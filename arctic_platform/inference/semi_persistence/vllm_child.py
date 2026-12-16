"""vLLM child process loop.

Spawned by the worker process.  Owns CUDA and vLLM.
Reads (cmd, kwargs) from a pipe, puts results on result_queue.

Init loads real weights (load_format=auto) so that vLLM runs
process_weights_after_loading and produces its internal kernel format
(Marlin-packed for GPTQ, cutlass layout for FP8, plain tensors for
BF16).

The generate path drives LLMEngine directly via add_request() + step()
instead of using the blocking LLM.generate().  This allows the child
to accept new generate requests (and other commands) while the engine
is actively decoding, enabling concurrent request handling without
asyncio or extra threads.

Attach allocates CPU memory sized to model.named_parameters() plus any
weight-pool storage they do not cover (see _semip_param_tensors).  Stage
snapshots the post-processed GPU weights into that buffer.
plan_restore_weights walks the param index once and caches a chunk plan
(chunk_lo, chunk_hi, members) bounded by max_buffer_bytes.  If the host
buffer is pageable it also forms a small pinned double buffer (buffer_bytes
split into two halves) that restore_weights stages through.
restore_weights then loops over the cached plan: per chunk, copy a
slice of host memory into a single reused GPU staging buffer -- directly,
or half by half through the double buffer -- and scatter into model parameters by
name.  If no plan is cached, restore_weights falls back to a single-chunk
path.

All of that state lives on each vLLM worker (``worker._semip_*``) and
runs there via ``collective_rpc``, not in this process.  At TP>1 the
callable is cloudpickled into every worker subprocess, so a buffer held
here would be copied by value per worker and its writes discarded; each
rank also owns a different shard of the parameters.  The same code path
serves TP=1, where the single worker is in-process.
"""
import ctypes, json, os, re, shutil, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor


def _drop_caps_for_portable_image():
    """Zero this process's Linux capabilities so its CRIU image restores on
    nodes whose capability bounding set can't grant them.

    Must run in the spawned vLLM child BEFORE ``import torch`` -- torch/vLLM
    spawn many background threads (cuda, jemalloc, hf-xet, gloo, ...) and
    CRIU records credentials *per thread*.  A thread inherits the creating
    thread's capabilities, so dropping here (before any are created) yields
    an image where every task records an empty cap set; restore_creds()
    (capset) then trivially succeeds instead of failing with EPERM on a
    node lacking CAP_SYS_ADMIN etc.  (Dropping later, e.g. in
    prepare_criu_dump, would only affect the main thread and leave the
    others with full caps.)

    Gated by the internal _SEMIP_CHILD_DROP_CAPS signal (set transiently by
    the worker only across this child's spawn -- NOT a user-facing flag; the
    user-facing switch is SEMIP_UNPRIVILEGED) so ONLY the child drops -- the
    parent worker keeps its caps to seize this child with ``criu``.  Safe for
    inference: host pinning uses RLIMIT_MEMLOCK (unlimited on GPU nodes), not
    CAP_IPC_LOCK, and all sockets bind to unprivileged ports.

    NO_NEW_PRIVS is set for the restore, not for this process.  CRIU's
    restore_creds() trims the bounding set by calling PR_CAPBSET_DROP for
    every capability *absent from the recorded cap_bnd*, without first
    checking whether it is already absent from its own -- and the kernel's
    cap_prctl_drop() tests CAP_SETPCAP before it tests anything else, so an
    already-dropped capability still returns EPERM.  On a pod granting only
    CAP_CHECKPOINT_RESTORE + CAP_SYS_PTRACE that is fatal for all ~200 tasks
    (restorer.c:317 "Unable to drop capability 0", then BUG at
    restorer.c:820).

    `setcap cap_setpcap` on criu cannot fix it, and makes things worse rather
    than merely not better.  CAP_SETPCAP is outside that bounding set, and
    bprm_caps_from_vfs_caps() computes pP' = (pB & fP) | (pI & fI) and then
    returns EPERM if any file-permitted bit did not survive -- whenever the
    file's effective bit is set, which the +e we require for a root worker
    does.  So a criu carrying a capability the pod cannot grant fails to
    execve at all.  CRIU's own escape hatch is the image recording
    no_new_privs with an empty permitted set, in which case the EPERM
    degrades to a warning -- so set it here, where it lands in every task's
    recorded creds.
    """
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        PR_CAPBSET_DROP = 24
        PR_CAP_AMBIENT = 47
        PR_CAP_AMBIENT_CLEAR_ALL = 4
        PR_SET_DUMPABLE = 4
        PR_SET_NO_NEW_PRIVS = 38
        # Drop the bounding set first -- it needs CAP_SETPCAP, which the
        # capset() below removes.  EINVAL past the last valid cap is ignored.
        # These calls are expected to fail with EPERM on a pod that never had
        # CAP_SETPCAP; the image then records the pod's own bounding set, and
        # the NO_NEW_PRIVS below is what makes that restorable.
        for cap in range(64):
            libc.prctl(PR_CAPBSET_DROP, cap, 0, 0, 0)
        libc.prctl(PR_CAP_AMBIENT, PR_CAP_AMBIENT_CLEAR_ALL, 0, 0, 0)
        # Needs no privilege, is irreversible, and is inherited by every
        # thread and child forked after it -- which is why it belongs here,
        # before torch spawns any: CRIU dumps creds per thread.  It only
        # forbids gaining privilege through execve (setuid/setgid binaries and
        # file capabilities), and nothing the child execs wants that.  It must
        # not leak to the worker, which execs a file-capability `criu`.
        nnp = libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)

        class _CapHeader(ctypes.Structure):
            _fields_ = [("version", ctypes.c_uint32), ("pid", ctypes.c_int)]

        class _CapData(ctypes.Structure):
            _fields_ = [("effective", ctypes.c_uint32),
                        ("permitted", ctypes.c_uint32),
                        ("inheritable", ctypes.c_uint32)]

        _LINUX_CAPABILITY_VERSION_3 = 0x20080522
        hdr = _CapHeader(_LINUX_CAPABILITY_VERSION_3, 0)
        data = (_CapData * 2)()  # zero-initialized -> clears eff/prm/inh
        rc = libc.capset(ctypes.byref(hdr), ctypes.byref(data))
        # Keep the process dumpable so `criu` seizes it cleanly after
        # the credential change (capset can reset dumpable to suid_dumpable).
        libc.prctl(PR_SET_DUMPABLE, 1, 0, 0, 0)
        print(f"[semip] dropped capabilities for portable image "
              f"(capset rc={rc}, no_new_privs rc={nnp})", flush=True)
    except Exception as e:  # never block startup on a cap-drop failure
        print(f"[semip] cap-drop failed (continuing): {e}", flush=True)


# Internal signal (leading underscore): the worker sets _SEMIP_CHILD_DROP_CAPS
# only in this spawned child's environment when running unprivileged.  It is
# deliberately NOT the user-facing SEMIP_UNPRIVILEGED flag -- the worker itself
# imports this module and must keep its caps to run `criu` against this child.
if os.environ.get("_SEMIP_CHILD_DROP_CAPS") == "1":
    _drop_caps_for_portable_image()

import torch

import semip_logging

# Ensure this package dir is importable in the child + its TP worker
# subprocesses (worker_cls="_semip_worker.SemipGPUWorker" and ca_graph_rebind
# are resolved by bare module name).
_semip_here = os.path.dirname(os.path.abspath(__file__))
if _semip_here not in sys.path:
    sys.path.insert(0, _semip_here)

try:
    import ca_graph_rebind  # dense-TP graph reuse support
    _CA_REBIND_AVAILABLE = True
except Exception as _ca_e:  # best-effort: reuse degrades to full recapture
    _CA_REBIND_AVAILABLE = False
    ca_graph_rebind = None
    print(f"[semip-ca-rebind] unavailable: {_ca_e}", flush=True)


def _truncate_for_display(value, limit=200):
    """Truncate strings (or strings inside a list/tuple) to ``limit`` chars,
    appending ``...(<n> chars)`` when the original exceeds ``limit``.
    """
    if isinstance(value, str):
        if len(value) > limit:
            return f"{value[:limit]}...({len(value)} chars)"
        return value
    if isinstance(value, (list, tuple)):
        out = [_truncate_for_display(v, limit) for v in value]
        return out if isinstance(value, list) else tuple(out)
    return value


# Shard size / parallelism for save_weights + load_weights disk I/O.
_WEIGHTS_SHARD_BYTES = 2 * 2**30   # 2 GiB per shard
_WEIGHTS_IO_WORKERS = 8            # thread pool size for shard I/O

# Fraction of *measured* free VRAM the restore staging buffer may claim.
# The budget that reaches this file is predicted on the host from
# ``total_gpu_bytes * gpu_memory_utilization - weights``, which treats
# everything in the allotment that is not weights as available.  It is not:
# CUDA graph private pools, one CUDA context per rank *on every GPU* (NCCL
# P2P/CUMEM peer mapping maps them all), and activations sit in there too.
# On GLM-5.3 at TP=8 that came to ~9 GiB of headroom that did not exist.
_STAGING_FREE_FRACTION = 0.9

_cudart = ctypes.CDLL("libcudart.so")
_cudart.cudaHostUnregister.argtypes = [ctypes.c_void_p]
_cudart.cudaHostUnregister.restype = ctypes.c_int
_cudart.cudaHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
_cudart.cudaHostRegister.restype = ctypes.c_int
_cudart.cudaGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int)]
_cudart.cudaGetDevice.restype = ctypes.c_int
_cudart.cudaGetDeviceCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
_cudart.cudaGetDeviceCount.restype = ctypes.c_int
_cudart.cudaDeviceGetPCIBusId.argtypes = [ctypes.c_char_p, ctypes.c_int,
                                          ctypes.c_int]
_cudart.cudaDeviceGetPCIBusId.restype = ctypes.c_int
_cudart.cudaHostAlloc.argtypes = [ctypes.POINTER(ctypes.c_void_p),
                                  ctypes.c_size_t, ctypes.c_uint]
_cudart.cudaHostAlloc.restype = ctypes.c_int
_cudart.cudaFreeHost.argtypes = [ctypes.c_void_p]
_cudart.cudaFreeHost.restype = ctypes.c_int
_cudart.cudaGetErrorString.argtypes = [ctypes.c_int]
_cudart.cudaGetErrorString.restype = ctypes.c_char_p


def _cuda_err(ret):
    """``cudaError`` as ``<int> (<name>)``, which is what a reader needs."""
    try:
        text = _cudart.cudaGetErrorString(ctypes.c_int(ret))
        return f"{ret} ({(text or b'?').decode(errors='replace')})"
    except Exception:  # noqa: BLE001
        return str(ret)


_NVML_SO = "libnvidia-ml.so.1"
_NVML_P2P_CAPS_INDEX_READ = 0
# One directory per GPU on the *node*, named by its real PCI address. Measured
# 2026-09-22: a pod holding only /dev/nvidia1 still sees all eight entries here,
# so this is the node's inventory and not the pod's allocation -- useful for
# knowing the node width, and wrong to use as "an address we own".
_NVIDIA_PROC_GPUS = "/proc/driver/nvidia/gpus"


class _NvmlPciInfo(ctypes.Structure):
    """``nvmlPciInfo_t``. Only ``busId`` is read; the rest fixes the layout."""

    _fields_ = [
        ("busIdLegacy", ctypes.c_char * 16),
        ("domain", ctypes.c_uint),
        ("bus", ctypes.c_uint),
        ("device", ctypes.c_uint),
        ("pciDeviceId", ctypes.c_uint),
        ("pciSubSystemId", ctypes.c_uint),
        ("busId", ctypes.c_char * 32),
    ]


def _load_nvml():
    """``libnvidia-ml.so.1`` via ``dlopen``, the same way NCCL reaches it.

    NCCL does not link NVML; ``nvmlwrap.cc`` dlopens it and caches the function
    pointers. Loading it the same way keeps this probe answering the question
    NCCL asks rather than a nearby one.
    """
    lib = ctypes.CDLL(_NVML_SO)
    lib.nvmlErrorString.argtypes = [ctypes.c_int]
    lib.nvmlErrorString.restype = ctypes.c_char_p
    lib.nvmlInit_v2.argtypes = []
    lib.nvmlInit_v2.restype = ctypes.c_int
    lib.nvmlDeviceGetCount_v2.argtypes = [ctypes.POINTER(ctypes.c_uint)]
    lib.nvmlDeviceGetCount_v2.restype = ctypes.c_int
    lib.nvmlDeviceGetHandleByIndex_v2.argtypes = [ctypes.c_uint,
                                                  ctypes.POINTER(ctypes.c_void_p)]
    lib.nvmlDeviceGetHandleByIndex_v2.restype = ctypes.c_int
    lib.nvmlDeviceGetHandleByPciBusId_v2.argtypes = [ctypes.c_char_p,
                                                     ctypes.POINTER(ctypes.c_void_p)]
    lib.nvmlDeviceGetHandleByPciBusId_v2.restype = ctypes.c_int
    lib.nvmlDeviceGetIndex.argtypes = [ctypes.c_void_p,
                                       ctypes.POINTER(ctypes.c_uint)]
    lib.nvmlDeviceGetIndex.restype = ctypes.c_int
    lib.nvmlDeviceGetPciInfo_v3.argtypes = [ctypes.c_void_p,
                                            ctypes.POINTER(_NvmlPciInfo)]
    lib.nvmlDeviceGetPciInfo_v3.restype = ctypes.c_int
    lib.nvmlDeviceGetP2PStatus.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                           ctypes.c_int,
                                           ctypes.POINTER(ctypes.c_uint)]
    lib.nvmlDeviceGetP2PStatus.restype = ctypes.c_int
    return lib


def _nvml_err(lib, ret):
    try:
        text = lib.nvmlErrorString(ctypes.c_int(ret))
        return f"{ret} ({(text or b'?').decode(errors='replace')})"
    except Exception:  # noqa: BLE001
        return str(ret)


def _local_pci_bus_ids():
    """The PCI addresses of the GPUs this pod actually holds, uppercased."""
    try:
        return sorted(name.upper() for name in os.listdir(_NVIDIA_PROC_GPUS))
    except OSError:
        return []


def _bus_id_variants(bus_id):
    """``bus_id`` in every spelling NVML might want, most literal first.

    Both domain widths and both cases. Ordered so the caller's own string is
    tried first and the answer stays attributable to it when it works.
    """
    out = []
    for text in (bus_id, bus_id.upper(), bus_id.lower()):
        parts = text.split(":")
        forms = [text]
        if len(parts) == 3:
            try:
                domain = int(parts[0], 16)
            except ValueError:
                domain = None
            if domain is not None:
                rest = ":".join(parts[1:])
                forms += ["%04X:%s" % (domain, rest), "%08X:%s" % (domain, rest),
                          "%04x:%s" % (domain, rest), "%08x:%s" % (domain, rest)]
        for form in forms:
            if form not in out:
                out.append(form)
    return out


def _nvml_probe(stale_bus_id):
    """Which of the seven lines in NCCL's ``commAlloc`` actually fails.

    A slot-mismatched TP>1 restore dies inside ``commAlloc``: the last NCCL line
    is ``Using network Socket`` and ``Init START`` -- logged immediately after
    ``commAlloc`` returns -- never appears. Between them sit
    ``ncclNvmlDeviceGetHandleByPciBusId(busId, &nvmlDev)`` and
    ``ncclNvmlDeviceGetIndex``, and the former returns ``ncclSystemError`` when
    NVML cannot resolve the address, which is the error observed.

    But the matching ``NVMLCHECK`` WARN (``nvmlDeviceGetHandleByPciBusId()
    failed: Not Found``) is *absent* from the logs while other NCCL WARNs are
    present, and there is a second path that would explain that silence:
    ``ncclNvmlDeviceGetHandleByPciBusId`` first calls
    ``ncclNvmlEnsureInitialized``, which returns a cached ``initResult`` with no
    new warning if NVML initialisation failed earlier -- and that init walks a
    P2P-status matrix over every visible device.

    So two candidates, indistinguishable from the logs. This separates them by
    making both calls directly:

    ``init`` / ``p2p_matrix``
        Reproduces ``ncclNvmlEnsureInitialized``. A failure here means the
        cached-init path, and the bus-ID lookup is never the real story.
    ``lookup_stale``
        The suspect call, on the address CUDA still reports from the dump node.
        ``NOT_FOUND`` here with a healthy init confirms the bus-ID reading.
    ``lookup_owned``
        Control, on an address NVML itself enumerated. It must succeed; if it
        does not, NVML is broken generally rather than confused by a stale id.

    Answered on hardware 2026-09-22, on a slot-mismatched TP=2 restore:
    ``init`` Success, ``p2p_matrix`` OK, ``lookup_owned`` Success,
    ``lookup_stale`` ``6 (Not Found)``. So it is the bus-ID lookup, and the
    cached-init path is not involved.

    Never raises: this runs on a restore that is already in trouble.
    """
    out = {}
    try:
        lib = _load_nvml()
    except BaseException as exc:  # noqa: BLE001
        return {"dlopen": f"{type(exc).__name__}: {exc}"}
    try:
        rc = lib.nvmlInit_v2()
        out["init"] = _nvml_err(lib, rc)
        if rc != 0:
            return out

        count = ctypes.c_uint(0)
        rc = lib.nvmlDeviceGetCount_v2(ctypes.byref(count))
        out["device_count"] = count.value if rc == 0 else _nvml_err(lib, rc)

        handles = []
        for i in range(count.value if rc == 0 else 0):
            h = ctypes.c_void_p()
            hrc = lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(i),
                                                    ctypes.byref(h))
            if hrc != 0:
                out.setdefault("handle_by_index_failures", []).append(
                    f"{i}: {_nvml_err(lib, hrc)}")
            else:
                handles.append(h)

        # The walk ncclNvmlEnsureInitialized performs. One bad pair is enough to
        # fail the init and poison every later call with a cached result.
        p2p_failures = []
        for i, a in enumerate(handles):
            for j, b in enumerate(handles):
                if i == j:
                    continue
                status = ctypes.c_uint(0)
                prc = lib.nvmlDeviceGetP2PStatus(
                    a, b, ctypes.c_int(_NVML_P2P_CAPS_INDEX_READ),
                    ctypes.byref(status))
                if prc != 0:
                    p2p_failures.append(f"{i}->{j}: {_nvml_err(lib, prc)}")
        out["p2p_matrix"] = ("OK (%d pairs)" % (len(handles) * (len(handles) - 1))
                             if not p2p_failures else p2p_failures)

        def lookup(bus_id):
            """Resolve ``bus_id``, trying every spelling before believing a miss.

            CUDA renders the domain in 8 hex digits (``00000000:8B:00.0``) and
            /proc in 4 (``0000:8b:00.0``). Without trying both, a formatting
            difference would read as ``NOT_FOUND`` and be mistaken for the very
            thing this probe exists to detect.
            """
            if not bus_id:
                return "no bus id to try"
            first_err = None
            for form in _bus_id_variants(bus_id):
                h = ctypes.c_void_p()
                lrc = lib.nvmlDeviceGetHandleByPciBusId_v2(
                    form.encode(), ctypes.byref(h))
                if lrc != 0:
                    if first_err is None:
                        first_err = _nvml_err(lib, lrc)
                    continue
                # NCCL's very next call, so a handle that resolves but cannot be
                # indexed still shows up as the failure it would cause.
                idx = ctypes.c_uint(0)
                irc = lib.nvmlDeviceGetIndex(h, ctypes.byref(idx))
                got = (f"OK -> index {idx.value}" if irc == 0
                       else f"handle OK but GetIndex {_nvml_err(lib, irc)}")
                return got if form == bus_id else f"{got} (as {form})"
            return f"{first_err} (tried {len(_bus_id_variants(bus_id))} spellings)"

        # The control has to be an address NVML *owns*, which is not the same as
        # an address on this node. Measured 2026-09-22: /proc/driver/nvidia/gpus
        # lists all eight node GPUs even in a one-GPU pod, so taking its first
        # entry tested a device the pod was never allocated and returned
        # NOT_FOUND for a reason that had nothing to do with the bug. Enumerate
        # through NVML instead, so a passing control really does mean "NVML can
        # resolve what it holds".
        owned = []
        for i, h in enumerate(handles):
            info = _NvmlPciInfo()
            prc = lib.nvmlDeviceGetPciInfo_v3(h, ctypes.byref(info))
            if prc == 0:
                owned.append(info.busId.decode(errors="replace"))
            else:
                out.setdefault("pci_info_failures", []).append(
                    f"{i}: {_nvml_err(lib, prc)}")
        out["owned_bus_ids"] = owned
        out["node_bus_ids"] = _local_pci_bus_ids()
        out["stale_bus_id"] = stale_bus_id
        out["lookup_stale"] = lookup(stale_bus_id)
        out["lookup_owned"] = lookup(owned[0] if owned else None)
    except BaseException as exc:  # noqa: BLE001
        out["probe_error"] = f"{type(exc).__name__}: {exc}"
    return out


def _unpin_buffer(buf):
    ret = _cudart.cudaHostUnregister(ctypes.c_void_p(buf.data_ptr()))
    if ret != 0:
        raise RuntimeError(f"cudaHostUnregister failed with cudaError={ret}")


def _repin_buffer(buf):
    ret = _cudart.cudaHostRegister(
        ctypes.c_void_p(buf.data_ptr()),
        ctypes.c_size_t(buf.numel() * buf.element_size()),
        ctypes.c_uint(0),
    )
    if ret != 0:
        raise RuntimeError(f"cudaHostRegister failed with cudaError={ret}")


def _install_faulthandler():
    """Make ``kill -USR1 <pid>`` dump every thread's Python stack.

    The 302 s post-restore warmup hangs left a rank burning a core in
    userspace with nothing in the log, and the image ships neither py-spy nor
    gdb. ``faulthandler`` is stdlib and needs no privilege at all, unlike ptrace
    -- which matters because the pod runs with ``CapEff: 0000000000000000``.

    Registered from ``_cuda_restore_probe`` because that already runs in every
    rank on the restore path, so a hung rank is always dumpable by the time
    anything can hang. The handler is left installed for the process's life.

    Never raises: this is diagnostics.
    """
    try:
        import faulthandler
        import signal
        if getattr(_install_faulthandler, "_done", False):
            return "already"
        faulthandler.register(signal.SIGUSR1, all_threads=True, chain=False)
        _install_faulthandler._done = True
        return "registered on SIGUSR1"
    except BaseException as exc:  # noqa: BLE001
        return f"unavailable: {type(exc).__name__}: {exc}"


def _cuda_restore_probe(worker):
    """What CUDA believes about this rank's device, and whether pinning works.

    Answers the question a failed ``reinit_nccl`` cannot. NCCL's init calls
    ``ncclCudaHostCalloc`` and, when that fails, returns ``ncclSystemError`` --
    surfaced as ``NCCL error: unhandled system error`` with the underlying
    ``cudaError`` discarded. Measured 2026-09-20 on a slot-mismatched restore,
    the last thing NCCL logs is ``init.cc:1994 Cuda Host Alloc`` and then it
    dies, so the pinned host allocation is the operation that fails and its
    error code is the one fact nobody has. This performs the same call directly
    and names the result.

    The device identity is recorded beside it because a restored rank carries
    its dump-time view: NCCL prints the *cached* ``busId`` (a5000, i.e. GPU
    slots 6,7) while the pod it landed in actually holds different PCI
    addresses. Printing both CUDA's answer and the physical one is how a stale
    mapping becomes visible rather than inferred.

    The ``nvml`` key carries ``_nvml_probe``, which narrows the failure from
    "somewhere in ``commAlloc``" to a specific call. See its docstring.

    Never raises. This is diagnostics on the path of a restore that is already
    in trouble; it must not be what breaks it.
    """
    out = {"rank": getattr(worker, "rank", "?")}
    out["faulthandler"] = _install_faulthandler()
    try:
        dev = ctypes.c_int(-1)
        out["get_device"] = _cuda_err(_cudart.cudaGetDevice(ctypes.byref(dev)))
        out["device"] = dev.value
        count = ctypes.c_int(-1)
        _cudart.cudaGetDeviceCount(ctypes.byref(count))
        out["device_count"] = count.value

        buf = ctypes.create_string_buffer(64)
        rc = _cudart.cudaDeviceGetPCIBusId(buf, 64, dev.value)
        out["pci_bus_id"] = (buf.value.decode(errors="replace") if rc == 0
                             else _cuda_err(rc))

        # The operation NCCL dies on, done in isolation. 4 KiB: the question is
        # whether pinning is possible at all, not how much of it.
        ptr = ctypes.c_void_p()
        rc = _cudart.cudaHostAlloc(ctypes.byref(ptr), ctypes.c_size_t(4096),
                                   ctypes.c_uint(0))
        out["cudaHostAlloc"] = _cuda_err(rc)
        if rc == 0:
            out["cudaFreeHost"] = _cuda_err(_cudart.cudaFreeHost(ptr))

        # Which line of commAlloc kills a slot-mismatched restore. Logged as its
        # own key so the answer is greppable rather than buried in prose.
        out["nvml"] = _nvml_probe(out.get("pci_bus_id"))
    except BaseException as exc:  # noqa: BLE001
        out["probe_error"] = f"{type(exc).__name__}: {exc}"
    return out


# ---------------------------------------------------------------------------
# Worker-local semi-persistence primitives (TP-safe).
#
# These run inside each vLLM worker via ``llm.collective_rpc``.  At TP>1 the
# callable is cloudpickled and executed in every worker process, so the
# staging buffer must live on the worker object (``worker._semip_*``), not in
# the vllm_child process -- a captured closure over a vllm_child-local buffer
# would be copied by value per worker and its writes discarded.  The same code
# path works at TP=1 (a single worker, in-process).  ``worker`` is whatever
# ``collective_rpc`` passes (the WorkerWrapperBase driver at TP=1, the real
# Worker at TP>1); attribute reads forward to the underlying Worker either way,
# and attribute writes persist across calls because the object is stable.
#
# Param names are namespaced ``main:p:`` / ``drafter:p:`` to match the layout
# built at attach so stage/restore dispatch each entry to the right tensor.
#
# Parameters are not all of the weights.  vLLM's triton_kernels MXFP4 MoE
# backends (gpt-oss on sm90) delete the expert Parameters in
# process_weights_after_loading and keep the swizzled experts as plain layer
# attributes, their scales in the quant method's PrecisionConfig.  A level-2
# sleep discards those with the rest of the "weights" pool, and wake_up maps
# memory under them that nothing refills.  So every storage in that pool which
# no parameter or buffer owns, and which a module reaches through its
# attributes, travels in the host copy too, as a ``main:s:`` / ``drafter:s:``
# entry: a flat uint8 view of the whole storage.  They follow every parameter,
# so a model that has none keeps the layout -- and the weight hash -- it had.
# ---------------------------------------------------------------------------
def _semip_weight_pool_ranges():
    """Sorted ``(start, end)`` of every CuMemAllocator allocation tagged "weights".

    Asleep allocations count: attach runs before wake_up_weights on a restore,
    and only addresses are compared, never contents.  ``None`` without vLLM's
    allocator, which semi-p always enables through sleep mode.
    """
    try:
        from vllm.device_allocator.cumem import CuMemAllocator
    except Exception:  # noqa: BLE001
        return None
    allocator = CuMemAllocator.instance
    if allocator is None:
        return None
    return sorted((int(ptr), int(ptr) + int(data.handle[1]))
                  for ptr, data in allocator.pointer_to_data.items()
                  if data.tag == "weights")


def _semip_unregistered_storages(module, prefix, excluded, ranges, max_depth=8):
    """``(name, uint8 view)`` of each weight-pool storage ``module`` reaches
    through attributes that is not in ``excluded``, named by its shortest path.

    The walk enters containers, dataclasses and plain objects (triton_kernels
    wraps its tensors in both), but not modules: ``named_modules`` visits those
    in the tree, and anything outside it is not this model's.  Breadth first,
    so the depth cap never hides an object a shorter path also reaches.
    """
    import bisect
    import collections
    import inspect
    starts = [lo for lo, _ in ranges]

    def in_pool(ptr):
        i = bisect.bisect_right(starts, ptr) - 1
        return i >= 0 and ptr < ranges[i][1]

    queue = collections.deque()
    for mod_name, mod in module.named_modules():
        for attr, value in vars(mod).items():
            if attr not in ("_parameters", "_buffers", "_modules"):
                queue.append((f"{mod_name}.{attr}" if mod_name else attr, value, 1))
    found, seen, visited = [], set(excluded), set()
    while queue:
        path, value, depth = queue.popleft()
        if isinstance(value, torch.Tensor):
            if not value.is_cuda:
                continue
            try:
                storage = value.untyped_storage()
                ptr = storage.data_ptr()
            except (RuntimeError, NotImplementedError):  # fake / meta tensors
                continue
            if storage.nbytes() and ptr not in seen and in_pool(ptr):
                seen.add(ptr)
                found.append((f"{prefix}{path}", torch.empty(
                    0, dtype=torch.uint8, device=value.device).set_(storage)))
            continue
        if (depth >= max_depth or id(value) in visited
                or isinstance(value, (torch.nn.Module, type, str, bytes))
                or inspect.ismodule(value) or inspect.isroutine(value)):
            continue
        if isinstance(value, dict):
            items = [(str(k), v) for k, v in value.items()]
        elif isinstance(value, (list, tuple, set, frozenset)):
            items = list(enumerate(value))
        elif hasattr(value, "__dict__"):
            items = list(vars(value).items())
        else:
            continue
        visited.add(id(value))
        queue.extend((f"{path}.{key}", item, depth + 1) for key, item in items)
    return found


# Which weight-pool storages outside named_parameters() are weights.  Only
# those go into the weight set, whose bytes key ``weights_hash``: the rest is
# scratch whose size or contents follow the engine config or the run (sparse
# attention top-k buffers sized by max_num_batched_tokens / max_num_seqs, GEMM
# lock workspaces, staged rows, prefetch ids, KV scales), and in the weight set
# it forked the hash of every config and backend.  It is still staged, as
# per-config state that rides the CRIU image (_semip_stage_state).  Anything
# not recognised as a weight is state, so a miss costs sharing, not a restore.
_WEIGHT_LIKE_PATH = re.compile(r"(^|\.)\w*weight(_scale\w*)?(\.|$)")


def _semip_weight_like(name):
    return bool(_WEIGHT_LIKE_PATH.search(name.split(":s:", 1)[-1]))


def _semip_param_tensors(worker, state=None):
    """Every tensor the host copy holds, by namespaced name, in layout order.

    ``state``, when given, collects the ``(name, view)`` of the weight-pool
    storages that are not weights; they are left out of the host copy."""
    mr = worker.model_runner
    models = [("main", mr.model)]
    get_draft_model = getattr(mr, "get_draft_model", None)
    if get_draft_model is not None:
        dm = get_draft_model()
    else:
        drafter = getattr(mr, "drafter", None)
        dm = getattr(drafter, "model", None) if drafter is not None else None
    if dm is not None:
        models.append(("drafter", dm))
    t = {}
    for ns, model in models:
        for n, p in model.named_parameters():
            t[f"{ns}:p:{n}"] = p.data
    ranges = _semip_weight_pool_ranges()
    if not ranges:
        return t
    # Buffers ride vLLM's own level-2 sleep snapshot and LoRA state its own
    # host copy (_semip_stage_lora), so neither is taken twice.
    excluded = {x.untyped_storage().data_ptr()
                for _, model in models
                for x in [*model.parameters(), *model.buffers()]}
    excluded |= {v.untyped_storage().data_ptr() for v in _semip_lora_views(worker)}
    for ns, model in models:
        for name, view in _semip_unregistered_storages(model, f"{ns}:s:", excluded, ranges):
            excluded.add(view.untyped_storage().data_ptr())
            if _semip_weight_like(name) and name not in getattr(worker, "_semip_volatile", ()):
                t[name] = view
            elif state is not None:
                state.append((name, view))
    return t


# Words per checksum chunk.  Integer sums upcast a copy of their input to
# int64, so the chunk bounds that copy (32 MiB) however large the storage.
_DIGEST_CHUNK = 1 << 22


def _semip_digest(view):
    """Content checksum of a GPU storage, computed on the device: the sum of
    its words and their position-weighted sum, so a permutation (reordered
    indices) shows too.  Both wrap mod 2**64."""
    flat = view.reshape(-1)
    if flat.numel() % 4 == 0:
        flat = flat.view(torch.int32)
    n = flat.numel()
    total = torch.zeros((), dtype=torch.int64, device=flat.device)
    weighted = torch.zeros((), dtype=torch.int64, device=flat.device)
    pos = torch.arange(1, min(n, _DIGEST_CHUNK) + 1, dtype=torch.int64,
                       device=flat.device)
    for start in range(0, n, _DIGEST_CHUNK):
        chunk = flat[start:start + _DIGEST_CHUNK].to(torch.int64)
        s = chunk.sum()
        total += s
        weighted += s * start + chunk.mul_(pos[:chunk.numel()]).sum()
    return int(total.item()), int(weighted.item())


def _semip_weight_like_digests(worker):
    """Checksums of the weight-like storages outside named_parameters()."""
    return {name: _semip_digest(view)
            for name, view in _semip_param_tensors(worker).items() if ":s:" in name}


def _semip_record_weight_digests(worker):
    """At the end of init: what the weight-like storages hold before serving."""
    worker._semip_weight_digests = _semip_weight_like_digests(worker)
    return len(worker._semip_weight_digests)


def _semip_check_weight_digests(worker):
    """Weights do not change while the engine serves; scratch does.  A
    weight-like storage whose contents changed since init (the dump's warm-up
    generate ran in between) is moved to per-config state, so it cannot fork
    the weight hash.

    Once per process, and the verdict is taken before the storages are read:
    a restored engine inherits it with the image, and its weights are still
    asleep (unmapped) when it attaches."""
    before = getattr(worker, "_semip_weight_digests", None)
    if before is None or getattr(worker, "_semip_digests_checked", False):
        return []
    worker._semip_digests_checked = True
    worker._semip_weight_digests = None
    after = _semip_weight_like_digests(worker)
    moved = sorted(n for n, d in after.items() if n in before and before[n] != d)
    _semip_mark_volatile(worker, moved)
    return moved


def _semip_mark_volatile(worker, names):
    """Treat ``names`` as state from now on.  Every rank gets the union of
    what any rank saw change, so the ranks agree on what a weight is."""
    worker._semip_volatile = set(getattr(worker, "_semip_volatile", ())) | set(names)
    return len(worker._semip_volatile)


def _semip_state_views(worker):
    """``(name, view)`` of the weight-pool storages that are not weights."""
    state = []
    _semip_param_tensors(worker, state=state)
    return state


def _semip_stage_state(worker):
    """Copy the non-weight weight-pool storages to host memory before a
    level-2 sleep discards them.  The copy is part of the process, so it rides
    the CRIU image with the config it belongs to."""
    views = _semip_state_views(worker)
    bufs = [torch.empty(v.numel(), dtype=torch.uint8) for _, v in views]
    for buf, (_, view) in zip(bufs, views):
        buf.copy_(view)
    torch.cuda.synchronize()
    worker._semip_state_bufs = (tuple(n for n, _ in views), bufs)
    return sum(b.numel() for b in bufs)


def _semip_restore_state(worker):
    """Put the staged state back after restore_weights.  Nothing staged
    (a cold start) leaves the storages as they are."""
    staged = getattr(worker, "_semip_state_bufs", None)
    if staged is None:
        return 0
    names, bufs = staged
    views = _semip_state_views(worker)
    if tuple(n for n, _ in views) != names or \
            [b.numel() for b in bufs] != [v.numel() for _, v in views]:
        raise RuntimeError("weight-pool state layout changed since it was staged")
    for buf, (_, view) in zip(bufs, views):
        view.copy_(buf)
    torch.cuda.synchronize()
    return sum(b.numel() for b in bufs)


def _semip_layout(worker):
    return [(name, d.nbytes, d.dtype, tuple(d.shape))
            for name, d in _semip_param_tensors(worker).items()]


def _semip_attach(worker):
    """Size the host copy and record the layout.

    ``_semip_rows`` is the weight set's layout, every entry at its offset in
    the shards.  ``_semip_index`` is the host copy's: a parameter kept in its
    own mapping (``worker._semip_host``, see host_weights) is read and written
    in place, so it has no room in the buffer and nothing stages or restores
    it.  Without one the two offsets agree."""
    layout = _semip_layout(worker)
    host = getattr(worker, "_semip_host", None) or {}
    index, rows = {}, []
    offset = total_size = 0
    for name, nbytes, dtype, shape in layout:
        rows.append((name, offset, nbytes, dtype, shape))
        offset += nbytes
        if name not in host:
            index[name] = (total_size, nbytes, dtype, shape)
            total_size += nbytes
    worker._semip_buf = torch.empty(total_size, dtype=torch.uint8)
    worker._semip_index = index
    worker._semip_rows = rows
    worker._semip_chunk_plan = None
    worker._semip_chunk_size = None
    worker._semip_pinned = False
    storages = [nb for name, nb, _, _ in layout if ":s:" in name]
    return (total_size, len(layout), len(storages), sum(storages))


def _semip_stage(worker):
    buf = worker._semip_buf
    index = worker._semip_index
    sources = _semip_param_tensors(worker)
    for name, (offset, nbytes, dtype, shape) in index.items():
        src = sources[name].contiguous().reshape(-1).view(torch.uint8)
        buf[offset:offset + nbytes].copy_(src, non_blocking=True)
    torch.cuda.synchronize()
    return buf.numel()


def _semip_unpin(worker):
    # The double buffer is registered memory too, and nothing registered may
    # be left when a cuda_checkpoint follows.
    _semip_free_double_buffer(worker)
    # Idempotent: the attach buffer starts unpinned, so a cudaHostUnregister on
    # an unregistered (or already-unpinned) buffer would hard-error.
    buf = getattr(worker, "_semip_buf", None)
    if buf is None or not getattr(worker, "_semip_pinned", False):
        return 0
    _unpin_buffer(buf)
    worker._semip_pinned = False
    return buf.numel()


def _semip_repin(worker):
    # Idempotent: a double cudaHostRegister would hard-error.
    buf = getattr(worker, "_semip_buf", None)
    if buf is None:
        return 0
    if getattr(worker, "_semip_pinned", False):
        return buf.numel()
    _repin_buffer(buf)
    worker._semip_pinned = True
    # restore_weights copies a pinned host copy directly; the chunk plan
    # stands, as it does not depend on how the copy is staged.
    _semip_free_double_buffer(worker)
    return buf.numel()


def _semip_form_double_buffer(worker, buffer_bytes, threads):
    """Pin two halves of ``buffer_bytes`` for restore_weights.

    Registered with cudaHostRegister rather than allocated with
    ``pin_memory=True``: torch's caching host allocator keeps freed pinned
    blocks, so the buffer could never be given back.  One event per half says
    when its last H2D copy is done; the copies run on a side stream.
    """
    half_bytes = int(buffer_bytes) // 2
    halves = []
    try:
        for _ in range(2):
            half = torch.empty(half_bytes, dtype=torch.uint8)
            _repin_buffer(half)
            halves.append(half)
    except BaseException:
        for half in halves:
            _unpin_buffer(half)
        raise
    worker._semip_double_buffer = {
        "halves": halves,
        "events": [torch.cuda.Event() for _ in halves],
        "stream": torch.cuda.Stream(device=worker.device),
        "half_bytes": half_bytes,
        "threads": max(1, int(threads)),
    }


def _semip_free_double_buffer(worker):
    db = getattr(worker, "_semip_double_buffer", None)
    if db is None:
        return 0
    db["stream"].synchronize()
    for half in db["halves"]:
        _unpin_buffer(half)
    worker._semip_double_buffer = None
    return 2 * db["half_bytes"]


def _semip_plan_load_weights(worker, max_buffer_bytes=None, buffer_bytes=None,
                             buffer_threads=None):
    buf = worker._semip_buf
    index = worker._semip_index
    total_bytes = buf.numel()
    cs = total_bytes if max_buffer_bytes is None else min(int(max_buffer_bytes), total_bytes)
    # ``max_buffer_bytes`` is a prediction made on the host, which cannot see
    # this device and sends one number for every rank.  Ask the driver the same
    # question instead: this runs under collective_rpc with the rank's device
    # current, and the buffer it is sizing is a plain cudaMalloc that the driver
    # -- not torch's bookkeeping -- has to satisfy.  min() only, so a measured
    # reading can shrink a plan but never grow one, and the reading is taken
    # where it is valid: weights are already resident (wake_up_weights) and the
    # KV cache is not yet mapped (wake_up_kv_cache runs after restore_weights).
    free_bytes, _ = torch.cuda.mem_get_info(worker.device)
    free_cap = int(_STAGING_FREE_FRACTION * free_bytes)
    clamped = free_cap < cs
    cs = min(cs, free_cap)
    plan = []
    cur = []
    cur_lo = 0
    for name, (off, nbytes, dtype, shape) in index.items():
        if nbytes > cs:
            raise RuntimeError(f"param {name} ({nbytes}B) exceeds chunk_size ({cs}B)")
        if cur and (off + nbytes - cur_lo) > cs:
            cur_hi = cur[-1][1] + cur[-1][2]
            plan.append((cur_lo, cur_hi, cur))
            cur = []
            cur_lo = off
        cur.append((name, off, nbytes, dtype, shape))
    if cur:
        cur_hi = cur[-1][1] + cur[-1][2]
        plan.append((cur_lo, cur_hi, cur))
    worker._semip_chunk_plan = plan
    worker._semip_chunk_size = cs
    # The double buffer is decided here, with the plan, and restore_weights
    # only uses it: a pinned host copy needs none, and buffer_bytes 0 (or
    # unset) asks for none, leaving the slow direct copy from pageable memory.
    _semip_free_double_buffer(worker)
    if (not getattr(worker, "_semip_pinned", False) and buffer_bytes
            and int(buffer_bytes) >= 2):
        _semip_form_double_buffer(worker, buffer_bytes, buffer_threads or 1)
    db = getattr(worker, "_semip_double_buffer", None)
    return {"bytes": total_bytes, "n_chunks": len(plan), "chunk_size": cs,
            "free_bytes": free_bytes, "clamped": clamped,
            "double_buffer_bytes": 2 * db["half_bytes"] if db else 0,
            "pinned": bool(getattr(worker, "_semip_pinned", False))}


def _semip_double_buffer_h2d(db, src, dst, pool):
    """Copy host ``src`` into device ``dst`` half by half through the double buffer.

    Filling a half is a host memcpy split across the pool (``copy_`` drops the
    GIL; vLLM workers run one OpenMP thread, so a single ``copy_`` would use
    one core).  Each half's H2D runs on the side stream while the other half
    fills, and a half is refilled only once its event says its copy is done.
    """
    halves, events, stream = db["halves"], db["events"], db["stream"]
    half_bytes, threads = db["half_bytes"], db["threads"]
    stream.wait_stream(torch.cuda.current_stream())
    n = src.numel()
    fill_s = wait_s = 0.0
    for i, off in enumerate(range(0, n, half_bytes)):
        k = i % 2
        m = min(half_bytes, n - off)
        t0 = time.perf_counter()
        events[k].synchronize()
        t1 = time.perf_counter()
        half = halves[k]
        step = -(-m // threads)
        list(pool.map(
            lambda a: half[a:min(a + step, m)].copy_(
                src[off + a:off + min(a + step, m)]),
            range(0, m, step)))
        fill_s += time.perf_counter() - t1
        wait_s += t1 - t0
        with torch.cuda.stream(stream):
            dst[off:off + m].copy_(half[:m], non_blocking=True)
            events[k].record(stream)
    t0 = time.perf_counter()
    stream.synchronize()
    return fill_s, wait_s + time.perf_counter() - t0


def _cpu_throttled():
    """``(nr_throttled, throttled_usec)`` from this pod's cgroup v2 ``cpu.stat``,
    or None where it cannot be read."""
    try:
        with open("/sys/fs/cgroup/cpu.stat") as f:
            stat = dict(line.split() for line in f if line.strip())
        return int(stat["nr_throttled"]), int(stat["throttled_usec"])
    except (OSError, KeyError, ValueError):
        return None


def _semip_restore_weights(worker):
    buf = worker._semip_buf
    index = worker._semip_index
    targets = _semip_param_tensors(worker)
    total_bytes = buf.numel()
    plan = worker._semip_chunk_plan
    cs = worker._semip_chunk_size
    if plan is None:
        plan = [(0, total_bytes,
                 [(n, o, nb, dt, sh) for n, (o, nb, dt, sh) in index.items()])]
        cs = total_bytes
    db = getattr(worker, "_semip_double_buffer", None)
    pool = (ThreadPoolExecutor(max_workers=db["threads"])
            if db is not None else None)
    # vLLM's extensible KV cache caps torch's allocator at what serving needs
    # (set_per_process_memory_fraction), and the cap outlives sleep and CRIU.
    # The staging buffer is sized against driver-free memory with the KV cache
    # unmapped, so it can exceed the cap; lift it for the copy, as vLLM's own
    # kv_cache_lent_for_weight_update does, and put it back once the buffer is
    # returned to the driver.
    kv_cache = getattr(getattr(worker, "model_runner", None), "extensible_kv_cache", None)
    torch_cap = getattr(kv_cache, "torch_memory_limit", None)
    if torch_cap is not None:
        kv_cache.set_torch_memory_limit(None)
    try:
        torch.cuda.synchronize()
        gpu_buf = torch.empty(cs, dtype=torch.uint8, device=worker.device)
        loaded = 0
        fill_s = h2d_s = scatter_s = 0.0
        try:
            for chunk_lo, chunk_hi, members in plan:
                n = chunk_hi - chunk_lo
                t0 = time.perf_counter()
                if db is not None:
                    fill, _ = _semip_double_buffer_h2d(db, buf[chunk_lo:chunk_hi], gpu_buf[:n], pool)
                    fill_s += fill
                else:
                    gpu_buf[:n].copy_(buf[chunk_lo:chunk_hi], non_blocking=True)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                for name, off, nbytes, dtype, shape in members:
                    start = off - chunk_lo
                    src = gpu_buf[start:start + nbytes].view(dtype).reshape(shape)
                    targets[name].copy_(src)
                    loaded += 1
                torch.cuda.synchronize()
                h2d_s += t1 - t0
                scatter_s += time.perf_counter() - t1
        finally:
            if pool is not None:
                pool.shutdown()
        gpu_buf.storage().resize_(0)
        del gpu_buf
    finally:
        # Return the staging buffer to the CUDA *driver*, not just to torch's
        # caching allocator.  resize_(0)/free only hands the ~cs-byte block back
        # to torch's pool (cudaMalloc arena); it stays reserved from the driver's
        # point of view.  The next step, wake_up(["kv_cache"]), maps the KV cache
        # via vLLM's cumem allocator (cuMemCreate/cuMemMap), which allocates from
        # driver-free memory -- so a torch-cached staging block (up to the full
        # 50+ GiB weight size at chunk_size == total) starves it and the KV map
        # OOMs.  empty_cache() releases torch's cached blocks so cumem can map.
        torch.cuda.empty_cache()
        if torch_cap is not None:
            kv_cache.set_torch_memory_limit(torch_cap)
    return {"bytes": total_bytes, "loaded": loaded,
            "n_chunks": len(plan), "chunk_size": cs,
            "staging": "double_buffer" if db is not None else "direct",
            "h2d_s": h2d_s, "fill_s": fill_s, "scatter_s": scatter_s}


def _semip_detach(worker):
    _semip_free_double_buffer(worker)
    buf = getattr(worker, "_semip_buf", None)
    total = buf.numel() if buf is not None else 0
    if buf is not None and getattr(worker, "_semip_pinned", False):
        _unpin_buffer(buf)
    worker._semip_buf = None
    worker._semip_index = None
    worker._semip_rows = None
    worker._semip_chunk_plan = None
    worker._semip_chunk_size = None
    worker._semip_pinned = False
    return total


# LoRA state -- the adapter slots, their enabled flags and the punica index
# buffers -- lives in plain tensor attributes that vLLM allocates with the
# weights, so a level-2 sleep discards it as well.  It is not in the host copy:
# a dumped engine holds no adapter, so the image would only carry empty slots.
# A serving child stages it into a host buffer of its own before every sleep,
# because adapters load and swap slots without any call semi-p sees, and puts
# it back after restore_weights.  The first restore after CRIU has nothing
# staged and zeroes it instead, which is the state vLLM creates it in.
def _semip_lora_manager(worker):
    return getattr(getattr(worker.model_runner, "lora_manager", None),
                   "_adapter_manager", None)


def _semip_lora_views(worker):
    """A flat byte view of each CUDA storage behind the LoRA state, in a fixed order."""
    manager = _semip_lora_manager(worker)
    if manager is None:
        return []
    from vllm.lora.layers import BaseLayerWithLoRA

    model = worker.model_runner.model
    owned = {t.untyped_storage().data_ptr()
             for t in [*model.parameters(), *model.buffers()]}
    holders = [m for m in model.modules() if isinstance(m, BaseLayerWithLoRA)]
    holders += list(getattr(manager, "punica_wrapper_mapping", {}).values())

    # The punica wrapper keeps its per-batch metadata in dataclasses
    # (LoRAKernelMeta), so the walk enters those as well as containers.
    import dataclasses

    visited = set()

    def tensors(value):
        if isinstance(value, torch.Tensor):
            yield value
            return
        if id(value) in visited:
            return
        if isinstance(value, (list, tuple, dict)):
            visited.add(id(value))
            for item in (value.values() if isinstance(value, dict) else value):
                yield from tensors(item)
        elif dataclasses.is_dataclass(value) and not isinstance(value, type):
            visited.add(id(value))
            for item in vars(value).values():
                yield from tensors(item)

    seen, views = set(), []
    for holder in holders:
        for value in vars(holder).values():
            for t in tensors(value):
                storage = t.untyped_storage()
                ptr = storage.data_ptr()
                if not t.is_cuda or ptr in owned or ptr in seen or storage.nbytes() == 0:
                    continue
                seen.add(ptr)
                views.append(torch.empty(0, dtype=torch.uint8, device=t.device).set_(storage))
    return views


def _semip_stage_lora(worker):
    views = _semip_lora_views(worker)
    bufs = getattr(worker, "_semip_lora_bufs", None)
    if bufs is None or [b.numel() for b in bufs] != [v.numel() for v in views]:
        bufs = [torch.empty(v.numel(), dtype=torch.uint8) for v in views]
        worker._semip_lora_bufs = bufs
    for buf, view in zip(bufs, views):
        buf.copy_(view)
    torch.cuda.synchronize()
    return sum(b.numel() for b in bufs)


def _semip_restore_lora(worker):
    views = _semip_lora_views(worker)
    bufs = getattr(worker, "_semip_lora_bufs", None)
    if bufs is None:
        for view in views:
            view.zero_()
    else:
        if [b.numel() for b in bufs] != [v.numel() for v in views]:
            raise RuntimeError("LoRA state layout changed since it was staged")
        for buf, view in zip(bufs, views):
            view.copy_(buf)
    torch.cuda.synchronize()
    manager = _semip_lora_manager(worker)
    if manager is not None:
        # Makes the next step rebuild the punica metadata rather than trust
        # what was put back: zeroes after CRIU map every token to slot 0.
        manager._last_mapping = None
        manager._last_slot_layout = None
    return sum(v.numel() for v in views)


def _semip_lora_wrappers(worker):
    """``{namespace: names of the modules that are vLLM LoRA wrappers}``.

    With LoRA enabled vLLM replaces each layer it can adapt by a
    ``BaseLayerWithLoRA`` holding the original as ``base_layer``, so the
    layer's parameters gain a ``.base_layer.`` segment while their bytes,
    order and shapes stay what they are without LoRA.  Empty without LoRA."""
    if _semip_lora_manager(worker) is None:
        return {}
    from vllm.lora.layers import BaseLayerWithLoRA

    mr = worker.model_runner
    models = [("main", mr.model)]
    get_draft_model = getattr(mr, "get_draft_model", None)
    if get_draft_model is not None:
        dm = get_draft_model()
    else:
        drafter = getattr(mr, "drafter", None)
        dm = getattr(drafter, "model", None) if drafter is not None else None
    if dm is not None:
        models.append(("drafter", dm))
    return {ns: {name for name, m in model.named_modules()
                 if isinstance(m, BaseLayerWithLoRA)}
            for ns, model in models}


def _semip_canonical_name(name, wrappers):
    """``name`` without the ``base_layer`` segments LoRA wrappers inserted:
    only one that follows the path of a module in ``wrappers`` is dropped."""
    ns, _, rest = name.partition(":")
    wrapped = wrappers.get(ns)
    if not wrapped:
        return name
    kind, _, path = rest.partition(":")
    parts, prefix = [], ""
    for part in path.split("."):
        dropped = part == "base_layer" and prefix in wrapped
        prefix = f"{prefix}.{part}" if prefix else part
        if not dropped:
            parts.append(part)
    return f"{ns}:{kind}:{'.'.join(parts)}"


def _semip_canonical_names(worker, names):
    """The names the weight set records for ``names``: a LoRA engine's are the
    full engine's, so the two share one weight set.  Raises if two map to one."""
    wrappers = _semip_lora_wrappers(worker)
    if not any(wrappers.values()):
        return list(names)
    out, seen = [], {}
    for name in names:
        canonical = _semip_canonical_name(name, wrappers)
        if canonical in seen:
            raise RuntimeError(
                f"{seen[canonical]} and {name} would both be {canonical} in the "
                f"weight set once the LoRA wrappers' base_layer is dropped")
        seen[canonical] = name
        out.append(canonical)
    return out


def _semip_segments(worker):
    """The weight set's bytes as ``(lo, hi, source)`` runs, in order.

    ``source`` is the run's offset in the host copy, or the name of a
    parameter that lives in its own mapping (``worker._semip_host``).
    Neighbouring host-copy entries merge, so a model with no such parameter
    is one run, the whole buffer."""
    host = getattr(worker, "_semip_host", None) or {}
    segments = []
    for name, off, nbytes, _, _ in worker._semip_rows:
        if name in host:
            segments.append((off, off + nbytes, name))
        elif segments and isinstance(segments[-1][2], int) and segments[-1][1] == off:
            segments[-1] = (segments[-1][0], off + nbytes, segments[-1][2])
        else:
            segments.append((off, off + nbytes, worker._semip_index[name][0]))
    return segments


def _semip_read_into(path, pos, dst):
    """Read ``len(dst)`` bytes of ``path`` from ``pos`` into ``dst``; how many arrived."""
    got = 0
    with open(path, "rb", buffering=0) as f:
        if pos:
            f.seek(pos)
        while got < len(dst):
            r = f.readinto(dst[got:])
            if not r:
                break
            got += r
    return got


def _semip_save_weights(worker, weights_dir, shard_bytes=None, io_workers=None):
    buf = worker._semip_buf
    rows = worker._semip_rows
    names = _semip_canonical_names(worker, [name for name, *_ in rows])
    shard_bytes = int(shard_bytes or _WEIGHTS_SHARD_BYTES)
    workers = int(io_workers or _WEIGHTS_IO_WORKERS)
    # TP1 keeps the flat weights/ layout; TP>1 fans out per-rank shards into
    # weights/rank{R}/, since each rank holds a different slice of the params.
    rank_dir = (weights_dir if _semip_tp_size(worker) <= 1
                else os.path.join(weights_dir, f"rank{worker.rank}"))
    if os.path.exists(rank_dir):
        try:
            shutil.rmtree(rank_dir)
        except PermissionError as e:
            raise RuntimeError(
                f"cannot clear stale weights at {rank_dir}: {e}. They were "
                f"written by a run under a different uid; remove them by hand "
                f"as that user and re-run save_weights()") from e
    os.makedirs(rank_dir, exist_ok=True)

    host = getattr(worker, "_semip_host", None) or {}
    total = sum(nbytes for _, _, nbytes, _, _ in rows)
    mv = memoryview(buf.numpy())
    segments = _semip_segments(worker)
    ranges = []
    lo = 0
    i = 0
    while lo < total:
        hi = min(lo + shard_bytes, total)
        ranges.append((i, lo, hi))
        lo = hi
        i += 1

    def _write_shard(i, lo, hi):
        fd = os.open(os.path.join(rank_dir, f"shard_{i:04d}.bin"),
                     os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        try:
            for s_lo, s_hi, src in segments:
                a, b = max(lo, s_lo), min(hi, s_hi)
                if a >= b:
                    continue
                if isinstance(src, int):
                    view = mv[src + a - s_lo:src + b - s_lo]
                else:
                    view = host[src].view()[a - s_lo:b - s_lo]
                pos = 0
                while pos < len(view):
                    pos += os.write(fd, view[pos:])
            os.fsync(fd)
        finally:
            os.close(fd)

    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(ranges)))) as ex:
        for fu in [ex.submit(_write_shard, *r) for r in ranges]:
            fu.result()

    manifest = {
        "total_bytes": total,
        "n_params": len(rows),
        "shard_bytes": shard_bytes,
        "shards": [{"name": f"shard_{i:04d}.bin", "offset": lo, "nbytes": hi - lo}
                   for (i, lo, hi) in ranges],
        "layout": [[name, off, nbytes, str(dtype), list(shape)]
                   for name, (_, off, nbytes, dtype, shape) in zip(names, rows)],
    }
    with open(os.path.join(rank_dir, "weights_meta.json"), "w") as f:
        json.dump(manifest, f)
    return total


def _semip_load_weights(worker, weights_dir, io_workers=None):
    """Read the shards into the host copy.  Parameters kept in their own
    mapping are skipped: refill_host_weights reads those.

    Names are compared canonically (``_semip_canonical_names``) on both
    sides, so a LoRA engine loads a full engine's weight set, the other way
    round, and its own from before the names were canonical."""
    buf = worker._semip_buf
    workers = int(io_workers or _WEIGHTS_IO_WORKERS)
    rank_dir = (weights_dir if _semip_tp_size(worker) <= 1
                else os.path.join(weights_dir, f"rank{worker.rank}"))
    meta_path = os.path.join(rank_dir, "weights_meta.json")
    with open(meta_path) as f:
        manifest = json.load(f)

    rows = worker._semip_rows
    total = sum(nbytes for _, _, nbytes, _, _ in rows)
    if int(manifest["total_bytes"]) != total:
        raise RuntimeError(
            f"weights size mismatch: manifest {manifest['total_bytes']}B but "
            f"attached layout {total}B (config/model changed?)")
    wrappers = _semip_lora_wrappers(worker)
    names = _semip_canonical_names(worker, [name for name, *_ in rows])
    cur_layout = [[name, off, nbytes, str(dtype)]
                  for name, (_, off, nbytes, dtype, _) in zip(names, rows)]
    man_layout = [[_semip_canonical_name(row[0], wrappers), row[1], row[2], row[3]]
                  for row in manifest.get("layout", [])]
    if man_layout and man_layout != cur_layout:
        raise RuntimeError("weights layout mismatch between manifest and "
                           "attached model (param order/sizes/dtypes differ)")

    mv = memoryview(buf.numpy())
    shards = manifest["shards"]
    segments = [s for s in _semip_segments(worker) if isinstance(s[2], int)]

    def _read_shard(s):
        lo = int(s["offset"])
        hi = lo + int(s["nbytes"])
        path = os.path.join(rank_dir, s["name"])
        for s_lo, s_hi, src in segments:
            a, b = max(lo, s_lo), min(hi, s_hi)
            if a >= b:
                continue
            got = _semip_read_into(path, a - lo, mv[src + a - s_lo:src + b - s_lo])
            if got != b - a:
                raise RuntimeError(f"{s['name']}: read {got} != {b - a}")

    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(shards)))) as ex:
        for fu in [ex.submit(_read_shard, s) for s in shards]:
            fu.result()
    return buf.numel()


# Parameters kept in their own mapping (host_weights, on the worker as
# ``_semip_host``).  Each target reports ``down``: whether any of them is
# unregistered, which the child refuses to serve on.
def _semip_host_census(worker):
    host = getattr(worker, "_semip_host", None)
    return host.census() if host else {"n": 0, "bytes": 0, "down": False}


def _semip_unpin_host(worker):
    host = getattr(worker, "_semip_host", None)
    return host.unpin() if host else {"n": 0, "bytes": 0, "down": False}


def _semip_repin_host(worker):
    host = getattr(worker, "_semip_host", None)
    return host.repin() if host else {"n": 0, "bytes": 0, "down": False}


def _semip_release_host_weights(worker):
    host = getattr(worker, "_semip_host", None)
    if not host:
        return {"n": 0, "bytes": 0, "released": [], "kept": [], "seconds": 0.0,
                "down": False}
    return {"rank": worker.rank, **host.release()}


def _semip_refill_host_weights(worker, weights_dir, io_workers=None):
    """Read each released parameter's bytes from the shards straight into its
    mapping, then register and check them all (``HostWeights.finish_refill``).

    Raises before anything serves on a missing or mismatched manifest entry,
    a short read, a failed registration or a wrong checksum."""
    host = getattr(worker, "_semip_host", None)
    if not host:
        return {"n": 0, "refilled": 0, "refilled_bytes": 0, "down": False}
    released = [name for name, e in host.items() if e.dropped]
    t0 = time.perf_counter()
    if released:
        workers = int(io_workers or _WEIGHTS_IO_WORKERS)
        rank_dir = (weights_dir if _semip_tp_size(worker) <= 1
                    else os.path.join(weights_dir, f"rank{worker.rank}"))
        with open(os.path.join(rank_dir, "weights_meta.json")) as f:
            manifest = json.load(f)
        wrappers = _semip_lora_wrappers(worker)
        where = {_semip_canonical_name(row[0], wrappers): (int(row[1]), int(row[2]))
                 for row in manifest.get("layout", [])}
        shards = [(os.path.join(rank_dir, s["name"]), int(s["offset"]),
                   int(s["offset"]) + int(s["nbytes"])) for s in manifest["shards"]]
        pieces = []
        for name in released:
            entry = host[name]
            off, nbytes = where.get(_semip_canonical_name(name, wrappers), (None, None))
            if nbytes != entry.nbytes:
                raise RuntimeError(
                    f"{name}: {entry.nbytes} B in the image but "
                    f"{'absent' if nbytes is None else f'{nbytes} B'} in "
                    f"{rank_dir}/weights_meta.json")
            entry.open()
            dst = entry.view()
            for path, lo, hi in shards:
                a, b = max(lo, off), min(hi, off + nbytes)
                if a < b:
                    pieces.append((name, path, a - lo, dst[a - off:b - off]))
            covered = sum(len(p[3]) for p in pieces if p[0] == name)
            if covered != nbytes:
                raise RuntimeError(f"{name}: the shards in {rank_dir} cover "
                                   f"{covered} of its {nbytes} B")

        def _read(piece):
            name, path, pos, dst = piece
            got = _semip_read_into(path, pos, dst)
            if got != len(dst):
                raise RuntimeError(f"{name}: {os.path.basename(path)} read "
                                   f"{got} != {len(dst)}")

        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(pieces)))) as ex:
            for fu in [ex.submit(_read, p) for p in pieces]:
                fu.result()
    out = host.finish_refill(released, read_s=time.perf_counter() - t0)
    return {"rank": worker.rank, **out}


# ---------------------------------------------------------------------------
# TP>1 NCCL teardown / reinit around CRIU (worker-local, via collective_rpc).
#
# CRIU cannot restore live NCCL communicators or CustomAllreduce IPC handles,
# so they are torn down before checkpoint and rebuilt after restore.  The
# teardown is always graph-preserving (unilateral ncclCommAbort, not the
# collective ncclCommDestroy that a live captured graph would deadlock); for
# MoE/EP the abort must also be concurrent (see _nccl_abort_comms_concurrent).
#
# Graph reuse is the only mode.  There was a `full` alternative -- drop the
# preserved graphs and rebuild them with capture_model() -- selectable at dump
# time through SEMIP_GRAPH_MODE.  Retired 2026-09-24 after wave 10 (17/17) and
# GLM-5.3 at TP=8: reuse-against-a-warm-image is the only method we trust, so
# it is the only one anyone can select.  Warming the image is likewise no longer
# a knob; it is part of `init`.  See skills/tp_DESIGN.md section 5.
# ---------------------------------------------------------------------------


# (env var, directory under <model_dir>/compilation). Every library here loads
# what it compiled by path -- dlopen() of a .so, cuModuleLoad() of a .cubin --
# so CRIU records the file and needs it at restore. Defaults are node-local:
# ~/.triton, ~/.cache/vllm, /tmp/torchinductor_*, ~/.cache/flashinfer,
# ~/.humming/cache, ~/.tilelang/cache, ~/.cache/tvm-ffi,
# ~/.cache/torch_extensions, /tmp/<user>/quack_cache.
#
# DG_JIT_CACHE_DIR is where vLLM points DeepGEMM anyway (VLLM_CACHE_ROOT/
# deep_gemm), but only once its lazy init runs; pinning it here covers a
# DeepGEMM JIT that happens before that.
_COMPILE_CACHE_DIRS = (
    ("TRITON_CACHE_DIR", "triton"),
    ("VLLM_CACHE_ROOT", "vllm"),
    ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
    ("FLASHINFER_WORKSPACE_BASE", "flashinfer"),
    ("DG_JIT_CACHE_DIR", os.path.join("vllm", "deep_gemm")),
    ("HUMMING_CACHE_DIR", "humming"),
    ("TILELANG_CACHE_DIR", "tilelang"),
    ("TVM_FFI_CACHE_DIR", "tvm-ffi"),
    ("TORCH_EXTENSIONS_DIR", "torch_extensions"),
    ("QUACK_CACHE_DIR", "quack"),
)
_COMPILE_CACHE_ENVS = tuple(env for env, _ in _COMPILE_CACHE_DIRS)


def _pin_compile_caches(model_dir):
    """Point every JIT cache at ``<model_dir>/compilation/<name>``.

    Has to run before vLLM is imported: FlashInfer resolves its root at import
    and humming memoizes its cache dir on first use.
    """
    _compile_root = os.path.join(model_dir, "compilation")
    for env, sub in _COMPILE_CACHE_DIRS:
        cache_dir = os.path.join(_compile_root, sub)
        os.environ[env] = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
    return _compile_root


def _compile_cache_fingerprint(budget_s=2.0):
    """File count and byte total under each JIT cache dir.

    Taken on both sides of the checkpoint. The caches are pinned into
    ``<model_dir>/compilation`` so CRIU can find the dlopen'd .so's at restore,
    which also puts them on shared storage, outside the image, writable by every
    instance of this model at once. With a reading from each side, a restore that
    JIT-compiles a kernel can be attributed: absent from the cache means it was
    never built, present means the restored process missed the cache key. Those
    have different fixes and are indistinguishable today.

    Time-boxed rather than exhaustive -- this walks a network filesystem, and a
    truncated count compared against another truncated count is still a signal.
    """
    out = {}
    deadline = time.monotonic() + budget_s
    for env in _COMPILE_CACHE_ENVS:
        path = os.environ.get(env)
        if not path:
            continue
        n = total = 0
        truncated = False
        try:
            for root, _dirs, files in os.walk(path):
                for fn in files:
                    try:
                        total += os.stat(os.path.join(root, fn)).st_size
                        n += 1
                    except OSError:
                        pass
                if time.monotonic() > deadline:
                    truncated = True
                    break
        except OSError:
            continue
        out[env] = {"files": n, "bytes": total, "truncated": truncated}
    return out


_MISSING = object()
_LIBNCCL = None


def _semip_config_value(config, key, default=None):
    """Read ``key`` from a vllm config object or dict, falling back to its
    nested ``parallel_config``."""
    if config is None:
        return default
    if isinstance(config, dict):
        if key in config:
            return config[key]
        pc = config.get("parallel_config")
    else:
        if hasattr(config, key):
            return getattr(config, key)
        pc = getattr(config, "parallel_config", None)
    if pc is not None:
        if isinstance(pc, dict):
            if key in pc:
                return pc[key]
        elif hasattr(pc, key):
            return getattr(pc, key)
    return default


def _semip_tp_size(worker):
    return int(_semip_config_value(
        getattr(worker, "vllm_config", None), "tensor_parallel_size", 1) or 1)


def _is_arctic_parallel_worker(worker):
    # Ulysses / shift SP is out of scope for this port (dense TP + EP only).
    return False


def _iface_ip(ifname):
    """IPv4 address of *ifname*, read live from the kernel."""
    import fcntl
    import socket as _sock
    import struct
    s = _sock.socket(_sock.AF_INET, _sock.SOCK_DGRAM)
    try:
        packed = fcntl.ioctl(s.fileno(), 0x8915,  # SIOCGIFADDR
                             struct.pack("256s", ifname[:15].encode()))
    finally:
        s.close()
    return _sock.inet_ntoa(packed[20:24])


def _clear_fd_backed_nccl_env():
    """Drop restored NCCL/OFI env that points at process-local fds (closed
    before CRIU save), so the next NCCL init regenerates them."""
    native_keys = (
        "NCCL_TOPO_FILE", "NCCL_TUNER_PLUGIN", "NCCL_NETDEVS_POLICY",
        "NCCL_NET_FORCE_FLUSH", "NCCL_NVLS_CHUNKSIZE",
        "NCCL_NVLSTREE_MAX_CHUNKSIZE", "NCCL_P2P_NET_CHUNKSIZE",
        "FI_EFA_FORK_SAFE",
    )
    for key in native_keys:
        os.environ.pop(key, None)
        os.unsetenv(key)
    for key, value in list(os.environ.items()):
        if key == "NCCL_TOPO_FILE" or (
                key.startswith("NCCL_") and value.startswith("/proc/self/fd/")):
            os.environ.pop(key, None)
            os.unsetenv(key)


def _nccl_abort_comm(comm):
    """ncclCommAbort(comm) via ctypes -- UNILATERAL and non-blocking, unlike the
    collective ncclCommDestroy which deadlocks when a live captured graph or an
    overlapping MoE/EP topology pins the comm."""
    global _LIBNCCL
    if _LIBNCCL is None:
        _LIBNCCL = ctypes.CDLL("libnccl.so.2")
        _LIBNCCL.ncclCommAbort.restype = ctypes.c_int
        _LIBNCCL.ncclCommAbort.argtypes = [ctypes.c_void_p]
    cp = comm if isinstance(comm, ctypes.c_void_p) else ctypes.c_void_p(int(comm))
    return _LIBNCCL.ncclCommAbort(cp)


def _nccl_abort_comms_concurrent(targets, timeout=60.0, after_fire=None):
    """Abort a set of pynccl comms CONCURRENTLY (one thread each).  Sequential
    abort deadlocks on DeepSeek-style overlapping world/tp/dp/ep comms: the
    shared per-rank proxy only drains once every comm's abort flag is set.  The
    ``after_fire`` hook sets the torch ProcessGroupNCCL abort flags while the
    pynccl aborts are in flight, so all flags are set together.

    Returns ``(results, stuck)``: ``stuck`` names the comms whose abort was
    still running at the deadline."""
    import threading
    import time as _t
    results = {}

    def _worker(nm, ptr):
        try:
            results[nm] = ("ok", _nccl_abort_comm(ptr))
        except BaseException as e:  # noqa: BLE001
            results[nm] = ("err", f"{type(e).__name__}: {e}")

    threads = []
    for nm, ptr in targets:
        th = threading.Thread(target=_worker, args=(nm, ptr), daemon=True)
        th.start()
        threads.append(th)
    if after_fire is not None:
        try:
            after_fire()
        except BaseException:  # noqa: BLE001
            pass
    deadline = _t.monotonic() + timeout
    for th in threads:
        th.join(max(0.0, deadline - _t.monotonic()))
    stuck = [nm for (nm, _ptr), th in zip(targets, threads) if th.is_alive()]
    return results, stuck


def _abort_torch_process_groups():
    """Abort (non-blocking) every torch NCCL process group so the subsequent
    clean destroy does not deadlock on a comm a live graph still pins."""
    import torch
    from torch.distributed import distributed_c10d as c
    try:
        world = getattr(c, "_world", None)
        pg_map = dict(getattr(world, "pg_map", {}) or {})
        for pg in list(pg_map.keys()):
            try:
                be = pg._get_backend(torch.device("cuda"))
            except Exception:  # noqa: BLE001
                be = None
            fn = getattr(be, "abort", None) or getattr(pg, "abort", None)
            if fn is not None:
                fn()
    except Exception:  # noqa: BLE001
        pass


def _mark_rst_on_close(fd_int):
    """Set SO_LINGER(1,0) on an inet TCP socket so its eventual close sends RST
    (skips TIME_WAIT) -> avoids restore-time EADDRINUSE on the rebind. AF_UNIX
    and non-stream sockets are left untouched. Operates on a *dup* so we never
    close the worker's live fd here -- the option lives on the shared socket, so
    the original fd RSTs when it is finally closed by teardown/CRIU-kill."""
    import socket, struct
    try:
        dup = os.dup(fd_int)
    except OSError:
        return None
    try:
        s = socket.socket(fileno=dup)   # Linux auto-detects family/type/proto
    except OSError:
        os.close(dup)
        return None
    try:
        if (s.family in (socket.AF_INET, socket.AF_INET6)
                and s.type == socket.SOCK_STREAM):
            s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER,
                         struct.pack("ii", 1, 0))
            try:
                return (fd_int, s.family.name, s.getsockname())
            except OSError:
                return (fd_int, s.family.name, None)
    finally:
        s.close()   # closes the dup only; fd_int stays open for CRIU
    return None


def _mark_inet_sockets_rst(where):
    """Scan this worker's fds and SO_LINGER(1,0) every inet TCP socket, so the
    next close (distributed teardown / destructive CRIU dump) sends RST and the
    tuple skips TIME_WAIT -> restore rebinds the rendezvous port immediately with
    no cooldown. AF_UNIX / non-stream sockets are left alone. Returns marked
    (fd, family, addr) tuples."""
    pid = os.getpid()
    marked = []
    try:
        fd_names = os.listdir(f"/proc/{pid}/fd")
    except OSError:
        return []
    for fd_name in fd_names:
        try:
            fd_int = int(fd_name)
            if fd_int <= 2:
                continue
            link = os.readlink(f"/proc/{pid}/fd/{fd_name}")
        except (OSError, ValueError):
            continue
        if not link.startswith("socket:"):
            continue
        r = _mark_rst_on_close(fd_int)
        if r is not None:
            marked.append(r)
    if marked:
        print(f"[rst-on-dump] {where}: SO_LINGER(1,0) on {len(marked)} "
              f"inet TCP socket(s): {marked}", flush=True)
    return marked


# Set once this process has aborted its NCCL comms in ``_destroy_nccl``.  The
# abort is unilateral, so once it returns the torch rendezvous is dead whether or
# not the clean destroy that follows it succeeded -- and that, not torch's
# bookkeeping, is what the dump-side listener close needs to know.  On this path
# the bookkeeping is exactly what fails: the ``destroy_process_group()`` that
# clears ``GroupMember.WORLD`` (and so flips ``is_initialized()``) runs only
# inside vLLM's ``destroy_distributed_environment()``, which
# ``destroy_model_parallel()`` never reaches when it raises on an aborted comm.
#
# Per-process, and deliberately so: ``_destroy_nccl`` is a ``collective_rpc``
# target, so this becomes true in the worker processes and stays False in the
# driver -- which keeps relying on its own ``destroyed_pg``.  It also stays False
# at TP1, where ``_destroy_nccl`` returns before the abort.  See Complication 15.
_PG_ABORTED = False

# Set by ``arm_mq_park``: the rendezvous directory ``prepare_criu_dump`` parks
# the executor's message queues into, as its last collective step.  The park
# cannot be a command of its own before ``cuda_checkpoint``, because
# ``destroy_nccl`` and ``prepare_criu_dump`` still need the queues after it.
_MQ_PARK = {}

# A follower node's headless executor, and the leader's new broadcast writer
# between mq_begin_unpark and mq_finish_unpark.
_FOLLOWER = {}
_UNPARK = {}

# What the dump did with the captured graphs, as recorded into ``meta.json``:
# ``graphs_dropped``, ``graphs_dropped_reason`` and ``graph_nccl_nodes``. Rides
# into the image, so a restored child knows there is nothing to rebind; cleared
# by a successful ``recapture_graphs``.
_GRAPH_DROP = {}

# Node identity when this child is one node-partition of a TP group that spans pods:
# ``MultiNode.as_init_kwargs()``, set once at spawn.  ``None`` means
# single-node, which is every TP <= 8 deployment and the path that keeps its
# graphs through the dump and rebinds them.
#
# This is the one source of truth inside the child.  It gates the broadcaster
# close, the model process-group detach, the graph drop and ``_reinit_nccl``,
# so a stale second copy would split those decisions.  The experiment driver's
# ``SEMIP_EXP_MULTINODE_IFNAME`` seeds it at startup rather than being consulted
# separately.
_MULTINODE = None


# Both helpers below have to answer in two kinds of process.  ``_MULTINODE`` is
# set in the child, but ``_destroy_nccl`` and ``_reinit_nccl`` are
# ``collective_rpc`` targets that run in the vLLM worker processes, which import
# this module fresh and never see the child's globals.  What the workers do
# inherit is the environment, so the child exports the same two facts there
# before vLLM spawns them -- and a restored worker carries the dump's environ,
# which is where ``_reinit_nccl`` reads them from.


def _multinode_ifname():
    """The interface a multi-node group rendezvouses and runs NCCL on.

    ``None`` when single-node, which is what every caller branches on.
    """
    return ((_MULTINODE or {}).get("ifname")
            or os.environ.get("SEMIP_MULTINODE_IFNAME") or None)


def _is_multinode():
    """True when this process belongs to a TP group that spans machines."""
    if _MULTINODE is not None:
        return True
    return int(os.environ.get("SEMIP_NNODES", "1") or 1) > 1


def _communicator_checkpoint_targets(ps):
    """Every distinct device communicator, in an order all ranks agree on.

    vLLM 0.30's communicator checkpoint hooks end in a cross-rank barrier
    (``flashinfer/comm/allreduce.py``: "Do not return until every rank has
    released all workspace handles"), so a rank that visits a different set --
    or the same set in a different order -- wedges the job rather than failing
    it. Group names are identical on every rank, so sort by them instead of
    trusting ``_groups`` insertion order.

    Deduped by communicator identity because several group names share one
    communicator. The hooks are idempotent ("repeated successful calls are
    no-ops"), so this is a tidiness measure, not a correctness one.
    """
    seen = set()
    out = []
    groups = getattr(ps, "_groups", {})
    for name in sorted(groups):
        ref = groups[name]
        group = ref() if callable(ref) else ref
        if group is None:
            continue
        comm = getattr(group, "device_communicator", None)
        if comm is None or id(comm) in seen:
            continue
        seen.add(id(comm))
        out.append((name, comm))
    return out


# Where ``checkpoint_prepare``'s inventory waits for the restore half to read it.
# A worker attribute rather than a module global because that is what
# ``_reinit_nccl`` already holds, and it rides the CRIU image exactly the way
# ``_semip_rank_data_keep`` does -- both are ordinary in-process memory.  The
# references are strong on purpose: the prepared workspaces are orphaned the
# moment ``_reinit_nccl`` replaces the groups that own them, and a weakref would
# let them be collected somewhere in the middle of the dump.
_CKPT_PREPARED_ATTR = "_semip_ckpt_prepared"

# Group-name prefix -> the ``parallel_state`` getter for that role.  The restore
# half resolves roles through these rather than through ``ps._groups[name]``
# because the names carry a disambiguating suffix that a rebuild bumps (``ep:0``
# becomes ``ep:1``), while the getters always name the live group.
_CKPT_ROLE_GETTERS = {
    "tp": "get_tp_group",
    "ep": "get_ep_group",
    "dp": "get_dp_group",
    "pp": "get_pp_group",
    "world": "get_world_group",
}


def _fi_ar_workspaces_for(comm):
    """The FlashInfer all-reduce workspaces this communicator's hooks will touch.

    The same list ``checkpoint_prepare`` and ``checkpoint_restore`` iterate --
    vLLM reaches it through ``_fi_ar_workspaces_for_group(self.cpu_group)`` --
    which is the whole point of computing it here.  Counting the list on both
    sides is what turns "the loop body never ran" from an invisible no-op into a
    number that disagrees.

    A missing module means vLLM 0.26 or older, where none of this exists and the
    answer is honestly zero.  Anything the lookup itself raises is a real fault
    and propagates: it refuses a workspace whose creating group was dropped
    ("process group was not retained"), which is precisely the condition the
    caller needs to hear about.
    """
    try:
        from vllm.distributed.device_communicators import (
            flashinfer_all_reduce as fiar)
    except Exception:  # noqa: BLE001 - pre-0.30 has no fabric workspaces
        return []
    group = getattr(comm, "cpu_group", None)
    if group is None:
        return []
    return list(fiar._fi_ar_workspaces_for_group(group))


def _checkpoint_target_inventory(name, comm):
    """What one target's checkpoint hook is about to act on.

    Must be taken *before* ``checkpoint_prepare`` runs: afterwards the workspaces
    are detached and the all2all buffers are gone, and neither leaves a record of
    how many there were.

    Two resources, reached two different ways, and they need opposite handling on
    the way back.  The FlashInfer workspaces are process-level globals that vLLM
    matches to their creating group by object identity, so re-keying them is
    enough to put them back in the hook's path.  The MoE all2all buffers hang off
    *this* communicator's ``all2all_manager``, an object the restore side never
    sees again -- so the manager itself has to be carried across, and restored by
    hand.
    """
    rec = {"name": name, "role": name.split(":")[0],
           "workspaces": [], "all2all": None, "err": None}
    try:
        rec["workspaces"] = _fi_ar_workspaces_for(comm)
    except Exception as exc:  # noqa: BLE001
        rec["err"] = f"workspace inventory: {type(exc).__name__}: {exc}"
    mgr = getattr(comm, "all2all_manager", None)
    # `initialized` is what gates vLLM's own all2all hooks; an uninitialized
    # manager's `checkpoint_prepare` is a no-op, so counting it would invent an
    # obligation the restore side could never discharge.
    if mgr is not None and getattr(mgr, "initialized", False):
        rec["all2all"] = mgr
    return rec


def _run_communicator_checkpoint_hook(ps, which, worker=None):
    """Drive ``checkpoint_prepare`` / ``checkpoint_restore`` across every group.

    vLLM 0.30 backs the FlashInfer all-reduce workspace -- and, under EP, the
    MoE all2all buffers -- with MNNVL fabric handles. ``cuCheckpointProcess*``
    cannot carry those: NVIDIA's list of unsupported memory is "IPC, UVM, RDMA,
    or fabric handle" (cuda-checkpoint#14), and because the driver "does not
    attempt to keep the process in a good state" on error it shows up two ways.
    Measured on GLM-5.3 TP=8, same payload throughout: vLLM 0.26 checkpointed in
    26.8 s and restored in 15.9 s; 0.30 either stalled in ``cuda_checkpoint``
    indefinitely or checkpointed in 43.9 s and then failed
    ``cuCheckpointProcessRestore`` with CUresult=801 (CUDA_ERROR_NOT_SUPPORTED).

    The hooks detach the *physical* backing and keep the virtual address stable,
    so nothing baked into a captured graph moves and ``ca_graph_rebind`` has
    nothing extra to do -- the opposite of custom all-reduce, whose meta_ptrs
    really do move.

    A failure is logged rather than raised. Every rank runs identical code over
    an identical group set, so a raise here is uniform across ranks and none of
    them reached the barrier; letting one rank abandon the loop early would turn
    a clean failure into a wedge.

    ``worker`` is what makes the two halves comparable. On the prepare side each
    target's inventory is stashed on it; on the restore side the same counts are
    recomputed so the caller can check that what was detached came back. Passing
    None keeps the old fire-and-forget behaviour, which is all the TP1 and 0.26
    paths need.

    ``failed_material`` is the subset of failures on targets that actually held
    something. A stale group left over from a rebuild can raise here while owning
    no workspace at all, and failing the restore over that would be a regression;
    a raise on a target that *was* carrying a workspace is a different matter,
    and the counts cannot see it because the inventory is taken before the call.
    """
    done, failed, failed_material, targets = [], [], [], []
    n_workspaces = 0
    for name, comm in _communicator_checkpoint_targets(ps):
        fn = getattr(comm, which, None)
        if fn is None:
            continue
        rec = _checkpoint_target_inventory(name, comm)
        material = bool(rec["workspaces"]) or rec["all2all"] is not None
        n_workspaces += len(rec["workspaces"])
        targets.append(rec)
        if rec["err"]:
            failed.append(f"{name}: {rec['err']}")
            failed_material.append(f"{name}: {rec['err']}")
        try:
            fn()
            done.append(name)
        except Exception as exc:  # noqa: BLE001
            failed.append(f"{name}: {type(exc).__name__}: {exc}")
            if material:
                failed_material.append(f"{name}: {type(exc).__name__}: {exc}")
            # The message alone is not enough when the raise comes from inside
            # FlashInfer: `checkCudaErrors` renders every driver failure the same
            # way, so "CUDA error code=101" could be any of half a dozen calls
            # and only the frame says which. Printed rather than returned -- the
            # return value crosses a collective_rpc and is quoted into a job
            # error, where a multi-line traceback per rank is unreadable.
            import traceback as _tb
            print(f"[ckpt-hook] {which} traceback for {name}:\n"
                  f"{_tb.format_exc()}", flush=True)
    n_all2all = sum(1 for rec in targets if rec["all2all"] is not None)
    if worker is not None and which == "checkpoint_prepare":
        setattr(worker, _CKPT_PREPARED_ATTR,
                {"targets": targets, "n_workspaces": n_workspaces,
                 "n_all2all": n_all2all})
    if done or failed:
        # Worker process, not the child: `log` is a child-process local, and the
        # worker-side idiom here is stdout, which vLLM prefixes with the rank.
        # The counts are on the same line as the names because the names alone
        # are what made this bug survive three runs: two matching target sets say
        # nothing about whether either one moved any memory.
        print(f"[ckpt-hook] {which}: ok={','.join(done) or 'none'} "
              f"failed={'; '.join(failed) or 'none'} "
              f"workspaces={n_workspaces} all2all={n_all2all}", flush=True)
    return {"ok": done, "failed": failed, "failed_material": failed_material,
            "n_workspaces": n_workspaces, "n_all2all": n_all2all}


def _prepared_device_indices(prepared):
    """The CUDA devices the prepared workspaces were built on.

    ``SymmDeviceMemory`` keeps the ``device_idx`` it was constructed with and
    feeds it straight back into ``allocation_prop.location.id`` and
    ``cuMulticastBindMem`` when the handles are re-mapped, so this -- not
    whatever the restoring thread happens to have current -- is the device the
    restore has to run on.

    Reach it down the same attribute path FlashInfer's own hooks use:
    ``MNNVLAllReduceFusionWorkspace.checkpoint_restore`` reads
    ``self.handle.mcast_device_memory`` and refuses anything that is not a
    ``SymmDeviceMemory``.  ``mem_handles`` is a field of ``MnnvlMemory``'s
    allocation record, not of the fusion workspace, and asking only for it is
    why job 6e386668 printed ``probe={}`` on all eight ranks: the list came
    back empty, ``_probe_restore_devices`` queried no device at all, and the
    context binding fell through to ``worker.local_rank``.  Both shapes are
    accepted here because both exist in FlashInfer; neither is assumed.
    """
    out = []
    for rec in prepared.get("targets", ()):
        for ws in rec.get("workspaces", ()):
            memory = getattr(getattr(ws, "handle", None),
                             "mcast_device_memory", None)
            for holder in (memory, *(getattr(ws, "mem_handles", None) or ())):
                idx = getattr(holder, "device_idx", None)
                if isinstance(idx, int) and idx not in out:
                    out.append(idx)
    return out


def _bind_cuda_context_for_restore(worker, prepared):
    """Make the right primary context current before FlashInfer re-maps handles.

    ``SymmDeviceMemory.__init__`` establishes it and only then maps::

        cu_device   = cuDeviceGet(device_idx)
        primary_ctx = cuDevicePrimaryCtxRetain(cu_device)
        cuCtxSetCurrent(primary_ctx)
        cudaSetDevice(device_idx)
        ...
        self._create_and_map_handles(self.comm_backend)

    The restore path reaches ``_create_and_map_handles`` directly and it repeats
    none of that -- it reads ``self.device_idx`` into the allocation properties
    and the multicast bind and trusts the caller's context.  Its only guard,
    ``_verify_cuda_context``, logs a warning and carries on.  Nothing on the
    semi-p restore path sets a device either, so the thread runs with whatever
    CRIU and ``cuda_restore`` left current, and the driver answers
    CUDA_ERROR_INVALID_DEVICE (101).

    The before/after device is reported rather than just fixed, because the two
    already agreeing would mean the 101 comes from a stale ``device_idx``
    instead -- a different fault with a different fix, and one this cannot
    distinguish without saying what it saw.
    """
    out = {"want": None, "want_src": None, "before": None, "after": None,
           "problems": []}
    wanted = _prepared_device_indices(prepared)
    if len(wanted) > 1:
        out["problems"].append(
            f"prepared workspaces span devices {wanted}; expected one per rank")
    if wanted:
        out["want_src"] = "workspace"
    else:
        # Say so. On job 6e386668 this fallback fired on all eight ranks and
        # `want` was read as the workspace's device when it was only the
        # worker's -- so `before == want` proved less than it appeared to.
        out["want_src"] = "local_rank_fallback"
        idx = getattr(worker, "local_rank", None)
        wanted = [idx] if isinstance(idx, int) else []
    if not wanted:
        out["problems"].append("no device index to bind: no workspace handle "
                               "carried one and the worker has no local_rank")
        return out
    device_idx = wanted[0]
    out["want"] = device_idx
    try:
        from cuda.bindings import driver as _cu
    except Exception:  # noqa: BLE001 - cuda-python < 13 spells it differently
        try:
            from cuda import cuda as _cu
        except Exception as exc:  # noqa: BLE001
            out["problems"].append(
                f"no cuda driver bindings: {type(exc).__name__}: {exc}")
            return out

    def _ck(res):
        err = res[0]
        if err != _cu.CUresult.CUDA_SUCCESS:
            raise RuntimeError(str(err))
        return res[1] if len(res) > 1 else None

    try:
        out["before"] = int(_ck(_cu.cuCtxGetDevice()))
    except Exception as exc:  # noqa: BLE001 - no current context is the finding
        out["before"] = f"none ({type(exc).__name__}: {exc})"
    try:
        import torch
        torch.cuda.set_device(device_idx)
        cu_device = _ck(_cu.cuDeviceGet(device_idx))
        primary = _ck(_cu.cuDevicePrimaryCtxRetain(cu_device))
        _ck(_cu.cuCtxSetCurrent(primary))
        out["after"] = int(_ck(_cu.cuCtxGetDevice()))
    except Exception as exc:  # noqa: BLE001
        out["problems"].append(
            f"binding device {device_idx}: {type(exc).__name__}: {exc}")
    return out


def _probe_restore_devices(prepared):
    """What the driver thinks of the devices the prepared handles name.

    ``_create_and_map_handles``' very first act is ``make_handle_exchanger()``,
    which calls ``is_mnnvl_fabric_supported(device_idx)``, which is::

        checkCudaErrors(cuda.cuDeviceGetAttribute(
            CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, device_idx))

    That runs *before* FlashInfer's own ``_verify_cuda_context``, and it is a
    device-level query rather than a context-level one -- so a
    CUDA_ERROR_INVALID_DEVICE out of it says the ordinal is wrong, not that the
    context is unset.  The ordinal is whatever the workspace was constructed
    with on the dump side, and nothing guarantees it still resolves here: the
    restore may land on a different node with a different visible set, which is
    the whole point of not requiring ``SEMIP_REQUIRE_DEVICE_MATCH``.

    So ask the same questions first, in our own code, where the answer can be
    logged rather than raised from six frames inside a vendor package.
    """
    import os as _os
    out = {"visible": _os.environ.get("CUDA_VISIBLE_DEVICES"), "count": None,
           "devices": {}}
    try:
        import torch
        out["count"] = torch.cuda.device_count()
    except Exception as exc:  # noqa: BLE001
        out["count"] = f"unavailable ({type(exc).__name__})"
    try:
        from cuda.bindings import driver as _cu
    except Exception:  # noqa: BLE001
        try:
            from cuda import cuda as _cu
        except Exception:  # noqa: BLE001
            return out
    for idx in _prepared_device_indices(prepared):
        info = {}
        # Report the attribute *value*, not merely that the driver answered.
        # The first version recorded "ok" whenever the call returned
        # CUDA_SUCCESS and threw away ``res[1]``, so job 07fd79b4 printed
        # ``multicast: 'ok'`` on all eight ranks while saying nothing at all
        # about whether multicast is supported -- a successful query returning
        # 0 and a successful query returning 1 read identically. That is the
        # question this whole probe exists to answer, and it is the same
        # silent-success shape as the bugs it was written to catch.
        # ``cuDeviceGet`` returns a handle rather than a flag, so it stays a
        # status; the two attribute queries report what the driver said.
        for label, call, is_attr in (
                ("get", lambda i=idx: _cu.cuDeviceGet(i), False),
                ("fabric", lambda i=idx: _cu.cuDeviceGetAttribute(
                    _cu.CUdevice_attribute
                    .CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, i),
                 True),
                ("multicast", lambda i=idx: _cu.cuDeviceGetAttribute(
                    _cu.CUdevice_attribute
                    .CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, i), True)):
            try:
                res = call()
                err = res[0]
                if err != _cu.CUresult.CUDA_SUCCESS:
                    info[label] = str(err)
                elif not is_attr:
                    info[label] = "ok"
                else:
                    value = res[1] if len(res) > 1 else None
                    info[label] = int(value) if isinstance(
                        value, int) else f"ok(value={value!r})"
            except Exception as exc:  # noqa: BLE001
                info[label] = f"{type(exc).__name__}: {exc}"
        out["devices"][idx] = info
    return out


def _current_role_communicator(ps, role):
    """The device communicator ``parallel_state`` currently gives for a role."""
    getter = _CKPT_ROLE_GETTERS.get(role)
    if getter is None:
        return None
    try:
        grp = getattr(ps, getter)()
    except Exception:  # noqa: BLE001 - absent roles are not an error here
        return None
    if grp is None:
        return None
    return getattr(grp, "device_communicator", None)


def _restore_prepared_comm_state(ps, worker):
    """Point what ``checkpoint_prepare`` detached at the groups that exist now.

    ``_reinit_nccl`` tears the distributed environment down and rebuilds it, so
    every ``ProcessGroup`` and every device communicator on this side of the
    restore is a new object.  vLLM finds a FlashInfer workspace by comparing
    ``workspace_group is group`` against the group that *created* it, so without
    this the lookup misses on every target, the loop body never runs, and the
    hook reports ``failed=none`` over an empty list -- the workspace keeps its
    reserved VA with no physical backing and the first graph replay faults.

    The two prepared resources need opposite treatment:

    * the workspaces are re-keyed here and then left to the normal
      ``checkpoint_restore`` hook, which hands FlashInfer a live
      ``TorchDistBackend(group=...)``.  That parameter exists precisely so a
      workspace can be restored against a group other than its creator's --
      ``checkpoint_prepare`` barriers over the backend it stored at creation,
      ``checkpoint_restore`` over whatever it is given.  Replaying the *old*
      communicators instead would satisfy the identity check and then hang, since
      the re-map's allgather needs a group whose sockets still exist.
    * the all2all managers are restored here, by hand.  The hook drives the new
      communicator, whose ``all2all_manager`` is a different object that was
      never prepared; the prepared one is reachable only through the stash.

    Re-keying assigns straight into ``_fi_ar_workspace_groups`` rather than
    re-registering: vLLM's registration path raises "already associated with a
    different process group" by design, and that guard is worth leaving intact.
    The entry is reassigned and never removed -- ``_fi_ar_workspaces_for_group``
    raises on a workspace whose group entry has gone missing.

    Targets are walked in the order the prepare side recorded them, which is
    sorted by group name and therefore identical on every rank.  The all2all
    restore below is collective, so that ordering is load-bearing here for the
    same reason it is in the hook.
    """
    out = {"n_workspaces": 0, "n_all2all": 0, "problems": []}
    prepared = getattr(worker, _CKPT_PREPARED_ATTR, None)
    if not prepared:
        return out
    # Before anything is re-mapped, and only when there is something to re-map:
    # FlashInfer's re-map reads the device out of the handle and trusts the
    # caller's context, and nothing on this path has set one.
    ctx = None
    if prepared["n_workspaces"] or prepared["n_all2all"]:
        probe = _probe_restore_devices(prepared)
        print(f"[ckpt-hook] devices: visible={probe['visible']} "
              f"count={probe['count']} probe={probe['devices']}", flush=True)
        ctx = _bind_cuda_context_for_restore(worker, prepared)
        out["problems"].extend(ctx["problems"])
        print(f"[ckpt-hook] cuda-ctx: want={ctx['want']} "
              f"src={ctx['want_src']} "
              f"before={ctx['before']} after={ctx['after']}", flush=True)
    try:
        from vllm.distributed.device_communicators import (
            flashinfer_all_reduce as fiar)
    except Exception as exc:  # noqa: BLE001
        if prepared["n_workspaces"]:
            out["problems"].append(
                f"flashinfer_all_reduce import: {type(exc).__name__}: {exc}")
        fiar = None
    for rec in prepared["targets"]:
        if not rec["workspaces"] and rec["all2all"] is None:
            continue
        comm = _current_role_communicator(ps, rec["role"])
        group = getattr(comm, "cpu_group", None) if comm is not None else None
        if group is None:
            # Nothing to re-key onto. Never skip quietly: a detached workspace
            # with no live group is exactly the state that faults later.
            out["problems"].append(
                f"{rec['name']}: no live '{rec['role']}' group after reinit")
            continue
        if fiar is not None:
            for ws in rec["workspaces"]:
                try:
                    fiar._fi_ar_workspace_groups[id(ws)] = group
                    out["n_workspaces"] += 1
                except Exception as exc:  # noqa: BLE001
                    out["problems"].append(
                        f"{rec['name']}: re-key: {type(exc).__name__}: {exc}")
        mgr = rec["all2all"]
        if mgr is not None:
            try:
                mgr.cpu_group = group
                mgr.checkpoint_restore()
                out["n_all2all"] += 1
            except Exception as exc:  # noqa: BLE001
                out["problems"].append(
                    f"{rec['name']}: all2all restore: "
                    f"{type(exc).__name__}: {exc}")
    print(f"[ckpt-hook] rekey: workspaces={out['n_workspaces']} "
          f"all2all={out['n_all2all']} "
          f"problems={'; '.join(out['problems']) or 'none'}", flush=True)
    return out


def _assert_checkpoint_state_restored(worker, rekey, restored):
    """Fail here rather than let a detached workspace fault in the first forward.

    Every step involved is a loop over a set that can be empty, and an empty loop
    returns cleanly: ``checkpoint_restore_fi_ar_workspaces`` over no workspaces
    reports exactly what a full restore reports.  That is how a workspace stayed
    detached across three cluster runs while the hook printed ``failed=none``, so
    the count is the check -- what ``checkpoint_prepare`` detached has to come
    back, and any other number is an error even though nothing raised.

    Zero prepared stays legal.  A bf16 model never builds a workspace and the
    0.26 path has no hooks at all; the invariant is equality, not presence.

    Called after the hook's loop has finished, never from inside it. Every rank
    has to clear the barriers in there before any rank is allowed to unwind --
    failing earlier would leave the others waiting on a rank that has left.
    """
    prepared = getattr(worker, _CKPT_PREPARED_ATTR, None)
    if not prepared:
        return
    problems = list(rekey.get("problems", ()))
    problems += [f"restore hook: {f}"
                 for f in restored.get("failed_material", ())]
    want_ws, got_ws = prepared["n_workspaces"], restored.get("n_workspaces", 0)
    if got_ws != want_ws:
        problems.append(
            f"checkpoint_prepare detached {want_ws} FlashInfer workspace(s), "
            f"checkpoint_restore saw {got_ws}")
    want_a2a, got_a2a = prepared["n_all2all"], rekey.get("n_all2all", 0)
    if got_a2a != want_a2a:
        problems.append(
            f"checkpoint_prepare prepared {want_a2a} all2all manager(s), "
            f"{got_a2a} were restored")
    if problems:
        raise RuntimeError("communicator checkpoint state was not fully "
                           "restored: " + "; ".join(problems))


# Model attributes that held a ProcessGroup when the dump detached them, as
# ``(module, attr, group_prefix, "device_group" | "cpu_group")``.  Process
# memory, so it rides through CRIU to the restore that re-points them.
_DETACHED_PG_ATTRS = []


def _worker_model(worker):
    try:
        return worker.get_model()
    except Exception:  # noqa: BLE001
        return getattr(getattr(worker, "model_runner", None), "model", None)


def _detach_model_process_groups(worker, ps):
    """Drop every ProcessGroup a model module holds as a plain attribute.

    MoE layers keep ``self.ep_group = get_ep_group().device_group``, so the
    model outlives vLLM's teardown still referencing the old group, and the
    group keeps its rendezvous store.  Across nodes that store is a TCPStore:
    every rank keeps an established connection to rank 0, and the image has
    to carry them.
    """
    import torch
    from torch.distributed import ProcessGroup
    owners = {}
    for name, ref in list(getattr(ps, "_groups", {}).items()):
        group = ref() if callable(ref) else ref
        if group is None:
            continue
        for kind in ("device_group", "cpu_group"):
            pg = getattr(group, kind, None)
            if pg is not None:
                owners[id(pg)] = (name.split(":")[0], kind)
    model = _worker_model(worker)
    if not isinstance(model, torch.nn.Module):
        return []
    detached = []
    for mod in model.modules():
        for attr, val in list(vars(mod).items()):
            if isinstance(val, ProcessGroup):
                prefix, kind = owners.get(id(val), (None, None))
                detached.append((mod, attr, prefix, kind))
                setattr(mod, attr, None)
    return detached


def _reattach_model_process_groups(ps):
    """Point the attributes ``_detach_model_process_groups`` cleared at the
    rebuilt groups.  Returns ``(reattached, unowned)`` counts."""
    reattached = unowned = 0
    for mod, attr, prefix, kind in _DETACHED_PG_ATTRS:
        getter = getattr(ps, f"get_{prefix}_group", None) if prefix else None
        group = getter() if getter is not None else None
        pg = getattr(group, kind, None) if group is not None else None
        if pg is None:
            unowned += 1
            continue
        setattr(mod, attr, pg)
        reattached += 1
    return reattached, unowned


def _own_store_connections(port):
    """This process's ESTABLISHED TCP sockets with *port* at either end."""
    inodes = set()
    for fd_name in os.listdir("/proc/self/fd"):
        try:
            link = os.readlink(f"/proc/self/fd/{fd_name}")
        except OSError:
            continue
        if link.startswith("socket:["):
            inodes.add(link[8:-1])
    found = []
    for table in ("tcp", "tcp6"):
        try:
            with open(f"/proc/self/net/{table}") as f:
                next(f)
                for line in f:
                    parts = line.split()
                    if parts[3] != "01" or parts[9] not in inodes:
                        continue
                    lport = int(parts[1].rsplit(":", 1)[1], 16)
                    rport = int(parts[2].rsplit(":", 1)[1], 16)
                    if port in (lport, rport):
                        found.append((lport, rport))
        except OSError:
            continue
    return found


def _process_group_holders(limit=12):
    """Python containers that still reference a ProcessGroup or Store.

    pybind objects are not GC-tracked themselves, so this finds them through
    the containers that hold them, and names a dict by the object it is the
    ``__dict__`` of.
    """
    import gc
    from torch.distributed import ProcessGroup, Store
    found = []
    for obj in gc.get_objects():
        try:
            refs = gc.get_referents(obj)
        except Exception:  # noqa: BLE001
            continue
        hits = [r for r in refs if isinstance(r, (ProcessGroup, Store))]
        if not hits:
            continue
        where = f"{type(obj).__module__}.{type(obj).__qualname__}"
        if isinstance(obj, dict):
            keys = [k for k, v in obj.items() if any(v is h for h in hits)]
            owners = [f"{type(o).__module__}.{type(o).__qualname__}"
                      for o in gc.get_referrers(obj)
                      if getattr(o, "__dict__", None) is obj][:2]
            where = f"dict{keys[:3]} of {owners or '?'}"
        found.append(f"{where} -> {[type(h).__name__ for h in hits]}")
        if len(found) >= limit:
            break
    return found


# vLLM functools caches keyed on a process group or GroupCoordinator. An entry
# keeps the group, and across nodes its TCPStore sockets, alive past the
# teardown, and ``_process_group_holders`` cannot see it: the cache key is a
# tuple of untracked pybind objects, which the GC stops tracking.
_VLLM_GROUP_CACHES = (
    ("vllm.distributed.device_communicators.nvlink_fabric",
     "get_symmetric_memory_topology"),
    ("vllm.v1.attention.ops.cp_common", "_symm_mem_spans_group"),
)


def _clear_vllm_group_caches():
    """Empty vLLM's per-group caches so the torn-down groups can be freed.

    Only modules already imported are touched: one that was never imported has
    no entries, and importing it here would run its NVML setup into the image.
    Returns the names of the caches cleared.
    """
    cleared = []
    for module, name in _VLLM_GROUP_CACHES:
        clear = getattr(getattr(sys.modules.get(module), name, None),
                        "cache_clear", None)
        if clear is not None:
            clear()
            cleared.append(name)
    return cleared


def _destroy_nccl(worker):
    """Tear down NCCL process groups before checkpoint.  No-op at TP1.

    Always graph-preserving: abort (unilateral ncclCommAbort) rather than
    collective-destroy, because a live captured graph pins the comm and the
    MoE/EP topology would deadlock a collective destroy.  The collective path
    is gone with the `full` mode that was its only caller.

    The abort itself still waits for any live graph holding one of the comm's
    collectives, so graphs with NCCL kernels must be dropped first (see
    ``drop_graphs_if_nccl``).  A comm whose abort outlives the deadline raises
    here rather than riding into an image that cannot restore.
    """
    import torch.distributed as dist

    if _semip_tp_size(worker) <= 1:
        return None

    def _close_custom_allreduce_ipc_handles(ca):
        if ca is None or getattr(ca, "disabled", True):
            return
        rank = ca.rank
        for pointers in (getattr(ca, "meta_ptrs", []),
                         getattr(ca, "buffer_ptrs", [])):
            for i, ptr in enumerate(pointers):
                if i == rank or not ptr:
                    continue
                ret = _cudart.cudaIpcCloseMemHandle(ctypes.c_void_p(ptr))
                if ret != 0:
                    raise RuntimeError(
                        f"cudaIpcCloseMemHandle failed with cudaError={ret}")

    if not dist.is_initialized():
        return {}
    from vllm.distributed import parallel_state as ps
    from vllm.distributed.parallel_state import (
        destroy_model_parallel, destroy_distributed_environment)

    # RST-on-close: mark the rendezvous inet TCP sockets now, while they are
    # still open, so the teardown below closes them with RST (skips TIME_WAIT).
    # Otherwise the destructive dump leaves the tuple in TIME_WAIT and the
    # restore rebind fails with EADDRINUSE (sk-inet.c: Address already in use).
    # Runs per-worker (this is a collective_rpc target), so it hits each rank's
    # rendezvous socket.
    _mark_inet_sockets_rst("destroy_nccl")

    # Before the abort, while cpu_group still works: the hooks barrier across
    # ranks, and an aborted comm cannot carry one.  The worker carries the
    # inventory to the restore side, which cannot rediscover it: by then the
    # groups that owned these workspaces have been replaced.
    _run_communicator_checkpoint_hook(ps, "checkpoint_prepare", worker)

    seen_pynccl_ids = set()
    seen_ca_ids = set()
    abort_targets = []
    abort_pynccls = []
    # Every group, not just tp/world: MoE adds ep (and may add dp/dcp/pcp/eplb);
    # leaving any undestroyed leaks NCCL/NVLS handles across the checkpoint.
    for name, ref in list(getattr(ps, "_groups", {}).items()):
        group = ref() if callable(ref) else ref
        if group is None:
            continue
        comm = getattr(group, "device_communicator", None)
        if comm is None:
            continue
        pynccl = getattr(comm, "pynccl_comm", None)
        if pynccl is not None and getattr(pynccl, "comm", None) is not None:
            if id(pynccl) not in seen_pynccl_ids:
                seen_pynccl_ids.add(id(pynccl))
                cp = pynccl.comm
                cp = (int(cp.value) if isinstance(cp, ctypes.c_void_p)
                      else int(cp))
                abort_targets.append((name, cp))
                abort_pynccls.append(pynccl)
        ca = getattr(comm, "ca_comm", None)
        if ca is not None and id(ca) not in seen_ca_ids:
            seen_ca_ids.add(id(ca))
            _close_custom_allreduce_ipc_handles(ca)
            ca.close()
            comm.ca_comm = None

    _multinode = _is_multinode()
    if _multinode:
        _DETACHED_PG_ATTRS[:] = _detach_model_process_groups(worker, ps)
        print(f"[semip-exp] rank {getattr(worker, 'rank', '?')} detached "
              f"{len(_DETACHED_PG_ATTRS)} model process-group attr(s): "
              f"{sorted({(a, p, k) for _, a, p, k in _DETACHED_PG_ATTRS})}",
              flush=True)
        # Across nodes a group's broadcaster holds TCP sockets bound to the pod
        # address, and MessageQueue has no close of its own.
        import mq_plane
        seen_mq = set()
        for name, ref in list(getattr(ps, "_groups", {}).items()):
            group = ref() if callable(ref) else ref
            mq = getattr(group, "mq_broadcaster", None) if group else None
            if mq is not None and id(mq) not in seen_mq:
                seen_mq.add(id(mq))
                mq_plane.close_queue(mq)
                group.mq_broadcaster = None

    if abort_targets:
        results, stuck = _nccl_abort_comms_concurrent(abort_targets)
        if stuck:
            # Never dump past this. The comm keeps its P2P/cuMem peer mappings,
            # which cuCheckpointProcessCheckpoint accepts and
            # cuCheckpointProcessRestore rejects with CUresult=801.
            raise RuntimeError(
                f"rank {getattr(worker, 'rank', '?')}: ncclCommAbort did not "
                f"return for {', '.join(stuck)} within the deadline. NCCL waits "
                f"for every CUDA graph that captured one of a comm's "
                f"collectives to be destroyed (localPersistentRefs != 0), so "
                f"the kept graphs likely captured NCCL collectives; they must "
                f"be dropped before destroy_nccl. Dumping now would fail "
                f"cuda_restore with CUresult=801.")
        failed = {nm: r for nm, r in results.items()
                  if r[0] != "ok" or r[1] != 0}
        if failed:
            print(f"[semip] rank {getattr(worker, 'rank', '?')} "
                  f"ncclCommAbort reported {failed}", flush=True)
        for pynccl in abort_pynccls:
            pynccl.comm = None

    # The ``after_fire`` hook on the concurrent abort existed to set these flags
    # while the pynccl aborts were in flight, which only mattered on the clean
    # collective-destroy path.  Preserving the graph means we always abort, so
    # this runs afterwards and unconditionally.
    _abort_torch_process_groups()

    # Recorded here rather than at the top of the function: every early return
    # above (TP1, never-initialized) leaves the comms alone, so only code that
    # has actually aborted them may claim it.  And recorded before the clean
    # destroy rather than after, because that destroy is expected to raise and
    # the listener close downstream depends on this surviving the raise.
    global _PG_ABORTED
    _PG_ABORTED = True

    try:
        destroy_model_parallel()
        destroy_distributed_environment()
    except Exception:  # noqa: BLE001
        # Aborted comms make the clean destroy raise; parallel_state is reset
        # enough for reinit to rebuild.  We always abort, so this is expected
        # rather than a failure to report.
        pass
    _clear_fd_backed_nccl_env()
    _cleared_caches = _clear_vllm_group_caches()
    if _multinode:
        print(f"[semip-exp] rank {getattr(worker, 'rank', '?')} cleared vLLM "
              f"group caches: {_cleared_caches}", flush=True)
        import gc
        gc.collect()
        _port = int(getattr(worker.vllm_config.parallel_config,
                            "master_port", 0) or 0)
        _left = _own_store_connections(_port) if _port else []
        if _left:
            print(f"[semip-exp] rank {getattr(worker, 'rank', '?')} still "
                  f"holds {len(_left)} rendezvous connection(s) on :{_port} "
                  f"after teardown; holders: {_process_group_holders()}",
                  flush=True)
    return {}


def _force_dist_uninitialized_for_restore():
    """Force torch.distributed + parallel_state to a clean uninitialized state so
    the next init rebuilds a FRESH process group / TCP store / NCCL comms.  After
    an abort-based teardown the CRIU image can carry is_initialized()==True with
    dead PGs, which makes post-restore init skip init_process_group and deadlock."""
    from vllm.distributed import parallel_state as ps
    try:
        import torch.distributed as dist  # noqa: F401
        from torch.distributed import distributed_c10d as c10d
        try:
            c10d._update_default_pg(None)
        except BaseException:  # noqa: BLE001
            c10d.GroupMember.WORLD = None
        w = getattr(c10d, "_world", None)
        if w is not None:
            for _attr in ("comms", "pg_map", "pg_names", "pg_group_ranks",
                          "pg_backend_config", "pg_to_tag", "tags_to_pg",
                          "pg_coalesce_state"):
                try:
                    getattr(w, _attr).clear()
                except BaseException:  # noqa: BLE001
                    pass
            try:
                w.group_count = 0
            except BaseException:  # noqa: BLE001
                pass
        try:
            c10d._unregister_all_process_groups()
        except BaseException:  # noqa: BLE001
            pass
    except BaseException:  # noqa: BLE001
        pass
    # `initialize_model_parallel` asserts each of its groups is None, so one
    # left behind turns the next init into an AssertionError instead of a
    # rebuild -- and the assert names the group, which is the only reason the
    # 0.30 upgrade was diagnosable at all.  The set is version-dependent: 0.30
    # added `_ETP` and `_ENGRAM_DP`, and a hand-kept list silently misses the
    # next one, so discovery is the primary mechanism and the names below are
    # only the floor.  Discovery cannot stand alone because a group left as
    # None-but-present, or a non-coordinator like `_NODE_COUNT`, is invisible
    # to it.
    _named = ("_WORLD", "_INNER_DP_WORLD", "_NODE_COUNT", "_TP", "_PP", "_DP",
              "_DCP", "_PCP", "_EP", "_EPLB", "_ETP", "_ENGRAM_DP", "_SP",
              "_SP_TP")
    _found = []
    try:
        from vllm.distributed.parallel_state import GroupCoordinator
        _found = [n for n in dir(ps)
                  if n.startswith("_")
                  and isinstance(getattr(ps, n, None), GroupCoordinator)]
    except BaseException:  # noqa: BLE001
        pass
    for _g in dict.fromkeys(_named + tuple(_found)):
        try:
            if hasattr(ps, _g):
                setattr(ps, _g, None)
        except BaseException:  # noqa: BLE001
            pass


_RPC_TIMEOUT_DEFAULT_S = 300.0


def _descendant_pids(root=None):
    """Every descendant of ``root`` (default: this process), breadth first."""
    root = os.getpid() if root is None else root
    found, queue = [], [root]
    while queue:
        pid = queue.pop(0)
        try:
            tasks = os.listdir(f"/proc/{pid}/task")
        except OSError:
            continue
        for tid in tasks:
            try:
                with open(f"/proc/{pid}/task/{tid}/children") as f:
                    kids = f.read().split()
            except OSError:
                continue
            for kid in kids:
                kid = int(kid)
                if kid not in found:
                    found.append(kid)
                    queue.append(kid)
    return found


def _hang_report():
    """Where every descendant is blocked -- one line each, for a timeout.

    ``wchan`` is the kernel function a task is parked in, and it is enough to
    tell the three candidates apart without a debugger in the image:
    ``futex_wait_queue`` is an internal lock, ``ep_poll``/``do_poll`` is
    waiting on a peer, and anything in ``ioctl`` is the CUDA driver.
    """
    lines = []
    for pid in _descendant_pids():
        try:
            with open(f"/proc/{pid}/comm") as f:
                comm = f.read().strip()
            with open(f"/proc/{pid}/stat") as f:
                state = f.read().rsplit(")", 1)[1].split()[0]
        except (OSError, IndexError):
            continue
        try:
            with open(f"/proc/{pid}/wchan") as f:
                wchan = f.read().strip() or "-"
        except OSError:
            wchan = "?"
        lines.append(f"{pid}({comm}) state={state} wchan={wchan}")
    return "; ".join(lines) or "no descendants readable"


def _collective_rpc_with_timeout(llm, fn, args, timeout_s=None, log=None):
    """``llm.collective_rpc``, bounded, and self-diagnosing when it expires.

    An unbounded ``collective_rpc`` is how a single deadlocked rank turns into
    a job that sits idle for its full timeout with nothing in the log after
    ``>>> reinit_nccl``. The RPC cannot be cancelled once a worker is wedged,
    so this does not try: it reports where every process is parked and raises,
    which is strictly more than the caller had before.

    ``timeout_s`` arrives as a command kwarg rather than from the environment
    on purpose. This process is restored, so its ``environ`` is the dump's and
    no ``extra_env`` set on the restoring job would ever be visible here.
    """
    timeout_s = _RPC_TIMEOUT_DEFAULT_S if timeout_s is None else float(timeout_s)
    box = {}

    def _run():
        try:
            box["result"] = llm.collective_rpc(fn, args=args)
        except BaseException as exc:  # noqa: BLE001
            box["error"] = exc

    thread = threading.Thread(target=_run, daemon=True,
                              name=f"rpc-{getattr(fn, '__name__', fn)}")
    thread.start()
    thread.join(timeout_s)
    if thread.is_alive():
        report = _hang_report()
        if log is not None:
            log.error("  %s did not return within %.0fs; %s",
                      getattr(fn, "__name__", fn), timeout_s, report)
        raise TimeoutError(
            f"{getattr(fn, '__name__', fn)} did not return within "
            f"{timeout_s:.0f}s. Where each process is blocked: {report}")
    if "error" in box:
        raise box["error"]
    return box["result"]


def _default_route_ifname(route_file="/proc/net/route"):
    """The interface of this network namespace's IPv4 default route, or None."""
    try:
        with open(route_file) as f:
            next(f, None)
            for line in f:
                fields = line.split()
                if (len(fields) > 3 and fields[1] == "00000000"
                        and int(fields[3], 16) & 0x1):  # RTF_UP
                    return fields[0]
    except (OSError, ValueError):
        pass
    return None


def _single_node_job_nccl(worker, job_nccl_env):
    """Give a restored single-node rank the restoring job's NCCL settings and
    a routable bootstrap interface, ahead of ``_reinit_nccl``'s rebuild.

    The cold start bound every NCCL socket to loopback so the image restores
    on any node (``vllm_child_loop``), and a restored process keeps the dump
    job's environment. A communicator to another pod -- a trainer's weight
    sync -- needs a routable address and this job's settings (its
    aws-ofi-nccl rails, say), and nothing is dumped after a restore, so from
    here on NCCL bootstraps on the job's ``NCCL_SOCKET_IFNAME`` or, unset,
    this pod's default-route interface. The rank's own groups are local and
    run over NVLink/P2P either way. Returns ``nccl_bootstrap.reset()``'s
    report, or None where the rank stays on loopback, which only a
    communicator to another pod notices.
    """
    rank = getattr(worker, "rank", "?")
    env = dict(job_nccl_env or {})
    target = env.pop("NCCL_SOCKET_IFNAME", None) or _default_route_ifname()
    os.environ.update(env)
    if not target:
        print(f"[semip] rank {rank}: no default route, so NCCL stays on "
              f"loopback and a communicator to another pod will fail",
              flush=True)
        return None
    import nccl_bootstrap
    os.environ["NCCL_SOCKET_IFNAME"] = target
    try:
        report = nccl_bootstrap.reset()
    except Exception as e:  # noqa: BLE001 - serving does not need it
        os.environ["NCCL_SOCKET_IFNAME"] = "lo"
        print(f"[semip] rank {rank}: NCCL stays on loopback, since resetting "
              f"its bootstrap failed ({type(e).__name__}: {e}); a communicator "
              f"to another pod will fail", flush=True)
        return None
    print(f"[semip] rank {rank}: NCCL bootstraps on {target} with "
          f"{len(env)} setting(s) from this job", flush=True)
    return report


def _reinit_nccl(worker, port, master_addr=None, ifname=None, job_nccl_env=None):
    """Re-initialize NCCL after restore on a fresh TCP port, then rebind the
    canonical tp:0/world:0 (+ ep:0/dp:0 for MoE) group slots the captured graphs
    look up.

    ``ifname`` is the multi-node interface, passed as a kwarg rather than read
    from the environment: this process is restored, so its ``environ`` is the
    dump's and nothing the restoring job sets would be visible here.  It falls
    back to the inherited value so a single-node restore is unchanged.
    ``job_nccl_env`` is the restoring job's NCCL settings, for the same reason;
    a single-node rank takes them (see ``_single_node_job_nccl``).
    """
    import traceback
    import weakref
    from vllm.config import set_current_vllm_config
    from vllm.distributed import parallel_state as ps
    from vllm.v1.worker.gpu_worker import init_worker_distributed_environment
    try:
        _clear_fd_backed_nccl_env()
        _force_dist_uninitialized_for_restore()
        _net_reset = None
        _reinit_ifname = (ifname or os.environ.get("SEMIP_EXP_REINIT_IFNAME")
                          or _multinode_ifname())
        if _reinit_ifname:
            # The cold start ran on NCCL_NET=Socket so the image holds no
            # initialized EFA state; this is the first EFA bring-up.
            import nccl_bootstrap
            os.environ.pop("NCCL_NET", None)
            os.environ["NCCL_SOCKET_IFNAME"] = _reinit_ifname
            _net_reset = nccl_bootstrap.reset()
            print(f"[semip-exp] rank {getattr(worker, 'rank', '?')} "
                  f"nccl_bootstrap.reset -> {_net_reset}", flush=True)
        elif not _is_multinode():
            _net_reset = _single_node_job_nccl(worker, job_nccl_env)
        # NVLS / SymmMem exchange fds that do not survive CRIU -> keep them off.
        # FlashInfer allreduce is off for a different reason -- the captured
        # graphs must hold `cross_device_reduce` nodes for the rebind to have
        # anything to rewrite -- but it has to hold on both sides, or the
        # rebuilt communicator disagrees with the graphs it is rebound into.
        os.environ["NCCL_NVLS_ENABLE"] = "0"
        os.environ["VLLM_ALLREDUCE_USE_SYMM_MEM"] = "0"
        os.environ["VLLM_ALLREDUCE_USE_FLASHINFER"] = "0"
        _mn_ifname = ifname or _multinode_ifname()
        if _mn_ifname:
            # The restored environ carries the dump pod's address, and the
            # rebuilt groups' broadcasters bind to get_ip().
            import vllm.envs as _envs
            os.environ["VLLM_HOST_IP"] = _iface_ip(_mn_ifname)
            _envs.disable_envs_cache()
            _envs.enable_envs_cache()
        _host = master_addr or "127.0.0.1"
        _pc = worker.vllm_config.parallel_config
        if int(getattr(_pc, "nnodes", 1) or 1) > 1:
            # init_distributed_environment reads the rendezvous from here, not
            # from distributed_init_method, once nnodes > 1.
            _pc.master_addr = _host
            _pc.master_port = port
        # G3: the rank_data reuse patch keeps the preserved graphs' baked
        # CustomAllreduce `_dp` pointers valid across the rebuild.  Across
        # nodes there are no preserved graphs and no CustomAllreduce, so
        # reusing a dump-era tensor would only pin memory the recapture needs.
        _rd_keep = (None if _is_multinode()
                    else getattr(worker, "_semip_rank_data_keep", None))
        with set_current_vllm_config(worker.vllm_config):
            # Reuse the preserved cold-start rank_data tensor (same VA) so the
            # kept-graph CA _dp pointers stay valid.
            _rd_patched = bool(
                _CA_REBIND_AVAILABLE and ca_graph_rebind is not None
                and _rd_keep is not None
                and ca_graph_rebind.install_rank_data_reuse_patch(_rd_keep))
            try:
                init_worker_distributed_environment(
                    worker.vllm_config,
                    worker.rank,
                    distributed_init_method=f"tcp://{_host}:{port}",
                    local_rank=worker.local_rank,
                    backend="nccl",
                )
            finally:
                if _rd_patched:
                    ca_graph_rebind.restore_rank_data_reuse_patch()
        new_tp = ps.get_tp_group()
        new_world = ps.get_world_group()
        if hasattr(ps, "_groups"):
            ps._groups["tp:0"] = weakref.ref(new_tp)
            ps._groups["world:0"] = weakref.ref(new_world)
            # Gated on the group existing, not on `enable_expert_parallel`.
            # vLLM builds ep/dp groups for any MoE model -- the flag only decides
            # whether experts are sharded across them -- so testing the flag left
            # GLM-5.3, which is MoE with the flag off, holding a dead weakref at
            # `ep:0` while the rebuilt group registered itself as `ep:1`. That is
            # what made the two `[ckpt-hook]` lines name different group sets.
            for _grp_name, _getter in (("ep:0", "get_ep_group"),
                                       ("dp:0", "get_dp_group")):
                try:
                    _grp = getattr(ps, _getter)()
                except Exception:  # noqa: BLE001
                    _grp = None
                if _grp is not None:
                    ps._groups[_grp_name] = weakref.ref(_grp)
        if _DETACHED_PG_ATTRS:
            _reattached, _unowned = _reattach_model_process_groups(ps)
            print(f"[semip-exp] rank {getattr(worker, 'rank', '?')} "
                  f"reattached {_reattached} model process-group attr(s), "
                  f"{_unowned} left None", flush=True)
        # Re-attach the physical backing that checkpoint_prepare detached on the
        # dump side. Last, because the hook barriers over the rebuilt cpu_group
        # and reads the canonical slots written just above.
        _rekey = _restore_prepared_comm_state(ps, worker)
        _restored = _run_communicator_checkpoint_hook(ps, "checkpoint_restore",
                                                      worker)
        # After the hook's loop, never inside it: every rank has to clear the
        # barriers in there before any rank is allowed to fail.
        _assert_checkpoint_state_restored(worker, _rekey, _restored)
        out = {"ok": True, "rank": getattr(worker, "rank", "?")}
        # L3: aws-ofi-nccl exports its EFA defaults ("Adding X to environment")
        # when it initializes, which on this path is right here.  The cold start
        # pinned those same values so that a restored engine computes
        # bit-identically to an EFA cold start -- so a plugin upgrade that
        # changes a default silently breaks that property.  Report the drift
        # rather than assert: a mismatch is a correctness warning for the next
        # dump, not a reason to fail a restore that is otherwise healthy.
        try:
            from multinode import PINNED_OFI_ENV
            drift = {k: (v, os.environ.get(k))
                     for k, v in PINNED_OFI_ENV.items()
                     if os.environ.get(k) not in (None, v)}
            if drift:
                out["ofi_drift"] = drift
        except Exception:  # noqa: BLE001
            pass
        if _net_reset is not None:
            import nccl_bootstrap
            out["net_reset"] = _net_reset
            out["bootstrap_after"] = nccl_bootstrap.bootstrap_state()
            out["ib_fds"] = sum(
                1 for fd in os.listdir("/proc/self/fd")
                if os.path.realpath(f"/proc/self/fd/{fd}").startswith(
                    "/dev/infiniband/"))
        return out
    except BaseException as e:  # noqa: BLE001
        return {"ok": False, "rank": getattr(worker, "rank", "?"),
                "error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc()}


# Threads torch leaves behind around its rendezvous.  Two lists, not one, and the
# difference matters:
#
# ``_WAIT_STORE_THREADS`` are the ones a teardown is expected to reap, so waiting
# on them terminates quickly.  ``pt_gloo_runloop`` is deliberately absent -- gloo's
# listening socket lives for the whole process (see the ``GLOO_SOCKET_IFNAME`` note
# in ``init``), so waiting on it would turn a fast poll into a guaranteed timeout
# and a warning on every dump.
#
# ``_CENSUS_STORE_THREADS`` adds it anyway, for reporting only.  The live-process
# probe behind Complication 15 found ``pt_gloo_runloop`` holding one of the
# restored listeners, so whether it is still alive at dump time is worth knowing
# -- it decides whether thread death could ever gate the close.
_WAIT_STORE_THREADS = ("pt_tcpstore", "pt_nccl_watchdg", "pt_nccl_heartbt")
_CENSUS_STORE_THREADS = _WAIT_STORE_THREADS + ("pt_gloo_runloop",)


def _live_store_threads(pid=None, names=_CENSUS_STORE_THREADS):
    """``tid(comm)`` for every rendezvous/watchdog thread still alive in *pid*."""
    pid = os.getpid() if pid is None else pid
    alive = []
    try:
        tids = os.listdir(f"/proc/{pid}/task")
    except OSError:
        return alive
    for tid_name in tids:
        try:
            with open(f"/proc/{pid}/task/{tid_name}/comm") as f:
                comm = f.read().strip()
        except OSError:
            continue
        if any(comm.startswith(n) for n in names):
            alive.append(f"{tid_name}({comm})")
    return alive


def _wait_store_threads_exit(pid=None, attempts=50, interval=0.05):
    """Wait for the reapable rendezvous threads to exit.

    Returns ``(ok, still_alive, polls)``.  Advisory: callers log the outcome and
    carry on either way, because a thread outliving the teardown costs a noisy
    dump, not a wrong one.  Waits on ``_WAIT_STORE_THREADS`` only -- see the note
    there for why gloo is excluded.
    """
    alive = _live_store_threads(pid, _WAIT_STORE_THREADS)
    for n in range(attempts):
        if not alive:
            return True, [], n
        time.sleep(interval)
        alive = _live_store_threads(pid, _WAIT_STORE_THREADS)
    return False, alive, attempts


def _ephemeral_port_range():
    """``(low, high)`` from ``ip_local_port_range``, or ``(None, None)``.

    Duplicated from ``worker.py`` rather than imported: these two modules do not
    import each other, and the child must not grow a dependency on the worker.
    """
    try:
        with open("/proc/sys/net/ipv4/ip_local_port_range") as f:
            lo, hi = f.read().split()[:2]
        return int(lo), int(hi)
    except (OSError, ValueError):
        return None, None


def _loopback_listeners():
    """This process's listening loopback TCP sockets, split by port kind.

    Returns ``(ephemeral, fixed)``, each a list of ``(fd, "addr:port")``.  Pure:
    nothing is closed and no fd is consumed, so a caller that only wants to
    describe what the image is about to record cannot accidentally alter it.
    That separation is deliberate -- see ``_close_loopback_listeners``, which is
    the only thing in this module allowed to close one of these.

    The split is the whole question of Complication 15:

    * **ephemeral** (inside ``ip_local_port_range``) is torch's rendezvous at
      TP=1, and the restore discards it -- seven ports were recorded in the
      measured image and none of the seven was live afterwards, because
      ``reinit_nccl`` rebuilds the rendezvous from scratch.
    * **fixed** is a service advertising itself.  NCCL's RAS listener sits on
      ``localhost:28028`` (``NCCL_RAS_ADDR``), behind a thread no torch teardown
      stops.

    An unreadable port range reports nothing as ephemeral, which keeps the safe
    direction: describe less, and so close less.
    """
    import socket as _sock
    pid = os.getpid()
    lo, hi = _ephemeral_port_range()
    ephemeral = []
    fixed = []
    for fd_name in sorted(os.listdir(f"/proc/{pid}/fd"), key=int):
        try:
            fd_int = int(fd_name)
            if fd_int <= 2:
                continue
            link = os.readlink(f"/proc/{pid}/fd/{fd_name}")
            if not link.startswith("socket:"):
                continue
            # socket(fileno=) takes ownership of the fd, so detach() before
            # deciding anything -- letting the wrapper be collected would
            # close sockets that have to survive the dump.
            s = _sock.socket(fileno=fd_int)
            try:
                fam = s.family
                listening = s.getsockopt(_sock.SOL_SOCKET,
                                         _sock.SO_ACCEPTCONN)
                addr = s.getsockname()
            finally:
                s.detach()
            if not listening:
                continue
            if fam not in (_sock.AF_INET, _sock.AF_INET6):
                continue
            if addr[0] not in ("127.0.0.1", "::1"):
                continue
            row = (fd_int, f"{addr[0]}:{addr[1]}")
            if lo is not None and lo <= addr[1] <= hi:
                ephemeral.append(row)
            else:
                fixed.append(row)
        except (OSError, ValueError):
            pass
    return ephemeral, fixed


def _close_loopback_listeners():
    """Close this process's orphaned torch rendezvous listeners.  **TP=1 only.**

    ``destroy_process_group()`` retires torch's TCPStore and Gloo threads but
    not their listening sockets: the threads exit, the fds stay open, and the FD
    keep-list preserves every ``socket:`` fd into the image.  CRIU then has to
    ``bind()`` every recorded port on every restore, and those ports are
    ephemeral -- the kernel assigned them on the dump host -- so a live occupant
    in the restoring pod fails the whole restore with EADDRINUSE.
    ``SO_REUSEADDR`` does not help against a live listener, and retrying never
    clears it.  Nothing reuses the ports either: ``reinit_nccl`` builds a fresh
    rendezvous, so the rebind buys nothing.

    **Callers must confirm the process group is down first**, and must be on the
    TP=1 path.  Both conditions, because only their conjunction makes these
    sockets nobody's:

    * At TP=1 this is measured to be exactly torch's set -- seven listeners, all
      on the driver's own fds, with ``pt_tcpstore`` and fourteen
      ``pt_gloo_runloop`` threads beside them -- and NCCL's RAS subsystem is not
      running at all, so there is nothing else here to catch.
    * **At TP>1 there is nothing of torch's left to close.**  Its teardown
      retires its own listeners before the dump (measured: 28 across two ranks
      during init, 2 by dump time), and the ephemeral loopback listener that
      survives belongs to RAS.  Closing it left RAS calling ``accept()`` on a
      dead fd after restore, spinning ``EBADF`` with no backoff at ~143 MB/s
      while the job reported ``RUNNING`` and served correct answers.  So the
      TP>1 path censuses via ``_loopback_listeners`` and closes nothing.

    Fixed ports are skipped even here.  It costs nothing at TP=1, where there are
    none, and it is the second line of defence if RAS ever does appear on this
    path: a fixed loopback port is how a long-lived service advertises itself,
    never something the kernel handed out by accident.

    Returns ``(closed, skipped)`` as ``addr:port`` strings.
    """
    ephemeral, fixed = _loopback_listeners()
    closed = []
    for fd_int, tag in ephemeral:
        try:
            os.close(fd_int)
            closed.append(tag)
        except OSError:
            pass
    return closed, [tag for _, tag in fixed]


_PSM_PREFIXES = ("/dev/shm/psm_", "/dev/shm/psm2_")
_SEM_PREFIXES = ("/dev/shm/sem.",)


def _own_shm_paths(pids, prefixes, proc="/proc", shm_dir="/dev/shm"):
    """The ``/dev/shm`` files *pids* map or hold open, among *prefixes*.

    The dump unlinks these so CRIU captures their mappings as memory rather than
    as files to reopen. It used to glob ``/dev/shm`` instead, which reached every
    other replica in the pod: a segment unlinked under a live sibling breaks the
    next process that opens it by name -- a rank attaching to its broadcast
    queue, or a worker spawned with a queue whose semaphores it reopens.
    Restricting the unlink to what this tree actually maps leaves the siblings
    alone. Already-unlinked files are skipped.

    **A mapping's path is not always the file's name.** glibc's ``sem_open``
    creates the semaphore under a temporary ``sem.XXXXXX``, links it to the real
    name (``sem.loky-<pid>-...``) and unlinks the temporary, so ``maps`` shows
    ``sem.XXXXXX (deleted)`` while the file still has a live name. Left linked,
    CRIU cannot ghost it and link-remaps it instead: it hard-links
    ``/dev/shm/link_remap.<id>`` in the dumping pod, which the image then needs
    at restore -- nowhere else has it, the first restore consumes it, and
    replicas whose trees number their files alike collide on the same ``<id>``
    and fail the dump. So every mapped ``(device, inode)`` under *shm_dir* is
    matched back to the names that still point at it, and those are returned
    too.
    """
    found = set()
    inodes = set()
    for pid in pids:
        try:
            with open(f"{proc}/{pid}/maps") as handle:
                for line in handle:
                    parts = line.split(None, 5)
                    if len(parts) < 6:
                        continue
                    path = parts[5].strip()
                    if not path.startswith(prefixes):
                        continue
                    if not path.endswith("(deleted)"):
                        found.add(path)
                    try:
                        major, minor = (int(x, 16) for x in parts[3].split(":"))
                        inodes.add((os.makedev(major, minor), int(parts[4])))
                    except ValueError:
                        pass
        except OSError:
            pass
        try:
            fds = os.listdir(f"{proc}/{pid}/fd")
        except OSError:
            continue
        for fd_name in fds:
            try:
                link = os.readlink(f"{proc}/{pid}/fd/{fd_name}")
            except OSError:
                continue
            if link.startswith(prefixes) and not link.endswith("(deleted)"):
                found.add(link)
    if inodes:
        names = tuple(p[len("/dev/shm/"):] for p in prefixes
                      if p.startswith("/dev/shm/"))
        try:
            entries = os.listdir(shm_dir)
        except OSError:
            entries = []
        for name in entries:
            if not name.startswith(names):
                continue
            path = os.path.join(shm_dir, name)
            try:
                st = os.stat(path)
            except OSError:
                continue
            if (st.st_dev, st.st_ino) in inodes:
                found.add(path)
    return sorted(found)


def _tree_pids(root, proc="/proc"):
    """*root* and every descendant, via ``/proc/<pid>/task/<tid>/children``."""
    seen = []
    stack = [root]
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.append(pid)
        try:
            tids = os.listdir(f"{proc}/{pid}/task")
        except OSError:
            continue
        for tid in tids:
            try:
                with open(f"{proc}/{pid}/task/{tid}/children") as handle:
                    stack.extend(int(c) for c in handle.read().split())
            except (OSError, ValueError):
                pass
    return seen


def _unlink_paths(paths):
    removed = []
    for path in paths:
        try:
            os.remove(path)
            removed.append(path)
        except OSError:
            pass
    return removed


def _prepare_worker_dump(worker):
    """Clean up per-worker FDs / io_uring / IB verbs mappings for CRIU dump.
    Invoked from the parent's prepare_criu_dump handler via collective_rpc so
    each TP worker subprocess sheds state CRIU cannot serialize."""
    pid = os.getpid()
    closed_fds = []
    unmapped = []
    # fd 1/2 stay on the pod-log pipe inherited from the child: CRIU dumps it as
    # the same external pipe as the child's, and the restore hands it back.
    # Complication 15, worker side.  At TP>1 each rank is its own process with its
    # own torch rendezvous listeners, so the driver-side close in
    # prepare_criu_dump cannot reach them -- and these are the only ones that
    # matter: CRIU seized nine processes for the TP8 image and every recorded
    # listener sat in one of the eight workers, none in the driver.
    # `destroy_nccl` runs before `criu_dump` (auto-inserted by
    # Instance.cuda_checkpoint when n_gpus > 1), so the group is down by now.
    #
    # **Nothing is closed here.**  This runs only at TP>1 -- prepare_criu_dump
    # gates the collective_rpc on len(gpus) > 1 -- and at TP>1 torch has already
    # retired its own rendezvous listeners by the time the dump prep runs.
    # Measured on a 35B TP=2: 28 ephemeral loopback listeners across the two
    # ranks during init, 26 of them gone without anyone closing anything, and the
    # one per rank that survived belonged to NCCL's RAS thread, which no torch
    # teardown stops.  Closing that one is what produced a restore that spun
    # accept() on EBADF at ~143 MB/s while the job reported RUNNING.
    #
    # So the ports ride into the image, which is both what RAS needs and the only
    # thing the restore survives.  It costs no collision exposure that was
    # avoidable: the survivor is RAS's, and RAS needs it recorded either way.
    # The TP=1 driver path in prepare_criu_dump still closes, because there the
    # listeners really are torch's and RAS is not running -- see
    # `_close_loopback_listeners`.
    #
    # The census travels back in the reply as well as the log, because what the
    # image records is the thing a restore failure will ask about.
    listener_diag = {"pg_aborted": _PG_ABORTED,
                     "store_threads": _live_store_threads()}
    try:
        import torch.distributed as _dist
        listener_diag["dist_initialized"] = bool(_dist.is_initialized())
    except Exception as _e:  # noqa: BLE001
        listener_diag["dist_initialized"] = f"unreadable: {_e!r}"
    try:
        _eph, _fixed = _loopback_listeners()
        # Named for what they are -- what this image will carry -- rather than
        # `would_close`, which implied a close was being withheld pending some
        # condition.  It is not: at TP>1 there is no condition under which these
        # should be closed.
        listener_diag["recorded_ephemeral"] = [tag for _, tag in _eph]
        listener_diag["recorded_fixed"] = [tag for _, tag in _fixed]
    except Exception as _e:  # noqa: BLE001
        listener_diag["error"] = repr(_e)

    # Before the fd sweep below closes them, so the fds still name the files.
    own_psm = _own_shm_paths([pid], _PSM_PREFIXES)

    close_anon = ("infinibandevent", "io_uring")
    close_shm = ("/dev/shm/psm_",)
    keep_prefixes = ("/dev/nvidia", "/dev/shm", "anon_inode:", "socket:", "pipe:")
    for fd_name in sorted(os.listdir(f"/proc/{pid}/fd"), key=int):
        try:
            fd_int = int(fd_name)
            if fd_int <= 2:
                continue
            link = os.readlink(f"/proc/{pid}/fd/{fd_name}")
            if link.startswith("anon_inode:"):
                if any(bad in link for bad in close_anon):
                    os.close(fd_int)
                    closed_fds.append(fd_int)
                continue
            if any(link.startswith(p) for p in close_shm):
                os.close(fd_int)
                closed_fds.append(fd_int)
                continue
            if any(link.startswith(p) for p in keep_prefixes):
                continue
            os.close(fd_int)
            closed_fds.append(fd_int)
        except (OSError, ValueError):
            pass
    libc = ctypes.CDLL("libc.so.6")
    with open(f"/proc/{pid}/maps") as f:
        for line in f:
            if (("io_uring" in line) or ("/dev/infiniband/" in line)
                    or ("uverbs" in line)):
                start_s, end_s = line.split()[0].split("-")
                start = int(start_s, 16)
                length = int(end_s, 16) - start
                libc.munmap(ctypes.c_void_p(start), ctypes.c_size_t(length))
                unmapped.append(f"0x{start:x}")

    # PSM (IB/EFA) shm: do NOT munmap -- the mapping may still be referenced by
    # a live provider thread even after NCCL teardown, so munmap SIGSEGVs the
    # worker.  Instead unlink the /dev/shm/psm_* file while keeping the mapping;
    # the inode stays alive so the worker is unaffected, and CRIU then carries
    # the file inside the image as a ghost (no file to reopen on restore).  The
    # ghost must fit criu's --ghost-limit; see _shm_ghost_limit in worker.py.
    removed_psm = _unlink_paths(own_psm)
    return {"closed_fds": closed_fds, "unmapped": unmapped,
            "removed_psm": removed_psm,
            "listener_diag": listener_diag}


# ---------------------------------------------------------------------------
# CUDA graph handling around CRIU (worker-local, via collective_rpc).
#
# Graphs are preserved in the CRIU image and their stale CustomAllreduce
# addresses are rewritten after reinit by ca_graph_rebind -- unless they hold
# NCCL kernels (always across nodes; single-node models whose graphs capture a
# PyNccl collective), which ncclCommAbort cannot outlive.  Those are dropped
# before destroy_nccl and recaptured after the restore.
# ---------------------------------------------------------------------------
def _semip_prepare_graph_reuse_snapshot(worker):
    """Cold-start hook: record the CA meta/buffer/rank_data snapshot the
    post-reinit rebind rewrites against.  No-op at TP1 or without ca_graph_rebind.
    The cold capture was already forced onto the CA copy path + keep_graph by
    SemipGPUWorker.compile_or_warm_up_model, so this only records state."""
    if _semip_tp_size(worker) <= 1:
        return {"enabled": False, "reason": "tp1"}
    if not _CA_REBIND_AVAILABLE or ca_graph_rebind is None:
        return {"available": False}
    try:
        return ca_graph_rebind.store_snapshot(worker, None, None)
    except Exception as e:  # noqa: BLE001
        return {"available": True, "ok": False, "error": f"{type(e).__name__}: {e}"}


def _semip_cudagraphs_disabled(worker):
    """True when vLLM was configured to capture no CUDA graphs at all.

    ``enforce_eager`` is the catalog spelling (GLM-5.3 standard); vLLM turns it
    into ``compilation_config.cudagraph_mode = NONE``, which is also reachable
    directly, so both are read."""
    cfg = getattr(worker, "vllm_config", None)
    if getattr(getattr(cfg, "model_config", None), "enforce_eager", False):
        return True
    mode = getattr(getattr(cfg, "compilation_config", None),
                   "cudagraph_mode", None)
    return getattr(mode, "name", mode) == "NONE"


def _semip_confirmed_graphless(worker):
    """The census, if it proves this rank holds no captured graph; else None.

    The config alone is not proof: it says what vLLM was asked for, not what
    the process holds.  The census walks both registries and then the heap, so
    zero from a scan that completed is the absence of a graph.  ``gc_scanned``
    tells that apart from a heap scan that raised, whose zero proves nothing.
    """
    census = ca_graph_rebind.graph_exec_census(worker)
    disc = census.get("discovery") or {}
    if (census.get("ok") and census.get("n_graphs") == 0
            and disc.get("gc_scanned")):
        return census
    return None


def _semip_rebind_graphs(worker):
    """Repair preserved CUDA graphs against the post-restore runtime by rewriting
    the moved CustomAllreduce addresses (ca_graph_rebind).  No capture_model().

    This is address staleness, not missing execs.  A warm image carries every
    cudaGraphExec_t through CRIU intact (measured on GLM-5.3 at TP=8: 4080
    exec_ok and 0 uninstantiated at the dump, and the same on the restored
    side).  What does not survive is the CA meta/buffer *contents* baked into
    the graph nodes, because destroy_nccl -> reinit_nccl reallocates them at
    new addresses -- 144126 kernel argument slots and 16014 memcpy pointers per
    rank on that run.  No amount of dump-time warming can pre-empt that; the
    addresses only go stale after the restore.

    An eager engine (``enforce_eager``, cudagraph mode NONE) has no graphs, so
    nothing holds a pre-restore address: its all-reduces read the CA object
    ``reinit_nccl`` just built.  The rebind would find nothing to patch and
    report that as failure, so it is skipped -- but only once the census
    confirms zero graphs.  A config that says eager while a graph exists goes
    through the rebind and is judged by it like any other.
    """
    if _semip_tp_size(worker) <= 1:
        torch.cuda.synchronize()
        return {"ok": True, "recaptured": False,
                "skipped": "tp1_no_rebind",
                "rank": getattr(worker, "rank", "?")}
    if not _CA_REBIND_AVAILABLE or ca_graph_rebind is None:
        return {"ok": False, "error": "ca_graph_rebind unavailable",
                "rank": getattr(worker, "rank", "?")}
    if _semip_cudagraphs_disabled(worker):
        census = _semip_confirmed_graphless(worker)
        if census is not None:
            torch.cuda.synchronize()
            return {"ok": True, "recaptured": False,
                    "skipped": "no_cuda_graphs",
                    "n_graphs": census.get("n_graphs"),
                    "rank": getattr(worker, "rank", "?")}
    ca_rebind = ca_graph_rebind.rebind_after_reinit(worker)
    torch.cuda.synchronize()
    return {"ok": bool(ca_rebind.get("ok")), "recaptured": False,
            "ca_rebind": ca_rebind,
            "rank": getattr(worker, "rank", "?")}


def _graph_wrappers():
    """Every live CUDAGraphWrapper and BreakableCUDAGraphWrapper."""
    wrappers = []
    for mod, name in (("vllm.compilation.cuda_graph", "CUDAGraphWrapper"),
                      ("vllm.compilation.breakable_cudagraph",
                       "BreakableCUDAGraphWrapper")):
        try:
            cls = getattr(__import__(mod, fromlist=[name]), name)
            wrappers += list(getattr(cls, "_all_instances", ()) or ())
        except Exception:  # noqa: BLE001
            pass
    return wrappers


def _semip_drop_graphs(worker):
    """Destroy every captured CUDA graph and empty the containers holding them.

    ``ncclCommAbort`` does not return while a graph that captured the
    communicator is alive. So a dump whose graphs hold NCCL kernels drops them
    before ``destroy_nccl``, and the restore captures them again with
    ``capture_model()``. That is every multi-node dump, where vLLM has no
    custom all-reduce, and any single-node one whose graphs captured a PyNccl
    collective (``_semip_nccl_graph_census``).

    On vLLM 0.30 the graphs sit in three places: the wrapper entries, the V2
    runner's manager, and piecewise segments reachable only through bound
    ``replay`` methods. ``_collect_graph_entries`` finds all three, so every
    graph is reset explicitly rather than left to garbage collection.
    """
    import gc
    rank = getattr(worker, "rank", "?")
    if not _CA_REBIND_AVAILABLE or ca_graph_rebind is None:
        return {"ok": False, "error": "ca_graph_rebind unavailable",
                "rank": rank}
    torch.cuda.synchronize()
    free_before = torch.cuda.mem_get_info()[0]
    entries, diag = ca_graph_rebind._collect_graph_entries(worker)
    n_found = len(entries)
    n_reset = 0
    reset_errors = []
    for _key, graph in entries:
        try:
            graph.reset()
            n_reset += 1
        except Exception as e:  # noqa: BLE001
            if len(reset_errors) < 3:
                reset_errors.append(f"{type(e).__name__}: {e}")
    del entries

    # Empty the containers too, or capture_model() finds the entries and
    # replays the reset graphs instead of capturing.
    wrappers = _graph_wrappers()
    n_cleared = 0
    for w in wrappers:
        for attr in ("concrete_cudagraph_entries", "entries"):
            m = getattr(w, attr, None)
            if isinstance(m, dict):
                n_cleared += len(m)
                m.clear()
    managers, _why = ca_graph_rebind._graph_manager_holders(worker)
    for mgr in managers:
        graphs = getattr(mgr, "graphs", None)
        if isinstance(graphs, dict):
            n_cleared += len(graphs)
            graphs.clear()
        if hasattr(mgr, "_graphs_captured"):
            mgr._graphs_captured = False

    # A fresh shared pool: recapturing into the old one leaves its blocks
    # pinned, and without a shared pool each size gets a private one.
    pool_refreshed = False
    try:
        from vllm.platforms import current_platform
        type(current_platform)._global_graph_pool = None
        fresh = current_platform.get_global_graph_pool()
        for w in wrappers:
            if hasattr(w, "graph_pool"):
                w.graph_pool = fresh
        for mgr in managers:
            if getattr(mgr, "pool", None) is not None:
                mgr.pool = fresh
        pool_refreshed = True
    except Exception:  # noqa: BLE001
        pass
    try:
        import vllm.utils.torch_utils as _vtu
        if getattr(_vtu, "_aux_stream", None) is not None:
            _vtu._aux_stream = None
    except Exception:  # noqa: BLE001
        pass

    gc.unfreeze()
    try:
        gc.collect()
    finally:
        gc.freeze()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    free_after = torch.cuda.mem_get_info()[0]
    census = ca_graph_rebind.graph_exec_census(worker)
    return {"ok": n_found > 0 and not census.get("n_exec_ok"),
            "rank": rank, "n_found": n_found, "n_reset": n_reset,
            "n_cleared": n_cleared, "pool_refreshed": pool_refreshed,
            "freed_mib": (free_after - free_before) >> 20,
            "exec_ok_after": census.get("n_exec_ok"),
            "discovery": {k: diag.get(k) for k in (
                "n_wrapper_graphs", "n_manager_graphs",
                "n_gc_fallback_graphs", "complete")},
            "reset_errors": reset_errors}


def _semip_recapture_graphs(worker):
    """Capture the CUDA graphs again after a restore whose dump dropped them.

    Calls ``capture_model()`` directly rather than ``compile_or_warm_up_model``,
    which also redoes one-time warmup. Outside that method the keep-graph patch
    is not installed, so this is stock capture and every graph is
    instantiated.

    ``capture_model()`` ends with ``lock_workspace()``, so by the time a dump
    happens the workspace refuses any allocation bigger than the current one.
    Unlocking first puts the recapture back in the state the cold-start capture
    ran in; ``capture_model()`` locks it again on the way out.

    A single-node rank still has CustomAllreduce, and its stock capture exports
    every activation it all-reduced through the legacy IPC API on exit, which
    fails on the cuMem-backed memory sleep mode puts in play (the fault
    ``install_force_copy_patch`` documents). The cold start captured on the
    copy path for that reason, so the recapture does too.
    """
    rank = getattr(worker, "rank", "?")
    torch.cuda.synchronize()
    free_before = torch.cuda.mem_get_info()[0]
    unlocked = False
    try:
        from vllm.v1.worker.workspace import unlock_workspace
        unlock_workspace()
        unlocked = True
    except Exception:  # noqa: BLE001
        pass
    ca_copy = bool(_CA_REBIND_AVAILABLE and ca_graph_rebind is not None
                   and ca_graph_rebind._find_ca(worker) is not None
                   and ca_graph_rebind.install_force_copy_patch())
    t0 = time.monotonic()
    try:
        worker.model_runner.capture_model()
    finally:
        if ca_copy:
            ca_graph_rebind.restore_force_copy_patch()
    torch.cuda.synchronize()
    seconds = time.monotonic() - t0
    free_after = torch.cuda.mem_get_info()[0]
    census = (ca_graph_rebind.graph_exec_census(worker)
              if _CA_REBIND_AVAILABLE and ca_graph_rebind is not None else {})
    n_graphs = census.get("n_graphs") or 0
    n_exec_ok = census.get("n_exec_ok") or 0
    # G5: the cold start subtracted this from the KV budget
    # (VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS), so it is the number the
    # recapture is supposed to fit inside.  Reported rather than enforced --
    # the estimate is an estimate, and an over-run that still fits in free
    # memory is not a failure -- but a recapture creeping past it is how the
    # restore's staging budget starts colliding with the capture.
    used_mib = (free_before - free_after) >> 20
    estimate = getattr(worker, "cudagraph_memory_estimate", None)
    # Every captured graph must come back instantiated.  `n_exec_ok > 0` would
    # pass on a recapture that built one graph of four thousand, which is the
    # failure this is here to catch: `capture_model()` silently returns 0 when
    # the manager thinks it has nothing to capture.
    return {"ok": n_graphs > 0 and n_exec_ok == n_graphs, "rank": rank,
            "seconds": round(seconds, 2),
            "unlocked_workspace": unlocked,
            "ca_copy_path": ca_copy,
            "used_mib": used_mib,
            "estimate_mib": (int(estimate) >> 20) if estimate else None,
            "free_after_mib": free_after >> 20,
            "n_graphs": n_graphs,
            "n_exec_ok": n_exec_ok}


def _semip_nccl_graph_census(worker):
    """This rank's count of NCCL kernel nodes in its kept graphs.

    A config with graphs off is answered without a walk once the census proves
    the rank graphless, the same proof ``_semip_rebind_graphs`` skips on.
    """
    rank = getattr(worker, "rank", "?")
    if _semip_tp_size(worker) <= 1:
        return {"ok": True, "complete": True, "rank": rank,
                "n_nccl_nodes": 0, "skipped": "tp1"}
    if not _CA_REBIND_AVAILABLE or ca_graph_rebind is None:
        return {"ok": False, "complete": False, "rank": rank,
                "incomplete_why": "ca_graph_rebind unavailable"}
    if _semip_cudagraphs_disabled(worker):
        if _semip_confirmed_graphless(worker) is not None:
            return {"ok": True, "complete": True, "rank": rank,
                    "n_graphs": 0, "n_nccl_nodes": 0,
                    "skipped": "no_cuda_graphs"}
    out = ca_graph_rebind.nccl_node_census(worker)
    out["rank"] = rank
    return out


def _semip_graph_drop_decision(censuses, n_ranks):
    """Whether the dump must drop its graphs, from every rank's NCCL census.

    The meta fields the dump records: ``graphs_dropped``,
    ``graphs_dropped_reason`` (``nccl_in_graphs`` / ``census_incomplete``) and
    ``graph_nccl_nodes`` (rank -> count, None where the rank's census is not a
    full reading). A rank with no reading counts as one holding NCCL: keeping
    a graph that does stalls ``destroy_nccl`` and makes an unrestorable image,
    while dropping one that does not only costs a recapture.
    """
    counts = {}
    unknown = []
    for i, c in enumerate(censuses or ()):
        if not isinstance(c, dict):
            unknown.append(str(i))
            continue
        rank = str(c.get("rank", i))
        n = c.get("n_nccl_nodes")
        n = n if isinstance(n, int) and not isinstance(n, bool) else None
        complete = bool(c.get("ok") and c.get("complete")) and n is not None
        # A partial walk that already found NCCL is a reading; its zero is not.
        counts[rank] = n if (complete or n) else None
        if not complete:
            unknown.append(rank)
    missing = max(0, int(n_ranks or 0) - len(censuses or ()))
    if missing:
        unknown.append(f"{missing} rank(s) unreported")
    if any(n for n in counts.values()):
        reason = "nccl_in_graphs"
    elif unknown:
        reason = "census_incomplete"
    else:
        reason = None
    return {"graphs_dropped": reason is not None,
            "graphs_dropped_reason": reason,
            "graph_nccl_nodes": counts,
            "census_unknown": unknown}


def _semip_graph_drop_message(decision, censuses=()):
    """The one line that says what the dump did with its graphs, and why."""
    counts = decision.get("graph_nccl_nodes") or {}
    known = {r: n for r, n in counts.items() if n is not None}
    reason = decision.get("graphs_dropped_reason")
    if reason == "nccl_in_graphs":
        rank, n = next((r, v) for r, v in known.items() if v)
        return (f"semi_p: kept graphs hold {n} NCCL kernel node(s) on rank "
                f"{rank} (max {max(known.values())}); dropping graphs before "
                f"destroy_nccl, restore will recapture. Per rank: {counts}")
    if reason == "census_incomplete":
        why = {str(c.get("rank", "?")): c.get("incomplete_why")
               or c.get("error") for c in censuses or ()
               if isinstance(c, dict) and not c.get("complete")}
        return (f"semi_p: NCCL census of the kept graphs is incomplete on "
                f"{decision.get('census_unknown')} ({why}); treating it as "
                f"NCCL present, dropping graphs before destroy_nccl, restore "
                f"will recapture. Per rank: {counts}")
    return (f"semi_p: kept graphs hold no NCCL kernel nodes on any of "
            f"{len(counts)} rank(s); keeping them for rebind_graphs. "
            f"Per rank: {counts}")


def _semip_graph_census(worker):
    """Per-rank count of captured graphs that currently hold a cudaGraphExec_t.

    Cheap enough to call between warmup rungs: a warm image holds the count flat
    across the whole ladder, a cold one steps by one wrapper-set per rung, and
    that difference is the direct read on whether a rung replayed or built."""
    if not _CA_REBIND_AVAILABLE or ca_graph_rebind is None:
        return {"ok": False, "error": "ca_graph_rebind unavailable",
                "rank": getattr(worker, "rank", "?")}
    out = ca_graph_rebind.graph_exec_census(worker)
    out["rank"] = getattr(worker, "rank", "?")
    return out


def _log_graph_census(llm, log, when):
    """Run the census on every rank, log one compact line each, return the dicts.

    The return value is what lets a caller enforce ``uninstantiated == 0``
    rather than leave it to whoever reads the log.  An empty list means the
    census itself failed, which is deliberately not the same as a clean reading:
    a census must never be the reason a dump or a restore fails, so callers that
    treat it as an invariant have to decide what an absent answer means.
    """
    try:
        census = [c for c in llm.collective_rpc(_semip_graph_census)
                  if isinstance(c, dict)]
    except Exception:
        log.warning("  census[%s] failed", when, exc_info=True)
        return []
    for _c in census:
        log.info("  census[%s] rank=%s exec_ok=%s uninstantiated=%s "
                 "shapes=%s per_shape=%s", when, _c.get("rank", "?"),
                 _c.get("n_exec_ok"), _c.get("n_uninstantiated"),
                 _c.get("n_shapes_instantiated"),
                 _c.get("execs_per_shape_hist"))
    return census


# -- Serving the engine core over ZMQ ----------------------------------------
#
# After a restore, ``serve_core`` hands this child's ``EngineCore`` to a real
# vLLM ``AsyncLLM`` front end in the server process.  The core stays where it
# is; it gains vLLM's own socket threads and is driven by the main loop through
# ``_semip_serving_tick`` instead of by ``LLMEngine.step``.

# Commands a serving child refuses: requests arrive over the sockets, vLLM's
# pause replaces semi-p's, and a dump would capture live sockets and threads.
_SERVING_REFUSED_CMDS = frozenset(
    {"generate", "pause", "resume", "prepare_criu_dump", "serve_core"})

# Commands that run the model, or hand it to something that will, refused
# while a host-resident parameter is unregistered: its kernels would read an
# unmapped (released: PROT_NONE and empty) address.
_HOST_DOWN_REFUSED_CMDS = frozenset(
    {"wake_up_kv_cache", "rebind_graphs", "recapture_graphs", "serve_core",
     "resume"})
_HOST_DOWN_ERROR = (
    "{cmd} refused: host-resident parameters are not registered (released at "
    "the dump, or unpinned); refill_host_weights after a restore, or repin, "
    "registers them")

# How long an idle serving child waits for a request before checking the pipe.
_SERVING_IDLE_WAIT_S = 0.005

_SERVING_READY_TIMEOUT_S = 30.0


def _semip_core_summary(vllm_config):
    """The fields a front end must agree on with the core it attaches to.

    A plain dict of plain values, so it crosses the pipe; the config itself
    holds live modules.  ``server/semip_frontend.core_summary`` reads the same
    fields from the front end's config, and a test keeps the two in step.
    """
    mc = vllm_config.model_config
    pc = vllm_config.parallel_config
    sc = vllm_config.scheduler_config
    cc = vllm_config.cache_config
    so = getattr(vllm_config, "structured_outputs_config", None)
    spec = getattr(vllm_config, "speculative_config", None)
    return {
        "model": str(mc.model),
        "tokenizer": str(mc.tokenizer),
        "dtype": str(mc.dtype).removeprefix("torch."),
        "tensor_parallel_size": int(pc.tensor_parallel_size),
        "worker_extension_cls": str(getattr(pc, "worker_extension_cls", "") or ""),
        "max_num_seqs": int(sc.max_num_seqs),
        "max_num_batched_tokens": int(sc.max_num_batched_tokens),
        "reasoning_parser": str(getattr(so, "reasoning_parser", "") or ""),
        "structured_outputs_backend": str(getattr(so, "backend", "") or ""),
        "speculative_method": str(getattr(spec, "method", "") or ""),
        "num_speculative_tokens": int(
            getattr(spec, "num_speculative_tokens", 0) or 0),
        "lora": getattr(vllm_config, "lora_config", None) is not None,
        "max_model_len": int(mc.max_model_len),
        "block_size": int(cc.block_size),
        "num_gpu_blocks": int(cc.num_gpu_blocks or 0),
        "enable_prefix_caching": bool(cc.enable_prefix_caching),
    }


def _semip_serve_core(core, input_address, output_address):
    """Turn this child's in-process ``EngineCore`` into a ZMQ-served one.

    The object becomes an ``EngineCoreProc`` in place -- its scheduler, KV
    cache and executor are the restored ones -- with the attributes
    ``EngineCoreProc.__init__`` would have set, then vLLM's own input and
    output socket threads.  The front end binds both addresses; the input
    thread connects and sends the ready message the front end waits for.
    """
    import collections
    import queue
    import threading

    from vllm.v1.engine import EngineCoreRequestType
    from vllm.v1.engine.core import EngineCoreProc, EngineShutdownState
    from vllm.v1.engine.utils import EngineZmqAddresses

    core.__class__ = EngineCoreProc
    core.input_queue = queue.Queue()
    core.output_queue = queue.Queue()
    core.engine_index = 0
    core.engines_running = False
    core.shutdown_state = EngineShutdownState.RUNNING
    core.tensor_ipc_receiver = None
    core.has_coordinator = False
    core.frontend_stats_publish_address = None
    core.publish_dp_lb_stats = False
    core.last_counts = (0, 0)
    # vLLM 0.33's ready response reads addresses.coordinator_input.
    core.addresses = EngineZmqAddresses(
        inputs=[input_address], outputs=[output_address])
    core.process_input_queue_block = False
    core.enable_fault_tolerance = False
    # vLLM 0.33 reads it for every ADD (pause_generation/resume_scheduler set it).
    core.reject_new_requests = False
    # vLLM 0.34's busy loop drains it before it polls the input queue.
    core._deferred_inputs = collections.deque()
    core.model_executor.register_failure_callback(
        lambda: core.input_queue.put_nowait(
            (EngineCoreRequestType.EXECUTOR_FAILED, b"")))

    identity = core.engine_index.to_bytes(length=2, byteorder="little")
    ready = threading.Event()
    input_thread = threading.Thread(
        target=core.process_input_sockets,
        args=([input_address], None, identity, ready),
        daemon=True, name="semip-core-input")
    input_thread.start()
    core.output_thread = threading.Thread(
        target=core.process_output_sockets,
        args=([output_address], None, core.engine_index),
        daemon=True, name="semip-core-output")
    core.output_thread.start()

    if not ready.wait(timeout=_SERVING_READY_TIMEOUT_S):
        raise RuntimeError(
            "engine core input thread "
            + ("died" if not input_thread.is_alive() else "is not ready")
            + f" after {_SERVING_READY_TIMEOUT_S:.0f}s")
    # Older snapshots omit this field and must not receive the optional worker RPC.
    return dict(_semip_core_summary(core.vllm_config), forced_route_support_rpc=True)


def _semip_serving_tick(core, pipe_conn, asleep,
                        idle_wait_s=_SERVING_IDLE_WAIT_S):
    """One main-loop pass for a serving core; True when a pipe command waits.

    Takes in what the input thread queued, then steps the core when it has
    work.  An asleep core is never stepped: a paused scheduler still calls
    ``execute_model``, and the executor is asleep.  Requests that arrive while
    asleep still reach the scheduler and run after ``wake_up_kv_cache``.
    """
    import queue

    core._process_input_queue()
    if asleep:
        return pipe_conn.poll(idle_wait_s)
    if core.has_work():
        core._process_engine_step()
        return pipe_conn.poll(0)
    if pipe_conn.poll(0):
        return True
    try:
        request = core.input_queue.get(timeout=idle_wait_s)
    except queue.Empty:
        return False
    core._handle_client_request(*request)
    return pipe_conn.poll(0)


def vllm_child_loop(pipe_conn, instance_id, gpus, model_dir=None,
                    multinode=None):
    """Runs in a spawned child process: owns CUDA and vLLM.

    ``gpus`` is the physical GPU list for this instance (a single-element
    list at TP=1).  ``multinode`` is ``MultiNode.as_init_kwargs()`` when this
    child is one node-partition of a TP group that spans pods, and ``None`` -- the
    single-node case -- otherwise.  It arrives at spawn rather than with the
    ``init`` command because the environment it decides (the NCCL/gloo
    interface, ``VLLM_HOST_IP`` and the pinned aws-ofi-nccl values) has to be
    in place before vLLM is imported.

    The main loop has two modes:
    - **Idle**: blocks on pipe_conn.recv() (zero CPU).
    - **Active** (engine has unfinished requests): alternates between
      engine.step() and non-blocking pipe_conn.poll() so new generate
      requests can be submitted mid-decode.
    """
    if isinstance(gpus, int):
        gpus = [gpus]
    gpus = list(gpus)
    rank = gpus[0]
    global _MULTINODE
    if multinode:
        _MULTINODE = dict(multinode)
    elif os.environ.get("SEMIP_EXP_MULTINODE_IFNAME"):
        # The experiment driver predates the MultiNode parameter and sets the
        # interface in the environment.  Fold it into the same state rather
        # than leaving two sources of truth for the gates below.
        _MULTINODE = {"ifname": os.environ["SEMIP_EXP_MULTINODE_IFNAME"],
                      "node_rank": None, "master_addr": None,
                      "master_port": None}
    if len(gpus) > 1:
        # TP>1: keep ALL GPUs visible so tensor parallelism can span the
        # group; each vLLM worker is placed on its physical GPU by
        # SemipGPUWorker.init_device via SEMIP_GPU_MAP.  Any inherited
        # CUDA_VISIBLE_DEVICES mask must be cleared first, else the physical
        # indices in SEMIP_GPU_MAP disagree with the visible-device namespace
        # (and it would confuse the cuda-checkpoint physical-GPU addressing).
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        os.environ["SEMIP_GPU_MAP"] = ",".join(str(g) for g in gpus)
    else:
        # TP1: unchanged single-GPU behavior -- pin to the one GPU so it is
        # visible as device 0.
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpus[0])
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["USE_LIBUV"] = "0"

    # Bind vLLM's internal rendezvous (the torch.distributed TCPStore) to
    # loopback instead of the node's routable IP.  get_ip() otherwise picks
    # the routable interface address, which CRIU bakes into the image as the
    # listening socket's bound address; restoring on a different node then
    # fails at bind() with EADDRNOTAVAIL.  127.0.0.1 exists identically on
    # every node, so loopback makes images node-portable.
    _mn_ifname = _multinode_ifname()
    os.environ["VLLM_HOST_IP"] = (_iface_ip(_mn_ifname)
                                  if _mn_ifname else "127.0.0.1")
    # VLLM_HOST_IP only steers vLLM's own rendezvous.  The collective
    # libraries pick their transport interface independently and default to
    # the routable NIC: gloo keeps a persistent listening socket for the life
    # of the process and NCCL opens a bootstrap listener, both of which get
    # baked into the image bound to the capture node's IP.  Pin them to
    # loopback so every internal socket binds to 127.0.0.1.  An instance is
    # single-node even at TP>1 -- the TP group's ranks are local, so their
    # NCCL bootstrap reaches across loopback fine and the data path rides
    # NVLink/P2P rather than these sockets.
    # A multi-node group cannot rendezvous over loopback; every socket bound
    # to the pod address has to be closed before the dump instead.
    # Assignment, not setdefault: dss pins NCCL_SOCKET_IFNAME=^lo into the
    # job's extra_env for multi-node jobs, which the child inherits, and a
    # semi-p cold start has to bind sockets its dump can account for and close.
    os.environ["NCCL_SOCKET_IFNAME"] = _mn_ifname or "lo"
    os.environ["GLOO_SOCKET_IFNAME"] = _mn_ifname or "lo"

    if _is_multinode():
        # L2: the multi-node cold-start environment, before vLLM is imported.
        #
        # NCCL_NET=Socket keeps EFA out of the image -- its state does not
        # survive CRIU, and the restore's re-init is the first EFA bring-up.
        # The pinned aws-ofi-nccl values are what make a restored engine
        # compute bit-identically to an EFA cold start: NCCL caches its
        # parameters at the first init in a process, so a socket cold start
        # would otherwise cache socket-era defaults and the plugin's EFA
        # values would arrive at the re-init, too late to take effect.
        from multinode import MULTINODE_COLD_START_ENV, PINNED_OFI_ENV
        for _k, _v in {**MULTINODE_COLD_START_ENV, **PINNED_OFI_ENV}.items():
            os.environ[_k] = _v
        # Readable by the vLLM worker processes, which see the environment but
        # not this module's globals.  SEMIP_NNODES joins it at ``init``, where
        # the config is known.
        os.environ["SEMIP_MULTINODE_IFNAME"] = _mn_ifname

    # JIT/compile caches (_COMPILE_CACHE_DIRS) all produce files that get
    # mapped into the process. CRIU records those mappings by absolute path
    # and requires the files to exist at restore; their defaults live in
    # node-local dirs, so on another node they are absent and restore fails
    # with "Can't open file ...".
    #
    # When the Instance supplies a model_dir, the cache lives at
    # <model_dir>/compilation -- embedded next to the CRIU image so the
    # compile cache is isolated per model and travels with the image as one
    # unit.  This makes restore-on-another-node require model_dir to exist
    # at the same absolute path on that node (copy the whole model_dir over
    # first).  Absent a model_dir, the caches keep their defaults, which is
    # correct for same-node restore.
    #
    # Must be set before vLLM (and FlashInfer, whose env module resolves
    # these at import) is imported.
    if model_dir:
        _pin_compile_caches(model_dir)

    # vLLM's own lines carry the replica tag too, since several replicas share
    # one pod log. Before vLLM is imported: its logger formats this in once.
    os.environ.setdefault(
        "VLLM_LOGGING_PREFIX",
        f"[r{os.environ.get('SEMIP_REPLICA_ID') or '0'}] ")

    semip_logging.init_process(role="child")
    log = semip_logging.child(instance_id, rank)
    # Route this process's stdout/stderr to the pod log from the very first
    # byte. The TP ranks inherit both fds, and CRIU dumps them as an external
    # pipe that the restore hands back with --inherit-fd -- so a restored tree
    # keeps writing to the new pod's log with nothing to rebind.
    semip_logging.redirect_stdio_to_pod_log()

    # Detach from the controlling terminal before anything is captured.
    # fd 1/2 are already the pod log (above); fd 0 is still
    # the interactive shell's pts, inherited down the spawn chain.  A pts
    # on fd 0 makes CRIU dump the process as a --shell-job tied to an
    # external terminal/session, which cannot be reattached when the tree
    # is restored inside a private PID namespace (criu tty.c: TIOCSPGRP
    # fails because the namespaced pgid can't own the host terminal).
    # Point fd 0 at /dev/null and start a fresh session so the captured
    # tree owns its own session and holds no controlling terminal.
    try:
        _devnull = os.open(os.devnull, os.O_RDONLY)
        os.dup2(_devnull, 0)
        os.close(_devnull)
    except OSError:
        pass
    try:
        os.setsid()
    except OSError:
        # Already a session/group leader (rare for a spawned child); the
        # fd-0 redirect above is the part that matters for CRIU.
        pass

    # TP1 pins its single GPU via CUDA_VISIBLE_DEVICES, so it is device 0
    # here.  At TP>1 all GPUs stay visible, so address the group's first
    # physical GPU directly.
    torch.cuda.set_device(0 if len(gpus) == 1 else gpus[0])

    llm = None
    engine = None
    # The staging buffer, param index and chunk plan live on each vLLM worker
    # (``worker._semip_*``), not here -- see the worker-local primitives above.
    # A buffer held in this process could not be written by the workers at
    # TP>1, where collective_rpc cloudpickles the callable into subprocesses.

    _active_reqs = {}     # req_id -> {"t0", "engine_ids", "finished"}
    _engine_to_req = {}   # engine_request_id -> req_id
    _next_engine_id = 0
    _deferred_cmds = []   # non-generate commands received during drain

    # Pause/resume state.  `_paused` gates the engine.step() call in
    # the main loop, and is also the single switch that routes
    # generate-while-paused submits: `_submit_generate` parks them
    # in `_saved_requests` (skipping the engine entirely) iff
    # `_paused` is True.  `_saved_requests` is populated by both
    # `pause` (which snapshots active requests and aborts them in
    # the engine) and post-pause `_submit_generate` (which
    # synthesises a never-stepped record), then drained on `resume`
    # via `engine.add_request` for each entry.  All of this lives
    # in plain Python state so CRIU dumps and restores it for free
    # across cuda_checkpoint/cuda_restore cycles, and keeping the
    # engine untouched while paused makes the path robust to any
    # pipe interleaving of pause / sleep / cuda_checkpoint /
    # generate that the orchestrator's "Walking down past `up`
    # while paused" rule permits.
    #
    # `_dormant` is a separate, *defensive* flag that brackets the
    # span where the vLLM engine is unsafe to mutate because
    # `llm.sleep(level=2)` discarded its KV cache and possibly
    # `cuda-checkpoint` froze the entire CUDA context.  Set True at
    # the bottom of the `sleep` handler, False at the bottom of the
    # `wake_up_kv_cache` handler.  `_submit_generate` checks it
    # BEFORE `_paused` and, when True, sends back a `generate_done`
    # ack carrying a `RuntimeError("generate against dormant
    # engine")` instead of touching the engine -- so any race that
    # slips past the orchestrator's Phase-2 eviction sentinel
    # (`Orchestrator._evict_for_phase2`) surfaces as a loud, fail-
    # fast future exception in `_on_generate_done` instead of a
    # silent hang inside `engine.step()` on a torn-down executor.
    # Defense in depth: with the sentinel intact this branch is
    # unreachable in normal operation; the historical record of the
    # `_engine_dormant` / `_paused` unification (commit `ad74086`)
    # is in `orchestrator_DESIGN.md` "Eviction-mid-generate
    # dormant-engine wedge".
    _paused = False
    _dormant = False
    # Parameters the workers keep in their own mappings (host_weights): how
    # many across ranks, their bytes, and whether any is unregistered --
    # released by the dump or unpinned -- in which case nothing may run the
    # model until refill_host_weights or repin registers it again.
    _host_n = 0
    _host_bytes = 0
    _host_down = False
    _saved_requests = []
    # The core once ``serve_core`` has handed it to a front end; from then on
    # the main loop drives it through ``_semip_serving_tick``.
    _served_core = None

    def _alloc_engine_id():
        nonlocal _next_engine_id
        eid = f"req-{_next_engine_id}"
        _next_engine_id += 1
        return eid

    def _add_request(eid, prompt, sp, reasoning_ended=None):
        """``engine.add_request``, plus the ``reasoning_ended`` AsyncLLM takes.

        LLMEngine has no such argument; AsyncLLM sets it on the processed
        request, so do the same and hand the engine that request.
        """
        if reasoning_ended is None:
            engine.add_request(eid, prompt, sp)
            return
        request = engine.input_processor.process_inputs(
            eid, prompt, sp, supported_tasks=engine.get_supported_tasks())
        request.reasoning_ended = reasoning_ended
        engine.add_request(eid, request, sp)

    def _portable_logprobs(logprobs):
        """Sample or prompt logprobs in a form that pickles across the pipe.

        Stock vLLM gives one ``{token_id: Logprob}`` per position (``None`` at
        prompt position 0); the dense prompt-logprobs patch gives a dict of
        tensors, sent as numpy arrays.
        """
        if logprobs is None:
            return None
        if isinstance(logprobs, dict):
            return {key: value.cpu().numpy() if hasattr(value, "cpu") else value
                    for key, value in logprobs.items()}
        return [None if pos is None else dict(pos) for pos in logprobs]

    def _join_logprobs(pre, new, pre_count):
        """Pre-pause sample logprobs followed by the resumed ones."""
        if new is None:
            return None
        if pre is None:
            return new if pre_count == 0 else None
        return list(pre) + list(new)

    def _submit_generate(req_id, prompts, sampling_params_dict,
                         reasoning_ended=None):
        if _host_down and not _paused:
            raise RuntimeError(_HOST_DOWN_ERROR.format(cmd="generate"))
        if _dormant and not _paused:
            # Defense-in-depth fail-fast: the orchestrator should
            # never enqueue a generate cmd onto an engine that has
            # been put to sleep without a corresponding pause (the
            # Phase-2 eviction sentinel in
            # ``Orchestrator._evict_for_phase2`` gates this).  If
            # that gate ever has a hole, abort with a loud error
            # ack instead of silently hanging inside
            # ``engine.step()`` on a torn-down executor.  Routes
            # through the demuxer's standard error path
            # (``error is not None`` on the result tuple), which
            # latches the error, decrements ``_pending_count``
            # cleanly, and surfaces to ``Orchestrator.
            # _on_generate_done`` as the ``error`` arg so the
            # in-flight ``done_event.set()`` happens with
            # ``q_rec["state"]="error"``.
            err = RuntimeError(
                f"generate req_id={req_id} arrived against dormant "
                f"engine (sleep without prior pause); orchestrator "
                f"sentinel breach -- see orchestrator_DESIGN.md "
                f"'Eviction-mid-generate dormant-engine wedge'")
            log.error(
                "  _dormant fail-fast: rejecting req_id=%s "
                "(prompts=%s)  -- %s",
                req_id, _truncate_for_display(list(prompts)), err)
            pipe_conn.send((
                "generate_done", 0.0, err, {"req_id": req_id}))
            return
        if _paused:
            # Single rule: while paused, the vLLM engine sees no
            # scheduler mutations from this child.  Park the request
            # in `_saved_requests` and let the next `resume` reload
            # it; `pause` already did the same for whatever was
            # in-flight at pause-time, so on resume the deferred
            # entries and the pause-snapshotted entries flow back
            # into the engine through one code path.
            #
            # This keeps the engine untouched for the entire dormant
            # span -- `llm.sleep` discards cumem-allocated KV blocks
            # and `cuda-checkpoint` (during `cuda_checkpoint`)
            # freezes the CUDA context, so any `engine.add_request`
            # / `engine.abort_request` call inside that window would
            # either enqueue into a scheduler that can never `step`
            # or block on a torn-down executor.  It is also
            # order-independent w.r.t. pipe interleavings of
            # generate/sleep/checkpoint/etc. while paused.
            #
            # `prompt_token_ids: []` (not None) matches the shape
            # `_snapshot_active_into_saved` produces for an empty
            # per-eid state via its `list(... or [])` clause, so
            # the resume branch's `len(prompt_tids)` works and its
            # `if prompt_tids:` test falls through to the
            # `elif i < len(prompts_orig)` re-prefill branch.
            _saved_requests.append({
                "req_id": req_id,
                "t0": time.perf_counter(),
                "first_token_ts": None,
                "prompts": list(prompts),
                "sampling_params": dict(sampling_params_dict),
                "reasoning_ended": reasoning_ended,
                "eids": [{"prompt_token_ids": [],
                          "output_token_ids": [],
                          "output_text": "",
                          "output_logprobs": None,
                          "prompt_logprobs": None}
                         for _ in prompts],
            })
            log.info("  submitted req_id=%s  prompts=%s  "
                     "(deferred to _saved_requests; paused)",
                     req_id, _truncate_for_display(list(prompts)))
            return

        from vllm import SamplingParams
        sp = SamplingParams(**sampling_params_dict)
        engine_ids = []
        for prompt in prompts:
            eid = _alloc_engine_id()
            _add_request(eid, prompt, sp, reasoning_ended)
            _engine_to_req[eid] = req_id
            engine_ids.append(eid)
        # `per_eid` tracks the latest cumulative engine output per
        # sub-request so that `pause` can snapshot the current state
        # without poking engine internals.  Updated in
        # `_process_step_outputs` on every step.
        per_eid = {eid: {"prompt_token_ids": None,
                         "output_token_ids": [],
                         "output_text": "",
                         "logprobs": None,
                         "prompt_logprobs": None} for eid in engine_ids}
        _active_reqs[req_id] = {
            "t0": time.perf_counter(),
            "engine_ids": engine_ids,
            "finished": {},
            "prompts": list(prompts),
            "first_token_ts": None,
            "sampling_params": dict(sampling_params_dict),
            "reasoning_ended": reasoning_ended,
            "per_eid": per_eid,
        }
        log.info("  submitted req_id=%s  prompts=%s",
                 req_id, _truncate_for_display(list(prompts)))

    def _process_step_outputs(step_outputs):
        for output in step_outputs:
            eid = output.request_id
            req_id = _engine_to_req.get(eid)
            if req_id is None:
                continue
            entry = _active_reqs.get(req_id)
            if entry is None:
                continue

            # First-token detection: stamp on the first step that
            # produced any decoded tokens for any sub-request of this
            # req_id.  output_kind defaults to CUMULATIVE so token_ids
            # is the running total -- non-empty iff at least one token
            # has been generated.
            if entry["first_token_ts"] is None and any(
                    o.token_ids for o in output.outputs):
                entry["first_token_ts"] = time.perf_counter()

            # Per-eid cumulative snapshot used by `pause`.  This must
            # happen on every step (not just the finishing one)
            # because pause can be invoked mid-decode.  We track only
            # the n=1 case (outputs[0]).
            per_eid_state = entry.get("per_eid", {}).get(eid)
            if per_eid_state is not None:
                if (per_eid_state["prompt_token_ids"] is None
                        and output.prompt_token_ids):
                    per_eid_state["prompt_token_ids"] = list(
                        output.prompt_token_ids)
                if (per_eid_state["prompt_logprobs"] is None
                        and output.prompt_logprobs is not None):
                    per_eid_state["prompt_logprobs"] = output.prompt_logprobs
                if output.outputs:
                    per_eid_state["output_token_ids"] = list(
                        output.outputs[0].token_ids)
                    per_eid_state["output_text"] = output.outputs[0].text
                    # A reference, not a copy: cumulative, and only
                    # converted if a pause snapshots it.
                    per_eid_state["logprobs"] = output.outputs[0].logprobs

            if not output.finished:
                continue
            _engine_to_req.pop(eid, None)
            entry["finished"][eid] = output

            if len(entry["finished"]) == len(entry["engine_ids"]):
                ordered = [entry["finished"][e] for e in entry["engine_ids"]]

                # If this entry was resumed via `resume`, fold
                # pre-pause output back into the reported view
                # so the caller sees seamless continuation.
                pre_completion = entry.get("pre_pause_completion")
                pre_text = entry.get("pre_pause_text")
                orig_prompt_tokens = entry.get("original_prompt_tokens")

                if pre_completion is not None:
                    eid_index = {e: i for i, e in enumerate(entry["engine_ids"])}
                    pre_ids = entry["pre_pause_token_ids"]
                    orig_prompt_ids = entry["original_prompt_token_ids"]
                    outputs = [
                        [pre_text[eid_index[r.request_id]] + o.text
                         for o in r.outputs]
                        for r in ordered]
                    pre_lps = entry["pre_pause_logprobs"]
                    orig_prompt_lps = entry["original_prompt_logprobs"]
                    completion_token_ids = [
                        [pre_ids[eid_index[r.request_id]] + list(o.token_ids)
                         for o in r.outputs]
                        for r in ordered]
                    completion_logprobs = [
                        [_join_logprobs(pre_lps[eid_index[r.request_id]],
                                        _portable_logprobs(o.logprobs),
                                        pre_completion[eid_index[r.request_id]])
                         for o in r.outputs]
                        for r in ordered]
                    # A request paused before its first step has no recorded
                    # prompt ids, and nothing generated either, so the prompt
                    # the engine just ran is the original one.
                    prompt_token_ids = [
                        orig_prompt_ids[eid_index[r.request_id]]
                        or list(r.prompt_token_ids or [])
                        for r in ordered]
                    prompt_logprobs = [
                        orig_prompt_lps[eid_index[r.request_id]]
                        if orig_prompt_ids[eid_index[r.request_id]]
                        else _portable_logprobs(r.prompt_logprobs)
                        for r in ordered]
                    completion_tokens = sum(
                        len(o.token_ids)
                        + pre_completion[eid_index[r.request_id]]
                        for r in ordered for o in r.outputs)
                    prompt_tokens = sum(orig_prompt_tokens)
                else:
                    outputs = [[o.text for o in r.outputs] for r in ordered]
                    completion_token_ids = [
                        [list(o.token_ids) for o in r.outputs]
                        for r in ordered]
                    completion_logprobs = [
                        [_portable_logprobs(o.logprobs) for o in r.outputs]
                        for r in ordered]
                    prompt_token_ids = [
                        list(r.prompt_token_ids or []) for r in ordered]
                    prompt_logprobs = [
                        _portable_logprobs(r.prompt_logprobs)
                        for r in ordered]
                    prompt_tokens = sum(
                        len(r.prompt_token_ids) for r in ordered)
                    completion_tokens = sum(
                        len(o.token_ids) for r in ordered for o in r.outputs)
                cached_tokens = sum(
                    (r.num_cached_tokens or 0) for r in ordered)
                finish_reasons = sorted({
                    o.finish_reason for r in ordered for o in r.outputs
                    if o.finish_reason is not None
                })
                info = {
                    "req_id": req_id,
                    "outputs": outputs,
                    # [ids per prompt] and [[ids per sample] per prompt],
                    # shaped like ``outputs``.
                    "prompt_token_ids": prompt_token_ids,
                    "completion_token_ids": completion_token_ids,
                    # The same shapes; ``None`` where none were requested.
                    "prompt_logprobs": prompt_logprobs,
                    "completion_logprobs": completion_logprobs,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "num_cached_tokens": cached_tokens,
                    "finish_reasons": finish_reasons,
                }

                t_done = time.perf_counter()
                elapsed = t_done - entry["t0"]
                first_token_ts = entry["first_token_ts"]
                ttft = (first_token_ts - entry["t0"]
                        if first_token_ts is not None else None)
                decode_time = (t_done - first_token_ts
                               if first_token_ts is not None else None)
                tpot_ms = (decode_time * 1000.0 / (completion_tokens - 1)
                           if (decode_time is not None
                               and completion_tokens > 1) else None)
                gen_tput = (completion_tokens / elapsed
                            if elapsed > 0 else 0.0)

                info["ttft_s"] = ttft
                info["decode_s"] = decode_time
                info["tpot_ms"] = tpot_ms
                info["gen_tput_tok_s"] = gen_tput

                prompts = entry.get("prompts")
                del _active_reqs[req_id]
                log.info(
                    "<<< generate req_id=%s OK (%.3fs)  "
                    "prompt_tokens=%s  completion_tokens=%s  "
                    "cached_tokens=%s  finish=%s  "
                    "prompt=%s  output=%s",
                    req_id, elapsed,
                    prompt_tokens, completion_tokens,
                    cached_tokens, finish_reasons,
                    _truncate_for_display(prompts),
                    _truncate_for_display(outputs),
                )
                log.info(
                    "    perf  ttft=%s  decode=%s  tpot=%s  "
                    "gen_tput=%.1f tok/s",
                    f"{ttft * 1000:.1f}ms" if ttft is not None else "n/a",
                    (f"{decode_time:.3f}s"
                     if decode_time is not None else "n/a"),
                    (f"{tpot_ms:.2f}ms"
                     if tpot_ms is not None else "n/a"),
                    gen_tput,
                )
                pipe_conn.send(("generate_done", elapsed, None, info))

    def _drain_engine():
        if _served_core is not None:
            while (_served_core.has_work()
                   and not _served_core.is_scheduler_paused()):
                _served_core._process_engine_step()
            return
        while engine is not None and engine.has_unfinished_requests():
            _process_step_outputs(engine.step())

    def _lora_enabled():
        return getattr(llm.llm_engine.vllm_config, "lora_config", None) is not None

    # The five rungs the post-restore pass drives to verify the rebind.  Still
    # wave 9's ladder: it is no longer a warmup, but keeping the shapes fixed
    # keeps its timings comparable against every earlier wave.
    _REBIND_VERIFY_SIZES = (1, 2, 4, 8, 16)

    def _capture_sizes():
        """Every batch size vLLM captured a graph for, ascending.

        The warm pass drives this rather than a hand-picked ladder. Instantiation
        is already shape-agnostic -- ``instantiate_captured_graphs`` walks every
        entry of every wrapper -- but JIT is not: a kernel is only compiled by
        running the shape that dispatches to it, and the dispatch demonstrably
        moves with batch size (the CuTeDSL delta-rule kernel first appears
        between decode 8 and 16, while the preserved graphs bake the Triton one).
        Warming five of fifty-one shapes would just relocate the first-run
        compile from the restore warmup into live traffic.

        Falls back to the old ladder if the config cannot be read: a warm pass
        over the wrong sizes is still better than none, and this must not be
        able to fail a cold start.
        """
        try:
            cc = llm.llm_engine.vllm_config.compilation_config
            sizes = sorted({int(s) for s in
                            (cc.cudagraph_capture_sizes or []) if int(s) > 0})
            if sizes:
                return tuple(sizes)
        except Exception:  # noqa: BLE001
            log.warning("  could not read cudagraph_capture_sizes; warming the "
                        "verify rungs only", exc_info=True)
        return _REBIND_VERIFY_SIZES

    def _ladder_plan(sizes):
        """The original warmup's ``(nreq, toklen)`` pairs for a set of sizes.

        Kept exactly as wave 9 ran it -- a 64-token budget per rung, capped at
        20 tokens per request -- because the restore path's timings are only
        comparable against the earlier waves if its rungs are identical.
        """
        return [(n, max(1, min(64 // n, 20))) for n in sizes]

    def _warm_plan(sizes):
        """``(nreq, toklen)`` pairs that reach every captured shape on both axes.

        The size sweep covers all the decode shapes, and -- because the token
        budget collapses toklen to 1 once nreq passes 64 -- most of the mixed
        prefill ones too. What it cannot reach is the small end: at nreq below
        40 the budget yields 20-, 40- and 64-token prefills, so a 1-, 2-, 4-,
        8-, 16- or 32-token mixed batch never occurs. Those are exactly the
        shapes a single short request lands on, so leaving them cold would move
        the first-run JIT out of the warmup and into live traffic, which is the
        failure this whole change exists to remove.

        A single-request pass closes them. Prompts are held a little under
        max_model_len so the two sampled tokens still fit.
        """
        plan = _ladder_plan(sizes)

        def _pad(n):
            for s in sizes:
                if s >= n:
                    return s
            return None

        covered = {_pad(n * t) for n, t in plan}
        try:
            budget = int(llm.llm_engine.vllm_config.model_config.max_model_len) - 4
        except Exception:  # noqa: BLE001
            budget = 0
        missed = [s for s in sizes if s not in covered]
        reachable = [s for s in missed if 0 < s <= budget]
        plan += [(1, s) for s in reachable]
        if missed:
            log.info("  mixed shapes the size sweep misses: %s; warming %s "
                     "single-request (budget=%d tokens)",
                     missed, reachable, budget)
        return plan

    def _drive_warmup_ladder(phase, plan):
        """Drive a set of batch shapes through the engine.

        Runs on both sides of the checkpoint, doing a different job on each.
        Before the dump it is what makes the image warm: each rung forces the
        lazy first-replay instantiate of its shapes and the first-run JIT of the
        kernels only that shape reaches, so the restore finds both done. After a
        restore it builds nothing -- the warm image already carries the execs --
        and serves as the first collective traffic after the rebind, which is
        what would catch a rebind that read back clean but does not replay.

        Instrumented per rung. This loop, not the rebind, is where the 302 s
        hangs happened: a rank wedges, the peer starves in shm_broadcast, and the
        stall surfaces as "RPC call to sample_tokens timed out" because
        engine.step() samples. A rung that never completes leaves its "start"
        line as the last one rather than nothing at all. Those hangs were a cold
        image paying for its instantiate here, four ranks deep; warming the dump
        is what removed them.

        Callers census either side of this, never between rungs: a collective_rpc
        in the gaps would drop a fresh synchronisation point immediately before
        nreq=16, the rung the hang lives on, and perturbing the one measurement
        we are trying to take is not worth the detail.
        """
        from vllm import SamplingParams
        for nreq, toklen in plan:
            log.info("    %s nreq=%d toklen=%d start", phase, nreq, toklen)
            _t_warm = time.monotonic()
            for _ in range(nreq):
                engine.add_request(
                    _alloc_engine_id(),
                    {"prompt_token_ids": [0] * toklen},
                    SamplingParams(max_tokens=2, ignore_eos=True))
            _steps = 0
            while engine.has_unfinished_requests():
                engine.step()
                _steps += 1
            log.info("    %s nreq=%d OK (%.3fs, %d steps)",
                     phase, nreq, time.monotonic() - _t_warm, _steps)

    def _snapshot_active_into_saved() -> tuple[int, int]:
        """Snapshot every active sub-request into ``_saved_requests`` and
        abort it in the engine.  Mirrors the pause-time snapshot path,
        factored out so callers other than ``pause`` (e.g. a ``sleep``
        arriving on a paused engine that picked up a generate after
        pause) can preserve those requests for the next ``resume``
        instead of silently draining them to completion.

        Returns ``(saved_count, aborted_eid_count)``.  Safe to call when
        ``_active_reqs`` is empty (returns ``(0, 0)``).  Caller is
        responsible for any state flag updates (``_paused``) and for
        emitting the appropriate log line; this helper only touches the
        ledgers.
        """
        saved = []
        for req_id, entry in list(_active_reqs.items()):
            sp_dict = entry.get("sampling_params") or {}
            n_branch = sp_dict.get("n", 1)
            if n_branch != 1:
                raise RuntimeError(
                    f"snapshot with n={n_branch} not supported "
                    "(n=1 only)")
            # A request already resumed once runs on prompt + pre-pause
            # output; fold that back apart so a second resume re-prefills
            # the same sequence and reports the whole completion.
            pre_ids = entry.get("pre_pause_token_ids")
            pre_text = entry.get("pre_pause_text")
            pre_lps = entry.get("pre_pause_logprobs")
            orig_prompt_ids = entry.get("original_prompt_token_ids")
            orig_prompt_lps = entry.get("original_prompt_logprobs")
            eids_data = []
            for i, eid in enumerate(entry["engine_ids"]):
                per_eid_state = entry["per_eid"].get(eid, {})
                prompt_ids = list(per_eid_state.get("prompt_token_ids") or [])
                output_ids = list(per_eid_state.get("output_token_ids") or [])
                output_text = per_eid_state.get("output_text", "")
                output_lps = _portable_logprobs(per_eid_state.get("logprobs"))
                prompt_lps = _portable_logprobs(
                    per_eid_state.get("prompt_logprobs"))
                if pre_ids is not None:
                    if orig_prompt_ids[i]:
                        prompt_ids = list(orig_prompt_ids[i])
                        prompt_lps = orig_prompt_lps[i]
                    output_lps = _join_logprobs(
                        pre_lps[i], output_lps, len(pre_ids[i]))
                    output_ids = list(pre_ids[i]) + output_ids
                    output_text = pre_text[i] + output_text
                eids_data.append({
                    "prompt_token_ids": prompt_ids,
                    "output_token_ids": output_ids,
                    "output_text": output_text,
                    "output_logprobs": output_lps,
                    "prompt_logprobs": prompt_lps,
                })
            saved.append({
                "req_id": req_id,
                "t0": entry["t0"],
                "first_token_ts": entry["first_token_ts"],
                "prompts": list(entry.get("prompts") or []),
                "sampling_params": dict(sp_dict),
                "reasoning_ended": entry.get("reasoning_ended"),
                "eids": eids_data,
            })

        all_eids = [eid
                    for entry in _active_reqs.values()
                    for eid in entry["engine_ids"]]
        if all_eids:
            try:
                engine.abort_request(all_eids)
            except Exception as _e:
                log.warning("  snapshot: abort_request failed: %s", _e)

        _saved_requests.extend(saved)
        _active_reqs.clear()
        _engine_to_req.clear()
        return len(saved), len(all_eids)

    def _handle_command(cmd, kwargs):
        nonlocal llm, engine
        nonlocal _paused, _dormant
        nonlocal _served_core
        nonlocal _host_n, _host_bytes, _host_down

        error = None
        info = {}

        try:
            if _host_down and cmd in _HOST_DOWN_REFUSED_CMDS:
                raise RuntimeError(_HOST_DOWN_ERROR.format(cmd=cmd))
            if cmd == "init":
                vllm_config = dict(kwargs["vllm_config"])
                vllm_config["enable_sleep_mode"] = True

                # TP>1 only: steer the collective path onto shapes that survive
                # a checkpoint.  Fused allreduce+RMS and NVLS/symmetric-memory
                # allreduce keep state CRIU cannot serialize.
                _tp = int(vllm_config.get("tensor_parallel_size", 1) or 1)
                if _tp >= 2:
                    _cc = vllm_config.get("compilation_config")
                    _cc = dict(_cc) if isinstance(_cc, dict) else {}
                    _pc = dict(_cc.get("pass_config") or {})
                    _pc["fuse_allreduce_rms"] = False
                    _cc["pass_config"] = _pc
                    vllm_config["compilation_config"] = _cc
                    os.environ["NCCL_NVLS_ENABLE"] = "0"
                    os.environ["VLLM_ALLREDUCE_USE_SYMM_MEM"] = "0"
                    # The MoE shared-experts side stream has to be off where the
                    # restore recaptures the graphs (multi-node): a recapture with
                    # it on failed with cudaErrorStreamCaptureUnjoined. A
                    # single-pod restore rebinds the graphs it dumped instead.
                    if _is_multinode():
                        os.environ["VLLM_DISABLE_SHARED_EXPERTS_STREAM"] = "1"
                    # FlashInfer allreduce has to be off for the same reason,
                    # and it is the rebind's load-bearing assumption rather
                    # than a preference: `ca_graph_rebind` finds the pointers
                    # it must rewrite by matching `cross_device_reduce` kernel
                    # nodes, and FlashInfer's allreduce is not one, so its
                    # workspace addresses ride into the image unrebindable.
                    # This was true by default until vLLM 0.30 flipped
                    # VLLM_ALLREDUCE_USE_FLASHINFER to True, at which point
                    # every TP>1 restore patched 0 nodes of 2142 graphs and
                    # died on an illegal memory access. Pin it rather than
                    # inherit it.
                    os.environ["VLLM_ALLREDUCE_USE_FLASHINFER"] = "0"
                    # ...and that flag is not enough, which cost this ticket
                    # five bugs and twelve waves. It gates `cuda_communicator`
                    # building a FlashInferAllReduce; it does NOT gate
                    # `get_fi_ar_workspace`. Job 14f13e5a caught the real
                    # caller: fp8 models route through the DeepSeek-V3.2 layer
                    # path, which calls the getter directly --
                    #   deepseek_v32/nvidia/model.py:158 fused_allreduce_rms_norm
                    #     common/ops/fused_allreduce_rms_norm.py:41 _can_use_flashinfer
                    #       fused_allreduce_gemma_rms_norm.py:91   get_fi_ar_workspace
                    # -- during `determine_available_memory`'s
                    # `capture_model(profile_only=True)`. So the backends log
                    # honestly reads ['CUSTOM', 'PYNCCL'] while an MNNVL
                    # multicast workspace is built anyway, and that is the one
                    # class of memory `cuCheckpointProcess*` cannot carry:
                    # the restore's `cuMulticastAddDevice` returns
                    # CUDA_ERROR_INVALID_DEVICE and `reinit_nccl` dies.
                    #
                    # Refusing the allocation is the fix. `get_fi_ar_workspace`
                    # returning None is a supported outcome -- it is what every
                    # caller already gets on a GPU without NVSwitch multicast,
                    # and `_can_use_flashinfer` falls back to the unfused path.
                    # With it, GLM-5.3 TP=8 completes the round trip for the
                    # first time on 0.30 (job 14f13e5a, zero failures).
                    #
                    # `setdefault`, not assignment: unlike the pins above this
                    # one keeps an escape hatch, because a future driver or
                    # FlashInfer that can rebuild multicast would want the
                    # workspace back. Put SEMIP_SUPPRESS_FI_AR_WORKSPACE=0 in
                    # the payload's extra_env to get the old behaviour.
                    os.environ.setdefault("SEMIP_SUPPRESS_FI_AR_WORKSPACE", "1")
                    # The same multicast memory, owned by the model rather than
                    # a communicator: the inkling-2 vLLM fork's fused
                    # all-reduce workspace, refused in `SemipGPUWorker.load_model`.
                    os.environ.setdefault("SEMIP_SUPPRESS_INKLING2_AR_WORKSPACE", "1")

                # Per-model env vars: vllm_config["_env"] is a reserved
                # mapping applied to os.environ before vLLM is imported,
                # so flags vLLM reads at import time take effect.  The
                # trio set at the top of vllm_child_loop is reserved
                # (CUDA isolation + in-process EngineCore + libuv off);
                # silently drop any attempt to override it from _env.
                _RESERVED_ENV = {
                    "CUDA_VISIBLE_DEVICES",
                    "VLLM_ENABLE_V1_MULTIPROCESSING",
                    "USE_LIBUV",
                    # Loopback pinning: repointing these at a routable NIC
                    # bakes the capture node's IP into the image and breaks
                    # restore elsewhere with EADDRNOTAVAIL.
                    "VLLM_HOST_IP",
                    "NCCL_SOCKET_IFNAME",
                    "GLOO_SOCKET_IFNAME",
                    "SEMIP_GPU_MAP",
                    # Compile-cache roots: CRIU bakes the resulting .so
                    # paths into the image, so a user override here would
                    # make the image unrestorable.
                    *_COMPILE_CACHE_ENVS,
                }
                for k, v in (vllm_config.pop("_env", None) or {}).items():
                    if k in _RESERVED_ENV:
                        log.warning(
                            "ignoring reserved env key in _env: %s", k)
                        continue
                    if v == "":
                        # An empty value means *unset*, not "set to empty".
                        # Without this there is no way for a caller to take a
                        # variable back off that something else put on -- and
                        # for a few of them, NCCL_NET among them, "absent" and
                        # "empty" are different answers: absent lets NCCL pick
                        # its plugin, which is how an EFA cold start differs
                        # from the socket one a multi-node dump needs.
                        os.environ.pop(k, None)
                        log.info("  _env unset %s", k)
                        continue
                    os.environ[k] = str(v)

                # Force vLLM plugins (e.g. arctic_inference) to load
                # *before* `LLM(**vllm_config)` so plugin-installed
                # EngineArgs fields like `ulysses_sequence_parallel_size`
                # are present when EngineArgs is instantiated from
                # vllm_config.  vLLM normally loads plugins itself
                # during LLMEngine construction, but that fires too
                # late for plugins that extend the EngineArgs dataclass.
                # NB: `vllm.plugins` is a submodule, not auto-attached
                # to the `vllm` package on `import vllm` -- use the
                # `from vllm.plugins import ...` form.
                from vllm.plugins import load_general_plugins
                load_general_plugins()
                if _is_multinode():
                    # L1: node identity reaches the engine only here, on this
                    # private copy.  The caller's dict -- the one hashed into
                    # the image cache key and written to meta.json -- keeps
                    # only ``nnodes``, so every node-partition derives the same key
                    # and a restored engine can rendezvous somewhere new.
                    vllm_config["node_rank"] = _MULTINODE["node_rank"]
                    vllm_config["master_addr"] = _MULTINODE["master_addr"]
                    vllm_config["master_port"] = _MULTINODE["master_port"]
                    vllm_config.setdefault("distributed_executor_backend", "mp")
                    # G3: the keep-graph machinery runs in the worker
                    # processes vLLM is about to spawn, which cannot see this
                    # module's globals.  It only serves the rebind path, so at
                    # nnodes > 1 it builds execs for graphs the dump is about
                    # to destroy; the gate travels in the environment.
                    os.environ["SEMIP_NNODES"] = str(
                        int(vllm_config.get("nnodes", 2) or 2))
                    log.info(
                        "  multi-node: node_rank=%s master=%s:%s ifname=%s "
                        "nnodes=%s", _MULTINODE["node_rank"],
                        _MULTINODE["master_addr"], _MULTINODE["master_port"],
                        _MULTINODE["ifname"], os.environ["SEMIP_NNODES"])
                if int(vllm_config.get("node_rank", 0) or 0) > 0:
                    # Follower node: only this node's ranks, driven by the
                    # leader's executor. No LLM and no engine here, so every
                    # collective command must come from the leader.
                    from vllm.config import CompilationConfig
                    from vllm.engine.arg_utils import EngineArgs
                    from vllm.usage.usage_lib import UsageContext
                    from vllm.v1.executor.multiproc_executor import (
                        MultiprocExecutor)
                    _fkw = dict(vllm_config)
                    _fkw.setdefault("seed", 0)
                    _fkw.setdefault("disable_log_stats", True)
                    if isinstance(_fkw.get("compilation_config"), dict):
                        _fkw["compilation_config"] = CompilationConfig(
                            **_fkw["compilation_config"])
                    # The usage context picks scheduler defaults such as
                    # max_num_batched_tokens; it has to be the leader's
                    # (LLM_CLASS) or the node-partitions profile different shapes
                    # and deadlock in their first mismatched collective.
                    _fvc = EngineArgs(**_fkw).create_engine_config(
                        usage_context=UsageContext.LLM_CLASS, headless=True)
                    _FOLLOWER["executor"] = MultiprocExecutor(
                        _fvc, monitor_workers=False)
                    info["pid"] = os.getpid()
                    info["follower"] = True
                    return error, info
                # The patches InferenceWorker applies before a cold engine,
                # which the vLLM plugin does not: without them extra_args'
                # stop-token sequences are ignored, xgrammar can sample a
                # stop token its grammar rejects, and dense prompt logprobs,
                # spec-decode grammar checks and the hybrid state fixes are
                # missing. Every one is idempotent.
                from arctic_platform.inference.vllm.required_patches import (
                    apply_required_vllm_patches)
                apply_required_vllm_patches()
                from vllm import LLM
                # TP1 has no SemipGPUWorker, so its stock Worker gets the
                # host_weights rehome patched onto load_model for the build:
                # it has to run before the profiling capture inside LLM().
                _tp1_rehome = None
                if _tp <= 1:
                    try:
                        import _semip_worker as _tp1_rehome
                        _tp1_rehome.install_tp1_rehome()
                    except Exception as exc:  # noqa: BLE001
                        _tp1_rehome = None
                        log.warning("  [semip-host] TP1 rehome not installed, "
                                    "pinned host parameters stay in the image: "
                                    "%s: %s", type(exc).__name__, exc)
                try:
                    llm = LLM(**vllm_config)
                finally:
                    if _tp1_rehome is not None:
                        _tp1_rehome.restore_tp1_rehome()
                engine = llm.llm_engine
                info["pid"] = os.getpid()

                # Opt this worker out of arctic_inference's level-2
                # sleep/wake fast paths.  We restore main and drafter
                # params from a host-side pinned buffer ourselves
                # (stage / restore_weights), so:
                #   - skip the disk reload of the main model on wake_up
                #   - skip the per-sleep CPU snapshot of drafter
                #     ``named_parameters()`` (drafter ``named_buffers()``
                #     are still snapshotted; sub-MB)
                # Default arctic behavior is preserved for other users
                # because the flags are read via ``getattr(..., False)``.
                #
                # Note: ``GPUModelRunnerPatch.reload_weights`` is not
                # gated -- semi-persistence never calls
                # ``model_runner.reload_weights`` (the patched
                # ``Worker.wake_up`` reaches the unpatched original via
                # ``GPUModelRunnerPatch._orig_reload_weights``), so the
                # drafter-load augmentation in that path is never hit
                # from this child.
                def _enable_semi_persistence_flags(self):
                    # ``self`` here is the ``WorkerWrapperBase`` driver
                    # (see ``UniProcExecutor.collective_rpc`` ->
                    # ``run_method(self.driver_worker, ...)``).  Plain
                    # ``self.X = ...`` writes onto the wrapper; the
                    # wrapper only forwards ``__getattr__`` to
                    # ``self.worker``, so arctic's patched
                    # ``Worker.wake_up`` (where ``self`` is the real
                    # ``Worker``) would never see these flags and would
                    # fall back to the disk reload.  Write through to
                    # ``self.worker`` so the gating actually fires.
                    self.worker._skip_main_reload_on_wake = True
                    self.worker._skip_drafter_param_snapshot = True

                llm.collective_rpc(_enable_semi_persistence_flags)

                # Record the cold-start CustomAllreduce snapshot that the
                # post-reinit graph rebind rewrites against (TP>=2, reuse).
                #
                # G3: none of this block survives contact with a multi-node
                # dump.  The snapshot records CustomAllreduce state, which vLLM
                # does not even build across nodes; the warm pass builds execs
                # for graphs that `drop_graphs` destroys a few steps later; and
                # the COLD IMAGE census asks whether the restored engine will
                # replay or rebuild, when it is going to capture from scratch.
                if _tp >= 2 and _is_multinode():
                    log.info(
                        "  multi-node: graph reuse snapshot, warm pass and "
                        "COLD IMAGE census skipped -- the graphs are dropped "
                        "before destroy_nccl and recaptured after the restore")
                elif _tp >= 2:
                    # The return value used to be dropped. It carries this
                    # rank's meta_ptrs and the cold-start graph inventory --
                    # the only dump-side view of what goes into the image, and
                    # the counterpart to every post-restore dict we have been
                    # reading. Logged per rank rather than summarised: the four
                    # ranks are what the rebind later has to agree about.
                    for _i, _snap in enumerate(llm.collective_rpc(
                            _semip_prepare_graph_reuse_snapshot)):
                        log.info("  graph reuse snapshot rank=%d: %s",
                                 _i, _snap)
                    if engine is None:
                        engine = llm.llm_engine
                    # Warm the image while the process is still healthy, so the
                    # restore inherits built execs and compiled kernels instead
                    # of building them four ranks deep in the warmup ladder.
                    # The per-rank instantiate already ran inside
                    # compile_or_warm_up_model; this is the other half, the part
                    # that needs the engine and so cannot live in the worker.
                    # Unconditional since 2026-09-24: this is part of `init`,
                    # not a knob.  A cold image is not a supported artefact.
                    _sizes = _capture_sizes()
                    _plan = _warm_plan(_sizes)
                    log.info("  warming %d captured shape(s) in %d rung(s)",
                             len(_sizes), len(_plan))
                    _t_warm_all = time.monotonic()
                    try:
                        _drive_warmup_ladder("dump", _plan)
                        log.info("  warm pass done in %.1fs",
                                 time.monotonic() - _t_warm_all)
                    except Exception:
                        # A rung that fails costs warmth, not the image. The
                        # census below reports how far it got, and a
                        # partially warm image still beats no image at all
                        # -- this runs during init, so raising here would
                        # mean the dump never happens.
                        log.warning(
                            "  warm pass failed after %.1fs; dumping a "
                            "partially warm image",
                            time.monotonic() - _t_warm_all, exc_info=True)
                        _drain_engine()
                    # The invariant, checked rather than merely printed. Every
                    # captured graph must hold an exec before the checkpoint;
                    # a cold image restores into the 302 s warmup hang, and
                    # downstream a key minted from one is indistinguishable
                    # from a warm one. Loud rather than fatal because the dump
                    # has not happened yet and a partially warm image is still
                    # worth more than no image -- but nothing should be able to
                    # publish one quietly.
                    _cold = [c for c in _log_graph_census(llm, log, "dump:warm")
                             if (c.get("n_uninstantiated") or 0) > 0]
                    if _cold:
                        log.error(
                            "  COLD IMAGE: %d of %d rank(s) still hold "
                            "uninstantiated graphs after the warm pass %s -- "
                            "do not publish a key from this dump",
                            len(_cold), _tp,
                            [(c.get("rank", "?"), c.get("n_uninstantiated"))
                             for c in _cold])
                    log.info("  compile cache before dump: %s",
                             _compile_cache_fingerprint())
                try:
                    llm.collective_rpc(_semip_record_weight_digests)
                except Exception:  # noqa: BLE001 - the check is best effort
                    log.warning("  weight-like storage checksums failed; "
                                "skipping the volatility check", exc_info=True)
                _census = llm.collective_rpc(_semip_host_census)
                _host_n = sum(c["n"] for c in _census)
                _host_bytes = sum(c["bytes"] for c in _census)
                if _host_n:
                    log.info("  %d host-resident parameter(s), %.2f GiB across "
                             "%d worker(s), leave the image at the dump: %s",
                             _host_n, _host_bytes / 2**30, len(_census),
                             _census[0].get("names"))

            elif cmd == "attach":
                if llm is None:
                    raise RuntimeError("attach requires init first")
                try:
                    _moved = sorted(set().union(
                        *llm.collective_rpc(_semip_check_weight_digests)))
                    if _moved:
                        llm.collective_rpc(_semip_mark_volatile, args=(_moved,))
                        log.warning(
                            "  %d storage(s) outside named_parameters() look like "
                            "weights by name but changed between init and attach "
                            "(the warm-up generate wrote them), so they are staged "
                            "as per-config state, not into the weight set (narrow "
                            "_WEIGHT_LIKE_PATH so it does not match them): "
                            "%s%s", len(_moved), _moved[:8],
                            " ..." if len(_moved) > 8 else "")
                except Exception:  # noqa: BLE001 - the check is best effort
                    log.warning("  weight-like storage volatility check failed; "
                                "scratch named like a weight may be in the "
                                "weight set", exc_info=True)
                # Each worker allocates a plain (unpinned) CPU buffer sized to
                # its own shard and records the param layout on itself; pinning
                # is the explicit repin step.  Per-worker byte counts are
                # reported so the instance can size the restore chunk budget by
                # the largest worker shard (not the TP-aggregate sum).
                results = llm.collective_rpc(_semip_attach)
                worker_bytes = [r[0] for r in results]
                total_size = sum(worker_bytes)
                info["pinned_cpu_bytes"] = total_size
                info["pinned_bytes_per_worker"] = worker_bytes
                info["max_pinned_bytes_per_worker"] = max(worker_bytes, default=0)
                log.info("  attached %.2f GiB across %d worker(s)",
                         total_size / 2**30, len(results))
                if any(r[2] for r in results):
                    log.info("  of it %.2f GiB in %d weight storage(s) outside "
                             "named_parameters()",
                             sum(r[3] for r in results) / 2**30,
                             sum(r[2] for r in results))
                if _host_n:
                    log.info("  besides it %.2f GiB in %d host-resident "
                             "parameter(s), read and written in place",
                             _host_bytes / 2**30, _host_n)

            elif cmd == "attach_pinned":
                raise RuntimeError(
                    "attach_pinned is not implemented for the worker-local "
                    "staging path; use attach -> repin instead")

            elif cmd == "detach":
                if llm is not None:
                    results = llm.collective_rpc(_semip_detach)
                    total = sum(results)
                    log.info("  freed %.2f GiB pinned memory", total / 2**30)

            elif cmd == "unpin":
                if llm is None:
                    raise RuntimeError("unpin requires attach first")
                results = llm.collective_rpc(_semip_unpin)
                log.info("  unpinned %.2f GiB", sum(results) / 2**30)
                if _host_n:
                    _host_down = any(r["down"] for r in
                                     llm.collective_rpc(_semip_unpin_host))
                    log.info("  unpinned %.2f GiB of host-resident parameters",
                             _host_bytes / 2**30)

            elif cmd == "repin":
                if llm is None:
                    raise RuntimeError("repin requires attach first")
                results = llm.collective_rpc(_semip_repin)
                log.info("  repinned %.2f GiB", sum(results) / 2**30)
                if _host_n:
                    _host_down = any(r["down"] for r in
                                     llm.collective_rpc(_semip_repin_host))
                    log.info("  repinned host-resident parameters%s",
                             " -- some are still released, refill_host_weights "
                             "has to read them" if _host_down else "")

            elif cmd == "release_host_weights":
                if llm is None:
                    raise RuntimeError("release_host_weights requires init first")
                results = (llm.collective_rpc(_semip_release_host_weights)
                           if _host_n else [])
                _host_down = any(r["down"] for r in results)
                for r in results:
                    log.info("  released host weights rank=%s: %d of %d "
                             "param(s), %.2f GiB, dropped from the image in "
                             "%.2fs; unchanged since load %d/%d",
                             r.get("rank"), len(r["released"]), r["n"],
                             sum(nb for _, nb in r["released"]) / 2**30,
                             r["seconds"], len(r["released"]),
                             len(r["released"]) + len(r["kept"]))
                    if r["kept"]:
                        log.warning(
                            "  WARNING rank=%s: host-resident parameter(s) %s "
                            "CHANGED between load and dump, so they stay in "
                            "the CRIU image (%.2f GiB) instead of being "
                            "refilled from the weight set", r.get("rank"),
                            [n for n, _ in r["kept"]],
                            sum(nb for _, nb in r["kept"]) / 2**30)
                if results:
                    info["host_weights"] = {
                        "entries": results[0]["released"] + results[0]["kept"],
                        "bytes_per_rank": [sum(nb for _, nb in r["released"])
                                           for r in results],
                        "kept": [[r.get("rank"), n] for r in results
                                 for n, _ in r["kept"]],
                        "released": True,
                    }

            elif cmd == "refill_host_weights":
                if llm is None:
                    raise RuntimeError("refill_host_weights requires init first")
                results = (llm.collective_rpc(
                    _semip_refill_host_weights,
                    args=(kwargs["weights_dir"], kwargs.get("io_workers")))
                    if _host_n else [])
                _host_down = any(r["down"] for r in results)
                for r in results:
                    log.info("  refilled host weights rank=%s: %d param(s) "
                             "%.2f GiB read in %.2fs, %d registered in %.2fs, "
                             "checksums ok in %.2fs", r.get("rank"),
                             r["refilled"], r["refilled_bytes"] / 2**30,
                             r["read_s"], r["registered"], r["register_s"],
                             r["verify_s"])
                info["bytes"] = sum(r["refilled_bytes"] for r in results)

            elif cmd == "sleep":
                # Invariant: while `_paused` is True, `_active_reqs`
                # is empty -- `pause` snapshot-and-aborts whatever
                # was in flight at pause time and post-pause submits
                # go straight to `_saved_requests` via
                # `_submit_generate`, never touching the engine.
                # `_drain_engine` therefore has no scheduled work to
                # step through here.  If we are not paused, the
                # drain just runs the engine to completion as in a
                # normal cold sleep.
                _drain_engine()
                if _served_core is not None and _lora_enabled():
                    staged = sum(llm.collective_rpc(_semip_stage_lora))
                    log.info("  staged %.2f MiB of LoRA state", staged / 2**20)
                staged = sum(llm.collective_rpc(_semip_stage_state))
                if staged:
                    log.info("  staged %.2f MiB of weight-pool state outside "
                             "the weight set", staged / 2**20)
                # "keep", not the default "abort": the engine is drained, so
                # the two pause the same, and the routed-experts connector
                # refuses the cache reset an "abort" pause makes.
                try:
                    llm.sleep(level=2, mode="keep")
                except BaseException:
                    # vLLM pauses the scheduler before it fails, and nothing
                    # resumes it, so a failed sleep would stop all serving.
                    try:
                        llm.wake_up(tags=["scheduling"])
                    except Exception:
                        log.warning("  resuming the scheduler after a failed "
                                    "sleep also failed", exc_info=True)
                    raise
                torch.cuda.synchronize(0)
                torch.cuda.empty_cache()
                # Set _dormant AFTER llm.sleep so the fail-fast in
                # _submit_generate only fires once the engine is
                # actually torn down.  The flag is a defensive net
                # against the eviction-mid-generate wedge described
                # in orchestrator_DESIGN.md; the orchestrator's
                # Phase-2 sentinel is the primary gate.
                _dormant = True

            elif cmd == "stage":
                if llm is None:
                    raise RuntimeError("stage requires attach first")
                results = llm.collective_rpc(_semip_stage)
                total_bytes = sum(results)
                info["bytes"] = total_bytes
                log.info("  staged %.2f GiB across %d worker(s)",
                         total_bytes / 2**30, len(results))

            elif cmd == "wake_up_weights":
                llm.wake_up(tags=["weights"])

            elif cmd == "plan_restore_weights":
                if llm is None:
                    raise RuntimeError("plan_restore_weights requires init first")
                mb = kwargs.get("max_buffer_bytes")
                results = llm.collective_rpc(
                    _semip_plan_load_weights,
                    args=(mb, kwargs.get("buffer_bytes"), kwargs.get("buffer_threads")))
                worker_bytes = [r["bytes"] for r in results]
                chunk_bytes = [r["chunk_size"] for r in results]
                n_chunks = [r["n_chunks"] for r in results]
                info["bytes"] = sum(worker_bytes)
                info["pinned_bytes_per_worker"] = worker_bytes
                info["max_pinned_bytes_per_worker"] = max(worker_bytes, default=0)
                info["chunk_bytes_per_worker"] = chunk_bytes
                info["max_chunk_bytes_per_worker"] = max(chunk_bytes, default=0)
                info["n_chunks_per_worker"] = n_chunks
                info["n_chunks"] = max(n_chunks, default=0)
                info["chunk_size"] = max(chunk_bytes, default=0)
                log.info("  planned <= %d chunk(s) per worker (total %.2f GiB)",
                         info["n_chunks"], info["bytes"] / 2**30)
                # Predicted against actual, per rank.  Without this the only
                # record of the config budget overshooting free VRAM was the
                # OOM traceback itself, 22 minutes into a restore.
                free_bytes = [r["free_bytes"] for r in results]
                clamped_ranks = [i for i, r in enumerate(results) if r["clamped"]]
                info["free_bytes_per_worker"] = free_bytes
                info["clamped_workers"] = clamped_ranks
                log.info("  staging: host asked %.2f GiB, tightest device free "
                         "%.2f GiB, chunk %.2f GiB%s",
                         (mb if mb else info["bytes"]) / 2**30,
                         min(free_bytes, default=0) / 2**30,
                         min(chunk_bytes, default=0) / 2**30,
                         (f" -- clamped on rank(s) {clamped_ranks}"
                          if clamped_ranks else ""))
                db_bytes = [r["double_buffer_bytes"] for r in results]
                info["double_buffer_bytes_per_worker"] = db_bytes
                if any(db_bytes):
                    log.info("  double buffer: 2 x %.0f MiB pinned per worker",
                             max(db_bytes) / 2 / 2**20)
                elif all(r["pinned"] for r in results):
                    log.info("  double buffer: none (host copy pinned)")
                else:
                    log.info("  double buffer: none (buffer_bytes=%s); "
                             "restore_weights copies from pageable memory",
                             kwargs.get("buffer_bytes"))

            elif cmd == "restore_weights":
                if llm is None:
                    raise RuntimeError("restore_weights requires init first")
                throttled = _cpu_throttled()
                results = llm.collective_rpc(_semip_restore_weights)
                throttled = [b - a for a, b in zip(throttled, _cpu_throttled())] if throttled else None
                total_bytes = sum(r["bytes"] for r in results)
                total_loaded = sum(r["loaded"] for r in results)
                info["bytes"] = total_bytes
                info["n_chunks"] = max(r["n_chunks"] for r in results)
                info["staging"] = sorted({r["staging"] for r in results})
                for key in ("h2d_s", "fill_s", "scatter_s"):
                    info[key] = round(max(r[key] for r in results), 3)
                log.info("  loaded %d params in <= %d chunk(s) (total %.2f GiB) "
                         "via %s; slowest worker: host to GPU %.2fs (of it "
                         "filling the double buffer %.2fs), scatter %.2fs; "
                         "CPU throttled %s", total_loaded, info["n_chunks"],
                         total_bytes / 2**30, "/".join(info["staging"]),
                         info["h2d_s"], info["fill_s"], info["scatter_s"],
                         f"{throttled[0]} period(s), {throttled[1] / 1e6:.2f}s"
                         if throttled else "unknown")
                if _lora_enabled():
                    lora_bytes = sum(llm.collective_rpc(_semip_restore_lora))
                    log.info("  restored %.2f MiB of LoRA state", lora_bytes / 2**20)
                state_bytes = sum(llm.collective_rpc(_semip_restore_state))
                if state_bytes:
                    log.info("  restored %.2f MiB of weight-pool state", state_bytes / 2**20)

            elif cmd == "wake_up_kv_cache":
                llm.wake_up(tags=["kv_cache"])
                # Clear _dormant AFTER wake_up so the engine is
                # actually back up before _submit_generate stops
                # short-circuiting.  Pairs with the set in the
                # `sleep` handler.
                _dormant = False

            elif cmd == "pause":
                if engine is None:
                    raise RuntimeError("pause requires init first")

                was_paused = _paused
                _paused = True

                # Snapshot every active sub-request and abort it in
                # the engine so the upcoming `unpin` / `sleep` /
                # `cuda_checkpoint` runs against an empty scheduler.
                # Pending `generate_done` messages are deferred until
                # `resume` re-adds the requests via prefill.
                saved_count, aborted_count = _snapshot_active_into_saved()

                info["paused"] = True
                info["was_paused"] = was_paused
                info["saved"] = saved_count
                log.info("  pause: saved %d req_id(s) "
                         "(%d sub-requests aborted, was_paused=%s)",
                         saved_count, aborted_count, was_paused)

            elif cmd == "resume":
                if engine is None:
                    raise RuntimeError("resume requires init first")

                was_paused = _paused

                from vllm import SamplingParams
                from vllm.inputs import TokensPrompt

                restored = 0
                synthesized = 0
                for record in _saved_requests:
                    req_id = record["req_id"]
                    sp_dict = dict(record["sampling_params"] or {})
                    n_branch = sp_dict.get("n", 1)
                    if n_branch != 1:
                        raise RuntimeError(
                            f"resume with n={n_branch} not supported "
                            "(n=1 only)")
                    original_max = sp_dict.get("max_tokens")
                    eids_data = record["eids"]
                    prompts_orig = record["prompts"]

                    new_engine_ids = []
                    pre_pause_completion = []
                    pre_pause_text = []
                    pre_pause_token_ids = []
                    pre_pause_logprobs = []
                    original_prompt_token_ids = []
                    original_prompt_logprobs = []
                    original_prompt_tokens = []
                    all_finished_outputs = []

                    for i, eid_data in enumerate(eids_data):
                        prompt_tids = eid_data["prompt_token_ids"]
                        output_tids = eid_data["output_token_ids"]
                        output_text = eid_data["output_text"]
                        original_prompt_tokens.append(len(prompt_tids))
                        all_finished_outputs.append(output_text)

                        remaining = (original_max - len(output_tids)
                                     if original_max is not None else None)
                        if (remaining is not None and remaining <= 0):
                            # Already at max_tokens pre-pause; skip
                            # re-submission and synthesize the result.
                            continue

                        if prompt_tids:
                            full_token_ids = prompt_tids + list(output_tids)
                            prompt_obj = TokensPrompt(
                                prompt_token_ids=full_token_ids)
                        elif i < len(prompts_orig):
                            prompt_obj = prompts_orig[i]
                        else:
                            log.warning(
                                "  resume: req_id=%s eid#%d has no "
                                "prompt_token_ids and no original "
                                "prompt; skipping", req_id, i)
                            continue

                        sp_kwargs = dict(sp_dict)
                        if remaining is not None:
                            sp_kwargs["max_tokens"] = remaining
                        sp = SamplingParams(**sp_kwargs)

                        new_eid = _alloc_engine_id()
                        # Once tokens were generated the engine has to read
                        # the reasoning state off the re-prefilled prompt.
                        _add_request(new_eid, prompt_obj, sp,
                                     None if output_tids
                                     else record.get("reasoning_ended"))
                        _engine_to_req[new_eid] = req_id
                        new_engine_ids.append(new_eid)
                        pre_pause_completion.append(len(output_tids))
                        pre_pause_text.append(output_text)
                        pre_pause_token_ids.append(list(output_tids))
                        pre_pause_logprobs.append(
                            eid_data.get("output_logprobs"))
                        original_prompt_token_ids.append(list(prompt_tids))
                        original_prompt_logprobs.append(
                            eid_data.get("prompt_logprobs"))

                    if not new_engine_ids:
                        # Every branch was already finished pre-pause;
                        # emit a synthetic generate_done so the
                        # original waiter unblocks.
                        completion_tokens = sum(
                            len(d["output_token_ids"]) for d in eids_data)
                        prompt_tokens = sum(original_prompt_tokens)
                        synth_info = {
                            "req_id": req_id,
                            "outputs": [[t] for t in all_finished_outputs],
                            "prompt_token_ids": [
                                list(d["prompt_token_ids"]) for d in eids_data],
                            "completion_token_ids": [
                                [list(d["output_token_ids"])]
                                for d in eids_data],
                            "prompt_logprobs": [
                                d.get("prompt_logprobs") for d in eids_data],
                            "completion_logprobs": [
                                [d.get("output_logprobs")] for d in eids_data],
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "num_cached_tokens": 0,
                            "finish_reasons": ["length"],
                            "ttft_s": None,
                            "decode_s": None,
                            "tpot_ms": None,
                            "gen_tput_tok_s": 0.0,
                        }
                        pipe_conn.send(("generate_done", 0.0, None, synth_info))
                        synthesized += 1
                        log.info("  resume: req_id=%s synthesized "
                                 "(all branches at max_tokens pre-pause)",
                                 req_id)
                        continue

                    new_per_eid = {
                        new_eid: {"prompt_token_ids": None,
                                   "output_token_ids": [],
                                   "output_text": "",
                                   "logprobs": None,
                                   "prompt_logprobs": None}
                        for new_eid in new_engine_ids
                    }
                    _active_reqs[req_id] = {
                        "t0": record["t0"],
                        "engine_ids": new_engine_ids,
                        "finished": {},
                        "prompts": list(prompts_orig),
                        "first_token_ts": record["first_token_ts"],
                        "sampling_params": dict(sp_dict),
                        "reasoning_ended": record.get("reasoning_ended"),
                        "per_eid": new_per_eid,
                        "pre_pause_completion": pre_pause_completion,
                        "pre_pause_text": pre_pause_text,
                        "pre_pause_token_ids": pre_pause_token_ids,
                        "pre_pause_logprobs": pre_pause_logprobs,
                        "original_prompt_token_ids": original_prompt_token_ids,
                        "original_prompt_logprobs": original_prompt_logprobs,
                        "original_prompt_tokens": original_prompt_tokens,
                    }
                    restored += 1

                _saved_requests.clear()
                _paused = False

                info["paused"] = False
                info["was_paused"] = was_paused
                info["restored"] = restored
                info["synthesized"] = synthesized
                log.info("  resume: restored=%d synthesized=%d "
                         "(was_paused=%s)",
                         restored, synthesized, was_paused)

            elif cmd == "get_pipe_fd":
                info["pipe_fd"] = pipe_conn.fileno()

            elif cmd == "prepare_criu_dump":
                _drain_engine()

                # TP>1: each worker is a separate subprocess with its own FDs /
                # io_uring rings / IB verbs mappings that CRIU cannot serialize.
                # Clean them up before the tree is dumped.  Skipped at TP1, where
                # the "worker" is this same (driver) process -- running it here
                # would close this process's own FDs (incl. the worker pipe).
                if llm is not None and len(gpus) > 1:
                    try:
                        wr = llm.collective_rpc(_prepare_worker_dump)
                        info["worker_closed_fds"] = [r["closed_fds"] for r in wr]
                        info["worker_unmapped"] = [r["unmapped"] for r in wr]
                        # No `worker_closed_listeners`: the TP>1 path closes
                        # nothing, and an always-empty field reads like a close
                        # that found no work rather than one that is not
                        # attempted.  The census below is what this image
                        # carries, and it is the thing a restore failure asks
                        # about.
                        info["worker_listener_diag"] = [
                            r.get("listener_diag", {}) for r in wr]
                    except Exception as _e:
                        log.warning(
                            "  prepare_criu_dump: worker dump prep error: %s", _e)

                if llm is not None and len(gpus) > 1 and _MQ_PARK:
                    import mq_plane
                    try:
                        parked = mq_plane.park(
                            llm, _MQ_PARK["dir"],
                            lambda fn, args: _collective_rpc_with_timeout(
                                llm, fn, args, log=log),
                            ranks=_MQ_PARK.get("ranks"))
                        info["mq_park"] = {"ok": True,
                                           "dir": _MQ_PARK["dir"],
                                           "parked": parked["parked"]}
                        log.info("  prepare_criu_dump: message queues parked "
                                 "in %s for ranks %s", _MQ_PARK["dir"],
                                 parked["parked"])
                    except Exception as _e:  # noqa: BLE001
                        info["mq_park"] = {"ok": False,
                                           "error": f"{type(_e).__name__}: {_e}"}
                        log.error("  prepare_criu_dump: message-queue park "
                                  "failed: %s", _e)

                closed_fds = []
                unmapped = []
                destroyed_pg = False
                pid = os.getpid()

                try:
                    import torch.distributed as dist
                    if dist.is_initialized():
                        dist.destroy_process_group()
                        destroyed_pg = True
                except Exception as _e:
                    log.warning("  prepare_criu_dump: dist teardown error: %s", _e)

                if destroyed_pg:
                    _thr_ok, _thr_alive, _polls = _wait_store_threads_exit(pid)
                    if _thr_ok:
                        log.info("  prepare_criu_dump: store threads "
                                 "exited after %d polls", _polls)
                    else:
                        log.warning("  prepare_criu_dump: store threads "
                                    "still alive: %s", _thr_alive)

                # Complication 15, driver side -- **the TP=1 path**, and the only
                # one that still closes anything.  Only reachable once the group
                # is down, hence the gate: a failed teardown leaves sockets that
                # may still be live, and those must be left alone.  Here the
                # driver *is* the process holding the listeners and its own
                # destroy_process_group above is clean, because there was no
                # abort to make it raise.
                #
                # Measured at TP=1 on 35B: seven ephemeral loopback listeners,
                # all on this process's fds, `pt_tcpstore` and fourteen
                # `pt_gloo_runloop` threads beside them, and **no RAS listener
                # anywhere** -- NCCL does not start its RAS subsystem for a
                # single rank.  So this set is torch's, entirely, and closing it
                # is what keeps criu from rebinding seven ports the restore
                # throws away.  The restore that followed was clean: 0 NCCL
                # warnings and an 8 KB restore-side log.
                #
                # At TP>1 the ranks are separate processes handled in
                # _prepare_worker_dump, which closes nothing, and the driver
                # holds no listeners at all.
                #
                # `_PG_ABORTED` is accepted alongside destroyed_pg, but it is
                # False here by construction: _destroy_nccl is a collective_rpc
                # target, so it sets the flag in the workers and never in this
                # process.  It is listed because the condition should say what
                # makes the close safe, not what happens to be true today.
                closed_listeners = []
                listener_diag = {"destroyed_pg": destroyed_pg,
                                 "pg_aborted": _PG_ABORTED,
                                 "store_threads": _live_store_threads()}
                try:
                    import torch.distributed as _dist
                    listener_diag["dist_initialized"] = bool(
                        _dist.is_initialized())
                except Exception as _e:  # noqa: BLE001
                    listener_diag["dist_initialized"] = f"unreadable: {_e!r}"
                try:
                    if destroyed_pg or _PG_ABORTED:
                        closed_listeners, _skipped = _close_loopback_listeners()
                    else:
                        # Refused, so report the cost of refusing: these are the
                        # ports the image is about to demand back on every
                        # restore.  An empty `closed_listeners` otherwise cannot
                        # be told from a refused one, and the two mean opposite
                        # things.
                        _eph, _fix = _loopback_listeners()
                        listener_diag["would_close"] = [t for _, t in _eph]
                        _skipped = [t for _, t in _fix]
                    # A fixed loopback port left in the image on purpose.  There
                    # are none at TP=1 today; this is the line that would say so
                    # if RAS ever did appear on this path.
                    if _skipped:
                        listener_diag["skipped_fixed_port"] = _skipped
                except Exception as _e:  # noqa: BLE001
                    listener_diag["error"] = repr(_e)
                info["closed_listeners"] = closed_listeners
                info["listener_diag"] = listener_diag
                if closed_listeners:
                    log.info("  prepare_criu_dump: closed %d orphaned "
                             "loopback listener(s), so the image records no "
                             "port to re-bind: %s",
                             len(closed_listeners),
                             ", ".join(closed_listeners))
                else:
                    log.info("  prepare_criu_dump: closed no loopback "
                             "listeners; gate was %s", listener_diag)

                pipe_fd = kwargs.get("pipe_fd", -1)
                # stdout/stderr are the pod-log pipe (redirect_stdio_to_pod_log
                # at startup), which CRIU dumps as an external pipe and the
                # restore hands back with --inherit-fd.

                keep_prefixes = ("/dev/nvidia", "/dev/shm", "anon_inode:",
                                 "socket:", "pipe:")
                for fd_name in sorted(os.listdir(f"/proc/{pid}/fd"),
                                      key=int):
                    try:
                        fd_int = int(fd_name)
                        if fd_int == pipe_fd or fd_int <= 2:
                            continue
                        link = os.readlink(f"/proc/{pid}/fd/{fd_name}")
                        if any(link.startswith(p) for p in keep_prefixes):
                            continue
                        os.close(fd_int)
                        closed_fds.append(fd_int)
                    except (OSError, ValueError):
                        pass

                libc = ctypes.CDLL("libc.so.6")
                with open(f"/proc/{pid}/maps") as f:
                    for line in f:
                        if "io_uring" in line:
                            addr_range = line.split()[0]
                            start_s, end_s = addr_range.split("-")
                            start = int(start_s, 16)
                            length = int(end_s, 16) - start
                            libc.munmap(ctypes.c_void_p(start),
                                        ctypes.c_size_t(length))
                            unmapped.append(f"0x{start:x}")

                # Only this tree's semaphores: under spawn a SemLock keeps its
                # name for its whole life, and another replica's live Instance
                # reopens its queues' semaphores by name in every worker it
                # spawns -- a pod-wide glob here broke those.
                info["removed_sem"] = _unlink_paths(
                    _own_shm_paths(_tree_pids(pid), _SEM_PREFIXES))

                # Reap our own dead children before the tree is frozen.  This
                # process setsid()s at startup, so its pid names both its
                # process group and its session, and every child it ever
                # forked holds a reference on that pid -- zombies included,
                # because a corpse keeps those links.  Any stray left here
                # therefore keeps the leader's id allocated after the dump
                # kills the tree, and the restore cannot place the leader back
                # at it: clone3(set_tid) fails EEXIST on an id that /proc shows
                # as free.  Complements the worker's post-dump sweep, which
                # only reaches strays still alive at dump time; these are
                # already dead, so they are not in the image either way and
                # reaping them only drops references.  WNOHANG throughout, so
                # a live TP worker -- part of the tree being dumped -- is never
                # waited on.
                reaped_strays = []
                while True:
                    try:
                        _stray, _ = os.waitpid(-1, os.WNOHANG)
                    except OSError:
                        break          # ECHILD: nothing left to collect
                    if _stray == 0:
                        break          # children remain, but all still alive
                    reaped_strays.append(_stray)

                remaining_threads = []
                for tid_name in os.listdir(f"/proc/{pid}/task"):
                    try:
                        comm = open(
                            f"/proc/{pid}/task/{tid_name}/comm"
                        ).read().strip()
                        if comm != "python":
                            remaining_threads.append(f"{tid_name}({comm})")
                    except (OSError, ValueError):
                        pass
                info["closed_fds"] = closed_fds
                info["unmapped"] = unmapped
                info["destroyed_pg"] = destroyed_pg
                info["remaining_threads"] = remaining_threads
                info["reaped_strays"] = reaped_strays
                log.info("  prepare_criu_dump: fds=%s, unmapped=%s, "
                         "destroyed_pg=%s, remaining_threads=%s, "
                         "reaped_strays=%s",
                         closed_fds, unmapped, destroyed_pg,
                         remaining_threads, reaped_strays)

            elif cmd == "destroy_nccl":
                if llm is None:
                    raise RuntimeError("destroy_nccl requires init first")
                results = llm.collective_rpc(_destroy_nccl)
                if all(r is None for r in results):
                    log.info("  destroy_nccl: TP1 no-op")
                else:
                    log.info("  NCCL destroyed across %d workers", len(results))

            elif cmd == "arm_mq_park":
                _MQ_PARK.clear()
                _MQ_PARK.update(dir=kwargs["unpark_dir"],
                                ranks=kwargs.get("ranks"))
                info["mq_park"] = dict(_MQ_PARK)

            elif cmd == "park_mq":
                if llm is None:
                    raise RuntimeError("park_mq requires init first")
                import mq_plane
                parked = mq_plane.park(
                    llm, kwargs["unpark_dir"],
                    lambda fn, args: _collective_rpc_with_timeout(
                        llm, fn, args, kwargs.get("timeout_s"), log),
                    ranks=kwargs.get("ranks"))
                info["parked"] = parked["parked"]
                log.info("  message queues parked for ranks %s",
                         parked["parked"])

            elif cmd == "unpark_mq":
                if llm is None:
                    raise RuntimeError("unpark_mq requires init first")
                import mq_plane
                _t_unpark = time.perf_counter()
                result = mq_plane.unpark(
                    llm, kwargs["unpark_dir"],
                    remote_ranks=kwargs.get("remote_ranks") or (),
                    connect_ip=kwargs.get("connect_ip"),
                    timeout_s=kwargs.get("timeout_s") or 120.0)
                _MQ_PARK.clear()
                info.update(result)
                log.info("  message queues rebuilt in %.3fs: world=%d, "
                         "remote ranks=%s", time.perf_counter() - _t_unpark,
                         result["world"], result["remote"])

            elif cmd == "mq_begin_unpark":
                if llm is None:
                    raise RuntimeError("mq_begin_unpark requires init first")
                import base64
                import pickle
                import mq_plane
                writer, handle = mq_plane.begin_unpark(
                    llm, kwargs["remote_ranks"], kwargs["connect_ip"])
                _UNPARK["writer"] = writer
                mq_plane.write_orders(kwargs["unpark_dir"], handle,
                                      kwargs["local_ranks"])
                info["handle"] = base64.b64encode(
                    pickle.dumps(handle)).decode()

            elif cmd == "mq_follower_unpark":
                import base64
                import pickle
                import mq_plane
                handle = pickle.loads(base64.b64decode(kwargs["handle"]))
                ranks = kwargs["ranks"]
                mq_plane.write_orders(kwargs["unpark_dir"], handle, ranks,
                                      remote_ranks=ranks,
                                      connect_ip=kwargs["connect_ip"])
                handles = mq_plane.collect_handles(kwargs["unpark_dir"], ranks)
                info["handles"] = base64.b64encode(
                    pickle.dumps(handles)).decode()

            elif cmd == "mq_finish_unpark":
                if llm is None:
                    raise RuntimeError("mq_finish_unpark requires init first")
                import base64
                import pickle
                import mq_plane
                _t_unpark = time.perf_counter()
                handles = mq_plane.collect_handles(kwargs["unpark_dir"],
                                                   kwargs["local_ranks"])
                # One blob per follower node, as mq_follower_unpark returns it.
                remote = kwargs["remote_handles"]
                for blob in [remote] if isinstance(remote, str) else remote:
                    handles.update(pickle.loads(base64.b64decode(blob)))
                result = mq_plane.finish_unpark(llm, _UNPARK.pop("writer"),
                                                handles)
                _MQ_PARK.clear()
                info.update(result)
                log.info("  message queues rebuilt across nodes in %.3fs: "
                         "world=%d, remote ranks=%s",
                         time.perf_counter() - _t_unpark, result["world"],
                         result["remote"])

            elif cmd == "reinit_nccl":
                if llm is None:
                    raise RuntimeError("reinit_nccl requires init first")
                from vllm.utils.network_utils import get_open_port
                # The ranks' stdout is the pod log they kept through the dump,
                # but NCCL_DEBUG_FILE overrides it with a FILE* opened at cold
                # start, which the dump closed -- the combination is silent
                # rather than noisy, and cost the 2026-09-19 investigation all
                # six of its instrumented restores. The dump's environ is what
                # the restored ranks carry, so say so here.
                _ndf = os.environ.get("NCCL_DEBUG_FILE")
                if _ndf:
                    log.warning(
                        "  NCCL_DEBUG_FILE=%s was set when this image was "
                        "dumped, so NCCL writes to a FILE* that did not survive "
                        "the restore and its output will NOT appear in the pod "
                        "log. Re-dump without it to see NCCL from the ranks.",
                        _ndf)
                # What CUDA thinks it has, before NCCL asks it for anything.
                # A mismatched restore fails inside ncclCudaHostCalloc and NCCL
                # throws the cudaError away, so take it here while the answer is
                # still attributable to the restore rather than to NCCL.
                try:
                    for _p in llm.collective_rpc(_cuda_restore_probe):
                        log.info("  cuda probe: %s", _p)
                except Exception:
                    log.warning("  cuda probe failed", exc_info=True)
                # The leader picks the port unless the caller pinned one.  A
                # multi-node group rendezvouses on it, so at nnodes > 1 the
                # engine chooses it for every node-partition and retries jointly (E6);
                # a free port here would only be free on this node.
                port = int(kwargs.get("port") or 0) or get_open_port()
                results = _collective_rpc_with_timeout(
                    llm, _reinit_nccl,
                    (port, kwargs.get("master_addr"), kwargs.get("ifname"),
                     kwargs.get("job_nccl_env")),
                    timeout_s=kwargs.get("timeout_s"), log=log)
                failures = [r for r in results
                            if isinstance(r, dict) and not r.get("ok", True)]
                if failures:
                    # Re-probe on the way out: "unhandled system error" is the
                    # same string whatever went wrong, so the post-failure CUDA
                    # state is what distinguishes a device that vanished from
                    # one that merely cannot pin host memory.
                    try:
                        for _p in llm.collective_rpc(_cuda_restore_probe):
                            log.info("  cuda probe after failure: %s", _p)
                    except Exception:
                        log.warning("  post-failure cuda probe failed",
                                    exc_info=True)
                    raise RuntimeError(f"NCCL reinit failed on workers: {failures}")
                log.info("  NCCL re-initialized on port %d across %d workers",
                         port, len(results))
                _drift = {r.get("rank"): r["ofi_drift"] for r in results
                          if isinstance(r, dict) and r.get("ofi_drift")}
                if _drift:
                    log.warning(
                        "  aws-ofi-nccl exports differ from the pinned set on "
                        "%d rank(s): %s. The cold start pinned these so a "
                        "restore matches an EFA cold start bit for bit; a "
                        "plugin upgrade changing them means the next dump "
                        "needs the new values pinned instead.",
                        len(_drift), _drift)
                for _r in results:
                    if isinstance(_r, dict) and "net_reset" in _r:
                        log.info("    [semip-exp] reinit rank=%s bootstrap=%s "
                                 "ib_fds=%s", _r.get("rank"),
                                 _r.get("bootstrap_after"), _r.get("ib_fds"))

            elif cmd == "rebind_graphs":
                if llm is None:
                    raise RuntimeError("rebind_graphs requires init/load first")
                if _GRAPH_DROP.get("graphs_dropped"):
                    raise RuntimeError(
                        "rebind_graphs: the dump dropped this engine's graphs "
                        "before destroy_nccl (reason: "
                        f"{_GRAPH_DROP.get('graphs_dropped_reason')}), so there "
                        "is nothing to rebind. Call recapture_graphs() after "
                        "wake_up_kv_cache().")
                results = llm.collective_rpc(_semip_rebind_graphs)
                failures = [r for r in results
                            if not (isinstance(r, dict) and r.get("ok", False))]
                if failures:
                    raise RuntimeError(
                        f"semip rebind_graphs failed: {failures}")
                log.info("  rebind_graphs across %d worker(s)", len(results))
                # The rebind's own verdict, which used to be computed and
                # dropped. Measured 2026-09-22: a TP=2 restore logged the line
                # above at 1.7s and then hung for 302s, so the rebind "succeeds"
                # and something after it wedges -- but with the result discarded
                # there was no way to see what it thought it had done.
                for _r in results:
                    if isinstance(_r, dict):
                        log.info("    rebind rank=%s ok=%s skipped=%s ca_rebind=%s",
                                 _r.get("rank", "?"), _r.get("ok"),
                                 _r.get("skipped"), _r.get("ca_rebind"))
                # Verify the rebind before live traffic sees it.  This used to
                # be a warmup, on the premise that "restore drops most
                # cudaGraphExec handles" and they had to be re-instantiated in
                # lockstep across ranks.  That was true of a cold image, where
                # the execs never existed.  A warm image falsifies it: on
                # GLM-5.3 at TP=8 the census read exec_ok=4080 uninstantiated=0
                # identically before and after these rungs, 336 ms apart, on all
                # eight ranks.  Nothing is built here any more.
                #
                # It stays because it is the first collective traffic after the
                # rebind, so it is what catches a bad rebind -- rewritten
                # addresses that read back clean but do not replay -- while the
                # census either side still says whether the image arrived warm.
                if engine is None:
                    engine = llm.llm_engine
                info["compile_cache"] = _compile_cache_fingerprint()
                log.info("  compile cache after restore: %s",
                         info["compile_cache"])
                _log_graph_census(llm, log, "restore:pre-verify")
                _drive_warmup_ladder("verify",
                                     _ladder_plan(_REBIND_VERIFY_SIZES))
                _log_graph_census(llm, log, "restore:post-verify")

            elif cmd in ("drop_graphs", "recapture_graphs"):
                if llm is None:
                    raise RuntimeError(f"{cmd} requires init/load first")
                fn = (_semip_drop_graphs if cmd == "drop_graphs"
                      else _semip_recapture_graphs)
                results = llm.collective_rpc(fn)
                for _r in results:
                    log.info("  %s %s", cmd, _r)
                failures = [r for r in results
                            if not (isinstance(r, dict) and r.get("ok"))]
                if failures:
                    raise RuntimeError(f"semip {cmd} failed: {failures}")
                if cmd == "drop_graphs":
                    _GRAPH_DROP.clear()
                    _GRAPH_DROP.update(
                        graphs_dropped=True,
                        graphs_dropped_reason=kwargs.get("reason")
                        or "requested",
                        graph_nccl_nodes=None)
                    info["graph_drop"] = dict(_GRAPH_DROP)
                if cmd == "recapture_graphs":
                    _GRAPH_DROP.clear()
                    # G5: what the capture cost against what the cold start
                    # reserved for it, and what is left.  One line, because the
                    # ranks differ only in the low tens of MiB and the useful
                    # signal is the worst of them.
                    _ok = [r for r in results if isinstance(r, dict)]
                    if _ok:
                        _est = next((r.get("estimate_mib") for r in _ok
                                     if r.get("estimate_mib")), None)
                        log.info(
                            "  recapture: %d graphs/rank in %.1f-%.1fs, "
                            "%d-%d MiB used (cold-start estimate %s MiB), "
                            "%d MiB free on the tightest rank",
                            max(r.get("n_graphs") or 0 for r in _ok),
                            min(r.get("seconds") or 0 for r in _ok),
                            max(r.get("seconds") or 0 for r in _ok),
                            min(r.get("used_mib") or 0 for r in _ok),
                            max(r.get("used_mib") or 0 for r in _ok),
                            _est if _est is not None else "?",
                            min(r.get("free_after_mib") or 0 for r in _ok))
                info[cmd] = results

            elif cmd == "drop_graphs_if_nccl":
                if llm is None:
                    raise RuntimeError(f"{cmd} requires init/load first")
                try:
                    _expected = int(llm.llm_engine.vllm_config
                                    .parallel_config.world_size)
                except Exception:  # noqa: BLE001
                    _expected = 0
                try:
                    censuses = list(llm.collective_rpc(
                        _semip_nccl_graph_census))
                except Exception:  # noqa: BLE001 - an absent reading drops
                    log.warning("  NCCL graph census failed", exc_info=True)
                    censuses = []
                for _c in censuses:
                    log.info("  nccl census %s", _c)
                decision = _semip_graph_drop_decision(censuses, _expected)
                log.info("  %s", _semip_graph_drop_message(decision, censuses))
                if decision["graphs_dropped"]:
                    results = llm.collective_rpc(_semip_drop_graphs)
                    for _r in results:
                        log.info("  drop_graphs %s", _r)
                    failures = [r for r in results
                                if not (isinstance(r, dict) and r.get("ok"))]
                    if failures:
                        raise RuntimeError(
                            "semip drop_graphs failed ("
                            f"{decision['graphs_dropped_reason']}): {failures}")
                    info["drop_graphs"] = results
                _GRAPH_DROP.clear()
                _GRAPH_DROP.update(
                    {k: decision[k] for k in ("graphs_dropped",
                                              "graphs_dropped_reason",
                                              "graph_nccl_nodes")})
                info["graph_drop"] = dict(_GRAPH_DROP)

            elif cmd == "save_weights":
                if llm is None:
                    raise RuntimeError("save_weights requires attach+stage first")
                results = llm.collective_rpc(
                    _semip_save_weights,
                    args=(kwargs["weights_dir"], kwargs.get("shard_bytes"),
                          kwargs.get("io_workers")))
                total = sum(results)
                info["weights_dir"] = kwargs["weights_dir"]
                info["bytes"] = total
                log.info("  saved weights: %.2f GiB across %d worker(s)",
                         total / 2**30, len(results))

            elif cmd == "load_weights":
                if llm is None:
                    raise RuntimeError("load_weights requires attach first")
                results = llm.collective_rpc(
                    _semip_load_weights,
                    args=(kwargs["weights_dir"], kwargs.get("io_workers")))
                total = sum(results)
                info["bytes"] = total
                log.info("  loaded weights: %.2f GiB across %d worker(s)",
                         total / 2**30, len(results))

            elif cmd == "serve_core":
                if llm is None:
                    raise RuntimeError("serve_core requires an initialized engine")
                if _active_reqs or llm.llm_engine.has_unfinished_requests():
                    raise RuntimeError(
                        "serve_core with semi-p requests in flight")
                core = llm.llm_engine.engine_core.engine_core
                info.update(_semip_serve_core(
                    core, kwargs["input_address"], kwargs["output_address"]))
                _served_core = core
                log.info("  serving engine core: input=%s output=%s",
                         kwargs["input_address"], kwargs["output_address"])

            else:
                error = f"unknown command: {cmd}"

        except Exception as e:
            import traceback
            traceback.print_exc()
            error = f"{type(e).__name__}: {e}"

        return error, info

    # -- Main loop --------------------------------------------------------------

    # The current in-flight command, captured outside the per-iteration
    # scope so the fatal-error reporter below can blame the right cmd.
    cmd = None

    try:
        while True:
            if _served_core is not None and not _semip_serving_tick(
                    _served_core, pipe_conn, _dormant):
                continue

            if engine is None and llm is not None:
                engine = llm.llm_engine

            has_active = (_served_core is None
                          and engine is not None
                          and engine.has_unfinished_requests()
                          and not _paused)

            if has_active:
                _process_step_outputs(engine.step())
                if not pipe_conn.poll(0):
                    continue

            if _deferred_cmds:
                cmd, kwargs = _deferred_cmds.pop(0)
            else:
                try:
                    cmd, kwargs = pipe_conn.recv()
                except EOFError:
                    break

            if cmd == "exit":
                _drain_engine()
                log.info("exit")
                pipe_conn.send("exit_ack")
                break

            log.info(">>> %s", cmd)

            if _served_core is not None and cmd in _SERVING_REFUSED_CMDS:
                error = f"{cmd} refused: the engine core is serving a front end"
                log.warning("<<< %s FAILED (0.000s): %s", cmd, error)
                if cmd == "generate":
                    pipe_conn.send(("generate_done", 0.0, error,
                                    {"req_id": kwargs.get("req_id")}))
                else:
                    pipe_conn.send((cmd, 0.0, error, {}))
                continue

            if cmd == "generate":
                req_id = kwargs.get("req_id")
                if req_id is None:
                    req_id = f"auto-{_next_engine_id}"
                try:
                    _submit_generate(req_id, kwargs["prompts"],
                                     kwargs["sampling_params"],
                                     kwargs.get("reasoning_ended"))
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    pipe_conn.send(("generate_done", 0.0,
                                    f"{type(e).__name__}: {e}",
                                    {"req_id": req_id}))
                # Drain any additional generate commands already on the pipe
                # so they get added to the engine before the first step().
                while pipe_conn.poll(0):
                    try:
                        cmd2, kwargs2 = pipe_conn.recv()
                    except EOFError:
                        break
                    if cmd2 == "generate":
                        rid2 = kwargs2.get("req_id",
                                           f"auto-{_next_engine_id}")
                        try:
                            _submit_generate(rid2, kwargs2["prompts"],
                                             kwargs2["sampling_params"],
                                             kwargs2.get("reasoning_ended"))
                        except Exception as e2:
                            import traceback
                            traceback.print_exc()
                            pipe_conn.send(("generate_done", 0.0,
                                            f"{type(e2).__name__}: {e2}",
                                            {"req_id": rid2}))
                    else:
                        log.info(">>> %s (deferred)", cmd2)
                        _deferred_cmds.append((cmd2, kwargs2))
                continue

            t0 = time.perf_counter()
            error, info = _handle_command(cmd, kwargs)
            elapsed = time.perf_counter() - t0
            status = "OK" if error is None else "FAILED"
            log.info("<<< %s %s (%.3fs)", cmd, status, elapsed)
            pipe_conn.send((cmd, elapsed, error, info))

    except BaseException as _fatal:
        # Last-resort reporter: any unhandled exception in the main loop
        # (including KeyboardInterrupt, SystemExit) gets a final error
        # frame on the pipe so the worker can attribute the failure to a
        # specific cmd instead of just seeing "child pipe broken".  Both
        # the traceback and the offending cmd are logged to the per-rank
        # log file via log so the post-mortem survives a CRIU restore.
        import traceback as _tb
        _trace = _tb.format_exc()
        log.error("FATAL in main loop (cmd=%s): %s: %s",
                  cmd, type(_fatal).__name__, _fatal)
        log.error("%s", _trace)
        if _served_core is not None:
            try:
                _served_core._send_engine_dead()
            except Exception:
                log.warning("could not tell the front end the core died",
                            exc_info=True)
        try:
            pipe_conn.send((
                cmd if cmd is not None else "__fatal__",
                0.0,
                f"FATAL {type(_fatal).__name__}: {_fatal}",
                {"traceback": _trace, "cmd": cmd},
            ))
        except Exception:
            pass
        raise
