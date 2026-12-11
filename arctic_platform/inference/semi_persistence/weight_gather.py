"""Gather a published weight set from the model-cache daemons into this pod.

With the weight grid on, the node-cache daemons partition each large weight
set: every node keeps a slice (``.neutrino_slice`` beside the manifest, listing
the files it vouches for) and serves verified files over HTTP at
``/image-cache/<path>``, byte ranges included. No single node's mirror then
holds the whole set, so a restore cannot read it in place; this module
assembles it in the pod's own cache instead:

1. Poke every daemon behind the Service (``GET /slices?set=<dir>``) for the
   files of this set it holds, verified, under this exact manifest.
2. Copy the files the local mirror vouches for with ``copy_file_range``,
   which shares the blocks outright when the mirror and the cache are one
   filesystem.
3. Fetch every other file in ranges, each range from one of the file's
   holders, balanced by bytes across holders. A range that fails moves to
   the file's next holder.
4. Check every size (and every sha256 with ``SEMIP_GATHER_VERIFY=sha256``),
   write ``.semip_gathered`` last, and rename the directory into place.

A file nobody holds, or a holder set that gives out, raises ``Unavailable``:
the caller treats that like any other miss and cold-starts. There is no S3
path here; the daemons fill their slices from S3, not jobs.

Standard library only, like ``semip_engine``: the tests load both straight
from their files, without the packages that pull in ray and torch.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import fcntl
import hashlib
import http.client
import json
import logging
import mmap
import os
import queue
import re
import shutil
import socket
import threading
import time
import urllib.parse
from typing import Any, Callable, NamedTuple

logger = logging.getLogger("arctic_platform.inference.server.semip")

# "peers" gathers sliced weight sets from the daemons; unset or "off" keeps
# reading weights in place from the mirror, as before.
MODE_ENV = "SEMIP_WEIGHT_GATHER"
# host:port of the daemons, or several comma-separated. A hostname resolves to
# every address it carries, which for the headless Service is every node.
SERVICE_ENV = "SEMIP_GATHER_SERVICE"
CHUNK_ENV = "SEMIP_GATHER_CHUNK"
THREADS_ENV = "SEMIP_GATHER_THREADS"
# "size" (the default) trusts the range accounting and the holders' own
# verification; "sha256" also hashes every gathered file against the manifest.
VERIFY_ENV = "SEMIP_GATHER_VERIFY"
# "0" turns off O_DIRECT writes. Buffered writes cap at ~11 GB/s on p5en;
# O_DIRECT reaches the disk's ~19 GB/s on a fraction of the CPU.
DIRECT_ENV = "SEMIP_GATHER_DIRECT"
DEADLINE_ENV = "SEMIP_GATHER_DEADLINE_S"

DEFAULT_SERVICE = "neutrino-model-cache.neutrino.svc.cluster.local:8081"
DEFAULT_CHUNK = 128 * 2**20
DEFAULT_THREADS = 32
DEFAULT_DEADLINE_S = 900.0

MANIFEST = "_neutrino_manifest.json"
WHOLE_MARKER = ".neutrino_verified"
SLICE_MARKER = ".neutrino_slice"
GATHERED_MARKER = ".semip_gathered"
URL_PREFIX = "/image-cache/"
# The daemon names a weight set by its path under its cache dir.
DAEMON_ROOT = "image-cache"

_POKE_CONNECT_S = 2.0
_POKE_READ_S = 5.0
_CONNECT_TIMEOUT_S = 2.0
_READ_TIMEOUT_S = 30.0
_ROUNDS = 3
_RETRY_S = 0.5
_BUF_BYTES = 8 * 2**20
# O_DIRECT wants offset, length and buffer address aligned to the logical
# block size; 4 KiB covers every block device here.
_ALIGN = 4096
# Filesystem timestamp granularity, as the daemon allows for.
_VERIFY_SKEW_S = 5.0


class Unavailable(RuntimeError):
    """The set cannot be assembled from what the daemons hold."""


class GatherStats(NamedTuple):
    files: int
    total_bytes: int
    peer_bytes: int
    local_bytes: int
    peers: int
    holders: int
    failed_peers: int
    flows: int
    direct: bool
    reused: bool
    elapsed_s: float


class _File(NamedTuple):
    path: str
    size: int
    sha256: str


class _Range(NamedTuple):
    file: _File
    start: int
    end: int
    holders: tuple[str, ...]  # preferred first


def mode() -> str:
    raw = os.environ.get(MODE_ENV, "").strip().lower() or "off"
    if raw in ("off", "peers"):
        return raw
    logger.warning("semi_p: %s=%r is not one of off, peers; not gathering weights",
                   MODE_ENV, raw)
    return "off"


def enabled() -> bool:
    return mode() == "peers"


_SIZE_SUFFIXES = {"": 1, "k": 10**3, "m": 10**6, "g": 10**9,
                  "ki": 2**10, "mi": 2**20, "gi": 2**30}


def _parse_bytes(raw: str) -> int:
    """``materialize``'s spelling of a byte count, so one knob reads the same in both."""
    match = re.fullmatch(r"\s*(\d+)\s*([kKmMgG]i?)?\s*", raw)
    if not match:
        raise ValueError(f"{raw!r} is not a byte count")
    return int(match.group(1)) * _SIZE_SUFFIXES[(match.group(2) or "").lower()]


def _env_number(name: str, default: float, cast: Callable[[str], Any] = int) -> Any:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = cast(raw)
    except ValueError:
        value = 0
    if value <= 0:
        logger.warning("semi_p: %s=%r is not a positive number; using %s",
                       name, raw, default)
        return default
    return value


# ---------------------------------------------------------------------------
# Manifest and markers
# ---------------------------------------------------------------------------


def parse_manifest(raw: bytes) -> tuple[list[_File], str]:
    """``(files, digest)`` of a daemon manifest; the digest is the daemon's.

    sha256 over sorted ``path NUL sha256 LF`` lines, exactly as
    ``sync_node_cache._manifest_digest`` computes it: the identity peers
    report in ``/slices``.
    """
    doc = json.loads(raw)
    entries = doc.get("files") if isinstance(doc, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError("manifest has no 'files' list")
    files = []
    for entry in entries:
        path = str(entry.get("path") or "")
        sha = str(entry.get("sha256") or "").lower()
        if not path or not sha:
            raise ValueError(f"manifest entry without path or sha256: {entry!r}")
        files.append(_File(path, int(entry.get("size_bytes") or 0), sha))
    h = hashlib.sha256()
    for f in sorted(files, key=lambda f: f.path):
        h.update(f.path.encode("utf-8"))
        h.update(b"\0")
        h.update(f.sha256.encode("utf-8"))
        h.update(b"\n")
    return files, h.hexdigest()


def _read_json(path: str) -> dict | None:
    try:
        with open(path) as handle:
            doc = json.load(handle)
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def local_vouched(mirror_dir: str, files: list[_File], digest: str) -> set[str]:
    """Paths the local mirror holds verified for *digest*, at size and not rewritten since."""
    whole = _read_json(os.path.join(mirror_dir, WHOLE_MARKER))
    part = _read_json(os.path.join(mirror_dir, SLICE_MARKER))
    listed: set[str] = set()
    at = None
    if whole and whole.get("manifest_digest") == digest:
        listed = {f.path for f in files}
        at = whole.get("verified_at")
    elif part and part.get("manifest_digest") == digest and isinstance(part.get("files"), list):
        listed = {str(p) for p in part["files"]}
        at = part.get("verified_at")
    if not isinstance(at, (int, float)):
        return set()
    out = set()
    for f in files:
        if f.path not in listed:
            continue
        try:
            st = os.stat(os.path.join(mirror_dir, f.path))
        except OSError:
            continue
        if st.st_size == f.size and st.st_mtime <= at + _VERIFY_SKEW_S:
            out.add(f.path)
    return out


# ---------------------------------------------------------------------------
# Peers
# ---------------------------------------------------------------------------


def resolve_peers(service: str) -> list[str]:
    """``host:port`` of every address the service names."""
    out: list[str] = []
    for item in service.split(","):
        item = item.strip()
        if not item:
            continue
        host, _, port = item.rpartition(":")
        try:
            infos = socket.getaddrinfo(host.strip("[]"), int(port), type=socket.SOCK_STREAM)
        except (OSError, ValueError) as exc:
            logger.warning("semi_p: cannot resolve weight-gather peers %r (%s)", item, exc)
            continue
        for info in infos:
            ip, p = info[4][0], info[4][1]
            addr = f"[{ip}]:{p}" if ":" in ip else f"{ip}:{p}"
            if addr not in out:
                out.append(addr)
    return out


def _connect(addr: str, connect_s: float, read_s: float) -> http.client.HTTPConnection:
    host, _, port = addr.rpartition(":")
    conn = http.client.HTTPConnection(host.strip("[]"), int(port), timeout=connect_s)
    conn.connect()
    conn.sock.settimeout(read_s)
    return conn


def _get(addr: str, path: str) -> bytes | None:
    try:
        conn = _connect(addr, _POKE_CONNECT_S, _POKE_READ_S)
    except OSError:
        return None
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        body = resp.read()
        return body if resp.status == 200 else None
    except (OSError, http.client.HTTPException):
        return None
    finally:
        conn.close()


def poke(peers: list[str], set_key: str) -> dict[str, tuple[str, frozenset[str]]]:
    """``{addr: (digest, files held)}`` for every peer holding *set_key* verified."""
    query = "/slices?set=" + urllib.parse.quote(set_key, safe="")
    out: dict[str, tuple[str, frozenset[str]]] = {}
    if not peers:
        return out
    with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(64, len(peers)), thread_name_prefix="semip-poke") as pool:
        for addr, body in zip(peers, pool.map(lambda a: _get(a, query), peers)):
            if body is None:
                continue
            try:
                info = (json.loads(body).get("sets") or {}).get(set_key)
            except (ValueError, AttributeError):
                continue
            if isinstance(info, dict) and isinstance(info.get("files"), list):
                out[addr] = (str(info.get("digest")), frozenset(map(str, info["files"])))
    return out


# ---------------------------------------------------------------------------
# Transfer
# ---------------------------------------------------------------------------


class _Writer:
    """``pwrite`` into one file, through O_DIRECT wherever alignment allows."""

    def __init__(self, path: str, direct: bool):
        self.fd = os.open(path, os.O_WRONLY)
        self.dfd = None
        if direct and hasattr(os, "O_DIRECT"):
            with contextlib.suppress(OSError):
                self.dfd = os.open(path, os.O_WRONLY | os.O_DIRECT)

    def write(self, view: memoryview, offset: int) -> None:
        written = 0
        head = len(view) - len(view) % _ALIGN
        if self.dfd is not None and head and offset % _ALIGN == 0:
            written = os.pwrite(self.dfd, view[:head], offset)
        while written < len(view):
            written += os.pwrite(self.fd, view[written:], offset + written)

    def close(self) -> None:
        os.close(self.fd)
        if self.dfd is not None:
            os.close(self.dfd)


class _PeerFailed(Exception):
    pass


def _fetch(addr: str, url: str, dest: str, rng: _Range, buf: memoryview,
           direct: bool) -> None:
    try:
        conn = _connect(addr, _CONNECT_TIMEOUT_S, _READ_TIMEOUT_S)
    except OSError as exc:
        raise _PeerFailed(f"connect: {exc}") from exc
    try:
        conn.request("GET", url, headers={"Range": f"bytes={rng.start}-{rng.end - 1}"})
        resp = conn.getresponse()
        expected = f"bytes {rng.start}-{rng.end - 1}/{rng.file.size}"
        if resp.status != 206 or resp.getheader("Content-Range") != expected:
            raise _PeerFailed(f"HTTP {resp.status} {resp.getheader('Content-Range')!r}")
        out = _Writer(dest, direct)
        try:
            offset = rng.start
            while offset < rng.end:
                want = min(len(buf), rng.end - offset)
                filled = 0
                while filled < want:
                    got = resp.readinto(buf[filled:want])
                    if not got:
                        raise _PeerFailed(f"short body at {offset + filled - rng.start}")
                    filled += got
                out.write(buf[:want], offset)
                offset += want
        finally:
            out.close()
    except (OSError, http.client.HTTPException) as exc:
        raise _PeerFailed(f"{type(exc).__name__}: {exc}") from exc
    finally:
        conn.close()


def _copy_local(src: str, dest: str, size: int, buf: memoryview, direct: bool) -> None:
    """Copy one mirror file; ``copy_file_range`` first, which reflinks on XFS."""
    sfd = os.open(src, os.O_RDONLY)
    try:
        if hasattr(os, "copy_file_range"):
            dfd = os.open(dest, os.O_WRONLY)
            try:
                done = 0
                while done < size:
                    n = os.copy_file_range(sfd, dfd, size - done, done, done)
                    if n <= 0:
                        break
                    done += n
                if done == size:
                    return
            except OSError:
                pass
            finally:
                os.close(dfd)
        out = _Writer(dest, direct)
        try:
            offset = 0
            while offset < size:
                n = os.preadv(sfd, [buf[:min(len(buf), size - offset)]], offset)
                if n <= 0:
                    raise RuntimeError(f"{src} ended early on the mirror, at {offset}")
                out.write(buf[:n], offset)
                offset += n
        finally:
            out.close()
    finally:
        os.close(sfd)


def _preallocate(path: str, size: int) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        if size and hasattr(os, "posix_fallocate"):
            try:
                os.posix_fallocate(fd, 0, size)
            except OSError:
                os.ftruncate(fd, size)
        else:
            os.ftruncate(fd, size)
    finally:
        os.close(fd)


def plan_ranges(files: list[_File], holders: dict[str, list[str]],
                chunk: int) -> tuple[list[_Range], dict[str, int]]:
    """Cut every file into ranges and give each to its least-loaded holder.

    Largest file first, so the long files start early. Returns the ranges and
    the bytes each holder was given.
    """
    load: dict[str, int] = {a: 0 for addrs in holders.values() for a in addrs}
    out: list[_Range] = []
    for f in sorted(files, key=lambda f: (-f.size, f.path)):
        addrs = holders[f.path]
        for start in range(0, f.size, chunk):
            end = min(start + chunk, f.size)
            ordered = sorted(addrs, key=lambda a: (load[a], a))
            load[ordered[0]] += end - start
            out.append(_Range(f, start, end, tuple(ordered)))
    return out, load


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb", buffering=0) as handle:
        for block in iter(lambda: handle.read(_BUF_BYTES), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Gather
# ---------------------------------------------------------------------------


def _reusable(dest: str, digest: str, files: list[_File]) -> bool:
    marker = _read_json(os.path.join(dest, GATHERED_MARKER))
    if not marker or marker.get("manifest_digest") != digest:
        return False
    for f in files:
        try:
            if os.stat(os.path.join(dest, f.path)).st_size != f.size:
                return False
        except OSError:
            return False
    return True


def _manifest_bytes(mirror_dir: str, url_dir: str, peers: list[str]) -> bytes:
    with contextlib.suppress(OSError):
        with open(os.path.join(mirror_dir, MANIFEST), "rb") as handle:
            return handle.read()
    url = URL_PREFIX + urllib.parse.quote(f"{url_dir}/{MANIFEST}")
    for addr in peers:
        body = _get(addr, url)
        if body:
            return body
    raise Unavailable(f"no manifest for {url_dir} on this node or any peer")


def gather_weights(mirror_dir: str, rel: str, dest: str,
                   peers: list[str] | None = None) -> GatherStats:
    """Assemble the weight set ``<source root>/<rel>`` (local copy *mirror_dir*) at *dest*.

    *rel* is the set's path under the image source root, e.g.
    ``GLM-5.3/weight/c65f56541db7``. Holds a lock beside *dest* while working,
    so replicas of one pod gather once and share the result.
    """
    t0 = time.monotonic()
    chunk = _env_number(CHUNK_ENV, DEFAULT_CHUNK, _parse_bytes)
    chunk = max(_ALIGN, -(-chunk // _ALIGN) * _ALIGN)
    threads = int(_env_number(THREADS_ENV, DEFAULT_THREADS))
    deadline = t0 + float(_env_number(DEADLINE_ENV, DEFAULT_DEADLINE_S, float))
    direct = os.environ.get(DIRECT_ENV, "").strip() != "0" and hasattr(os, "O_DIRECT")
    verify = (os.environ.get(VERIFY_ENV, "").strip().lower() or "size") == "sha256"
    if peers is None:
        peers = resolve_peers(os.environ.get(SERVICE_ENV, "").strip() or DEFAULT_SERVICE)

    os.makedirs(os.path.dirname(dest), exist_ok=True)
    lock_fd = os.open(dest + ".lock", os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        raw = _manifest_bytes(mirror_dir, rel, peers)
        try:
            files, digest = parse_manifest(raw)
        except ValueError as exc:
            raise Unavailable(f"manifest of {rel} is unusable: {exc}") from exc
        total = sum(f.size for f in files)
        if _reusable(dest, digest, files):
            return GatherStats(len(files), total, 0, 0, len(peers), 0, 0, 0, direct, True,
                               time.monotonic() - t0)

        local = local_vouched(mirror_dir, files, digest)
        held = {a: paths for a, (d, paths) in poke(peers, f"{DAEMON_ROOT}/{rel}").items()
                if d == digest}
        holders = {f.path: sorted(a for a, paths in held.items() if f.path in paths)
                   for f in files if f.path not in local and f.size}
        missing = sorted(p for p, addrs in holders.items() if not addrs)
        if missing:
            raise Unavailable(
                f"{len(missing)} file(s) of {rel} are on no reachable daemon "
                f"({len(held)}/{len(peers)} hold it), e.g. {missing[0]}")

        incoming = dest + ".incoming"
        shutil.rmtree(incoming, ignore_errors=True)
        shutil.rmtree(dest, ignore_errors=True)
        for f in files:
            _preallocate(os.path.join(incoming, f.path), f.size)
        ranges, _ = plan_ranges([f for f in files if f.path in holders], holders, chunk)

        work: queue.Queue = queue.Queue()
        for f in sorted((f for f in files if f.path in local), key=lambda f: -f.size):
            work.put(("local", f))
        for r in ranges:
            work.put(("peer", r))
        lock = threading.Lock()
        counts = {"peer": 0, "local": 0}
        failed_peers: dict[str, str] = {}
        errors: list[BaseException] = []
        url_base = URL_PREFIX + urllib.parse.quote(rel)

        def fetch(r: _Range, buf: memoryview) -> None:
            url = f"{url_base}/{urllib.parse.quote(r.file.path)}"
            out = os.path.join(incoming, r.file.path)
            last = ""
            for attempt in range(_ROUNDS):
                for addr in r.holders:
                    if time.monotonic() > deadline:
                        raise Unavailable(f"gathering {rel} passed its deadline")
                    try:
                        _fetch(addr, url, out, r, buf, direct)
                        return
                    except _PeerFailed as exc:
                        last = f"{addr}: {exc}"
                        with lock:
                            first = addr not in failed_peers
                            failed_peers.setdefault(addr, str(exc))
                        if first:
                            logger.warning("semi_p: weight-gather peer %s failed %s [%d, %d): "
                                           "%s; trying other holders", addr, r.file.path,
                                           r.start, r.end, exc)
                time.sleep(_RETRY_S * (attempt + 1))
            raise Unavailable(f"no holder delivered {r.file.path} "
                              f"[{r.start}, {r.end}) of {rel} (last {last})")

        def worker() -> None:
            buf = memoryview(mmap.mmap(-1, _BUF_BYTES))
            while not errors:
                try:
                    kind, item = work.get_nowait()
                except queue.Empty:
                    return
                try:
                    if kind == "local":
                        _copy_local(os.path.join(mirror_dir, item.path),
                                    os.path.join(incoming, item.path), item.size, buf, direct)
                        n = item.size
                    else:
                        fetch(item, buf)
                        n = item.end - item.start
                    with lock:
                        counts[kind] += n
                except BaseException as exc:  # noqa: BLE001 - reported below
                    with lock:
                        errors.append(exc)
                    return

        flows = max(1, min(threads, work.qsize()))
        pool = [threading.Thread(target=worker, name=f"semip-wgather-{i}", daemon=True)
                for i in range(flows)]
        for t in pool:
            t.start()
        for t in pool:
            t.join()
        if errors:
            shutil.rmtree(incoming, ignore_errors=True)
            if isinstance(errors[0], Unavailable):
                raise errors[0]
            raise RuntimeError(f"gathering {rel} failed: {errors[0]}") from errors[0]
        if counts["peer"] + counts["local"] != total:
            raise RuntimeError(f"gathered {counts['peer'] + counts['local']} of "
                               f"{total} bytes of {rel}")
        for f in files:
            got = os.stat(os.path.join(incoming, f.path)).st_size
            if got != f.size:
                raise RuntimeError(f"{f.path} is {got} bytes, the manifest says {f.size}")
        if verify:
            with concurrent.futures.ThreadPoolExecutor(
                    max_workers=threads, thread_name_prefix="semip-wverify") as pool_:
                bad = [f.path for f, h in zip(files, pool_.map(
                    lambda f: _sha256(os.path.join(incoming, f.path)), files)) if h != f.sha256]
            if bad:
                shutil.rmtree(incoming, ignore_errors=True)
                raise RuntimeError(f"{len(bad)} gathered file(s) of {rel} fail their "
                                   f"manifest sha256, e.g. {bad[0]}")
        with open(os.path.join(incoming, MANIFEST), "wb") as handle:
            handle.write(raw)
        with open(os.path.join(incoming, GATHERED_MARKER), "w") as handle:
            json.dump({"manifest_digest": digest, "gathered_at": time.time(),
                       "peer_bytes": counts["peer"], "local_bytes": counts["local"]}, handle)
        os.replace(incoming, dest)
        return GatherStats(len(files), total, counts["peer"], counts["local"], len(peers),
                           len(held), len(failed_peers), flows, direct, False,
                           time.monotonic() - t0)
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)
