# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CPU tests for the universal-checkpoint DP resize helpers, without torch.distributed (a single rank)."""

from __future__ import annotations

import fcntl
import os
import re
import socket
import subprocess
import sys
import textwrap
import time
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from arctic_platform.common.utils import universal_checkpoint as uc
from arctic_platform.common.utils import universal_staging
from arctic_platform.testing_utils import TestCasePlus
from arctic_platform.testing_utils import require_deepspeed
from arctic_platform.testing_utils import torch_assert_equal

TAG = "global_step3"


def _write_checkpoint(tag_dir: Path, *, dp: int, shards: list[int] | None = None, **state) -> None:
    import torch

    tag_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"dp_world_size": dp, "mp_world_size": 1, **state}, tag_dir / "mp_rank_00_model_states.pt")
    for rank in range(dp) if shards is None else shards:
        (tag_dir / f"bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt").write_bytes(b"")
    (tag_dir.parent / "latest").write_text(tag_dir.name, encoding="utf-8")


_EXPERTS = "layers.0.mlp.experts"
_EXPERT_SHAPES = {"w1": (2, 3, 4), "w2": (2, 4, 3), "w3": (2, 3, 4)}


def _expert_shard_paths(tag_dir: Path) -> list[str]:
    return [str(tag_dir / f"experts_ep_rank_{rank:03d}.pt") for rank in range(2)]


def _write_expert_parallel_checkpoint(
    tag_dir: Path, dp: int = 2, edp_groups=None, num_layers: int = 1, dtype=None
) -> dict:
    """A DP ``dp`` x EP 2 checkpoint with ``num_layers`` MoE layers of two local experts per rank, in ``dtype``
    (default float32); returns each EP rank's expert tensors.

    ``edp_groups`` defaults to DeepSpeed's expert-data-parallel groups, EP rank r's replicas being ranks r, r + 2, ...
    """
    import torch

    from arctic_platform.common.utils import expert_parallel_checkpoint as epc

    names = {
        f"layers.{layer}.mlp.experts.{w}": shape for layer in range(num_layers) for w, shape in _EXPERT_SHAPES.items()
    }
    param_shapes = [{"dense.weight": (4, 4)}, names]
    _write_checkpoint(tag_dir, dp=dp, param_shapes=param_shapes, module={"dense.weight": torch.zeros(4, 4)})
    if edp_groups is None:
        edp_groups = [list(range(r, dp, 2)) for r in range(2)]
    epc._write_expert_layout(str(tag_dir), epc.expert_layout(2, edp_groups), rank=0)
    shards = {}
    for rank, path in enumerate(_expert_shard_paths(tag_dir)):
        shards[rank] = {
            f"layers.{layer}.mlp.experts.{w}": (
                (
                    torch.arange(torch.Size(shape).numel(), dtype=torch.float32).view(shape)
                    + 100 * rank
                    + 1000 * layer
                ).to(dtype or torch.float32)
            )
            for layer in range(num_layers)
            for w, shape in _EXPERT_SHAPES.items()
        }
        torch.save(shards[rank], path)
    return shards


# Stand-ins for the staging CLI, given its arguments after any of their own.
_STUB_STAGE_CLI = """
    from unittest import mock

    from arctic_platform.common.utils import universal_staging

    def stage(src, staging, shards):
        return [{"src": src, "staging": staging, "shards": shards}], {"files": 0}

    with mock.patch.object(universal_staging, "stage", stage):
        universal_staging.main()
"""
_INELIGIBLE_STAGE_CLI = """
    from unittest import mock

    from arctic_platform.common.utils import universal_staging

    def stage(src, staging, shards):
        raise universal_staging.NotEligible("a shard is a view")

    with mock.patch.object(universal_staging, "stage", stage):
        universal_staging.main()
"""
_FAILING_STAGE_CLI = """
    import os, sys

    os.makedirs(sys.argv[sys.argv.index("--staging") + 1])  # what a worker that died halfway leaves behind
    print("io_queue_init failed")
    sys.exit(1)
"""
_RESULTLESS_STAGE_CLI = """
    import os, sys

    os.makedirs(sys.argv[sys.argv.index("--staging") + 1])
    if sys.argv[1] == "garbled":
        with open(sys.argv[sys.argv.index("--result") + 1], "w") as f:
            f.write("{")
"""
_STUCK_STAGE_CLI = """
    import os, sys, time

    worker = os.fork()
    if worker == 0:
        time.sleep(600)
        os._exit(0)
    with open(sys.argv[1], "w") as f:
        f.write(str(worker))
    os.makedirs(sys.argv[sys.argv.index("--staging") + 1])
    time.sleep(600)
"""
_SLOW_STAGE_CLI = """
    import os, sys, time

    staging = sys.argv[sys.argv.index("--staging") + 1]
    os.makedirs(staging)
    chunks, chunk = int(sys.argv[1]), 256 << 10
    with open(os.path.join(staging, "mp_rank_00_model_states.pt"), "wb") as f:
        f.truncate(chunks * chunk)  # sized up front, as FastFileWriter does
        for i in range(chunks):
            time.sleep(0.25)
            f.write(b"x" * chunk)
            f.flush()
            os.fsync(f.fileno())
    print("staged slowly")
    sys.exit(1)
"""
_ORPHANED_WORKER = """
    import os, sys, time

    from arctic_platform.common.utils import universal_staging

    parent = os.getpid()
    worker = os.fork()
    if worker == 0:
        universal_staging._die_with_parent(parent)
        time.sleep(600)
        os._exit(0)
    print(worker, flush=True)
    time.sleep(1)
"""


class _PlainAio:
    """``universal_staging._Aio`` with plain reads and ``torch.save``, for a machine without DeepNVMe."""

    files = 0

    def read_ranges(self, path, ranges):
        import numpy as np

        with open(path, "rb") as f:
            return [
                np.frombuffer(os.pread(f.fileno(), size, offset), dtype=np.uint8).copy() for offset, size in ranges
            ]

    def save(self, obj, path, src_path=None):
        import torch

        torch.save(obj, path)
        self.files += 1


def _staging_cli_runs(env: dict, script: str, *args: str):
    """Make ``stage_in_subprocess`` run ``script`` with ``args`` and the staging CLI's arguments, in ``env``."""
    popen = subprocess.Popen

    def run(cmd, **kwargs):
        return popen([sys.executable, "-c", textwrap.dedent(script), *args, *cmd[3:]], env=env, **kwargs)

    return mock.patch.object(universal_staging.subprocess, "Popen", side_effect=run)


def _running(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (FileNotFoundError, ProcessLookupError):  # the latter while the process is being torn down
        return False


def _die(task):
    os._exit(1)


class _FakeEngine:
    """Records each ``load_checkpoint`` call with the universal flag it saw."""

    def __init__(self, dp: int, stage: int = 2, mpu=None, params: dict | None = None, node_local: bool = False):
        self.seq_dp_world_size = dp
        self.mpu = mpu
        self.module = SimpleNamespace(named_parameters=lambda: iter((params or {}).items()))
        self._stage = stage
        self._node_local = node_local
        self._config = SimpleNamespace(load_universal_checkpoint=False)
        self.loads: list[tuple[str, str | None, bool, dict]] = []

    def zero_optimization_stage(self) -> int:
        return self._stage

    def use_node_local_storage(self) -> bool:
        return self._node_local

    def load_checkpoint(self, load_dir, tag=None, **kwargs):
        self.loads.append((load_dir, tag, self._config.load_universal_checkpoint, kwargs))
        return os.path.join(load_dir, str(tag)), {}


_DEFAULT_TIMEOUT_S = 2
_CONVERSION_S = 3 * _DEFAULT_TIMEOUT_S


def _slow_conversion_worker(rank: int, world_size: int, init_method: str, root: str) -> None:
    """One rank of a gloo job whose rank 0 converts for longer than the default process-group timeout."""
    import time
    from datetime import timedelta

    import torch.distributed as dist

    def slow_convert(src, out, **kwargs):
        time.sleep(_CONVERSION_S)
        Path(out).mkdir(parents=True)

    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=_DEFAULT_TIMEOUT_S),
    )
    uc.convert_to_universal = slow_convert
    try:
        engine = _FakeEngine(dp=world_size)
        uc.load_checkpoint_with_dp_resize(engine, root, conversion_timeout_s=60)
        assert [universal for _dir, _tag, universal, _kwargs in engine.loads] == [True]
    finally:
        dist.destroy_process_group()


@require_deepspeed
class TestCheckpointInspection(TestCasePlus):
    def test_shard_ranks_match_bf16_and_fp32_names_and_paths(self):
        names = [
            "bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt",
            "global_step3/zero_pp_rank_2_mp_rank_00_optim_states.pt",
            "fp16_zero_pp_rank_3_mp_rank_00_optim_states.pt",
            "mp_rank_00_model_states.pt",
            "bf16_zero_pp_rank_1_mp_rank_00_optim_states.pt.tmp",
        ]
        self.assertEqual(uc.optimizer_shard_ranks(names), {0, 2, 3})

    def test_saved_dp_and_latest_tag(self):
        root = Path(self.get_auto_remove_tmp_dir())
        self.assertIsNone(uc.latest_tag(str(root)))
        self.assertIsNone(uc.saved_dp_world_size(str(root / TAG)))
        _write_checkpoint(root / TAG, dp=4)
        self.assertEqual(uc.latest_tag(str(root)), TAG)
        self.assertEqual(uc.saved_dp_world_size(str(root / TAG)), 4)

    def test_saved_dp_from_a_listing_needs_every_rank(self):
        listing = [f"{TAG}/bf16_zero_pp_rank_{r}_mp_rank_00_optim_states.pt" for r in range(4)]
        self.assertEqual(uc.saved_dp_from_files(listing + [f"{TAG}/mp_rank_00_model_states.pt"]), 4)
        self.assertIsNone(uc.saved_dp_from_files([f"{TAG}/mp_rank_00_model_states.pt"]))
        # A listing with gaps would read as a smaller DP size and skip a conversion it needs.
        with self.assertRaisesRegex(RuntimeError, r"lack DP rank\(s\) \[1\]"):
            uc.saved_dp_from_files([listing[0], listing[2]])

    def test_resize_rules(self):
        self.assertTrue(uc.resize_needed(4, 2))
        self.assertFalse(uc.resize_needed(4, 4))
        self.assertFalse(uc.resize_needed(None, 2))
        self.assertEqual(uc.checkpoint_copy_key(False), "")
        self.assertEqual(uc.checkpoint_copy_key(True), socket.gethostname())
        # Ranks placed on hosts out of order: each copy's leader is its lowest rank.
        keys = ["b", "a", "b", "a"]
        self.assertEqual([r for r in range(4) if uc.is_copy_leader(keys, r)], [0, 1])
        self.assertEqual([r for r in range(4) if uc.is_copy_leader([""] * 4, r)], [0])

    def test_partial_checkpoint_is_refused(self):
        root = Path(self.get_auto_remove_tmp_dir())
        _write_checkpoint(root / TAG, dp=4, shards=[0, 1])
        with self.assertRaisesRegex(uc.IncompleteCheckpointError, r"lacks the optimizer shards of rank\(s\) \[2, 3\]"):
            uc.require_complete_checkpoint(str(root / TAG))
        _write_checkpoint(root / TAG, dp=4)
        self.assertEqual(uc.require_complete_checkpoint(str(root / TAG)), 4)

    def test_extra_optimizer_shards_are_refused(self):
        # A DP 2 save into a tag directory that a DP 4 save used: the converter would infer DP 4 from the files.
        root = Path(self.get_auto_remove_tmp_dir())
        _write_checkpoint(root / TAG, dp=4)
        _write_checkpoint(root / TAG, dp=2)
        with self.assertRaisesRegex(
            RuntimeError, r"saved at DP size 2 but also holds optimizer shards of rank\(s\) \[2, 3\]"
        ):
            uc.require_complete_checkpoint(str(root / TAG))

    def test_shards_of_saves_with_different_precisions_are_refused(self):
        # A bf16 save into a tag directory that an fp32 (or fp16) save used: every DP rank has a shard, but the
        # converter reads the first prefix it finds, the other save's.
        for stale, read in (("zero_pp_rank_", r"zero_pp_rank_\*"), ("fp16_zero_pp_rank_", r"fp16_zero_pp_rank_\*")):
            with self.subTest(stale=stale):
                root = Path(self.get_auto_remove_tmp_dir())
                _write_checkpoint(root / TAG, dp=2)
                (root / TAG / f"{stale}0_mp_rank_00_optim_states.pt").write_bytes(b"")
                with self.assertRaisesRegex(
                    RuntimeError,
                    rf"different precisions: \['bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt', "
                    rf"'bf16_zero_pp_rank_1_mp_rank_00_optim_states.pt', '{stale}0_mp_rank_00_optim_states.pt'\]"
                    rf"\. The converter would read only the {read} files",
                ):
                    uc.require_complete_checkpoint(str(root / TAG))

    def test_more_than_one_shard_for_a_dp_rank_is_refused(self):
        root = Path(self.get_auto_remove_tmp_dir())
        _write_checkpoint(root / TAG, dp=2)
        (root / TAG / "bf16_zero_pp_rank_1_mp_rank_01_optim_states.pt").write_bytes(b"")
        with self.assertRaisesRegex(
            RuntimeError,
            r"more than one optimizer shard for a DP rank: \['bf16_zero_pp_rank_1_mp_rank_00_optim_states.pt', "
            r"'bf16_zero_pp_rank_1_mp_rank_01_optim_states.pt'\]",
        ):
            uc.require_complete_checkpoint(str(root / TAG))


@require_deepspeed
class TestConversion(TestCasePlus):
    def _run_capturing(self, returncode: int = 0, stderr: str = ""):
        calls = []

        def fake_run(cmd, env):
            calls.append(cmd)
            return returncode, f"out\n{stderr}", []

        self.addCleanup(setattr, uc, "_run_converter", uc._run_converter)
        uc._run_converter = fake_run
        return calls

    def test_missing_info_injected_only_without_model_parallelism(self):
        from deepspeed.checkpoint.constants import CHECKPOINT_PARALLEL_DIMS

        root = Path(self.get_auto_remove_tmp_dir())
        calls = self._run_capturing()
        _write_checkpoint(root / "dense", dp=2)
        _write_checkpoint(root / "tp", dp=2, mp_world_size=2)
        _write_checkpoint(root / "pp", dp=2, **{CHECKPOINT_PARALLEL_DIMS: {"pp_degree": 2, "tp_degree": 1}})
        for name in ("dense", "tp", "pp"):
            uc.convert_to_universal(str(root / name), str(root / "out" / name))
        injected = ["--inject_missing_state" in cmd for cmd in calls]
        self.assertEqual(injected, [True, False, False])
        self.assertEqual(calls[0][1:3], ["-m", "deepspeed.checkpoint.ds_to_universal"])

    def test_converter_failure_carries_its_output(self):
        root = Path(self.get_auto_remove_tmp_dir())
        self._run_capturing(returncode=3, stderr="AssertionError: boom")
        _write_checkpoint(root / TAG, dp=2)
        with self.assertRaisesRegex(RuntimeError, r"(?s)exit 3.*AssertionError: boom"):
            uc.convert_to_universal(str(root / TAG), str(root / "out"))

    def _convert_with(
        self,
        *,
        cpus: int,
        memory: int | None,
        dp: int = 4,
        shard_bytes: int = 0,
        extract_workers: int | None = None,
        merge_workers: int | None = None,
        **state,
    ):
        root = Path(self.get_auto_remove_tmp_dir())
        _write_checkpoint(root / TAG, dp=dp, **state)
        for shard in (root / TAG).glob("*_optim_states.pt"):
            shard.write_bytes(b"\0" * shard_bytes)
        runs = []

        def fake_run(cmd, env):
            runs.append((cmd, env))
            return 0, "", []

        for name, value in (("_usable_cpus", lambda: cpus), ("_available_memory_bytes", lambda: memory)):
            self.addCleanup(setattr, uc, name, getattr(uc, name))
            setattr(uc, name, value)
        self.addCleanup(setattr, uc, "_run_converter", uc._run_converter)
        uc._run_converter = fake_run
        with mock.patch.dict(os.environ, {"OMP_NUM_THREADS": "1"}):
            uc.convert_to_universal(
                str(root / TAG), str(root / "out"), extract_workers=extract_workers, merge_workers=merge_workers
            )
        ((cmd, env),) = runs
        extract = int(cmd[cmd.index("--num_extract_workers") + 1])
        merge = int(cmd[cmd.index("--num_merge_workers") + 1])
        return extract, merge, int(env["OMP_NUM_THREADS"])

    def test_converter_uses_the_cpus_of_a_single_threaded_job(self):
        extract, merge, threads = self._convert_with(cpus=64, memory=None)
        self.assertEqual(extract, 4)
        self.assertGreater(merge, 2)
        self.assertGreater(threads, 1)
        self.assertLessEqual(max(extract, merge) * threads, 64)

    def test_converter_fits_extract_workers_in_host_memory(self):
        extract, _, _ = self._convert_with(cpus=64, memory=5000, shard_bytes=1000)
        self.assertEqual(extract, 2)
        extract, merge, threads = self._convert_with(cpus=1, memory=None)
        self.assertEqual((extract, merge, threads), (1, 1, 1))

    def test_converter_fits_merge_workers_in_host_memory(self):
        # The largest parameter has 1000 elements, so each merge worker needs 16 kB.
        param_shapes = [{"a": (10, 100), "b": (7,)}]
        _, merge, threads = self._convert_with(cpus=64, memory=3 * 16_000 + 1, param_shapes=param_shapes)
        self.assertEqual((merge, threads), (3, 16))
        _, merge, _ = self._convert_with(cpus=64, memory=100, param_shapes=param_shapes)
        self.assertEqual(merge, 1)

    def test_converter_worker_counts_can_be_fixed(self):
        param_shapes = [{"a": (10, 100), "b": (7,)}]
        # Memory allows 3 merge workers and 2 extract workers; fixed counts ignore that bound and set the threads.
        kwargs = dict(cpus=64, memory=3 * 16_000 + 1, shard_bytes=1000, param_shapes=param_shapes)
        self.assertEqual(self._convert_with(**kwargs)[:2], (4, 3))
        self.assertEqual(self._convert_with(merge_workers=8, **kwargs), (4, 8, 8))
        self.assertEqual(self._convert_with(extract_workers=1, merge_workers=4, **kwargs), (1, 4, 16))
        self.assertEqual(self._convert_with(extract_workers=1, **kwargs)[:2], (1, 3))

    def test_fixed_extract_workers_are_capped_at_the_shard_count(self):
        # One extract worker per optimizer shard: the other four would be idle and halve the threads.
        with self.assertLogs(uc.logger, "INFO") as logs:
            counts = self._convert_with(cpus=64, memory=None, dp=4, extract_workers=8, merge_workers=2)
        self.assertEqual(counts, (4, 2, 16))
        self.assertEqual(sum("extract_workers=8 is more than the 4 optimizer shard(s)" in m for m in logs.output), 1)
        with self.assertLogs(uc.logger, "INFO") as logs:
            self.assertEqual(self._convert_with(cpus=64, memory=None, dp=4, extract_workers=4)[0], 4)
        self.assertFalse(any("is more than" in m for m in logs.output))

    def _converter_script(self, script: str) -> list[str]:
        return [sys.executable, "-c", textwrap.dedent(script)]

    def test_converter_phases_are_timed_as_they_arrive(self):
        # Unflushed prints: without unbuffered output they would all arrive at the exit, 0.6 s after the start.
        cmd = self._converter_script(
            """
            import time
            print("args")
            time.sleep(0.2)
            print("*** 1. Extracting ZeRO fragments")
            time.sleep(0.4)
            print("*** 2. Merging slices .....")
            print("*** Done!")
            """
        )
        returncode, output, phases = uc._run_converter(cmd, dict(os.environ))
        self.assertEqual(returncode, 0)
        self.assertEqual([name for name, _ in phases], ["1. Extracting ZeRO fragments", "2. Merging slices", "Done!"])
        (_, extract), (_, merge), _ = phases
        self.assertGreaterEqual(extract, 0.2)
        self.assertLess(extract, 0.5)
        self.assertGreaterEqual(merge - extract, 0.3)  # the child sleeps 0.4 s; the two timestamps can differ a little
        self.assertIn("args", output)

    def test_converter_with_a_full_stderr_finishes(self):
        cmd = self._converter_script(
            """
            import sys
            for _ in range(2000):
                sys.stderr.write("x" * 1000 + "\\r")
            print("*** Done!")
            """
        )
        returncode, output, phases = uc._run_converter(cmd, dict(os.environ))
        self.assertEqual((returncode, [name for name, _ in phases]), (0, ["Done!"]))
        self.assertLessEqual(len(output.splitlines()), uc._OUTPUT_TAIL_LINES)

    def test_converter_failure_carries_both_streams(self):
        cmd = self._converter_script(
            """
            import sys
            print("*** 1. Extracting ZeRO fragments")
            sys.stderr.write("AssertionError: boom\\n")
            sys.exit(3)
            """
        )
        returncode, output, _ = uc._run_converter(cmd, dict(os.environ))
        self.assertEqual(returncode, 3)
        self.assertIn("*** 1. Extracting ZeRO fragments", output)
        self.assertIn("AssertionError: boom", output)

    def test_converter_phases_are_logged_apart_from_the_conversion_time(self):
        root = Path(self.get_auto_remove_tmp_dir())
        _write_checkpoint(root / TAG, dp=2)
        phases = [("1. Extracting ZeRO fragments", 1.5), ("2. Merging slices", 4.0), ("Done!", 9.0)]
        with (
            mock.patch.object(uc, "_run_converter", return_value=(0, "", phases)),
            mock.patch.object(uc.time, "monotonic", side_effect=[100.0, 110.0]),
        ):
            with self.assertLogs(uc.logger, "INFO") as logs:
                uc.convert_to_universal(str(root / TAG), str(root / "out"))
        (phase_line,) = [m for m in logs.output if "ds_to_universal phases" in m]
        self.assertIn(
            "setup 1.5s | 1. Extracting ZeRO fragments 2.5s | 2. Merging slices 5.0s | Done! 1.0s", phase_line
        )
        # The qa6 timing scripts read the conversion time and worker counts from the "converted" line alone.
        timed = [m for m in logs.output if re.search(r"in ([\d.]+)s \(([^)]*)\)", m)]
        self.assertEqual(len(timed), 1)
        self.assertRegex(timed[0], r"converted .* in 10\.0s \(\d+ extract, \d+ merge workers, \d+ threads each\)")

    def test_converter_without_phase_markers_logs_no_phases(self):
        root = Path(self.get_auto_remove_tmp_dir())
        _write_checkpoint(root / TAG, dp=2)
        with mock.patch.object(uc, "_run_converter", return_value=(0, "", [])):
            with self.assertLogs(uc.logger, "INFO") as logs:
                uc.convert_to_universal(str(root / TAG), str(root / "out"))
        self.assertFalse(any("phases" in m for m in logs.output))

    def test_expert_weights_count_at_their_consolidated_size(self):
        root = Path(self.get_auto_remove_tmp_dir())
        _write_expert_parallel_checkpoint(root / TAG)
        uc.stage_autoep_input(str(root / TAG), str(root / "staging"), _expert_shard_paths(root / TAG))
        # Each EP rank's w1 is 2 x 3 x 4; consolidated over EP 2 it has 48 elements, more than the 4 x 4 dense weight.
        self.assertEqual(uc._largest_merged_numel(str(root / "staging")), 48)
        self.assertEqual(uc._largest_merged_numel(str(root / TAG)), 24)

    def _fake_cgroup(self, files: dict[str, str], *, cpus: int = 64, mem_available_kb: int | None = None) -> None:
        root = Path(self.get_auto_remove_tmp_dir())
        for name, content in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(content + "\n")
        meminfo = root / "meminfo"
        meminfo.write_text(
            "MemTotal: 1 kB\n" + ("" if mem_available_kb is None else f"MemAvailable: {mem_available_kb} kB\n")
        )
        for name, value in (("_CGROUP_ROOT", str(root)), ("_MEMINFO", str(meminfo))):
            self.addCleanup(setattr, uc, name, getattr(uc, name))
            setattr(uc, name, value)
        patcher = mock.patch.object(uc.os, "sched_getaffinity", lambda pid: set(range(cpus)), create=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_cpus_are_bounded_by_the_cgroup_quota(self):
        for files, expected in [
            ({"cpu.max": "250000 100000"}, 3),
            ({"cpu.max": "max 100000"}, 64),
            ({"cpu/cpu.cfs_quota_us": "150000", "cpu/cpu.cfs_period_us": "100000"}, 2),
            ({"cpu/cpu.cfs_quota_us": "-1", "cpu/cpu.cfs_period_us": "100000"}, 64),
            ({"cpu.max": "50000 100000"}, 1),
            ({}, 64),
        ]:
            with self.subTest(files=files):
                self._fake_cgroup(files)
                self.assertEqual(uc._usable_cpus(), expected)

    def test_cpus_are_bounded_by_a_v1_quota_under_cpu_cpuacct(self):
        # A cgroup v1 host that mounts the CPU controller only as cpu,cpuacct/, without a cpu/ link.
        for files, expected in [
            ({"cpu,cpuacct/cpu.cfs_quota_us": "150000", "cpu,cpuacct/cpu.cfs_period_us": "100000"}, 2),
            ({"cpu,cpuacct/cpu.cfs_quota_us": "-1", "cpu,cpuacct/cpu.cfs_period_us": "100000"}, 64),
        ]:
            with self.subTest(files=files):
                self._fake_cgroup(files)
                self.assertEqual(uc._usable_cpus(), expected)

    def test_memory_is_bounded_by_the_cgroup_headroom(self):
        for files, mem_available_kb, expected in [
            ({"memory.max": "8192", "memory.current": "3072"}, 1000, 5120),
            ({"memory.max": "max", "memory.current": "3072"}, 1000, 1024000),
            ({"memory.max": "8192", "memory.current": "3072"}, None, 5120),
            ({"memory/memory.limit_in_bytes": "8192", "memory/memory.usage_in_bytes": "2048"}, 1000, 6144),
            ({"memory/memory.limit_in_bytes": "9223372036854771712", "memory/memory.usage_in_bytes": "2048"}, 1, 1024),
            ({"memory.max": "4096", "memory.current": "5000"}, 1000, 0),
            ({}, None, None),
        ]:
            with self.subTest(files=files, mem_available_kb=mem_available_kb):
                self._fake_cgroup(files, mem_available_kb=mem_available_kb)
                self.assertEqual(uc._available_memory_bytes(), expected)

    def test_expert_shards_are_staged_as_autoep_input_and_removed(self):
        root = Path(self.get_auto_remove_tmp_dir())
        _write_expert_parallel_checkpoint(root / TAG)
        out = root / "out" / TAG
        staged = []

        def fake_run(cmd, env):
            input_dir = Path(cmd[cmd.index("--input_folder") + 1])
            staged.append((input_dir, sorted(p.name for p in input_dir.iterdir())))
            # A concurrent sweep must not remove the staged input while the converter reads it, however old.
            an_hour_ago = time.time() - 3600
            os.utime(input_dir, (an_hour_ago, an_hour_ago))
            self.assertEqual(uc.remove_stale_universal_copies(str(out.parent), TAG, 60), [])
            return 0, "", []

        self.addCleanup(setattr, uc, "_run_converter", uc._run_converter)
        uc._run_converter = fake_run
        uc.convert_to_universal(str(root / TAG), str(out), expert_shards=_expert_shard_paths(root / TAG))
        ((input_dir, names),) = staged
        self.assertEqual(input_dir, Path(str(out) + ".autoep-input"))
        self.assertIn("layer_0_expert_3_mp_rank_00_model_states.pt", names)
        self.assertIn("bf16_zero_pp_rank_1_mp_rank_00_optim_states.pt", names)
        self.assertEqual(list(out.parent.iterdir()), [])

    def test_universal_load_flips_the_engine_flag_for_one_load(self):
        engine = _FakeEngine(dp=2)
        with uc.universal_load(engine):
            self.assertTrue(engine._config.load_universal_checkpoint)
        self.assertFalse(engine._config.load_universal_checkpoint)


@require_deepspeed
class TestAutoEPStaging(TestCasePlus):
    def test_metadata_describes_each_experts_block(self):
        shapes = {f"layers.{i}.mlp.experts.{w}": s for i in (0, 1) for w, s in _EXPERT_SHAPES.items()}
        layers = uc.autoep_layers_metadata({"dense.weight": (4, 4), **shapes}, list(shapes), ep_size=4)
        self.assertEqual(
            layers,
            [
                {
                    "moe_layer_id": i,
                    "expert_key_prefix": f"layers.{i}.mlp.experts",
                    "num_experts": 8,
                    "num_local_experts": 2,
                    "ep_size": 4,
                }
                for i in (0, 1)
            ],
        )

    def test_metadata_refuses_what_the_converter_cannot_consolidate(self):
        shapes = {f"{_EXPERTS}.{w}": s for w, s in _EXPERT_SHAPES.items()}
        engram = "layers.0.engram.embedding.weight"
        with self.assertRaisesRegex(ValueError, "not an experts.w1/w2/w3 weight"):
            uc.autoep_layers_metadata({**shapes, engram: (8, 4)}, [*shapes, engram], ep_size=2)
        with self.assertRaisesRegex(ValueError, "has no optimizer state"):
            uc.autoep_layers_metadata({}, list(shapes), ep_size=2)
        with self.assertRaisesRegex(ValueError, r"expected \['w1', 'w2', 'w3'\]"):
            uc.autoep_layers_metadata(shapes, list(shapes)[:2], ep_size=2)
        uneven = {**shapes, f"{_EXPERTS}.w3": (3, 3, 4)}
        with self.assertRaisesRegex(ValueError, "disagree on the local expert count"):
            uc.autoep_layers_metadata(uneven, list(uneven), ep_size=2)

    def test_staged_input_matches_autoep_layout(self):
        import torch

        root = Path(self.get_auto_remove_tmp_dir())
        src = root / TAG
        shards = _write_expert_parallel_checkpoint(src)
        staging = root / "staging"
        layers = uc.stage_autoep_input(str(src), str(staging), _expert_shard_paths(src))
        state = torch.load(staging / "mp_rank_00_model_states.pt", weights_only=False)
        self.assertEqual(state["ds_autoep_layers"], layers)
        self.assertEqual(layers[0]["num_experts"], 4)
        self.assertTrue(torch.equal(state["module"]["dense.weight"], torch.zeros(4, 4)))
        for name in ("bf16_zero_pp_rank_0_mp_rank_00_optim_states.pt", "experts_ep_rank_001.pt"):
            self.assertEqual(os.readlink(staging / name), str(src / name))
        for expert in range(4):
            rank, local = divmod(expert, 2)
            saved = torch.load(staging / f"layer_0_expert_{expert}_mp_rank_00_model_states.pt", weights_only=True)
            self.assertEqual(sorted(saved), [f"{_EXPERTS}.{w}.{expert}" for w in ("w1", "w2", "w3")])
            for w in ("w1", "w2", "w3"):
                tensor = saved[f"{_EXPERTS}.{w}.{expert}"]
                self.assertTrue(torch.equal(tensor, shards[rank][f"{_EXPERTS}.{w}"][local]))
                self.assertEqual(tensor.untyped_storage().nbytes(), tensor.numel() * tensor.element_size())

    def test_shards_that_do_not_fit_the_checkpoint_are_refused_before_staging(self):
        import torch

        root = Path(self.get_auto_remove_tmp_dir())
        src = root / TAG
        _write_expert_parallel_checkpoint(src)
        three_experts = {f"{_EXPERTS}.{w}": torch.zeros(3, *shape[1:]) for w, shape in _EXPERT_SHAPES.items()}
        for shard, error in (
            ({f"{_EXPERTS}.w1": torch.zeros(2, 3, 4)}, r"holds \['layers.0.mlp.experts.w2'"),
            (three_experts, "holds 3 experts of layers.0.mlp.experts.w1, expected 2"),
        ):
            torch.save(shard, _expert_shard_paths(src)[1])
            with (
                self.subTest(error=error),
                mock.patch.object(universal_staging, "unavailable_reason", return_value=None),
                mock.patch.object(universal_staging.subprocess, "Popen", side_effect=AssertionError("staged")),
                self.assertRaisesRegex(RuntimeError, error),
            ):
                uc.stage_autoep_input(str(src), str(root / "staging"), _expert_shard_paths(src))
            self.assertFalse((root / "staging").exists())

    def _stage_page_cache(self, root: Path, src: Path) -> tuple[list[dict], Path]:
        """Stage ``src`` the page-cache way, whatever this machine could do."""
        staging = root / "staging-page-cache"
        with mock.patch.object(universal_staging, "stage_in_subprocess", return_value=None):
            layers = uc.stage_autoep_input(str(src), str(staging), _expert_shard_paths(src))
        return layers, staging

    def _assert_same_staging(self, left: Path, right: Path) -> None:
        import torch

        self.assertEqual(sorted(os.listdir(left)), sorted(os.listdir(right)))
        for name in sorted(os.listdir(left)):
            if os.path.islink(left / name):
                self.assertEqual(os.readlink(left / name), os.readlink(right / name))
                continue
            a = torch.load(left / name, weights_only=False)
            b = torch.load(right / name, weights_only=False)
            if name == "mp_rank_00_model_states.pt":
                self.assertEqual(
                    {k: v for k, v in a.items() if k != "module"}, {k: v for k, v in b.items() if k != "module"}
                )
                a, b = a["module"], b["module"]
            self.assertEqual(sorted(a), sorted(b))
            for key in a:
                torch_assert_equal(a[key], b[key], msg=f"{name}: {key}")
                self.assertEqual(a[key].untyped_storage().nbytes(), b[key].untyped_storage().nbytes())

    def test_deepnvme_staging_stages_the_same_files_as_the_page_cache_path(self):
        if not universal_staging.available():
            self.skipTest(
                "needs a DeepSpeed with FastFileWriter.save(source=) and FastFileReader, and the async_io op"
            )
        root = Path(self.get_auto_remove_tmp_dir())
        src = root / TAG
        _write_expert_parallel_checkpoint(src)
        expected_layers, expected = self._stage_page_cache(root, src)
        with self.assertLogs(universal_staging.logger, level="INFO") as logs:
            layers = uc.stage_autoep_input(str(src), str(root / "staging"), _expert_shard_paths(src))
        self.assertIn("with DeepNVMe", logs.output[0])  # the fast path ran, not the fallback
        self.assertEqual(layers, expected_layers)
        self._assert_same_staging(root / "staging", expected)
        self.assertEqual([n for n in os.listdir(root) if n.endswith(".staging-result.json")], [])

    def test_a_failed_deepnvme_staging_falls_back_to_the_page_cache_path(self):
        root = Path(self.get_auto_remove_tmp_dir())
        src = root / TAG
        _write_expert_parallel_checkpoint(src)
        expected_layers, expected = self._stage_page_cache(root, src)
        with (
            mock.patch.object(universal_staging, "unavailable_reason", return_value=None),
            _staging_cli_runs(self.get_env(), _FAILING_STAGE_CLI),
            self.assertLogs(universal_staging.logger, level="WARNING") as logs,
        ):
            layers = uc.stage_autoep_input(str(src), str(root / "staging"), _expert_shard_paths(src))
        self.assertIn("io_queue_init failed", logs.output[0])
        self.assertEqual(layers, expected_layers)
        self._assert_same_staging(root / "staging", expected)

    def test_the_staging_cli_hands_its_result_to_the_caller(self):
        root = Path(self.get_auto_remove_tmp_dir())
        src, staging = root / TAG, root / "staging"
        _write_expert_parallel_checkpoint(src)
        shards = _expert_shard_paths(src)
        with (
            mock.patch.object(universal_staging, "unavailable_reason", return_value=None),
            _staging_cli_runs(self.get_env(), _STUB_STAGE_CLI),
            self.assertLogs(universal_staging.logger, level="INFO"),
        ):
            layers = universal_staging.stage_in_subprocess(str(src), str(staging), shards)
        self.assertEqual(layers, [{"src": str(src), "staging": str(staging), "shards": shards}])
        self.assertEqual(sorted(os.listdir(root)), [TAG, "latest"])

    def test_a_checkpoint_the_staging_cli_cannot_stage_falls_back_quietly(self):
        root = Path(self.get_auto_remove_tmp_dir())
        src, staging = root / TAG, root / "staging"
        _write_expert_parallel_checkpoint(src)
        with (
            mock.patch.object(universal_staging, "unavailable_reason", return_value=None),
            _staging_cli_runs(self.get_env(), _INELIGIBLE_STAGE_CLI),
            self.assertLogs(universal_staging.logger, level="INFO") as logs,
        ):
            layers = universal_staging.stage_in_subprocess(str(src), str(staging), _expert_shard_paths(src))
        self.assertIsNone(layers)
        self.assertEqual([r.levelname for r in logs.records], ["INFO"])
        self.assertIn("a shard is a view", logs.output[0])
        self.assertEqual(sorted(os.listdir(root)), [TAG, "latest"])

    def test_a_staging_cli_that_exits_without_a_result_falls_back(self):
        root = Path(self.get_auto_remove_tmp_dir())
        src = root / TAG
        _write_expert_parallel_checkpoint(src)
        for result, error in (("missing", "FileNotFoundError"), ("garbled", "JSONDecodeError")):
            with (
                self.subTest(result=result),
                mock.patch.object(universal_staging, "unavailable_reason", return_value=None),
                _staging_cli_runs(self.get_env(), _RESULTLESS_STAGE_CLI, result),
                self.assertLogs(universal_staging.logger, level="WARNING") as logs,
            ):
                staged = universal_staging.stage_in_subprocess(
                    str(src), str(root / "staging"), _expert_shard_paths(src)
                )
            self.assertIsNone(staged)
            self.assertIn(error, logs.output[0])
            self.assertEqual(sorted(os.listdir(root)), [TAG, "latest"])

    def test_a_stuck_staging_is_killed_with_its_workers(self):
        root = Path(self.get_auto_remove_tmp_dir())
        src = root / TAG
        _write_expert_parallel_checkpoint(src)
        pid_file = root / "worker.pid"
        with (
            mock.patch.object(universal_staging, "unavailable_reason", return_value=None),
            mock.patch.object(universal_staging, "_STALL_S", 5),
            mock.patch.object(universal_staging, "_POLL_S", 0.1),
            _staging_cli_runs(self.get_env(), _STUCK_STAGE_CLI, str(pid_file)),
            self.assertLogs(universal_staging.logger, level="WARNING") as logs,
        ):
            staged = universal_staging.stage_in_subprocess(str(src), str(root / "staging"), _expert_shard_paths(src))
        self.assertIsNone(staged)
        self.assertIn("no progress for 5s", logs.output[0])
        self.assertFalse((root / "staging").exists())
        self._assert_exits(int(pid_file.read_text(encoding="utf-8")))

    def _assert_exits(self, pid: int) -> None:
        deadline = time.monotonic() + 10
        while _running(pid) and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertFalse(_running(pid))

    def test_a_staging_that_keeps_writing_is_not_stopped(self):
        root = Path(self.get_auto_remove_tmp_dir())
        src = root / TAG
        _write_expert_parallel_checkpoint(src)
        with (
            mock.patch.object(universal_staging, "unavailable_reason", return_value=None),
            mock.patch.object(universal_staging, "_STALL_S", 3),
            mock.patch.object(universal_staging, "_POLL_S", 0.1),
            _staging_cli_runs(
                self.get_env(), _SLOW_STAGE_CLI, "20"
            ),  # 5 s of writes into one file, a chunk every 0.25 s
            self.assertLogs(universal_staging.logger, level="WARNING") as logs,
        ):
            universal_staging.stage_in_subprocess(str(src), str(root / "staging"), _expert_shard_paths(src))
        self.assertIn("exit 1:\nstaged slowly", logs.output[0])

    def test_a_staging_directory_that_cannot_be_removed_is_reported(self):
        root = Path(self.get_auto_remove_tmp_dir())
        (root / "staging").mkdir()
        with (
            mock.patch.object(universal_staging, "_REMOVE_S", 0),
            mock.patch.object(universal_staging.shutil, "rmtree"),
            self.assertRaisesRegex(RuntimeError, "is still there 0s after its DeepNVMe staging was killed"),
        ):
            universal_staging._remove_staging(str(root / "staging"))

    def test_a_staging_process_dies_with_its_parent(self):
        parent = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(_ORPHANED_WORKER)],
            capture_output=True,
            text=True,
            check=True,
            env=self.get_env(),
            timeout=60,  # the orphan holds the pipe open if it outlives its parent
        )
        self._assert_exits(int(parent.stdout))

    def test_staging_without_deepnvme_writes_what_the_page_cache_path_writes(self):
        import torch

        root = Path(self.get_auto_remove_tmp_dir())
        src = root / TAG
        _write_expert_parallel_checkpoint(src, num_layers=2, dtype=torch.bfloat16)
        expected_layers, expected = self._stage_page_cache(root, src)
        aio = _PlainAio()
        with (
            mock.patch.object(universal_staging, "_aio_for_process", return_value=aio),
            mock.patch.object(universal_staging, "_worker_count", return_value=2),  # not the host's memory and slots
        ):
            layers, totals = universal_staging.stage(str(src), str(root / "staging"), _expert_shard_paths(src))
        self.assertEqual(layers, expected_layers)
        self.assertEqual(totals["files"], 2 * 4 + 1)  # two layers of four experts, and the model states
        self._assert_same_staging(root / "staging", expected)

    def test_a_dead_staging_worker_fails_the_stage_instead_of_hanging(self):
        root = Path(self.get_auto_remove_tmp_dir())
        src = root / TAG
        _write_expert_parallel_checkpoint(src)
        main_aio = SimpleNamespace(save=lambda *args, **kwargs: None, files=0)
        with (
            mock.patch.object(universal_staging, "_stage_task", _die),
            mock.patch.object(universal_staging, "_aio_for_process", return_value=main_aio),
            mock.patch.object(universal_staging, "_worker_count", return_value=2),
            self.assertRaises(BrokenProcessPool),
        ):
            universal_staging.stage(str(src), str(root / "staging"), _expert_shard_paths(src))

    def test_staging_workers_fit_in_host_memory_and_async_io_slots(self):
        tasks = [("staging", "shard", "prefix", 0, rank, 2, [("w1", 0, 1 << 30, None, None)]) for rank in range(100)]
        for memory, slots, task_count, workers in (
            (None, None, 100, 48),
            (None, None, 3, 3),
            # (half of 21760 MiB - the main process's 1 GiB) // (1 GiB + 128 MiB) per worker
            (21760 << 20, None, 100, 8),
            (4 << 30, None, 100, "available memory"),
            (None, 65536, 100, 48),
            (None, 10000, 100, 8),  # (10000 - 3456 for the main process) // 768 per worker
            (None, 4224, 100, 1),
            (1 << 20, None, 100, "available memory"),
            (None, 4223, 100, "fs.aio-max-nr"),
        ):
            with (
                self.subTest(memory=memory, slots=slots, task_count=task_count),
                mock.patch.object(uc, "_usable_cpus", return_value=64),
                mock.patch.object(uc, "_available_memory_bytes", return_value=memory),
                mock.patch.object(universal_staging, "_free_aio_slots", return_value=slots),
            ):
                if isinstance(workers, str):
                    with self.assertRaisesRegex(universal_staging.NotEligible, workers):
                        universal_staging._worker_count(tasks[:task_count])
                else:
                    self.assertEqual(universal_staging._worker_count(tasks[:task_count]), workers)

    def test_the_page_cache_path_says_why_deepnvme_was_not_used(self):
        root = Path(self.get_auto_remove_tmp_dir())
        src = root / TAG
        _write_expert_parallel_checkpoint(src)
        with (
            mock.patch.object(universal_staging, "unavailable_reason", return_value="no FastFileReader"),
            self.assertLogs(universal_staging.logger, level="INFO") as logs,
        ):
            staged = universal_staging.stage_in_subprocess(str(src), str(root / "staging"), _expert_shard_paths(src))
        self.assertIsNone(staged)
        self.assertIn("no FastFileReader", logs.output[0])

    def test_shards_that_are_not_standalone_storages_are_staged_through_the_page_cache(self):
        import torch

        if not universal_staging.available():
            self.skipTest(
                "needs a DeepSpeed with FastFileWriter.save(source=) and FastFileReader, and the async_io op"
            )
        root = Path(self.get_auto_remove_tmp_dir())
        src = root / TAG
        shards = _write_expert_parallel_checkpoint(src)
        # Views of a larger storage: torch.save writes the whole storage, so the record is bigger than the tensor.
        wide = {w: torch.cat([shards[0][f"{_EXPERTS}.{w}"]] * 2) for w in _EXPERT_SHAPES}
        torch.save({f"{_EXPERTS}.{w}": wide[w][:2] for w in _EXPERT_SHAPES}, _expert_shard_paths(src)[0])
        expected_layers, expected = self._stage_page_cache(root, src)
        with self.assertLogs(universal_staging.logger, level="INFO") as logs:
            layers = uc.stage_autoep_input(str(src), str(root / "staging"), _expert_shard_paths(src))
        self.assertEqual(len(logs.records), 1)
        self.assertEqual(logs.records[0].levelname, "INFO")
        self.assertIn("not a standalone contiguous storage", logs.output[0])
        self.assertEqual(layers, expected_layers)
        self._assert_same_staging(root / "staging", expected)

    def test_shards_that_are_views_are_refused_before_staging(self):
        import torch

        root = Path(self.get_auto_remove_tmp_dir())
        src = root / TAG
        shards = _write_expert_parallel_checkpoint(src)
        wide = {w: torch.cat([shards[0][f"{_EXPERTS}.{w}"]] * 2) for w in _EXPERT_SHAPES}
        for name, views in (
            ("a slice of a larger storage", {f"{_EXPERTS}.{w}": wide[w][:2] for w in _EXPERT_SHAPES}),
            ("a view at an offset", {f"{_EXPERTS}.{w}": wide[w][2:] for w in _EXPERT_SHAPES}),
        ):
            torch.save(views, _expert_shard_paths(src)[0])
            with (
                self.subTest(name),
                self.assertRaisesRegex(universal_staging.NotEligible, "not a standalone contiguous storage"),
            ):
                universal_staging.stage(str(src), str(root / "staging"), _expert_shard_paths(src))
            self.assertFalse((root / "staging").exists())


@require_deepspeed
class TestResizeSupport(TestCasePlus):
    def test_zero3_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, "ZeRO stages 1 and 2, not stage 3"):
            uc.require_resize_support(_FakeEngine(dp=2, stage=3))

    def test_sequence_parallel_needs_a_deepspeed_that_records_one_replica(self):
        import deepspeed.runtime.engine as ds_engine
        from deepspeed.checkpoint.constants import CHECKPOINT_PARALLEL_DIMS
        from deepspeed.utils.bwc import bwc_pipeline_parallel_world_size
        from deepspeed.utils.bwc import bwc_tensor_model_parallel_world_size

        def reads_tp_from_the_mpu(mpu):
            # What a DeepSpeed without the fix records: the mpu's model-parallel size, which Ulysses sets to the SP size.
            tp, pp = bwc_tensor_model_parallel_world_size(mpu), bwc_pipeline_parallel_world_size(mpu)
            return {CHECKPOINT_PARALLEL_DIMS: {"tp_degree": tp, "pp_degree": pp}}

        def ignores_a_sequence_parallel_mpu(mpu):
            return reads_tp_from_the_mpu(None if hasattr(mpu, "initialize_sequence_parallel") else mpu)

        sp_mpu = SimpleNamespace(initialize_sequence_parallel=lambda size: None)
        patcher = mock.patch.object(ds_engine, "_checkpoint_parallel_metadata", reads_tp_from_the_mpu, create=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.assertFalse(uc.deepspeed_records_sequence_parallel_as_one_replica())
        with self.assertRaisesRegex(RuntimeError, "records the sequence-parallel size as TP"):
            uc.require_resize_support(_FakeEngine(dp=2, mpu=sp_mpu))
        uc.require_resize_support(_FakeEngine(dp=2))
        ds_engine._checkpoint_parallel_metadata = ignores_a_sequence_parallel_mpu
        self.assertTrue(uc.deepspeed_records_sequence_parallel_as_one_replica())
        uc.require_resize_support(_FakeEngine(dp=2, mpu=sp_mpu))
        del ds_engine._checkpoint_parallel_metadata
        self.assertFalse(uc.deepspeed_records_sequence_parallel_as_one_replica())


@require_deepspeed
class TestLoadWithDpResize(TestCasePlus):
    def setUp(self):
        super().setUp()
        self.root = Path(self.get_auto_remove_tmp_dir())
        self.converted = []
        self.expert_shards = []
        self.worker_counts = []

        def fake_convert(src, out, expert_shards=None, extract_workers=None, merge_workers=None):
            self.converted.append((src, out))
            self.expert_shards.append(expert_shards)
            self.worker_counts.append((extract_workers, merge_workers))
            Path(out).mkdir(parents=True)
            (Path(out).parent / "latest_universal").write_text(Path(out).name, encoding="utf-8")

        original = uc.convert_to_universal
        uc.convert_to_universal = fake_convert
        self.addCleanup(setattr, uc, "convert_to_universal", original)

    def test_same_dp_is_a_plain_load(self):
        _write_checkpoint(self.root / TAG, dp=2)
        engine = _FakeEngine(dp=2)
        uc.load_checkpoint_with_dp_resize(engine, str(self.root), load_optimizer_states=False)
        self.assertEqual(engine.loads, [(str(self.root), None, False, {"load_optimizer_states": False})])
        self.assertEqual(self.converted, [])

    def test_other_dp_loads_a_universal_copy_and_removes_it(self):
        _write_checkpoint(self.root / TAG, dp=4)
        engine = _FakeEngine(dp=2)
        load_path, _ = uc.load_checkpoint_with_dp_resize(engine, str(self.root))
        ((src, out),) = self.converted
        out_tag = Path(out).name
        self.assertRegex(out_tag, rf"^{TAG}{uc.UNIVERSAL_TAG_SUFFIX}_[0-9a-f]{{8}}$")
        self.assertEqual((src, out), (str(self.root / TAG), str(self.root / out_tag)))
        self.assertEqual(engine.loads, [(str(self.root), out_tag, True, {})])
        self.assertEqual(load_path, str(self.root / out_tag))
        self.assertFalse(engine._config.load_universal_checkpoint)
        left = sorted(p.name for p in self.root.iterdir())
        self.assertEqual(left, [TAG, "latest"])

    def test_each_load_converts_into_its_own_copy(self):
        # Jobs resizing the same shared checkpoint at once must not write into, or remove, each other's copy.
        _write_checkpoint(self.root / TAG, dp=4)
        uc.load_checkpoint_with_dp_resize(_FakeEngine(dp=2), str(self.root))
        uc.load_checkpoint_with_dp_resize(_FakeEngine(dp=2), str(self.root))
        first, second = (out for _src, out in self.converted)
        self.assertNotEqual(first, second)

    def test_scratch_dir_receives_the_copy(self):
        _write_checkpoint(self.root / TAG, dp=4)
        scratch = self.root / "scratch"
        engine = _FakeEngine(dp=1)
        uc.load_checkpoint_with_dp_resize(engine, str(self.root), TAG, scratch_dir=str(scratch))
        self.assertEqual(Path(self.converted[0][1]).parent, scratch)
        self.assertEqual(list(scratch.iterdir()), [])

    def test_a_failed_load_still_removes_the_copy(self):
        _write_checkpoint(self.root / TAG, dp=4)
        engine = _FakeEngine(dp=2)

        def failing_load(load_dir, tag=None, **kwargs):
            raise OSError("unreadable universal file")

        engine.load_checkpoint = failing_load
        with self.assertRaisesRegex(OSError, "unreadable universal file"):
            uc.load_checkpoint_with_dp_resize(engine, str(self.root))
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), [TAG, "latest"])

    def test_converter_worker_counts_reach_the_conversion(self):
        _write_checkpoint(self.root / TAG, dp=4)
        uc.load_checkpoint_with_dp_resize(_FakeEngine(dp=2), str(self.root))
        uc.load_checkpoint_with_dp_resize(_FakeEngine(dp=2), str(self.root), extract_workers=1, merge_workers=4)
        self.assertEqual(self.worker_counts, [(None, None), (1, 4)])

    def test_a_failed_conversion_removes_its_partial_copy(self):
        _write_checkpoint(self.root / TAG, dp=4)

        def failing_convert(src, out, **kwargs):
            Path(out).mkdir(parents=True)
            raise RuntimeError("ds_to_universal failed")

        uc.convert_to_universal = failing_convert
        engine = _FakeEngine(dp=2)
        with self.assertRaisesRegex(RuntimeError, "ds_to_universal failed"):
            uc.load_checkpoint_with_dp_resize(engine, str(self.root))
        self.assertEqual(engine.loads, [])
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), [TAG, "latest"])

    def test_copies_left_by_a_killed_converter_are_removed_once_stale(self):
        _write_checkpoint(self.root / TAG, dp=4)
        stale = [f"{TAG}{uc.UNIVERSAL_TAG_SUFFIX}_dead0000", f"{TAG}{uc.UNIVERSAL_TAG_SUFFIX}_dead0000.autoep-input"]
        fresh = [f"{TAG}{uc.UNIVERSAL_TAG_SUFFIX}_live0000", f"{TAG}{uc.UNIVERSAL_TAG_SUFFIX}_live0000.autoep-input"]
        other_source = f"global_step30{uc.UNIVERSAL_TAG_SUFFIX}_dead0000"
        for name in stale + fresh + [other_source]:
            (self.root / name / "zero").mkdir(parents=True)
        an_hour_ago = time.time() - 3600
        for name in stale + [other_source, TAG]:
            os.utime(self.root / name, (an_hour_ago, an_hour_ago))
        uc.load_checkpoint_with_dp_resize(_FakeEngine(dp=2), str(self.root), conversion_timeout_s=60)
        left = sorted(p.name for p in self.root.iterdir())
        self.assertEqual(left, sorted([TAG, "latest", other_source] + fresh))

    def _old_copy(self, name: str, *, lock: bool) -> Path:
        path = self.root / name
        (path / "zero").mkdir(parents=True)
        an_hour_ago = time.time() - 3600
        os.utime(path, (an_hour_ago, an_hour_ago))
        if lock:
            Path(uc._copy_lock_path(str(path))).touch()
        return path

    def _hold_lock(self, path: Path) -> None:
        fd = os.open(uc._copy_lock_path(str(path)), os.O_RDWR)
        self.addCleanup(os.close, fd)
        fcntl.flock(fd, fcntl.LOCK_EX)

    def test_a_live_loads_copy_survives_a_sweep_however_old(self):
        # Another load of the same checkpoint into the same directory sweeps while this load still reads its copy,
        # which may be older than the sweep's age cutoff.
        _write_checkpoint(self.root / TAG, dp=4)
        swept = []

        def load_while_another_load_sweeps(load_dir, tag, *, universal, **kwargs):
            copy = Path(load_dir) / tag
            an_hour_ago = time.time() - 3600
            os.utime(copy, (an_hour_ago, an_hour_ago))
            swept.append((uc.remove_stale_universal_copies(load_dir, TAG, 60), copy.is_dir()))

        uc.load_checkpoint_with_dp_resize(_FakeEngine(dp=2), str(self.root), load_fn=load_while_another_load_sweeps)
        self.assertEqual(swept, [([], True)])
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), [TAG, "latest"])

    def test_a_sweep_removes_an_old_copy_only_when_nobody_holds_its_lock(self):
        held = self._old_copy(f"{TAG}{uc.UNIVERSAL_TAG_SUFFIX}_held0000", lock=True)
        free = self._old_copy(f"{TAG}{uc.UNIVERSAL_TAG_SUFFIX}_free0000.autoep-input", lock=True)
        unlocked = self._old_copy(f"{TAG}{uc.UNIVERSAL_TAG_SUFFIX}_unlocked", lock=False)
        fresh = self.root / f"{TAG}{uc.UNIVERSAL_TAG_SUFFIX}_fresh000"
        fresh.mkdir()
        Path(uc._copy_lock_path(str(fresh))).touch()
        self._hold_lock(held)

        removed = uc.remove_stale_universal_copies(str(self.root), TAG, 60)

        self.assertEqual(sorted(removed), sorted([free.name, unlocked.name]))
        self.assertEqual(
            sorted(p.name for p in self.root.iterdir()),
            sorted([held.name, f".{held.name}.lock", fresh.name, f".{fresh.name}.lock"]),
        )

    def test_a_sweep_removes_an_old_lock_file_whose_copy_was_never_written(self):
        an_hour_ago = time.time() - 3600
        dead, live = (self.root / f".{TAG}{uc.UNIVERSAL_TAG_SUFFIX}_{name}.lock" for name in ("dead0000", "live0000"))
        for lock in (dead, live):
            lock.touch()
            os.utime(lock, (an_hour_ago, an_hour_ago))
        self._hold_lock(self.root / f"{TAG}{uc.UNIVERSAL_TAG_SUFFIX}_live0000")

        self.assertEqual(uc.remove_stale_universal_copies(str(self.root), TAG, 60), [dead.name])
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), [live.name])

    def test_sweeping_a_missing_scratch_dir_is_a_no_op(self):
        self.assertEqual(uc.remove_stale_universal_copies(str(self.root / "missing"), TAG, 60), [])

    def test_ranks_wait_for_a_conversion_longer_than_the_default_timeout(self):
        import torch.multiprocessing as mp

        _write_checkpoint(self.root / TAG, dp=4)
        mp.spawn(_slow_conversion_worker, args=(2, (self.root / "rendezvous").as_uri(), str(self.root)), nprocs=2)

    def test_expert_parallel_checkpoint_in_deepspeeds_moe_format_is_refused(self):
        _write_checkpoint(self.root / TAG, dp=4)
        expert = SimpleNamespace(allreduce=False, group_name="ep_size_2")
        engine = _FakeEngine(dp=2, params={f"{_EXPERTS}.w1": expert, "dense.weight": SimpleNamespace()})
        with self.assertRaisesRegex(
            RuntimeError, r"DeepSpeed's MoE checkpoint format.*save_expert_parallel_checkpoint"
        ):
            uc.load_checkpoint_with_dp_resize(engine, str(self.root))
        self.assertEqual((self.converted, engine.loads), ([], []))

    def test_expert_parallel_checkpoint_converts_through_its_expert_files(self):
        from arctic_platform.common.utils import expert_parallel_checkpoint as epc

        tag_dir = self.root / TAG
        _write_expert_parallel_checkpoint(tag_dir)
        expert = SimpleNamespace(allreduce=False, group_name="ep_size_2")
        engine = _FakeEngine(dp=1, params={f"{_EXPERTS}.w1": expert, "dense.weight": SimpleNamespace()})
        original = epc.expert_shard_paths
        epc.expert_shard_paths = lambda engine, src: _expert_shard_paths(Path(src))
        self.addCleanup(setattr, epc, "expert_shard_paths", original)
        loads = []
        uc.load_checkpoint_with_dp_resize(
            engine, str(self.root), load_fn=lambda d, t, *, universal, **kw: loads.append((t, universal, kw))
        )
        self.assertEqual(self.expert_shards, [_expert_shard_paths(tag_dir)])
        ((out_tag, universal, kwargs),) = loads
        self.assertEqual((universal, kwargs), (True, {}))
        self.assertTrue(out_tag.startswith(TAG + uc.UNIVERSAL_TAG_SUFFIX))

    def test_expert_parallel_layout_the_converter_misreads_is_refused(self):
        from arctic_platform.common.utils import expert_parallel_checkpoint as epc

        # Saved at SP 2 x DP 2 on a mesh that strides EP over SP: EP rank 0 is on ranks 0 and 1, but the converter
        # would take its experts' optimizer state from ranks 0 and 2.
        _write_expert_parallel_checkpoint(self.root / TAG, dp=4, edp_groups=[[0, 1], [2, 3]])
        expert = SimpleNamespace(allreduce=False, group_name="ep_size_2")
        engine = _FakeEngine(dp=2, params={f"{_EXPERTS}.w1": expert, "dense.weight": SimpleNamespace()})
        original = epc.expert_shard_paths
        epc.expert_shard_paths = lambda engine, src: _expert_shard_paths(Path(src))
        self.addCleanup(setattr, epc, "expert_shard_paths", original)
        with self.assertRaisesRegex(
            RuntimeError, r"\[\[0, 1\], \[2, 3\]\].*\[\[0, 2\], \[1, 3\]\].*not resizable yet"
        ):
            uc.load_checkpoint_with_dp_resize(engine, str(self.root), load_fn=lambda *a, **kw: None)
        self.assertEqual(self.converted, [])

    def test_load_fn_loads_at_the_saved_and_at_another_dp(self):
        _write_checkpoint(self.root / TAG, dp=2)
        loads = []

        def load_fn(load_dir, tag, *, universal, **kwargs):
            loads.append((load_dir, tag, universal, kwargs))
            return 7

        engine = _FakeEngine(dp=2)
        self.assertEqual(uc.load_checkpoint_with_dp_resize(engine, str(self.root), TAG, load_fn=load_fn, x=1), 7)
        engine = _FakeEngine(dp=1)
        self.assertEqual(uc.load_checkpoint_with_dp_resize(engine, str(self.root), TAG, load_fn=load_fn, x=1), 7)
        (same, resized) = loads
        self.assertEqual(same, (str(self.root), TAG, False, {"x": 1}))
        self.assertEqual((resized[0], resized[2], resized[3]), (str(self.root), True, {"x": 1}))
        self.assertEqual(engine.loads, [])

    def test_a_listing_decides_and_must_match_the_model_states(self):
        # Rank 0's local directory may hold a partial or stale checkpoint; the caller's listing decides.
        _write_checkpoint(self.root / TAG, dp=2)
        uc.load_checkpoint_with_dp_resize(_FakeEngine(dp=2), str(self.root), TAG, saved_dp=2)
        self.assertEqual(self.converted, [])
        with self.assertRaisesRegex(RuntimeError, "saved at DP size 2, but its listing has 4 optimizer shards"):
            uc.load_checkpoint_with_dp_resize(_FakeEngine(dp=2), str(self.root), TAG, saved_dp=4)
        self.assertEqual(self.converted, [])

    def test_peers_raise_the_callers_peer_error(self):
        class PeerFailed(RuntimeError):
            pass

        original = uc._gather
        self.addCleanup(setattr, uc, "_gather", original)
        uc._gather = lambda value, group=None: [value, "OSError('disk full')"]
        with self.assertRaisesRegex(PeerFailed, r"universal checkpoint load failed on rank\(s\) \[1\]"):
            uc._raise_if_any_failed(None, "universal checkpoint load", peer_error=PeerFailed)
        with self.assertRaisesRegex(uc.CheckpointPeerFailed, r"rank\(s\) \[1\]"):
            uc._raise_if_any_failed(None, "universal checkpoint load")
        with self.assertRaisesRegex(OSError, "mine"):
            uc._raise_if_any_failed(OSError("mine"), "universal checkpoint load", peer_error=PeerFailed)

    def test_converter_follows_the_declared_storage(self):
        # Ranks 0-3 on host a, 4-7 on host b; every process sees one GPU, so LOCAL_RANK would be 0 everywhere.
        hosts = ["a"] * 4 + ["b"] * 4
        original_world, original_gather = uc._world, uc._gather
        self.addCleanup(setattr, uc, "_world", original_world)
        self.addCleanup(setattr, uc, "_gather", original_gather)
        uc._gather = lambda value: list(hosts)
        for node_local, converters in ((False, [0]), (True, [0, 4])):
            found = []
            for rank in range(8):
                uc._world = lambda rank=rank: (rank, 8)
                if uc.is_universal_converter(_FakeEngine(dp=8, node_local=node_local)):
                    found.append(rank)
            self.assertEqual(found, converters, node_local)
            # The caller's declaration wins over DeepSpeed's flag.
            found = []
            for rank in range(8):
                uc._world = lambda rank=rank: (rank, 8)
                engine = _FakeEngine(dp=8, node_local=not node_local)
                if uc.is_universal_converter(engine, node_local_storage=node_local):
                    found.append(rank)
            self.assertEqual(found, converters, node_local)

    def test_sequence_parallel_resize_needs_a_checkpoint_recorded_as_one_replica(self):
        from deepspeed.checkpoint.constants import CHECKPOINT_PARALLEL_DIMS

        original = uc.deepspeed_records_sequence_parallel_as_one_replica
        self.addCleanup(setattr, uc, "deepspeed_records_sequence_parallel_as_one_replica", original)
        uc.deepspeed_records_sequence_parallel_as_one_replica = lambda: True
        sp_mpu = SimpleNamespace(initialize_sequence_parallel=lambda size: None)
        # Saved at SP 2 by a DeepSpeed that records the SP size as TP.
        _write_checkpoint(self.root / TAG, dp=4, **{CHECKPOINT_PARALLEL_DIMS: {"tp_degree": 2, "pp_degree": 1}})
        with self.assertRaisesRegex(RuntimeError, r"records parallel dims \{'tp_degree': 2, 'pp_degree': 1\}"):
            uc.load_checkpoint_with_dp_resize(_FakeEngine(dp=2, mpu=sp_mpu), str(self.root))
        self.assertEqual(self.converted, [])
        # Without sequence parallelism the converter, not this check, reads the dims.
        uc.load_checkpoint_with_dp_resize(_FakeEngine(dp=2), str(self.root))
        self.assertEqual(len(self.converted), 1)
        _write_checkpoint(self.root / TAG, dp=4, **{CHECKPOINT_PARALLEL_DIMS: {"tp_degree": 1, "pp_degree": 1}})
        engine = _FakeEngine(dp=2, mpu=sp_mpu)
        uc.load_checkpoint_with_dp_resize(engine, str(self.root))
        self.assertEqual([universal for _dir, _tag, universal, _kwargs in engine.loads], [True])

    def test_a_partial_node_local_copy_says_each_node_needs_the_whole_tag(self):
        # A multi-node job's node-local copy holds only its node's optimizer shards, and only node 0's holds the
        # model states.
        hint = "each node's copy of the checkpoint must hold the whole tag: use shared storage, or replicate the tag"
        _write_checkpoint(self.root / TAG, dp=4, shards=[0, 1])
        for node_local in (True, False):
            with self.subTest(node_local=node_local):
                engine = _FakeEngine(dp=2, node_local=node_local)
                with self.assertRaisesRegex(uc.IncompleteCheckpointError, r"rank\(s\) \[2, 3\]") as raised:
                    uc.load_checkpoint_with_dp_resize(engine, str(self.root))
                self.assertEqual(hint in str(raised.exception), node_local)
                self.assertEqual(engine.loads, [])
        (self.root / TAG / "mp_rank_00_model_states.pt").unlink()
        with self.assertRaisesRegex(uc.IncompleteCheckpointError, f"no mp_rank_00_model_states.pt .*{hint}"):
            uc.require_complete_checkpoint(str(self.root / TAG), node_local_storage=True)

    def test_partial_checkpoint_fails_before_loading(self):
        _write_checkpoint(self.root / TAG, dp=4, shards=[0, 1, 2])
        engine = _FakeEngine(dp=2)
        with self.assertRaisesRegex(RuntimeError, r"rank\(s\) \[3\]"):
            uc.load_checkpoint_with_dp_resize(engine, str(self.root))
        self.assertEqual(engine.loads, [])
