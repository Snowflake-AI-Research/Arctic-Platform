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

# !/usr/bin/env python3
"""Onboard one Arctic Platform config into the fixed correctness harness."""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import inspect
import json
import logging
import math
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextlib import nullcontext
from contextlib import redirect_stderr
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

from arctic_platform.correctness.harness.config import DEFAULT_REFERENCE_CALIBRATION_RUNS
from arctic_platform.correctness.harness.config import reference_calibration_worker_count
from arctic_platform.correctness.harness.config import reference_config_subpath
from arctic_platform.correctness.harness.config import validate_first_two_model_dtype
from arctic_platform.correctness.harness.storage import CORRECTNESS_LOGDIR_ENV
from arctic_platform.correctness.harness.storage import correctness_logdir
from arctic_platform.correctness.harness.storage import correctness_workdir
from arctic_platform.correctness.harness.storage import require_data_fast_path

CALIBRATION_RUNS = DEFAULT_REFERENCE_CALIBRATION_RUNS
# How far above the run-to-run variation the calibrated gate sits. Sixteen calibration runs measure the
# tail imperfectly: on the CPU-offloaded Qwen3.8-27B config a factor of two produced a 2e-03 gate that the
# validation run then exceeded at 2.929e-03, so a factor that only just covers the observed spread does not
# survive the next run. Four keeps that measurement inside the gate with room, and stays far below the
# disagreement a real defect produces -- a dropped microbatch gradient is a fraction of the correct norm,
# not a per-mille difference.
GATE_SAFETY_FACTOR = 4.0

OOM_EXIT = 42


def _stage(phase: str, name: str, detail: str = "") -> None:
    marker = "###" if phase.split()[0].casefold() == "onboarding" else "***"
    print(f"\n{marker} {phase.title()}: {name.title()} {marker}", flush=True)
    if detail:
        print(detail, flush=True)
    print(flush=True)


@contextmanager
def _phase(phase: str, name: str, detail: str = ""):
    from arctic_platform.correctness.harness.report import total_duration

    _stage(phase, name, detail)
    started = time.monotonic()
    try:
        yield
    finally:
        print(f"{phase.title()} run time: {total_duration(time.monotonic() - started)}", flush=True)


class _ConsoleLog:
    def __init__(self, console, log):
        self.console = console
        self.log = log

    def write(self, text):
        self.console.write(text)
        self.log.write(text)
        self.flush()
        return len(text)

    def flush(self):
        self.console.flush()
        self.log.flush()

    def isatty(self):
        return False


def _onboarding_failure(reason: str) -> None:
    heading, separator, details = reason.partition("\n")
    print(f"\n\n!!!!! ONBOARDING FAILED : {heading} !!!!!\n", file=sys.stderr, flush=True)
    if separator:
        print(details, file=sys.stderr, flush=True)
    print(file=sys.stderr, flush=True)


@contextmanager
def _logged_output(path: Path):
    """Retain prints and logger tracebacks before entering any backend context."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as log:
        stdout = _ConsoleLog(sys.stdout, log)
        stderr = _ConsoleLog(sys.stderr, log)
        logger = logging.getLogger()
        previous = logger.handlers[:]
        handler = logging.StreamHandler(stderr)
        logger.handlers = [handler]
        try:
            with redirect_stdout(stdout), redirect_stderr(stderr):
                try:
                    yield
                except BaseException:
                    # The outer boundary reports the exception to the console once.
                    traceback.print_exc(file=log)
                    raise
        finally:
            logger.handlers = previous
            handler.close()


@contextmanager
def _onboarding_test_log(args: argparse.Namespace):
    """Capture each test from preflight onward, including logger tracebacks."""
    directory = getattr(args, "_diagnostics_dir", None)
    if directory is None:
        yield None
        return
    path = directory / "test.log"
    with _logged_output(path):
        print(f"Onboarding log ({args.test_id}): {path}", flush=True)
        yield path


def _failure_log_detail(path: Path | None) -> str:
    if path is None:
        return ""
    return f"\nComplete log: {path}"


def _log_tail(path: Path) -> str:
    """Bound the fallback detail while leaving the full output in the saved log."""
    with path.open("rb") as log:
        log.seek(0, os.SEEK_END)
        log.seek(max(0, log.tell() - 8192))
        return "\n".join(log.read().decode("utf-8", errors="replace").splitlines()[-20:])


def _failure_reason(error: BaseException, path: Path | None) -> str:
    parts = []
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        parts.append(f"{type(error).__name__}: {error}")
        error = error.__cause__ or (None if error.__suppress_context__ else error.__context__)
    reason = "\nCaused by: ".join(parts)
    if path is not None and any(part.startswith("CalledProcessError:") for part in parts):
        reason += f"\nLast onboarding output:\n{_log_tail(path)}"
    return reason + _failure_log_detail(path)


@contextmanager
def _onboarding_test_time(args: argparse.Namespace, test_id: str):
    if not hasattr(args, "_onboarding_times"):
        args._onboarding_times = {}
    started = time.monotonic()
    try:
        yield
    finally:
        args._onboarding_times[test_id] = args._onboarding_times.get(test_id, 0.0) + time.monotonic() - started


def logged_run(args: argparse.Namespace) -> int:
    """Retain diagnostics even when prerequisites or specification loading fail."""
    from arctic_platform.correctness.harness.report import total_duration

    if getattr(args, "probe_layers", None) is not None:
        return run(args)
    started = time.monotonic()
    args._onboarding_times = {}
    previous_root = os.environ.get(CORRECTNESS_LOGDIR_ENV)
    args._resume_root = Path(previous_root or Path.cwd() / "work" / "logs") / "onboarding-state"
    args._diagnostics_dir = correctness_logdir("onboarding-")
    log_path = args._diagnostics_dir / "onboarding.log"
    os.environ[CORRECTNESS_LOGDIR_ENV] = str(args._diagnostics_dir)
    try:
        with log_path.open("w", encoding="utf-8") as log:
            stdout = _ConsoleLog(sys.stdout, log)
            stderr = _ConsoleLog(sys.stderr, log)
            handler = logging.StreamHandler(stderr)
            logger = logging.getLogger()
            previous_handlers = logger.handlers[:]
            logger.handlers = [handler]
            try:
                with redirect_stdout(stdout), redirect_stderr(stderr):
                    print(f"Onboarding log: {log_path}", flush=True)
                    try:
                        return run(args)
                    except Exception as exc:
                        reason = _failure_reason(exc, log_path)
                        traceback.print_exc()
                        timings = "".join(
                            f"\nOnboarding time ({test_id}): {total_duration(elapsed)}\n"
                            for test_id, elapsed in args._onboarding_times.items()
                        )
                        (args._diagnostics_dir / "report.md").write_text(
                            f"# Onboarding Failed\n\nConfig: `{args.config}`\n\n"
                            f"## Reason\n\n{reason}\n{timings}\n"
                            "Complete traceback: [onboarding.log](onboarding.log)\n",
                            encoding="utf-8",
                        )
                        _onboarding_failure(reason)
                        print(f"Report: {args._diagnostics_dir / 'report.md'}", file=sys.stderr, flush=True)
                        return 1
                    except KeyboardInterrupt:
                        traceback.print_exc(file=log)
                        raise
                    except BaseException:
                        traceback.print_exc()
                        raise
                    finally:
                        for test_id, elapsed in args._onboarding_times.items():
                            print(f"Onboarding time ({test_id}): {total_duration(elapsed)}", flush=True)
                        print(f"Total run time: {total_duration(time.monotonic() - started)}", flush=True)
            finally:
                logger.handlers = previous_handlers
                handler.close()
    finally:
        if previous_root is None:
            os.environ.pop(CORRECTNESS_LOGDIR_ENV, None)
        else:
            os.environ[CORRECTNESS_LOGDIR_ENV] = previous_root


def _stream_subprocess(command, *, cwd, env) -> int:
    """Stream child output through the console/log tee, including native-library output."""
    process = subprocess.Popen(
        command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    try:
        for line in process.stdout:
            print(line, end="", flush=True)
        return process.wait()
    except BaseException:
        process.kill()
        process.wait()
        raise
    finally:
        process.stdout.close()


def _configure_fixture_target(args: argparse.Namespace, config, selection: list[str]) -> None:
    from arctic_platform.correctness.harness.execution import _configure_e2e_model

    _configure_e2e_model(args, config, selection)
    if getattr(args, "backend", None) == "cortex-training":
        args.backend = "cortex"
    if (
        getattr(args, "prepare_references", False)
        or getattr(args, "probe_layers", None) is not None
        or getattr(args, "backend", "onprem") not in {"cortex", "cortex-training"}
        or (config.is_rl and getattr(args, "test_id", None) != "checkpoint-resume-loss")
        or not (
            set(selection).intersection((*CALIBRATED_TEST_IDS, "checkpoint-resume-loss"))
            or (getattr(args, "local_gateway_full_model", False) and selection == ["e2e-sft-train-validate"])
        )
    ):
        return
    from arctic_platform.correctness.harness.execution import _client_backend
    from arctic_platform.correctness.harness.gateway import require_local_cortex_gateway

    configured = any(
        getattr(args, name, None) or os.environ.get(f"ARCTIC_CORTEX_{name.upper()}") for name in ("base_url", "host")
    )
    if not configured:
        args._automatic_cortex_gateway = True
        # This URL is only a configuration placeholder; validation supplies the owned server's port.
        args.base_url = "http://127.0.0.1:1"
    try:
        require_local_cortex_gateway(_client_backend(args))
    except ValueError as exc:
        raise ValueError(
            "Local model onboarding requires an unauthenticated HTTP loopback Cortex-training gateway. "
            "Remove hosted ARCTIC_CORTEX_HOST/PAT settings to use the automatically managed local gateway, "
            "or pass --base-url for an existing local gateway. Hosted local-model onboarding is unsupported."
        ) from exc
    if args.test_id in (*CALIBRATED_TEST_IDS, "checkpoint-resume-loss"):
        args.local_cortex_fixture = True
    if args.test_id == "checkpoint-resume-loss":
        args._automatic_checkpoint_bridge = True


def _checkpoint_placement(args: argparse.Namespace, config):
    """Use the regression's explicit placement without mutating the reviewed config."""
    width = getattr(args, "checkpoint_training_gpus", None)
    if width is None:
        return config
    if type(width) is not int or width < 1:
        raise ValueError("--checkpoint-training-gpus must be a positive integer")
    if (
        args.test_id != "checkpoint-resume-loss"
        or config.is_rl
        or getattr(args, "prepare_references", False)
        or getattr(args, "probe_layers", None) is not None
    ):
        raise ValueError("--checkpoint-training-gpus requires supervised checkpoint-resume-loss onboarding")
    pool = getattr(args, "gpu_pool", None) or width
    if width > pool:
        raise ValueError(f"requested checkpoint training width {width} exceeds GPU pool {pool}")
    return config.at_gpu_width(width)


@contextmanager
def _validation_gateway(args: argparse.Namespace):
    """Use the installed DSS gateway, and shut down only the server this command started."""
    if not getattr(args, "_automatic_cortex_gateway", False):
        if getattr(args, "_automatic_checkpoint_bridge", False):
            from arctic_platform.correctness.harness.cortex import local_checkpoint_bridge

            with local_checkpoint_bridge():
                yield None
            return
        yield None
        return
    from arctic_platform.correctness.harness.gateway import local_cortex_gateway

    directory = getattr(args, "_diagnostics_dir", args.output_dir)
    if getattr(args, "_automatic_checkpoint_bridge", False):
        from arctic_platform.correctness.harness.execution import _regression_gateway

        with _regression_gateway(SimpleNamespace(**{**vars(args), "out": directory})) as url:
            yield url
        return
    with local_cortex_gateway(directory, gateway_module="arctic_platform.correctness.harness.gateway") as url:
        yield url


def _checkpoint_file_identity(path: Path | str) -> dict:
    """Rehash small resume artifacts even on filesystems with coarse modification timestamps."""
    with Path(path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        size = os.fstat(stream.fileno()).st_size
    return {"sha256": digest, "size": size}


def _resume_onboarding_timing(tree: ast.Module) -> ast.Module:
    """Normalize only the exact reviewed per-test timing additions."""
    removed = {
        ast.dump(ast.parse(source).body[0])
        for source in (
            """@contextmanager
def _onboarding_test_time(args: argparse.Namespace, test_id: str):
    if not hasattr(args, "_onboarding_times"):
        args._onboarding_times = {}
    started = time.monotonic()
    try:
        yield
    finally:
        args._onboarding_times[test_id] = args._onboarding_times.get(test_id, 0.0) + time.monotonic() - started""",
            "args._onboarding_times = {}",
            """if not hasattr(args, "_onboarding_times"):
    args._onboarding_times = {}""",
            """timings = "".join(
    f"\\nOnboarding time ({test_id}): {total_duration(elapsed)}\\n"
    for test_id, elapsed in args._onboarding_times.items()
)""",
            """for test_id, elapsed in args._onboarding_times.items():
    print(f"Onboarding time ({test_id}): {total_duration(elapsed)}", flush=True)""",
            'results[test_id]["elapsed_seconds"] = args._onboarding_times[test_id]',
            """if "combined reference preparation" in args._onboarding_times:
    lines.extend([
        "Combined reference preparation time: "
        f"{total_duration(args._onboarding_times['combined reference preparation'])}",
        "",
    ])""",
        )
    }
    selection_nodes = {
        ast.dump(ast.parse(source).body[0])
        for source in (
            "selection = args.reference_tests or [args.test_id]",
            'label = selection[0] if len(selection) == 1 else "combined reference preparation"',
        )
    }
    contexts = {
        ast.dump(ast.parse(f"with {source}:\n    pass").body[0].items[0])
        for source in (
            "_onboarding_test_time(args, label)",
            "_onboarding_test_time(args, args.test_id)",
            "_onboarding_test_time(child, test_id)",
            '_onboarding_test_time(args, "combined reference preparation")',
        )
    }
    report_import = ast.dump(
        ast.parse("from arctic_platform.correctness.harness.report import total_duration").body[0]
    )
    failure_report = (
        'f"# Onboarding Failed\\n\\nConfig: `{args.config}`\\n\\n"'
        'f"## Reason\\n\\n{reason}\\n{timings}\\n"'
        '"Complete traceback: [onboarding.log](onboarding.log)\\n"'
    )
    previous_failure_report = (
        'f"# Onboarding Failed\\n\\nConfig: `{args.config}`\\n\\n"'
        'f"## Reason\\n\\n{reason}\\n\\nComplete traceback: [onboarding.log](onboarding.log)\\n"'
    )
    failure_report_node = ast.dump(ast.parse(failure_report, mode="eval").body)
    timing_line = ast.dump(
        ast.parse(
            """(f"Onboarding time: {total_duration(result['elapsed_seconds'])}"
if "elapsed_seconds" in result else "Onboarding time: not run")""",
            mode="eval",
        ).body
    )
    combined_time = ast.dump(
        ast.parse('args._onboarding_times.get("combined reference preparation")', mode="eval").body
    )

    class TimingDisplay(ast.NodeTransformer):
        function = None

        def visit(self, node):
            identity = ast.dump(node)
            if identity in removed or self.function == "run" and identity in selection_nodes:
                return None
            if self.function == "_onboard_configuration" and identity == report_import:
                return None
            if identity == failure_report_node:
                return ast.parse(previous_failure_report, mode="eval").body
            return super().visit(node)

        def visit_FunctionDef(self, node):
            previous = self.function
            self.function = node.name
            node = self.generic_visit(node)
            self.function = previous
            return node

        def visit_With(self, node):
            node = self.generic_visit(node)
            if len(node.items) == 1 and ast.dump(node.items[0]) in contexts:
                return node.body
            return node

        def visit_Dict(self, node):
            for index in range(len(node.keys) - 1, -1, -1):
                if (
                    isinstance(node.keys[index], ast.Constant)
                    and node.keys[index].value == "combined_reference_elapsed_seconds"
                    and ast.dump(node.values[index]) == combined_time
                ):
                    del node.keys[index]
                    del node.values[index]
            return self.generic_visit(node)

        def visit_List(self, node):
            for index in range(len(node.elts) - 2, -1, -1):
                if ast.dump(node.elts[index]) == timing_line and ast.dump(node.elts[index + 1]) == ast.dump(
                    ast.Constant(value="")
                ):
                    del node.elts[index : index + 2]
            return self.generic_visit(node)

    return TimingDisplay().visit(tree)


def _resume_preparation_request(request: dict, root: Path) -> dict:
    """Exclude target transport and reviewed measurement-preserving bookkeeping changes."""
    preparation = {**request, "code": dict(request["code"])}
    preparation["code"].pop("harness/cortex.py", None)
    for relative in ("onboarding/onboard.py", "harness/runner.py"):
        if relative not in preparation["code"]:
            continue
        path = root / relative
        if _checkpoint_file_identity(path) != request["code"][relative]:
            raise ValueError(f"Onboarding source changed while recording retry state: {path}")
        tree = ast.parse(path.read_text())
        if relative == "onboarding/onboard.py":
            tree = _resume_onboarding_timing(tree)
            footer_nodes = {
                ast.dump(ast.parse(source).body[0])
                for source in (
                    "from arctic_platform.correctness.harness.report import duration",
                    "from arctic_platform.correctness.harness.report import total_duration",
                    "started = time.monotonic()",
                    'print(f"Total run time: {duration(time.monotonic() - started)}", flush=True)',
                    'print(f"Total run time: {total_duration(time.monotonic() - started)}", flush=True)',
                )
            }
            for function in tree.body:
                if isinstance(function, ast.FunctionDef) and function.name == "logged_run":
                    for node in ast.walk(function):
                        for field, value in ast.iter_fields(node):
                            if isinstance(value, list) and field in {"body", "orelse", "finalbody"}:
                                setattr(node, field, [item for item in value if ast.dump(item) not in footer_nodes])
            tree.body = [
                node
                for node in tree.body
                if not (isinstance(node, ast.FunctionDef) and node.name.startswith("_resume_"))
                and not (isinstance(node, ast.Import) and [alias.name for alias in node.names] == ["ast"])
            ]
        else:
            # These exact changes affect reuse/logging, not the measured HF recipe or gate.
            progress_context = ast.dump(
                ast.parse(
                    """with tqdm(
                        total=reference_calibration_runs,
                        desc=f"Optimizer calibration {arm.name}",
                        unit="run",
                        file=sys.stdout,
                        dynamic_ncols=True,
                        mininterval=0,
                        miniters=1,
                    ) as progress:
                        pass"""
                )
                .body[0]
                .items[0]
            )
            progress_update = ast.dump(ast.parse("progress.update(1)").body[0])
            progress_import = ast.dump(ast.parse("from tqdm.auto import tqdm").body[0])

            class CalibrationDisplay(ast.NodeTransformer):
                def visit_ImportFrom(self, node):
                    return None if ast.dump(node) == progress_import else node

                def visit_With(self, node):
                    node = self.generic_visit(node)
                    if len(node.items) == 1 and ast.dump(node.items[0]) == progress_context:
                        for child in ast.walk(node):
                            for field, value in ast.iter_fields(child):
                                if isinstance(value, list) and field in {"body", "orelse", "finalbody"}:
                                    setattr(
                                        child, field, [item for item in value if ast.dump(item) != progress_update]
                                    )
                        return node.body
                    return node

            tree = CalibrationDisplay().visit(tree)
            summaries = [
                """print(
                    f"\\n*** Optimizer Norm Summary: {arm.name} ***\\n"
                    f"Reading saved optimizer states from {len(manifests)} completed HF runs.",
                    flush=True,
                )""",
                "summary_started = time.monotonic()",
                """print(
                    f"Optimizer norm summary complete: arm={arm.name}, "
                    f"elapsed={time.monotonic() - summary_started:.1f}s, "
                    f"maximum_pairwise_norm_delta={spread:.9e}\\n",
                    flush=True,
                )""",
            ]
            ignored = {ast.dump(ast.parse(source).body[0]) for source in summaries}
            reuse = ast.dump(ast.parse('stepping and "single-step-optimizer" not in records', mode="eval").body)
            for node in ast.walk(tree):
                if isinstance(node, ast.If) and ast.dump(node.test) == reuse:
                    node.test = ast.Name(id="stepping", ctx=ast.Load())
                for field, value in ast.iter_fields(node):
                    if isinstance(value, list) and field in {"body", "orelse", "finalbody"}:
                        setattr(node, field, [item for item in value if ast.dump(item) not in ignored])
        preparation["code"][relative] = {
            "schema": "onboarding-preparation-ast-v1",
            "sha256": hashlib.sha256(ast.dump(tree).encode()).hexdigest(),
        }
    return preparation


def _resume_setup(args: argparse.Namespace) -> None:
    """Bind retained phase results to this config, options, sources and Python environment."""
    if not hasattr(args, "_resume_root"):
        return
    from arctic_platform.correctness.harness.storage import model_identity

    root = Path(__file__).resolve().parents[1]
    options = {
        name: str(value) if isinstance(value, Path) else value
        for name, value in vars(args).items()
        if not name.startswith("_")
        and name
        not in {
            "config",
            "checkout_root",
            "output_dir",
            "test_spec",
            "base_url",
            "func",
        }
    }
    if not getattr(args, "_automatic_cortex_gateway", False):
        options["base_url"] = getattr(args, "base_url", None) or os.environ.get("ARCTIC_CORTEX_BASE_URL")
    source = Path(args.source_checkpoint)
    request = {
        "config": _checkpoint_file_identity(args.config),
        "options": options,
        **_onboarding_runtime_sources(),
        "source": model_identity(source, refresh=True) if source.is_dir() else args.source_checkpoint,
    }
    digest = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    args._resume_dir = args._resume_root / args.test_spec.stem / args.test_id / digest
    args._resume_dir.mkdir(parents=True, exist_ok=True)
    preparation = _resume_preparation_request(request, root)
    manifest = {"schema": "onboarding-resume-request-v1", "request": request, "preparation_request": preparation}
    manifest_path = args._resume_dir / "request.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError(f"Conflicting onboarding retry request: {manifest_path}")
    else:
        temporary = manifest_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        temporary.replace(manifest_path)
    args._resume_candidates = []
    for candidate in sorted(args._resume_dir.parent.glob("*/request.json")):
        if candidate == manifest_path:
            continue
        try:
            saved = json.loads(candidate.read_text())
            original_digest = hashlib.sha256(json.dumps(saved["request"], sort_keys=True).encode()).hexdigest()
            if (
                saved["schema"] == manifest["schema"]
                and candidate.parent.name == original_digest
                and saved["preparation_request"] == preparation
            ):
                args._resume_candidates.append(candidate.parent)
        except (OSError, ValueError, KeyError, TypeError):
            continue


def _resume_phase(args: argparse.Namespace, phase: str, operation):
    """Reuse only completed phases whose input specification and retained artifacts still match."""
    if not hasattr(args, "_resume_dir"):
        return operation()
    from arctic_platform.correctness.harness.storage import model_identity

    checkpoint = args._resume_dir / f"{phase}.json"
    input_spec = _checkpoint_file_identity(args.test_spec) if args.test_spec.exists() else None
    candidates = [checkpoint]
    if phase != "validation":
        candidates.extend(path / f"{phase}.json" for path in getattr(args, "_resume_candidates", []))
    for candidate in candidates:
        if not candidate.exists():
            continue
        try:
            saved = json.loads(candidate.read_text())
            valid = phase in {"sizing", "fixture"} or saved["input_spec"] == input_spec
            valid = valid and all(
                _checkpoint_file_identity(path) == identity for path, identity in saved["files"].items()
            )
            valid = valid and all(
                model_identity(path, refresh=True) == identity for path, identity in saved["models"].items()
            )
            if valid:
                if saved["spec"] is not None:
                    args.test_spec.write_text(saved["spec"])
                _stage("Resume", phase.replace("-", " "), "Reusing the verified completed phase.")
                return saved["result"]
        except (OSError, ValueError, KeyError):
            pass
        print(f"Retained {phase} work is missing or changed; rebuilding this phase.", flush=True)
    # A rebuilt phase invalidates downstream results even if it happens to reproduce identical bytes.
    args._resume_candidates = []
    phases = ("sizing", "fixture", "calibration", "references", "validation")
    for name in phases[phases.index(phase) :]:
        (args._resume_dir / f"{name}.json").unlink(missing_ok=True)
    result = operation()
    if isinstance(result, int) and result != 0:
        return result
    if isinstance(result, dict) and result.get("status") not in {None, "fit", "pass"}:
        return result
    files = {}
    models = {}
    if isinstance(result, str) and Path(result).is_file():
        files[result] = _checkpoint_file_identity(result)
    if isinstance(result, dict) and result.get("model_path"):
        models[result["model_path"]] = model_identity(result["model_path"])
    if phase in {"references", "calibration", "validation"}:
        from arctic_platform.correctness.harness.storage import DEFAULT_RECORDS_DIR

        spec = json.loads(args.test_spec.read_text()) if args.test_spec.exists() else {}
        records = Path(args.reference_records_dir or DEFAULT_RECORDS_DIR) / reference_config_subpath(
            getattr(args, "config", None), spec.get("config_id", args.test_spec.stem)
        )
        files.update({str(path): _checkpoint_file_identity(path) for path in records.rglob("*.json")})
        model_path = spec.get("model", {}).get("cache_path")
        if model_path:
            models[model_path] = model_identity(model_path)
    if phase == "validation" and isinstance(result, dict):
        files.update(
            {
                str(result[name]): _checkpoint_file_identity(result[name])
                for name in ("report", "log")
                if result.get(name)
            }
        )
    saved = {
        "input_spec": input_spec,
        "result": result,
        "files": files,
        "models": models,
        "spec": args.test_spec.read_text() if args.test_spec.exists() else None,
    }
    temporary = checkpoint.with_suffix(".tmp")
    temporary.write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n")
    temporary.replace(checkpoint)
    return result


def _validate_storage(args: argparse.Namespace) -> None:
    args.cache_root = require_data_fast_path(args.cache_root, label="onboarding model cache")
    if getattr(args, "output_dir", None) is not None:
        args.output_dir = require_data_fast_path(args.output_dir, label="onboarding work directory")


def _checkout_root(config_path: Path) -> Path:
    """Resolve the executing source tree, requiring Git backing rather than adopting a parent tree."""
    source_root = Path(__file__).resolve().parents[3]
    subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=source_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return source_root


def _resolve_source(value: str) -> str:
    path = Path(value).expanduser()
    if path.exists() or value.startswith(("/", ".", "~")):
        return str(path.resolve())
    return value


def _select_source_checkpoint(override: str | None, config) -> str:
    """Use an explicit checkpoint override or the model named by the training config."""
    return _resolve_source(override or config.model_name)


def _onboarding_preflight(args: argparse.Namespace, config, selection: list[str] | None = None) -> None:
    """Fail before fixture creation, sizing, calibration or adapter generation."""
    from arctic_platform.correctness.harness import storage
    from arctic_platform.correctness.harness.gateway import _allocation_hostfile
    from arctic_platform.correctness.harness.gateway import recover_local_cortex_gateway
    from arctic_platform.correctness.harness.registry import onboarding_inapplicable_reason
    from arctic_platform.correctness.harness.registry import registered_tests

    tests = registered_tests()
    if selection is None:
        requested = list(tests) if args.test_id == "all" else [args.test_id]
        selection = [
            test_id for test_id in requested if onboarding_inapplicable_reason(tests[test_id], config) is None
        ]
    if not selection:
        return
    first_two = bool(set(selection).intersection(CALIBRATED_TEST_IDS))
    if first_two:
        validate_first_two_model_dtype(config)
    first_two_compares = first_two and (
        not config.is_rl and any(tests[test_id].compares_to_reference for test_id in selection)
    )
    if first_two_compares:
        from arctic_platform.correctness.harness.engine_admission import validate_reference_accumulation

        data_types = (config.training.get("ds_config") or {}).get("data_types") or {}
        if not isinstance(data_types, dict) or data_types.get("grad_accum_dtype") is not None:
            validate_reference_accumulation(config)
    elif not config.is_rl and any(tests[test_id].compares_to_reference for test_id in selection):
        ds_config = config.training.get("ds_config") or {}
        dtype = str(config.sub_job.get("dtype") or config.training.get("dtype") or "bfloat16").lower()
        bf16 = ds_config.get("bf16")
        bf16_enabled = bool(bf16.get("enabled", False)) if isinstance(bf16, dict) else dtype in ("bf16", "bfloat16")
        if bf16_enabled:
            from arctic_platform.common.deepspeed_engine import TrainingEngineSpec
            from arctic_platform.common.deepspeed_engine import build_deepspeed_config

            # ``build_deepspeed_config`` resolves the target's accumulation dtype with the rule the on-prem worker
            # shares: FP32 unless ``data_types.grad_accum_dtype`` is set, or DeepSpeed refuses FP32 accumulation under
            # the ZeRO setting. Only the ZeRO and ``data_types`` keys decide it, so the rest of the client config is
            # left for the target to validate.
            overrides = {key: ds_config[key] for key in ("data_types", "zero_optimization") if key in ds_config}
            resolved = build_deepspeed_config(
                TrainingEngineSpec(world_size=1, ds_overrides={**overrides, "bf16": {"enabled": True}})
            )
            data_types = resolved.get("data_types")
            remedy = None
            if data_types is not None and not isinstance(data_types, dict):
                remedy = f'Set data_types to a mapping with grad_accum_dtype "fp32" (got {data_types!r})'
            elif (accumulation := (data_types or {}).get("grad_accum_dtype")) is None:
                remedy = (
                    "DeepSpeed refuses FP32 gradient accumulation with ZeRO disabled and at ZeRO stage 1 with "
                    "compute_grad_norm false and no CPU optimizer offload, so the target would accumulate in BF16; "
                    "change zero_optimization"
                )
            elif accumulation != "fp32":
                remedy = f'Set data_types.grad_accum_dtype to "fp32" (got {accumulation!r})'
            if remedy is not None:
                raise ValueError(
                    f"{args.config.resolve()}: BF16 correctness comparisons use FP32 HF gradient accumulation. "
                    f"{remedy} in the supplied configuration's training.ds_config (training_config.ds_config for "
                    "Cortex recipes) before onboarding. Onboarding does not change this setting."
                )
    _configure_fixture_target(args, config, selection)
    if getattr(args, "local_gateway_full_model", False):
        from arctic_platform.correctness.harness import report as console
        from arctic_platform.correctness.harness.execution import _client_backend
        from arctic_platform.correctness.models.original import onboard_original_model

        with console.activity("Verifying the configured original checkpoint and saving its identity"):
            onboard_original_model(_client_backend(args), config, records_dir=args.reference_records_dir)
    if first_two_compares:
        validate_reference_accumulation(
            config, automatically_owned_local=getattr(args, "_automatic_cortex_gateway", False)
        )
    if getattr(args, "_prerequisites_checked", False):
        return
    if config.n_gpus < 1 or config.sp_size < 1 or config.n_gpus % config.sp_size:
        raise ValueError(f"invalid topology: sp_size={config.sp_size} must divide n_gpus={config.n_gpus}")
    reference_only = getattr(args, "prepare_references", False)
    target_local = not reference_only and (
        getattr(args, "backend", "onprem") == "onprem" or getattr(args, "_automatic_cortex_gateway", False)
    )
    reference = reference_only or any(tests[test_id].compares_to_reference for test_id in selection)
    # A first SFT spec requires the gradient fixture even when another check was requested.
    spec = args.test_spec or Path(__file__).resolve().parents[1] / "specs" / f"{config.config_id}.json"
    reference = reference or not config.is_rl and not Path(spec).exists()
    common = ["torch", "transformers", "huggingface_hub", "safetensors"]
    if config.training.get("peft_config"):
        common.append("peft")
    reference_modules = ["liger_kernel.transformers.fused_linear_cross_entropy"] if reference else []
    target_modules = ["deepspeed", "ray"] if target_local else []
    if getattr(args, "_automatic_cortex_gateway", False):
        target_modules.append("dss.ray_dss.gateway_server")
    if target_local and (config.is_rl or "inference-checkpoint-loss" in selection):
        if getattr(args, "_automatic_cortex_gateway", False):
            target_modules += [
                "arctic_platform.inference.server.multi_model",
                "arctic_platform.inference.server.config",
                "arctic_platform.inference.server.weight_sync.schedule",
                "arctic_platform.inference.server.weight_sync.sender",
                "arctic_platform.inference.server.weight_sync",
                "arctic_platform.inference.utils",
                "vllm",
            ]
            if config.is_rl:
                sampling_settings = [
                    sub.get("inference_config") or {}
                    for sub in getattr(config, "sub_jobs", [])
                    if sub.get("job_type") == "sampling"
                ]
                replay_enabled = bool((config.training.get("router_replay") or {}).get("enabled")) or any(
                    (settings.get("router_replay") or {}).get("enabled")
                    or (settings.get("vllm_config") or {}).get("enable_return_routed_experts")
                    for settings in sampling_settings
                )
                if replay_enabled:
                    target_modules.append("arctic_platform.inference.server.router_replay")
        else:
            target_modules += ["arctic_inference", "vllm"]
    attention = []
    if reference:
        attention.append(config.reference_attention_implementation)
    if target_local:
        attention.append(config.attention_implementation)
    if reference_only:
        from arctic_platform.correctness.harness.config import TestSpec

        source = TestSpec.read(spec).model.cache_path
    else:
        source = _select_source_checkpoint(getattr(args, "source_checkpoint", None), config)
    writable = {
        "onboarding model cache": str(args.cache_root),
        "onboarding scratch": str(
            args.output_dir or os.environ.get(storage.CORRECTNESS_TMPDIR_ENV) or "/data-fast/tmp"
        ),
    }
    request = {
        "modules": common + reference_modules + target_modules,
        "attention": sorted(set(attention)),
        "hf_attention": [config.reference_attention_implementation] if reference else [],
        "min_gpus": (getattr(args, "reference_calibration_workers", None) or 1) if reference else int(target_local),
        "gpu_type": config.gpu_type if target_local else None,
        "source": source if Path(source).is_absolute() else None,
        "model_id": source,
        "writable": {
            **writable,
            "specification output": str(Path(spec).parent),
            "reference records": str(
                getattr(args, "reference_records_dir", None) or Path(__file__).resolve().parents[1] / "reference_data"
            ),
        },
    }
    _stage(
        "Prerequisites",
        "Environment And Target",
        f"Config: {config.config_id}; checks: {', '.join(selection)}; Python: {sys.executable}\n"
        f"Config file: {args.config.resolve()}\nModel source: {source}\n"
        f"Configured sequence length: {config.max_seq_len:,} tokens",
    )
    if getattr(args, "_automatic_cortex_gateway", False):
        recover_local_cortex_gateway()
    local = storage.onboarding_node_prerequisites(request)
    failures = [f"{local['host']} ({local['python']}): {error}" for error in local["errors"]]
    if failures:
        raise ValueError("onboarding prerequisites failed before model work:\n  " + "\n  ".join(failures))
    required_gpus = config.n_gpus
    if target_local and config.is_rl:
        from arctic_platform.correctness.harness.gateway import rl_gpu_count

        required_gpus = rl_gpu_count(config)
    capacity = local["gpu_count"]
    if target_local and required_gpus > local["gpu_count"]:
        hostfile = _allocation_hostfile()
        if hostfile is None and Path("/job/hostfile").is_file():
            hostfile = Path("/job/hostfile")
        if hostfile is None:
            failures.append(
                f"config requires {required_gpus} GPUs, only {local['gpu_count']} are local and no allocation "
                "hostfile is available; set ARCTIC_HOSTFILE or DSS_GATEWAY_HOSTFILE to the same-job allocation"
            )
        else:
            peer_request = {
                **request,
                "modules": common + target_modules,
                "hf_attention": [],
                "attention": [config.attention_implementation],
                "min_gpus": 1,
                "source": None,
                "model_id": None,
                "writable": writable,
            }
            nodes = storage.allocation_onboarding_prerequisites(peer_request, hostfile)
            capacity = sum(entry.slots for entry in storage.parse_hostfile(hostfile))
            if capacity < required_gpus:
                failures.append(f"allocation hostfile supplies {capacity} GPUs, but config requires {required_gpus}")
            for host, node in nodes.items():
                failures += [f"{host} ({node['python']}): {error}" for error in node["errors"]]
                for name, version in local["versions"].items():
                    if name in peer_request["modules"] and node["versions"].get(name) != version:
                        failures.append(f"{host}: {name} version differs from the onboarding interpreter ({version})")
    if failures:
        raise ValueError("onboarding prerequisites failed before model work:\n  " + "\n  ".join(failures))
    if target_local:
        args._preflight_gpu_capacity = capacity
    args._prerequisites_checked = True
    scope = (
        "reference and target" if target_local else "local reference/fixture only; Cortex workers are not inspected"
    )
    print(f"preflight passed ({scope}); no attention backend was changed", flush=True)


def _model_shape(source_checkpoint: str) -> tuple[int, int, int]:
    """Return source depth, repeating period, and the smallest representative prefix.

    The prefix ends after every attention-layer type has appeared once and is never shorter than four
    layers. It deliberately does not search for the largest single-GPU model: onboarding needs a stable,
    representative regression fixture, not the maximum memory load.
    """
    from arctic_platform.correctness.onboarding.synth_model import detect_block_period
    from arctic_platform.correctness.onboarding.synth_model import load_source_config

    config = load_source_config(source_checkpoint)
    text_config = getattr(config, "text_config", config)
    full_layers = int(text_config.num_hidden_layers)
    layer_types = list(getattr(text_config, "layer_types", []))
    period = detect_block_period(layer_types) if layer_types else 1
    if full_layers < 4:
        raise ValueError(f"source model has {full_layers} layers; onboarding requires at least 4")
    if not layer_types:
        return full_layers, period, 4

    required = set(layer_types)
    seen = set()
    representative_layers = None
    for index, layer_type in enumerate(layer_types, start=1):
        seen.add(layer_type)
        if seen == required:
            representative_layers = index
            break
    if representative_layers is None:
        raise RuntimeError("could not find a prefix containing every attention-layer type")
    return full_layers, period, max(4, representative_layers)


def _optimizer_reference_model(spec, cache_root: Path) -> tuple[Path, int]:
    """Choose Test 2's minimum representative reference without changing Test 1's frozen model."""
    _, _, layers = _model_shape(spec.model.source_checkpoint)
    return cache_root / f"{Path(spec.model.source_checkpoint).name}-{layers}L", layers


def _probe_command(args: argparse.Namespace, layers: int, output: Path) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "arctic_platform.correctness",
        "onboard",
        "--config",
        str(args.config.resolve()),
        "--source-checkpoint",
        str(args.source_checkpoint),
        "--cache-root",
        str(args.cache_root),
        "--tokens",
        str(args.tokens),
        "--reference-token-budget",
        str(args.reference_token_budget),
        "--probe-layers",
        str(layers),
        "--probe-output",
        str(output),
    ]
    return command


def _run_probe(args: argparse.Namespace, layers: int) -> dict:
    output = getattr(args, "_diagnostics_dir", args.output_dir) / "sizing" / f"{layers}-layers.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.unlink(missing_ok=True)
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    _stage("Sizing", "Probe", f"Layers: {layers}")
    returncode = _stream_subprocess(_probe_command(args, layers, output), cwd=args.checkout_root, env=env)
    if not output.exists():
        raise RuntimeError(f"{layers}-layer sizing worker exited {returncode} without writing {output}")
    result = json.loads(output.read_text())
    if returncode == 0 and result.get("status") == "fit":
        return result
    if returncode == OOM_EXIT and result.get("status") == "oom":
        return result
    raise RuntimeError(f"{layers}-layer sizing worker exited {returncode}: {result.get('error', 'no error recorded')}")


def _sizing_request(args: argparse.Namespace, layers: int) -> dict:
    """Describe the HF sizing inputs, excluding unrelated native startup code."""
    import torch
    import transformers

    from arctic_platform.correctness.harness.config import load_config
    from arctic_platform.correctness.harness.sft import SEED
    from arctic_platform.correctness.harness.storage import file_identity

    config = load_config(args.config)
    root = Path(__file__).resolve().parents[1]
    sources = [
        *sorted((root / "reference").glob("*.py")),
        root / "onboarding" / "synth_model.py",
        *(root / "harness" / name for name in ("config.py", "sft.py", "sft.py", "optimizer.py")),
    ]
    return {
        "config_sha256": file_identity(args.config)["sha256"],
        "source_checkpoint": str(args.source_checkpoint),
        "source_config_sha256": file_identity(Path(args.source_checkpoint) / "config.json")["sha256"],
        "layers": layers,
        "seed": SEED,
        "tokens": args.tokens,
        "reference_token_budget": args.reference_token_budget,
        "reference_attention_implementation": config.reference_attention_implementation,
        "interpreter": sys.executable,
        "torch": str(torch.__version__),
        "transformers": str(transformers.__version__),
        "probe_source_sha256": hashlib.sha256(inspect.getsource(_probe_worker).encode()).hexdigest(),
        "reference_sources": {str(path.relative_to(root)): file_identity(path)["sha256"] for path in sources},
    }


def _read_sizing_json(path: Path, sha256: str) -> dict:
    if len(sha256) != 64 or any(character not in "0123456789abcdef" for character in sha256):
        raise ValueError("sizing reuse requires a full SHA256")
    with path.open("rb") as stream:
        raw = stream.read(1024 * 1024 + 1)
    if not raw or len(raw) > 1024 * 1024:
        raise ValueError("sizing reuse JSON must be nonempty and at most 1 MiB")
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("sizing reuse JSON SHA256 mismatch")
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("sizing reuse JSON must be an object")
    return value


def _reuse_sizing(args: argparse.Namespace, layers: int) -> dict:
    """Admit a reviewed, immutable sizing result before any calibration or model execution."""
    from transformers import AutoConfig

    from arctic_platform.correctness.harness.config import hash_directory
    from arctic_platform.correctness.harness.storage import model_identity
    from arctic_platform.correctness.onboarding.synth_model import count_parameters

    receipt = _read_sizing_json(args.reuse_sizing, args.reuse_sizing_sha256)
    if receipt.get("schema") != "correctness-sizing-reuse-v1":
        raise ValueError("unsupported sizing reuse schema")
    if receipt.get("request") != _sizing_request(args, layers):
        raise ValueError("sizing reuse workload/source/runtime mismatch")
    original = receipt["sizing_receipt"]
    selected = _read_sizing_json(Path(original["path"]), original["sha256"])
    if selected.get("status") != "fit" or type(selected.get("layers")) is not int or selected["layers"] != layers:
        raise ValueError("sizing reuse requires a successful fit at the original depth")
    peak = selected.get("peak_gib")
    if type(peak) not in (int, float) or not math.isfinite(peak) or peak <= 0:
        raise ValueError("sizing reuse requires a finite positive peak")
    model_path = require_data_fast_path(selected["model_path"], label="reused sizing model")
    expected_path = args.cache_root / f"{Path(args.source_checkpoint).name}-{layers}L"
    if model_path != expected_path.resolve() or not (model_path / "config.json").is_file():
        raise ValueError("sizing reuse model path is missing or differs from the original cache")
    if not list(model_path.glob("*.safetensors")):
        raise ValueError("sizing reuse requires the retained model weights")
    if selected.get("model_hash") != hash_directory(model_path):
        raise ValueError("sizing reuse model identity mismatch")
    if receipt.get("model_identity") != model_identity(model_path, refresh=True):
        raise ValueError("sizing reuse model contents changed after admission")
    model_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    text_config = getattr(model_config, "text_config", model_config)
    if text_config.num_hidden_layers != layers:
        raise ValueError("sizing reuse model depth mismatch")
    if type(selected.get("param_count")) is not int or selected["param_count"] != count_parameters(model_config):
        raise ValueError("sizing reuse parameter count mismatch")
    return selected


def _is_cuda_oom(error: BaseException) -> bool:
    try:
        import torch

        if isinstance(error, torch.OutOfMemoryError):
            return True
    except ImportError:
        pass
    message = str(error).lower()
    return "cuda" in message and "out of memory" in message


def _memory_snapshot() -> dict:
    import torch

    if not torch.cuda.is_available():
        return {"cuda_available": False}
    device = torch.cuda.current_device()
    return {
        "cuda_available": True,
        "device": device,
        "allocated_gib": torch.cuda.memory_allocated(device) / 1024**3,
        "reserved_gib": torch.cuda.memory_reserved(device) / 1024**3,
        "max_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
        "max_reserved_gib": torch.cuda.max_memory_reserved(device) / 1024**3,
        "total_gib": torch.cuda.get_device_properties(device).total_memory / 1024**3,
    }


def _probe_worker(args: argparse.Namespace) -> int:
    _validate_storage(args)
    os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
    os.environ["FLASH_ATTENTION_DETERMINISTIC"] = "0"

    import torch
    from transformers import AutoConfig

    from arctic_platform.correctness.harness.config import load_config
    from arctic_platform.correctness.harness.sft import SEED
    from arctic_platform.correctness.harness.sft import build_synthetic_batch as build_batch
    from arctic_platform.correctness.onboarding.synth_model import materialize_pretrained
    from arctic_platform.correctness.reference.hf_single_gpu import run as run_reference

    print(f"interpreter {sys.prefix}", flush=True)
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
    config = load_config(args.config)
    training = config.effective_training
    model_path = args.cache_root / f"{Path(args.source_checkpoint).name}-{args.probe_layers}L"
    cache_preexisting = (model_path / "config.json").exists()
    payload = {"layers": args.probe_layers, "model_path": str(model_path)}
    try:
        model = materialize_pretrained(
            str(args.source_checkpoint),
            str(model_path),
            args.probe_layers,
        )
        model_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        text_config = getattr(model_config, "text_config", model_config)
        batch = build_batch("gas1", 1, args.tokens, text_config.vocab_size, seed=SEED)
        result = run_reference(
            str(model_path),
            batch,
            token_budget=args.reference_token_budget,
            attn_implementation=config.reference_attention_implementation,
            fp32_lm_head=bool(training.get("fp32_lm_head", False)),
            fused_cross_entropy=training.get("fused_cross_entropy", False),
            matmul_precision=training.get("matmul_precision", "highest"),
            peft_config=training.get("peft_config"),
            seed=SEED,
            lm_head_token_chunk_size=config.lm_head_token_chunk_size,
            lm_head_vocab_chunk_size=training.get("fused_lm_head_vocab_chunk_size", 8192),
            huggingface_loader=config.huggingface_loader,
        )
        payload.update(
            status="fit",
            peak_gib=result.peak_gib,
            param_count=model.param_count,
            model_hash=model.content_hash,
        )
        exit_code = 0
    except Exception as error:  # CUDA OOM is an expected sizing outcome; other failures stay fatal.
        payload.update(memory=_memory_snapshot(), error=_failure_reason(error, None))
        if _is_cuda_oom(error):
            payload["status"] = "oom"
            if not cache_preexisting:
                shutil.rmtree(model_path, ignore_errors=True)
                payload["model_cache_removed"] = True
            exit_code = OOM_EXIT
        else:
            traceback.print_exc()
            payload["status"] = "error"
            exit_code = 1
    args.probe_output.parent.mkdir(parents=True, exist_ok=True)
    args.probe_output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(
        f"sizing layers={args.probe_layers} status={payload['status']} "
        f"peak_gib={payload.get('peak_gib', payload.get('memory', {}).get('max_allocated_gib'))}",
        flush=True,
    )
    return exit_code


def _spec_arms(cfg, arm_defs, vocab_size: int):
    """Describe the same generated comparison cases for reduced and full-source specifications."""
    from arctic_platform.correctness.harness.config import ArmSpec
    from arctic_platform.correctness.harness.config import correctness_microbatch_tokens
    from arctic_platform.correctness.harness.sft import SEED
    from arctic_platform.correctness.harness.sft import build_synthetic_batch as build_batch

    arms = []
    for definition in arm_defs:
        batch = build_batch(
            definition.name,
            definition.global_batch_size,
            definition.max_seq_len,
            vocab_size,
            seed=SEED,
        )
        arms.append(
            ArmSpec(
                name=definition.name,
                global_batch_size=definition.global_batch_size,
                max_seq_len=definition.max_seq_len,
                total_tokens=batch.total_tokens,
                active_tokens=batch.active_tokens,
                ap_microbatches=definition.microbatches(
                    correctness_microbatch_tokens(cfg.max_tokens_per_mb), cfg.dp_size
                ),
                pad_fraction=batch.pad_fraction,
            )
        )

    notes = []
    if not any(arm.ap_microbatches > 1 for arm in arms):
        notes.append(
            "No arm splits into more than one microbatch, so gradient accumulation is untested; "
            "raise a global batch size or lower mb_spec.max_tokens_per_mb."
        )
    return arms, notes


def build_spec(
    cfg,
    source_checkpoint: str,
    cache_root: str,
    arm_defs,
    *,
    attn_implementations=None,
    num_layers: int | None = None,
    workdir: Path | None = None,
):
    """Materialize the reduced reference model and freeze the generated cases."""
    cache_root = require_data_fast_path(cache_root, label="onboarding model cache")
    if workdir is not None:
        workdir = require_data_fast_path(workdir, label="onboarding work directory")

    from transformers import AutoConfig

    from arctic_platform.correctness.harness.config import TestSpec
    from arctic_platform.correctness.harness.config import config_checksum
    from arctic_platform.correctness.onboarding.synth_model import materialize_pretrained
    from arctic_platform.correctness.onboarding.synth_model import size_for_single_gpu

    temporary = workdir if workdir is not None else correctness_workdir("ap-onboard-")
    temporary.mkdir(parents=True, exist_ok=True)
    if num_layers is None:
        num_layers, _ = size_for_single_gpu(source_checkpoint)
    destination = str(cache_root / f"{Path(source_checkpoint).name}-{num_layers}L")
    model = materialize_pretrained(source_checkpoint, destination, num_layers)
    print(f"[onboard] model {model.param_count:,} params, {num_layers} layers -> {destination}", flush=True)

    model_config = AutoConfig.from_pretrained(destination, trust_remote_code=True)
    vocab_size = getattr(model_config, "text_config", model_config).vocab_size
    arms, notes = _spec_arms(cfg, arm_defs, vocab_size)
    implementations = attn_implementations or [cfg.attention_implementation]
    return TestSpec(
        config_id=cfg.config_id,
        config_path=str(cfg.path),
        model=model,
        arms=arms,
        attn_implementations=implementations,
        applicable_tests=["single-step-grads"],
        config_checksum=config_checksum(cfg),
        inapplicable={},
        param_name_map={},
        notes=notes,
    )


def _write_initial_spec(args: argparse.Namespace, selected: dict, first_oom: dict | None) -> None:
    from arctic_platform.correctness.harness.config import arms_for
    from arctic_platform.correctness.harness.config import load_config

    config = load_config(args.config)
    try:
        config.path = args.config.relative_to(args.checkout_root)
    except ValueError:
        pass
    spec = build_spec(
        config,
        str(args.source_checkpoint),
        str(args.cache_root),
        arms_for(args.tokens, config.n_gpus),
        num_layers=int(selected["layers"]),
        workdir=args.output_dir / "onboard",
    )
    spec.model.measured_reference_peak_gib = float(selected["peak_gib"])
    sizing_note = (
        f"Single-GPU reference uses {config.reference_attention_implementation} with {selected['layers']} "
        f"complete-cycle layers and peaks at {selected['peak_gib']:.3f} GiB."
    )
    if first_oom is not None:
        sizing_note += f" The next complete cycle, {first_oom['layers']} layers, reaches CUDA OOM."
    spec.notes.append(sizing_note)
    spec.write(args.test_spec)


def _shared_adapter(args: argparse.Namespace, config, model_path: Path | None = None) -> Path | None:
    from arctic_platform.correctness.harness.lora import shared_adapter_identity as adapter_identity

    path = getattr(args, "peft_adapter", None)
    if not config.training.get("peft_config"):
        if path is not None:
            raise ValueError("--peft-adapter requires a LoRA training config")
        return None
    if path is None:
        from arctic_platform.correctness.harness.lora import generate_adapter
        from arctic_platform.correctness.harness.sft import SEED

        if model_path is None:
            return None
        generated = getattr(args, "_generated_shared_adapters", {})
        key = str(model_path.resolve())
        if key not in generated:
            # The runner generates the regression adapter with SEED; its identity binds the recorded references.
            generated[key] = generate_adapter(
                model_path,
                config.training["peft_config"],
                correctness_workdir("shared-peft-") / "adapter",
                seed=SEED,
                huggingface_loader=config.huggingface_loader,
            )
        args._generated_shared_adapters = generated
        identity = adapter_identity(generated[key], config.training["peft_config"])
        identities = getattr(args, "_generated_shared_adapter_identities", {})
        if key in identities and identities[key] != identity:
            raise ValueError("shared adapter changed during onboarding")
        identities[key] = identity
        args._generated_shared_adapter_identities = identities
        return generated[key]
    path = require_data_fast_path(path, label="shared PEFT adapter").resolve(strict=True)
    identity = adapter_identity(path, config.training["peft_config"])
    expected = getattr(args, "_admitted_shared_adapter_identity", identity)
    if identity != expected:
        raise ValueError("shared adapter changed during onboarding")
    args._admitted_shared_adapter_identity = identity
    return path


def _render_and_run_calibration(args: argparse.Namespace, selected: dict) -> Path:
    from arctic_platform.correctness.harness.config import load_config

    from .calibration import render

    model_path = args.cache_root / f"{Path(args.source_checkpoint).name}-{selected['layers']}L"
    config = load_config(args.config)
    peft_adapter_path = _shared_adapter(args, config, model_path)
    calibration_json = getattr(args, "_diagnostics_dir", args.output_dir) / "reference-repeatability.json"
    calibration_script = args.output_dir / "reference_repeatability.py"
    render_args = argparse.Namespace(
        config=args.config,
        source_checkpoint=args.source_checkpoint,
        layers=int(selected["layers"]),
        model_path=model_path,
        output_json=calibration_json,
        output_script=calibration_script,
        work_dir=args.output_dir / "calibration-runs",
        test_spec=args.test_spec,
        test_id=args.test_id,
        tokens=args.tokens,
        reference_token_budget=args.reference_token_budget,
        peft_adapter_path=peft_adapter_path,
        reference_calibration_workers=getattr(args, "reference_calibration_workers", None),
    )
    calibration_script.write_text(render(render_args))
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    command = [sys.executable, str(calibration_script)]
    returncode = _stream_subprocess(command, cwd=args.checkout_root, env=env)
    if returncode:
        raise subprocess.CalledProcessError(returncode, command)
    _shared_adapter(args, config, model_path)
    return calibration_json


def _validation_outcome(returncode: int, output: str, report: dict | None) -> str:
    """Classify the frozen regression without mistaking process transport for a test result."""
    if _is_cuda_oom(RuntimeError(output)):
        return "oom"
    if returncode != 0:
        return "failed"
    if report is None:
        raise RuntimeError("final regression exited zero without writing report.json")
    totals = report.get("totals") or {}
    if int(totals.get("pass", 0)) <= 0:
        raise RuntimeError("final regression exited zero without a passing test result")
    if any(int(count) != 0 for name, count in totals.items() if name not in {"pass", "inapplicable"}) or any(
        result.get("outcome") not in {"pass", "inapplicable"} for result in report.get("results", [])
    ):
        raise RuntimeError("final regression exited zero with failing test results")
    return "pass"


def _require_validation_pass(validation: dict, description: str, *, config_id: str | None = None) -> None:
    if validation["status"] == "pass":
        return
    details = validation.get("reason") or "The target did not complete a passing comparison."
    if validation.get("execution_log"):
        details += f"\nComplete execution log: {validation['execution_log']}"
    context = f" for {config_id}" if config_id is not None else ""
    raise RuntimeError(
        f"{details}\n{description} {validation['status']}{context}\n"
        f"Report: {validation.get('report') or 'not written'}\nComplete log: {validation['log']}"
    )


def _optimizer_validation_bootstrap(args: argparse.Namespace) -> dict | None:
    """Admit the caller-owned child bootstrap without importing its native scope."""
    names = (
        "optimizer_validation_bootstrap",
        "optimizer_validation_bootstrap_sha256",
        "optimizer_validation_config",
        "optimizer_validation_config_sha256",
    )
    values = [getattr(args, name, None) for name in names]
    if all(value is None for value in values):
        return None
    if any(value is None for value in values):
        raise ValueError("optimizer validation requires both bootstrap/config paths and their full SHA256 pins")
    if (
        getattr(args, "backend", "onprem") != "cortex"
        or not getattr(args, "local_cortex_fixture", False)
        or args.test_id != "single-step-optimizer"
        or getattr(args, "prepare_references", False)
        or getattr(args, "probe_layers", None) is not None
        or getattr(args, "reference_tests", None)
    ):
        raise ValueError("optimizer validation bootstrap requires only local Cortex Test 2 onboarding")
    admitted = {}
    fields = ("st_dev", "st_ino", "st_mode", "st_nlink", "st_size", "st_mtime_ns", "st_ctime_ns")
    for role, value, digest in (
        ("bootstrap", values[0], values[1]),
        ("config", values[2], values[3]),
    ):
        path = Path(value)
        if (
            not path.is_absolute()
            or path.resolve() != path
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError(f"optimizer validation {role} requires a canonical absolute path and full SHA256")
        before = path.lstat()
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or not 0 < before.st_size <= 1 << 20:
            raise ValueError(f"optimizer validation {role} must be a bounded single-link regular file")
        with path.open("rb") as stream:
            opened = os.fstat(stream.fileno())
            raw = stream.read((1 << 20) + 1)
            after = os.fstat(stream.fileno())
        identity = [getattr(before, field) for field in fields]
        if (
            any(
                [getattr(snapshot, field) for field in fields] != identity
                for snapshot in (opened, after, path.lstat())
            )
            or hashlib.sha256(raw).hexdigest() != digest
        ):
            raise ValueError(f"optimizer validation {role} changed or SHA256 differs")
        admitted[role] = {"path": str(path), "sha256": digest, "file_identity": identity}
    return admitted


def _run_final_regression(args: argparse.Namespace, selected: dict, *, phase: str = "Validation") -> dict:
    """Run the frozen config exactly as future regression runs will execute it."""
    automatic_gateway = getattr(args, "_automatic_cortex_gateway", False) and (
        args.test_id in CALIBRATED_TEST_IDS
        or (getattr(args, "local_gateway_full_model", False) and args.test_id == "e2e-sft-train-validate")
    )
    bootstrap = _optimizer_validation_bootstrap(args)
    if bootstrap != getattr(args, "_admitted_optimizer_validation_bootstrap", bootstrap):
        raise ValueError("optimizer validation bootstrap/config changed after pre-calibration admission")
    layers = int(selected["layers"])
    out_dir = getattr(args, "_diagnostics_dir", args.output_dir) / "validation" / f"{layers}-layers"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "run.log"
    command = [
        sys.executable,
        "-m",
        "arctic_platform.correctness",
        "run",
        "--backend",
        getattr(args, "backend", "onprem"),
        "--config",
        str(args.config),
        "--config-dir",
        str(args.checkout_root / "arctic_platform" / "correctness" / "configs"),
        "--test",
        str(args.test_id),
        "--out",
        str(out_dir),
    ]
    if getattr(args, "test_spec", None) is not None:
        command += ["--test-spec", str(args.test_spec)]
    if args.test_id in {"single-step-grads", "single-step-optimizer"} and getattr(args, "tokens", None) is not None:
        command += ["--tokens", str(args.tokens)]
    for name in (
        "host",
        "database",
        "schema",
        "endpoint",
        "base_url",
        "pat_file",
        "gpu_pool",
        "checkpoint_training_gpus",
    ):
        if name == "base_url" and automatic_gateway:
            continue
        value = getattr(args, name, None)
        if value is not None:
            command += ["--" + name.replace("_", "-"), str(value)]
    if getattr(args, "local_gateway_full_model", False):
        command.append("--local-gateway-full-model")
    if getattr(args, "reference_records_dir", None) is not None:
        command += ["--reference-records-dir", str(args.reference_records_dir)]
    if getattr(args, "local_cortex_fixture", False):
        command.append("--local-cortex-fixture")
    inference_validation = args.test_id == "inference-checkpoint-loss"
    if inference_validation and getattr(args, "inference_sampling_topology", None) is not None:
        command += ["--inference-sampling-topology", *map(str, args.inference_sampling_topology)]
    if getattr(args, "peft_adapter", None) is not None:
        command += ["--peft-adapter", str(args.peft_adapter)]
    if inference_validation and getattr(args, "inference_export_allocation", None) is not None:
        command += [
            "--inference-export-allocation",
            str(args.inference_export_allocation),
            "--inference-export-allocation-sha256",
            str(args.inference_export_allocation_sha256),
        ]
    if getattr(args, "dense_checkpoint_allocation", None) is not None:
        command += [
            "--dense-checkpoint-allocation",
            str(args.dense_checkpoint_allocation),
            "--dense-checkpoint-allocation-sha256",
            str(args.dense_checkpoint_allocation_sha256),
        ]
    if inference_validation and getattr(args, "inference_initial_model_dir", None) is not None:
        command += ["--inference-initial-model-dir", str(args.inference_initial_model_dir)]
    if bootstrap is not None:
        command = [
            sys.executable,
            "-B",
            "-u",
            bootstrap["bootstrap"]["path"],
            "--bridge-config",
            bootstrap["config"]["path"],
            "--config-sha",
            bootstrap["config"]["sha256"],
            "--",
            *command[3:],
        ]
    description = selected.get("model_description", f"frozen {layers}-layer regression")
    _stage(phase, "Target Run", description)
    lines: list[str] = []
    gateway_context = nullcontext(None) if automatic_gateway else _validation_gateway(args)
    with _logged_output(log_path):
        with gateway_context as gateway_url:
            if gateway_url is not None:
                command += ["--base-url", gateway_url]
            env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
            process = subprocess.Popen(
                command,
                cwd=args.checkout_root,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert process.stdout is not None
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    lines.append(line)
                returncode = process.wait()
            except BaseException:
                process.kill()
                process.wait()
                raise
            finally:
                process.stdout.close()
    if bootstrap is not None and _optimizer_validation_bootstrap(args) != bootstrap:
        raise ValueError("optimizer validation bootstrap/config changed during target validation")
    output = "".join(lines)
    report_path = out_dir / "report.json"
    report_error = None
    try:
        report = json.loads(report_path.read_text()) if report_path.exists() else None
        if report is not None and (
            not isinstance(report, dict)
            or not isinstance(report.get("results", []), list)
            or any(not isinstance(row, dict) for row in report.get("results", []))
        ):
            raise ValueError("target report must contain an object with a results list")
    except (OSError, ValueError) as exc:
        report = None
        report_error = f"Could not read target report: {type(exc).__name__}: {exc}"
    failures = [
        f"{row.get('test_id', args.test_id)} / {row.get('arm') or '-'}: "
        f"{row.get('reason') or row.get('summary') or row.get('outcome', 'no verdict')}"
        for row in (report or {}).get("results", [])
        if row.get("outcome") not in {"pass", "inapplicable"}
    ]
    reason = "\n".join(failures)
    batch_path = out_dir / "batch.json"
    try:
        batch = json.loads(batch_path.read_text()) if batch_path.exists() else {}
        if not isinstance(batch, dict):
            raise ValueError("target batch report must contain an object")
    except (OSError, ValueError) as exc:
        from arctic_platform.correctness.harness.gateway import UnsafeCleanupError

        raise UnsafeCleanupError(
            f"Could not verify target cleanup: {type(exc).__name__}: {exc}\n"
            f"Last target output:\n{_log_tail(log_path)}\n"
            f"Report: {batch_path}\nComplete log: {log_path}"
        ) from exc
    if batch.get("stopped_unsafe") is True:
        from arctic_platform.correctness.harness.gateway import UnsafeCleanupError

        raise UnsafeCleanupError(
            f"{reason or report_error or 'Target execution stopped because owned cleanup could not be verified.'}\n"
            "Further onboarding stopped; owned worker cleanup must be verified before another test.\n"
            f"Report: {report_path if report is not None else 'not written'}\nComplete log: {log_path}"
        )
    if report_error is not None:
        raise RuntimeError(
            f"{report_error}\nLast target output:\n{_log_tail(log_path)}\n"
            f"Report: {report_path}\nComplete log: {log_path}"
        )
    try:
        outcome = _validation_outcome(returncode, output, report)
    except RuntimeError as exc:
        raise RuntimeError(
            f"{exc}\n{reason or 'No valid passing target report was produced.'}\n"
            f"Report: {report_path if report is not None else 'not written'}\nComplete log: {log_path}"
        ) from exc
    if outcome != "pass" and not reason:
        reason = f"Target process exited {returncode} without a reported failure reason."
    if outcome != "pass":
        tail = _log_tail(log_path)
        if tail:
            reason += f"\nLast target output:\n{tail}"
    result = {
        "layers": layers,
        "status": outcome,
        "returncode": returncode,
        "log": str(log_path),
        "report": str(report_path) if report_path.exists() else None,
        "reason": reason,
    }
    if (out_dir / "full.log").exists():
        result["execution_log"] = str(out_dir / "full.log")
    if bootstrap is not None:
        result["optimizer_validation_bootstrap"] = bootstrap
    (out_dir / "validation.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


FIXED_TOLERANCE = "fixed-tolerance"
# The checks whose gate is drawn from repeated reference executions rather than stated as a constant.
CALIBRATED_TEST_IDS = ("single-step-grads", "single-step-optimizer")


def _onboarding_kind(test_id: str) -> str:
    """Which onboarding a test id takes, or a refusal for an id that has none.

    The gradient and optimizer checks each measure a reference spread. Checkpoint-resume measures a Arctic Platform
    loss range with determinism off and writes that gate. Every other check holds its gate as a constant
    in its own module, so there is nothing to size beyond the reduced model the spec already names.
    """
    from arctic_platform.correctness.harness.registry import registered_tests

    if test_id == "checkpoint-resume-loss" or test_id in CALIBRATED_TEST_IDS:
        return test_id
    if registered_tests().get(test_id) is not None:
        return FIXED_TOLERANCE
    raise ValueError(f"onboarding does not support test id {test_id!r}")


def _onboard_checkpoint_resume(args: argparse.Namespace, config) -> int:
    """Measure three undeterministic 10-step runs, write twice that range, then run the check.

    The measurement turns determinism off. The validation run is the ordinary regression, which keeps
    best-effort determinism and reads the gate just written. A failed validation restores the spec.
    """
    from transformers import AutoConfig

    from arctic_platform.correctness.checks.checkpoint_resume import TEST_ID
    from arctic_platform.correctness.checks.checkpoint_resume import loss_range_gate
    from arctic_platform.correctness.checks.checkpoint_resume import measure_undeterministic_loss_range
    from arctic_platform.correctness.harness.config import TestSpec
    from arctic_platform.correctness.harness.config import config_checksum
    from arctic_platform.correctness.harness.config import scaled_for_placement

    test_id = args.test_id
    if test_id != TEST_ID:
        raise ValueError(f"{test_id} is not the checkpoint-resume check")
    bootstrap = config.is_rl and not args.test_spec.exists()
    if bootstrap:
        previous_spec = None
        spec = _build_reference_free_rl_spec(args, config)
    elif not args.test_spec.exists():
        raise ValueError(
            f"{test_id} reads the reduced model an onboarded config already has, so it requires an "
            f"existing reviewed spec at {args.test_spec}; onboard single-step-grads for "
            f"{config.config_id} first"
        )
    else:
        previous_spec = args.test_spec.read_bytes()
        spec = TestSpec.read(args.test_spec)
    if spec.config_id != config.config_id:
        raise ValueError(f"spec {spec.config_id!r} does not describe config {config.config_id!r}")
    current_checksum = config_checksum(config)
    if spec.config_checksum != current_checksum:
        raise ValueError(
            f"{config.config_id}: the reviewed spec records training config checksum "
            f"{spec.config_checksum[:12] or 'missing'} and the config hashes to "
            f"{current_checksum[:12]}. This path writes one tolerance and changes nothing else, so it "
            "neither re-stamps the checksum nor runs a check against a configuration nobody reviewed; "
            f"onboard single-step-grads again for {args.config} first"
        )
    placed = _checkpoint_placement(args, config)
    arms = scaled_for_placement(list(spec.arms), placed.n_gpus // config.n_gpus)
    model_cfg = AutoConfig.from_pretrained(spec.model.cache_path, trust_remote_code=True)
    vocab_size = int(getattr(model_cfg, "text_config", model_cfg).vocab_size)
    print("phase 1/2: three 10-step runs with determinism off, per case", flush=True)
    with _validation_gateway(args) as gateway_url:
        transport_options = {}
        if getattr(args, "backend", "onprem") == "cortex":
            from arctic_platform.correctness.harness.cortex import load_local_fixture
            from arctic_platform.correctness.harness.execution import _client_backend
            from arctic_platform.correctness.harness.gateway import HostedTransport

            backend = _client_backend(args)
            if gateway_url is not None:
                backend = backend.model_copy(update={"base_url": gateway_url})
            fixture = load_local_fixture(backend, spec)
            transport_options["transport_factory"] = lambda directory: HostedTransport(
                backend,
                placed,
                model_name=fixture["model_name"],
                spec=spec,
                published_fixture=fixture,
                attn_implementation=config.attention_implementation,
                determinism="off",
                **({"preserve_native_topology": True} if config.is_rl else {}),
            )
        raw_range, where = measure_undeterministic_loss_range(
            placed.training,
            spec.model.cache_path,
            slots=placed.n_gpus,
            vocab_size=vocab_size,
            arms=arms,
            workdir=args.output_dir / "checkpoint-resume-calibration",
            attn_implementation=config.attention_implementation,
            spec=spec,
            **transport_options,
        )
    gate = loss_range_gate(raw_range, where)
    print(
        f"phase 1/2 complete: raw_range={raw_range} worst={where} "
        f"computed={gate.computed_gate} absolute={gate.absolute}",
        flush=True,
    )
    layers = int(spec.model.num_hidden_layers)
    spec.test_tolerances[test_id] = gate
    spec.applicable_tests = sorted({*spec.applicable_tests, test_id})
    spec.write(args.test_spec)
    try:
        validation = _run_final_regression(args, {"layers": layers}, phase="phase 2/2")
        _require_validation_pass(validation, test_id, config_id=config.config_id)
    except BaseException:
        if previous_spec is None:
            if args.test_spec.exists():
                failed_spec = args.output_dir / f"unvalidated-rl-spec-{time.time_ns()}.json"
                shutil.move(str(args.test_spec), str(failed_spec))
        else:
            args.test_spec.write_bytes(previous_spec)
        raise
    manifest = {
        "config_id": config.config_id,
        "config_path": str(args.config),
        "test_id": test_id,
        "training_gpus": placed.n_gpus,
        "raw_loss_range": raw_range,
        "worst": where,
        "multiplier": gate.multiplier,
        "computed_gate": gate.computed_gate,
        "absolute": gate.absolute,
        "model_cache_path": spec.model.cache_path,
        "num_hidden_layers": layers,
        "applicable_tests": spec.applicable_tests,
        "test_spec": str(args.test_spec),
        "bootstrapped_reference_free_rl": bootstrap,
        "validation_attempts": [validation],
        "validated_report": validation["report"],
    }
    manifest_path = args.output_dir / f"onboarding-{test_id}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(
        f"onboarded {config.config_id} {test_id}: absolute={gate.absolute} validation=pass",
        flush=True,
    )
    print(f"spec: {args.test_spec}", flush=True)
    print(f"manifest: {manifest_path}", flush=True)
    print(f"validated report: {validation['report']}", flush=True)
    return 0


def _build_reference_free_rl_spec(args: argparse.Namespace, config):
    """Create an RL candidate without a supervised reference run or calibrated gate."""
    from arctic_platform.correctness.harness.config import TestSpec
    from arctic_platform.correctness.harness.config import arms_for
    from arctic_platform.correctness.harness.config import config_checksum
    from arctic_platform.correctness.harness.registry import RL_INAPPLICABLE_REASON
    from arctic_platform.correctness.harness.registry import registered_tests
    from arctic_platform.correctness.onboarding.synth_model import describe_source_model

    entry = registered_tests()[args.test_id]
    if not config.is_rl or entry.compares_to_reference or entry.requires_hosted_control_plane:
        raise ValueError("initial RL onboarding requires a reference-free, locally runnable check")
    canonical_spec = Path(__file__).resolve().parents[1] / "specs" / f"{config.config_id}.json"
    if args.test_spec.resolve() != canonical_spec:
        raise ValueError(
            f"initial RL onboarding must publish to {canonical_spec}; regression reads the canonical "
            "spec, not a custom --test-spec destination"
        )
    arm_defs = arms_for(config.max_seq_len, config.n_gpus)
    if args.tokens != arm_defs[0].max_seq_len:
        raise ValueError(
            f"initial RL onboarding requires the config-derived {arm_defs[0].max_seq_len}-token "
            "case width; a smaller --tokens value would not match the regression cases"
        )
    model, vocab_size, evidence = describe_source_model(str(args.source_checkpoint))
    arms, notes = _spec_arms(config, arm_defs, vocab_size)
    spec = TestSpec(
        config_id=config.config_id,
        config_path=str(config.path),
        model=model,
        arms=arms,
        attn_implementations=[config.attention_implementation],
        applicable_tests=[args.test_id],
        config_checksum=config_checksum(config),
        test_settings={args.test_id: {"source_metadata": evidence}},
        inapplicable={
            test_id: RL_INAPPLICABLE_REASON
            for test_id, test in registered_tests().items()
            if test.compares_to_reference
        },
        notes=notes,
    )
    spec.notes.append(
        f"Reference-free RL bootstrap retained all {model.num_hidden_layers} original text layers and "
        "the original vision configuration, and generated the cases from config and safetensors "
        "headers without constructing an HF model, reading tensor payloads, sizing a reference or "
        "calibrating a tolerance. RL checks use the configured full model. Parameter count, "
        "initialization seed and reference sizing are unknown/not measured; stored tensor elements "
        "include buffers and are not an architecture parameter count. The legacy model content_hash "
        "binds filenames and sizes only; source_metadata separately binds config/index bytes and "
        "tensor header schema, not weight payloads."
    )
    return spec


def _onboard_fixed_tolerance_test(args: argparse.Namespace, config) -> int:
    """Validate a fixed-gate check, bootstrapping an RL spec when none exists.

    An existing reviewed model and its settings remain frozen. Initial RL onboarding describes the
    original config and tensor headers and generates cases, with no reference sizing or calibration.
    Both paths use the check's own fixed criterion and publish applicability only after the ordinary regression passes.
    """
    from arctic_platform.correctness.harness.config import TestSpec
    from arctic_platform.correctness.harness.config import config_checksum
    from arctic_platform.correctness.harness.registry import registered_tests

    test_id = args.test_id
    entry = registered_tests()[test_id]
    if entry.requires_hosted_control_plane:
        raise ValueError(
            f"{test_id} creates jobs only the hosted control plane can create, so onboarding cannot run "
            "it here and must not publish a verdict it did not measure. The hosted command runs the "
            "checks named on its command line whether or not a spec lists them as applicable, so this "
            "check needs no entry in applicable_tests:\n"
            f"  python -m arctic_platform.correctness hosted --config {args.config} --test {test_id} "
            "--host <account-host> --database <database> --schema <schema> --pat-file <file>"
        )
    bootstrap = config.is_rl and not args.test_spec.exists()
    if bootstrap:
        previous_spec = None
        spec = _build_reference_free_rl_spec(args, config)
    elif not args.test_spec.exists():
        raise ValueError(
            f"{test_id} reads the reduced model an onboarded config already has, so it requires an "
            f"existing reviewed spec at {args.test_spec}; onboard single-step-grads for "
            f"{config.config_id} first"
        )
    else:
        previous_spec = args.test_spec.read_bytes()
        spec = TestSpec.read(args.test_spec)
    if spec.config_id != config.config_id:
        raise ValueError(f"spec {spec.config_id!r} does not describe config {config.config_id!r}")
    current_checksum = config_checksum(config)
    if spec.config_checksum != current_checksum:
        raise ValueError(
            f"{config.config_id}: the reviewed spec records training config checksum "
            f"{spec.config_checksum[:12] or 'missing'} and the config hashes to "
            f"{current_checksum[:12]}. This path publishes one test id and changes nothing else, so it "
            "neither re-stamps the checksum nor runs a check against a configuration nobody reviewed; "
            f"onboard single-step-grads again for {args.config} first"
        )

    layers = int(spec.model.num_hidden_layers)
    already_listed = not bootstrap and test_id in spec.applicable_tests
    full_model = (
        config.is_rl or test_id == "inference-checkpoint-loss" or getattr(args, "local_gateway_full_model", False)
    )
    model_description = (
        f"configured full model {config.model_name}"
        if full_model
        else f"frozen {layers}-layer {spec.model.cache_path}"
    )
    print(
        f"phase 1/1: {test_id} is gated by a constant in {entry.fn.__module__}, so there is nothing to "
        f"size and nothing to calibrate; running it against the {model_description}",
        flush=True,
    )
    spec.applicable_tests = sorted({*spec.applicable_tests, test_id})
    try:
        spec.write(args.test_spec)
        from arctic_platform.correctness.harness.storage import CRITERIA

        if test_id in CRITERIA:
            _prepare_references(args)
        validation = _run_final_regression(
            args, {"layers": layers, "model_description": model_description}, phase="phase 1/1"
        )
        _require_validation_pass(validation, test_id, config_id=config.config_id)
    except BaseException:
        if previous_spec is None:
            if args.test_spec.exists():
                failed_spec = args.output_dir / f"unvalidated-rl-spec-{time.time_ns()}.json"
                shutil.move(str(args.test_spec), str(failed_spec))
        else:
            args.test_spec.write_bytes(previous_spec)
        raise

    manifest = {
        "config_id": config.config_id,
        "config_path": str(args.config),
        "test_id": test_id,
        "tolerance": f"fixed constant in {entry.fn.__module__}; not calibrated and not written to the spec",
        "model_cache_path": spec.model.cache_path,
        "num_hidden_layers": layers,
        "validated_model_scope": "configured-full-model" if full_model else "frozen-reference",
        "validated_model_name": config.model_name if full_model else spec.model.cache_path,
        "frozen_reference_num_hidden_layers": None if config.is_rl else layers,
        "applicable_tests": spec.applicable_tests,
        "already_listed_before_this_run": already_listed,
        "bootstrapped_reference_free_rl": bootstrap,
        "test_spec": str(args.test_spec),
        "validation_attempts": [validation],
        "validated_report": validation["report"],
    }
    manifest_path = args.output_dir / f"onboarding-{test_id}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(
        f"onboarded {config.config_id} {test_id}: validation=pass, "
        f"applicable_tests={', '.join(spec.applicable_tests)}",
        flush=True,
    )
    print(f"spec: {args.test_spec}", flush=True)
    print(f"manifest: {manifest_path}", flush=True)
    print(f"validated report: {validation['report']}", flush=True)
    return 0


def _run_local_optimizer_calibration(args: argparse.Namespace, config, spec) -> Path:
    """Publish fresh per-arm scalar-norm references, never a legacy full-tensor gate."""
    from transformers import AutoConfig

    from arctic_platform.correctness.harness.config import ArmDefinition
    from arctic_platform.correctness.harness.config import TestTolerance
    from arctic_platform.correctness.harness.execution import _client_backend
    from arctic_platform.correctness.harness.runner import OPTIMIZER_LEARNING_RATE
    from arctic_platform.correctness.harness.runner import execute
    from arctic_platform.correctness.harness.sft import SEED
    from arctic_platform.correctness.harness.sft import load as load_batch
    from arctic_platform.correctness.harness.storage import CRITERIA
    from arctic_platform.correctness.harness.storage import batch_identity
    from arctic_platform.correctness.harness.storage import file_identity
    from arctic_platform.correctness.harness.storage import load_record
    from arctic_platform.correctness.harness.storage import model_identity
    from arctic_platform.correctness.harness.storage import publish_record_set
    from arctic_platform.correctness.harness.storage import require_git_records_dir
    from arctic_platform.correctness.harness.storage import workload_identity
    from arctic_platform.correctness.reference.model_features import uses_mixer_packing

    test_id = "single-step-optimizer"
    criterion = CRITERIA[test_id]
    runs = args.reference_calibration_runs
    if runs != CALIBRATION_RUNS:
        raise ValueError(f"local optimizer norm onboarding requires {CALIBRATION_RUNS} repeats per arm")
    workers = reference_calibration_worker_count(args.reference_calibration_workers, runs=runs)
    records_root = require_git_records_dir(args.reference_records_dir)
    records_root.mkdir(parents=True, exist_ok=True)
    model_config = AutoConfig.from_pretrained(args.optimizer_model_path, trust_remote_code=True)
    vocab_size = int(getattr(model_config, "text_config", model_config).vocab_size)
    arms = [ArmDefinition(arm.name, arm.global_batch_size, arm.max_seq_len) for arm in spec.arms]
    if len(arms) != 2 or {arm.name for arm in arms} != {"gas1", "gas4"}:
        raise ValueError("local optimizer norm onboarding requires frozen GAS1 and GAS4 input arms")
    spec.test_settings[test_id] = {
        "model_cache_path": str(args.optimizer_model_path),
        "num_hidden_layers": args.optimizer_layers,
        "reference_token_budget": args.reference_token_budget,
        "ce_chunk": 2048,
        "learning_rate": OPTIMIZER_LEARNING_RATE,
        "optimizer_dtype": config.optimizer_dtype,
        "calibration_metric": criterion,
    }
    reviewed_gate = _reviewed_gate(args, test_id)
    if reviewed_gate is not None:
        spec.test_settings[test_id]["reviewed_absolute_gate"] = reviewed_gate
    spec.applicable_tests = list(dict.fromkeys([*spec.applicable_tests, test_id]))
    ctx = SimpleNamespace(config_id=config.config_id, cfg=config, spec=spec)
    arm_receipts = {}
    tolerances = {}
    # A new compact-record directory forces fresh norm calibration without replacing retained records.
    with tempfile.TemporaryDirectory(prefix=".optimizer-onboarding-", dir=records_root) as temporary:
        ctx.reference_records_dir = Path(temporary)
        results = execute(
            config,
            spec,
            arms,
            vocab_size=vocab_size,
            select=[test_id],
            reference_token_budget=args.reference_token_budget,
            workdir=args.output_dir,
            prepare_references=True,
            reference_records_dir=ctx.reference_records_dir,
            reference_calibration_runs=runs,
            reference_calibration_workers=workers,
            client_backend=_client_backend(args),
            peft_adapter=_shared_adapter(args, config),
        )
        if results:
            raise ValueError(
                "optimizer reference preparation returned target results instead of reference-only success"
            )
        paths = sorted(
            (ctx.reference_records_dir / reference_config_subpath(config.path, config.config_id) / test_id).glob(
                "*.json"
            )
        )
        if len(paths) != len(arms):
            raise ValueError("optimizer norm publication requires exactly one compact reference for every frozen arm")
        expected_model = model_identity(args.optimizer_model_path)
        initialization = "external-model"
        if config.training.get("peft_config"):
            from arctic_platform.correctness.harness.lora import shared_adapter_identity as adapter_identity

            initialization = adapter_identity(_shared_adapter(args, config, args.optimizer_model_path))
        training = config.effective_training
        expected_training = {
            "fp32_lm_head": bool(training.get("fp32_lm_head", False)),
            "fused_cross_entropy": config.fused_cross_entropy,
            "mixer_packing": uses_mixer_packing(str(args.optimizer_model_path)),
            "matmul_precision": training.get("matmul_precision", "highest"),
            "peft_config": training.get("peft_config"),
            "lm_head_token_chunk_size": config.lm_head_token_chunk_size,
            "lm_head_vocab_chunk_size": training.get("fused_lm_head_vocab_chunk_size", 8192),
            "deterministic": True,
        }
        validated = []
        for path in paths:
            identity = json.loads(path.read_text())["identity"]
            recipe = identity["recipe"]
            inputs = recipe["synthetic_inputs"]
            arm = next((arm for arm in arms if arm.name == inputs["batch"]["name"]), None)
            if arm is None or arm.name in arm_receipts:
                raise ValueError("optimizer reference has an unexpected or duplicate frozen input arm")
            expected_inputs = {
                "version": "private-cpu-generator-v1",
                "seed": SEED,
                "rows": arm.global_batch_size,
                "max_seq_len": arm.max_seq_len,
                "vocab_size": vocab_size,
                "batch": batch_identity(load_batch(args.output_dir / f"batch-{arm.name}.pt")),
            }
            expected_optimizer = {
                "config": config.training["optimizer"],
                "learning_rate": OPTIMIZER_LEARNING_RATE,
                "gradient_clipping": config.training.get("gradient_clipping"),
                "dtype": config.optimizer_dtype,
            }
            if (
                recipe.get("model") != expected_model
                or recipe.get("initialization") != initialization
                or inputs != expected_inputs
                or recipe.get("optimizer") != expected_optimizer
                or recipe.get("attention") != config.reference_attention_implementation
                or recipe.get("token_budget") != args.reference_token_budget
                or recipe.get("ce_chunk") != 2048
                or recipe.get("training") != expected_training
                or identity != workload_identity(ctx, test_id, recipe)
            ):
                raise ValueError("optimizer norm reference does not bind the current fixture, inputs and sources")
            measurements = load_record(ctx, identity)
            gate = measurements["optimizer_norm_gate"]
            provenance = gate["provenance"]
            if not isinstance(provenance, dict) or (
                provenance.get("policy") != "onboarding-norm-repeatability-4x-upward-1e-3-v1"
                or provenance.get("calibration_runs") != runs
                or provenance.get("multiplier") != GATE_SAFETY_FACTOR
                or provenance.get("minimum_gate") != 0.001
            ):
                raise ValueError(f"optimizer norm gate requires fresh criterion-specific {runs}-repeat provenance")
            spread = provenance.get("maximum_pairwise_norm_delta")
            if type(spread) not in {float, int} or not math.isfinite(spread) or spread < 0:
                raise ValueError("optimizer norm calibration spread must be finite and nonnegative")
            tolerance = TestTolerance(
                absolute=gate["absolute"],
                calibration_runs=runs,
                raw_max_same_tensor_range=spread,
                multiplier=GATE_SAFETY_FACTOR,
                computed_gate=GATE_SAFETY_FACTOR * spread,
                worst_tensor=provenance.get("worst_quantity"),
                status=f"reviewed {criterion}; per-arm scalar norm spread, not full-tensor equivalence",
            )
            tolerances[arm.name] = tolerance
            arm_receipts[arm.name] = {"gate": gate, "identity": identity}
            validated.append((arm.name, identity, measurements))
        # Publish both validated arms in one transaction; regression reads each record's own gate.
        ctx.reference_records_dir = records_root
        published = publish_record_set(
            ctx,
            [(identity, measurements) for _, identity, measurements in validated],
            expected_identities=[identity for _, identity, _ in validated],
        )
        for name, identity, measurements in validated:
            path = next(path for path in published.values() if path.name == f"{name}.json")
            arm_receipts[name]["record"] = str(path)
            arm_receipts[name]["record_identity"] = file_identity(path)
    selected = max(tolerances.values(), key=lambda tolerance: tolerance.absolute)
    spec.test_tolerances[test_id] = selected
    spec.test_settings[test_id]["norm_gates_by_arm"] = {
        name: receipt["gate"]["absolute"] for name, receipt in arm_receipts.items()
    }
    output = getattr(args, "_diagnostics_dir", args.output_dir) / "optimizer-reference-repeatability.json"
    output.write_text(
        json.dumps(
            {
                "criterion": criterion,
                "calibration_runs_per_arm": runs,
                "calibration_workers": workers,
                "arms": arm_receipts,
                "tolerance": {
                    "selected_gate": selected.absolute,
                    "scope": "maximum per-arm gate for spec metadata; regression uses each immutable record's gate",
                },
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    )
    spec.write(args.test_spec)
    return output


def _onboard_optimizer_test(args: argparse.Namespace, config) -> int:
    """Calibrate and validate optimizer state independently, preserving the shared fixture."""
    from arctic_platform.correctness.harness.config import TestSpec
    from arctic_platform.correctness.harness.config import config_checksum
    from arctic_platform.correctness.onboarding.synth_model import materialize_pretrained

    if not args.test_spec.exists():
        raise ValueError("optimizer onboarding requires a prepared fixture specification and frozen inputs")
    previous_spec = args.test_spec.read_bytes()
    spec = TestSpec.read(args.test_spec)
    if spec.config_id != config.config_id:
        raise ValueError(f"spec {spec.config_id!r} does not describe config {config.config_id!r}")
    if spec.config_checksum != config_checksum(config):
        raise ValueError("the existing fixture specification does not match the supplied configuration")
    args._admitted_optimizer_validation_bootstrap = _optimizer_validation_bootstrap(args)
    optimizer_model_path, optimizer_layers = _optimizer_reference_model(spec, args.cache_root)
    local_fixture = getattr(args, "local_cortex_fixture", False)
    if local_fixture and (
        optimizer_model_path.resolve() != Path(spec.model.cache_path).resolve()
        or optimizer_layers != spec.model.num_hidden_layers
    ):
        raise ValueError("local optimizer fixture must match the frozen model; a separate fixture is unsupported")
    args.optimizer_model_path = optimizer_model_path
    args.optimizer_layers = optimizer_layers
    with _phase(
        "Phase 1/3",
        "Optimizer Reference Fixture",
        f"using the minimum representative {optimizer_layers}-layer prefix and the frozen input cases",
    ):
        if not local_fixture:
            materialize_pretrained(
                spec.model.source_checkpoint,
                str(optimizer_model_path),
                optimizer_layers,
                vision_depth=spec.model.vision_depth,
            )
        print(f"phase 1/3 complete: reference={optimizer_model_path}", flush=True)
    try:
        with _phase(
            "Phase 2/3",
            "Optimizer Calibration",
            f"Finding tolerance from {CALIBRATION_RUNS} nondeterministic HF reference steps per GAS arm; "
            "completed workers and periodic waits are logged.",
        ):
            calibration_json = Path(
                _resume_phase(args, "calibration", lambda: str(_run_local_optimizer_calibration(args, config, spec)))
            )
            if (getattr(args, "gpu_pool", None) or config.n_gpus) >= 2 * config.n_gpus:
                _resume_phase(args, "references", lambda: _prepare_references(args))
        selected = {"layers": optimizer_layers}
        with _phase("Phase 3/3", "Target Validation", f"Validating the frozen {optimizer_layers}-layer fixture."):
            validation = _resume_phase(args, "validation", lambda: _run_final_regression(args, selected))
            _require_validation_pass(validation, f"final {optimizer_layers}-layer Test 2 regression")
    except BaseException:
        args.test_spec.write_bytes(previous_spec)
        raise

    calibration = json.loads(calibration_json.read_text())
    manifest = {
        "config_id": config.config_id,
        "config_path": str(args.config),
        "test_id": "single-step-optimizer",
        "reference_layers": optimizer_layers,
        "reference_model_path": str(optimizer_model_path),
        "reference_token_budget": args.reference_token_budget,
        "test_spec": str(args.test_spec),
        "calibration": str(calibration_json),
        "selected_gate": calibration["tolerance"]["selected_gate"],
        "validation_attempts": [validation],
        "validated_report": validation["report"],
    }
    if local_fixture:
        manifest["criterion"] = calibration["criterion"]
        manifest["reference_records_by_arm"] = calibration["arms"]
    manifest_path = args.output_dir / "onboarding-t02.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(
        f"onboarded {config.config_id} Test 2: layers={optimizer_layers} "
        f"gate={manifest['selected_gate']:.9e} validation=pass",
        flush=True,
    )
    print(f"spec: {args.test_spec}", flush=True)
    print(f"validated report: {validation['report']}", flush=True)
    return 0


def _parent(args: argparse.Namespace) -> int:
    _validate_storage(args)
    args.checkout_root = _checkout_root(args.config)
    sys.path.insert(0, str(args.checkout_root))

    from arctic_platform.correctness.harness.config import load_config
    from arctic_platform.correctness.harness.config import validate_against_host
    from arctic_platform.correctness.harness.gateway import available_gpus
    from arctic_platform.correctness.harness.storage import ensure_no_interrupted_builds

    config = load_config(args.config)
    placed = _checkpoint_placement(args, config)
    _configure_fixture_target(args, config, [args.test_id])
    if config.is_rl:
        from arctic_platform.correctness.harness.registry import RL_INAPPLICABLE_REASON
        from arctic_platform.correctness.harness.registry import registered_tests

        entry = registered_tests().get(args.test_id)
        if entry is None or entry.compares_to_reference:
            own = sorted(t.test_id for t in registered_tests().values() if not t.compares_to_reference)
            raise ValueError(
                f"{config.config_id}: {RL_INAPPLICABLE_REASON}. Onboarding {args.test_id} freezes a tolerance "
                "against that reference, so there is nothing to onboard for it; the checks that do not use "
                f"the reference are onboarded with --test-id: {', '.join(own)}"
            )
    args.source_checkpoint = _select_source_checkpoint(args.source_checkpoint, config)
    local_fixture = getattr(args, "local_cortex_fixture", False)
    if local_fixture and (
        getattr(args, "backend", "onprem") != "cortex"
        or (config.is_rl and args.test_id != "checkpoint-resume-loss")
        or getattr(args, "local_gateway_full_model", False)
        or args.test_id not in (*CALIBRATED_TEST_IDS, "checkpoint-resume-loss")
    ):
        raise ValueError(
            "local Cortex fixture onboarding requires supervised Cortex gradients or optimizer, or checkpoint-resume"
        )
    if getattr(args, "backend", "onprem") == "cortex":
        from arctic_platform.correctness.harness.execution import _client_backend
        from arctic_platform.correctness.harness.gateway import require_local_cortex_gateway
        from arctic_platform.correctness.harness.gateway import rl_gpu_count

        full_model = getattr(args, "local_gateway_full_model", False)
        rl_fixed_check = (
            config.is_rl
            and args.test_id in {"inference-checkpoint-loss", "rl-weight-sync", "rl-router-replay"}
            and not full_model
        )
        supervised_full_model = (
            not config.is_rl and full_model and args.test_id in {"inference-checkpoint-loss", "e2e-sft-train-validate"}
        )
        supervised_initial_model = (
            not config.is_rl
            and not full_model
            and args.test_id == "inference-checkpoint-loss"
            and getattr(args, "inference_initial_model_dir", None) is not None
        )
        if supervised_initial_model:
            from arctic_platform.correctness.harness.execution import _load_inference_initial_model_dir

            _load_inference_initial_model_dir(
                SimpleNamespace(**{**vars(args), "test": [args.test_id], "all_configs": False})
            )
        if not (rl_fixed_check or supervised_full_model or supervised_initial_model or local_fixture):
            raise ValueError(
                "Cortex onboarding requires a local reference-free RL fixed-gate check or "
                "a local full-model supervised inference/e2e check, pinned initial-model inference, "
                "or an explicit local Cortex fixture"
            )
        require_local_cortex_gateway(_client_backend(args))
        required_gpus = rl_gpu_count(config) if config.is_rl else placed.n_gpus
        pool = getattr(args, "gpu_pool", None) or required_gpus
        if pool < required_gpus:
            raise ValueError(f"GPU pool is smaller than the required {required_gpus} GPUs")
    else:
        _onboarding_preflight(args, placed)
        validate_against_host(
            placed, args._preflight_gpu_capacity if hasattr(args, "_preflight_gpu_capacity") else available_gpus()
        )
        ensure_no_interrupted_builds()
    _onboarding_preflight(args, placed)
    from arctic_platform.correctness.harness.config import GAS1_TOKEN_CAP
    from arctic_platform.correctness.harness.config import correctness_microbatch_tokens
    from arctic_platform.correctness.harness.config import max_sequence_tokens

    requested_tokens = config.max_seq_len if args.tokens is None else min(args.tokens, config.max_seq_len)
    args.tokens = max_sequence_tokens(requested_tokens, config.n_gpus)
    if args.output_dir is None:
        args.output_dir = correctness_workdir("config-onboarding-") / config.config_id
    if args.test_spec is None:
        args.test_spec = Path(__file__).resolve().parent.parent / "specs" / f"{config.config_id}.json"
    else:
        args.test_spec = args.test_spec.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    requested_reference_budget = (
        args.reference_token_budget
        if args.reference_token_budget is not None
        else correctness_microbatch_tokens(config.max_tokens_per_mb)
    )
    args.reference_token_budget = min(requested_reference_budget, GAS1_TOKEN_CAP)
    _resume_setup(args)
    kind = _onboarding_kind(args.test_id)
    if kind == "single-step-optimizer":
        if not args.test_spec.exists():
            _prepare_onboarding_fixture(args, config)
        return _onboard_optimizer_test(args, config)
    if kind == "checkpoint-resume-loss":
        return _onboard_checkpoint_resume(args, config)
    if kind == FIXED_TOLERANCE:
        return _onboard_fixed_tolerance_test(args, config)

    from arctic_platform.correctness.harness.config import TestSpec

    selected, full_layers, period = _prepare_onboarding_fixture(args, config)
    observations = [selected]

    previous_spec = args.test_spec.read_bytes()
    spec = TestSpec.read(args.test_spec)
    frozen_tolerance = spec.test_tolerances.get(args.test_id)
    try:
        with _phase(
            "Phase 2/3",
            "Gradient Calibration",
            (
                f"Preserving reviewed tolerance {frozen_tolerance.absolute:.9e} from the frozen specification."
                if frozen_tolerance is not None
                else f"Finding tolerance from {CALIBRATION_RUNS} nondeterministic HF reference runs per GAS arm."
            ),
        ):
            spec.applicable_tests = list(dict.fromkeys([*spec.applicable_tests, args.test_id]))
            spec.write(args.test_spec)
            if frozen_tolerance is None:
                calibration_json = Path(
                    _resume_phase(
                        args,
                        "calibration",
                        lambda: str(_render_and_run_calibration(args, selected)),
                    )
                )
            else:
                calibration_json = getattr(args, "_diagnostics_dir", args.output_dir) / "reference-repeatability.json"
                calibration_json.write_text(
                    json.dumps(
                        {
                            "tolerance": {"selected_gate": frozen_tolerance.absolute},
                            "reused_spec_tolerance": json.loads(previous_spec)["test_tolerances"][args.test_id],
                        },
                        indent=2,
                        sort_keys=True,
                    )
                    + "\n"
                )
            calibration = json.loads(calibration_json.read_text())
            reviewed_gate = _reviewed_gate(args, args.test_id)
            if reviewed_gate is not None:
                calibrated_gate = calibration["tolerance"]["selected_gate"]
                if frozen_tolerance is not None and reviewed_gate != frozen_tolerance.absolute:
                    raise ValueError("a reviewed gate cannot replace an existing frozen gradient gate")
                calibrated_spec = TestSpec.read(args.test_spec)
                tolerance = calibrated_spec.test_tolerances[args.test_id]
                tolerance.absolute = reviewed_gate
                if frozen_tolerance is None:
                    tolerance.status += "; acceptance uses the explicitly reviewed absolute gate"
                calibrated_spec.write(args.test_spec)
                calibration["tolerance"].update(
                    calibrated_gate=calibrated_gate,
                    reviewed_absolute_gate=reviewed_gate,
                    selected_gate=reviewed_gate,
                )
                calibration_json.write_text(json.dumps(calibration, indent=2, sort_keys=True) + "\n")
            if local_fixture:
                _stage(
                    "Reference",
                    "Deterministic Baseline Preparation",
                    "Preparing compact HF records for GAS1 and GAS4 before target validation.",
                )
                _resume_phase(args, "references", lambda: _prepare_references(args))
        with _phase("Phase 3/3", "Target Validation", f"Validating the frozen {selected['layers']}-layer fixture."):
            validation = _resume_phase(args, "validation", lambda: _run_final_regression(args, selected))
            _require_validation_pass(validation, f"final {selected['layers']}-layer regression")
    except BaseException:
        args.test_spec.write_bytes(previous_spec)
        raise

    manifest = {
        "config_id": config.config_id,
        "config_path": str(args.config),
        "architecture_period": period,
        "source_layers": full_layers,
        "sizing_policy": "minimum prefix containing every attention-layer type, with a four-layer floor",
        "sizing_observations": observations,
        "selected_layers": selected["layers"],
        "sizing_reference_attention": config.reference_attention_implementation,
        "calibration_reference_attention": config.reference_attention_implementation,
        "first_oom_layers": None,
        "test_spec": str(args.test_spec),
        "calibration": str(calibration_json),
        "selected_gate": calibration["tolerance"]["selected_gate"],
        "validation_attempts": [validation],
        "validated_report": validation["report"],
    }
    if getattr(args, "reuse_sizing", None) is not None:
        manifest["reused_sizing"] = {
            "path": str(args.reuse_sizing),
            "sha256": args.reuse_sizing_sha256,
        }
    manifest_path = args.output_dir / "onboarding.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(
        f"onboarded {config.config_id}: layers={selected['layers']} "
        f"peak={selected['peak_gib']:.3f} GiB gate={manifest['selected_gate']:.9e} "
        "validation=pass",
        flush=True,
    )
    print(f"spec: {args.test_spec}", flush=True)
    print(f"manifest: {manifest_path}", flush=True)
    print(f"validated report: {validation['report']}", flush=True)
    return 0


def add_arguments(parser: argparse.ArgumentParser) -> None:
    from arctic_platform.correctness.harness.execution import add_connection_arguments
    from arctic_platform.correctness.harness.registry import registered_tests

    add_connection_arguments(parser)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--source-checkpoint",
        help="override the training config model_name with a local path or another Hub model",
    )
    parser.add_argument("--cache-root", type=Path, default=Path("/data-fast/base-models/synthetic"))
    parser.add_argument("--test-spec", type=Path)
    parser.add_argument(
        "--checkpoint-training-gpus",
        type=int,
        help=(
            "explicit supervised checkpoint calibration and validation placement; reviewed config and arms stay fixed"
        ),
    )
    parser.add_argument(
        "--inference-sampling-topology",
        type=int,
        nargs=3,
        metavar=("GPUS", "TP", "PP"),
        help="explicit original Flash-Next16 sampling allocation, TP and PP for final inference validation",
    )
    parser.add_argument("--inference-export-allocation", type=Path, help="same-job local inference allocation JSON")
    parser.add_argument("--inference-export-allocation-sha256", help="full SHA256 of the allocation JSON bytes")
    parser.add_argument(
        "--dense-checkpoint-allocation", type=Path, help="same-job local dense optimizer allocation JSON"
    )
    parser.add_argument(
        "--dense-checkpoint-allocation-sha256", help="full SHA256 of the dense optimizer allocation JSON bytes"
    )
    parser.add_argument(
        "--inference-initial-model-dir",
        type=Path,
        help="already admitted absolute FAST model directory for initial local Cortex inference training only",
    )
    parser.add_argument(
        "--test-id",
        "--test",
        default="all",
        help=(
            "onboard one check, or all applicable checks (default); prerequisites are automatic; available checks: "
            + ", ".join(registered_tests())
        ),
    )
    parser.add_argument(
        "--reference-tests",
        nargs="+",
        help="prepare these HF checks together using the same workload; requires --prepare-references",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--tokens", type=int)
    parser.add_argument("--reference-token-budget", type=int)
    parser.add_argument("--probe-layers", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--probe-output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument(
        "--reuse-sizing",
        type=Path,
        help="reuse a reviewed source-bound sizing receipt, then continue calibration and validation",
    )
    parser.add_argument("--reuse-sizing-sha256", help="full SHA256 of the immutable sizing reuse receipt")
    parser.add_argument(
        "--prepare-references",
        action="store_true",
        help="prepare or reuse compact Git HF references from an existing frozen spec; run no target",
    )
    parser.add_argument(
        "--reference-records-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "reference_data",
    )
    parser.add_argument("--reference-calibration-runs", type=int, default=CALIBRATION_RUNS)
    parser.add_argument(
        "--reviewed-gate",
        action="append",
        type=_reviewed_gate_argument,
        help="TEST=absolute gate retained during fresh calibration; repeat once per selected test",
    )
    parser.add_argument(
        "--peft-adapter",
        type=Path,
        help="optional standard PEFT adapter under /data-fast; otherwise generate upstream-default LoRA factors",
    )
    parser.add_argument(
        "--reference-calibration-workers",
        type=int,
        default=None,
        help="concurrent HF reference workers (default: available GPUs on this node, capped at 8)",
    )
    parser.add_argument(
        "--local-gateway-full-model",
        action="store_true",
        help="explicit full-model selection for inference; local supervised E2E selects it automatically",
    )
    parser.add_argument(
        "--local-cortex-fixture",
        action="store_true",
        help="validate the reduced supervised gradient or optimizer fixture through a local DSS gateway",
    )
    parser.add_argument(
        "--optimizer-validation-bootstrap",
        type=Path,
        help="source-pinned caller bootstrap for final local Cortex optimizer validation only",
    )
    parser.add_argument("--optimizer-validation-bootstrap-sha256", help="full SHA256 of the caller bootstrap")
    parser.add_argument("--optimizer-validation-config", type=Path, help="private caller bootstrap configuration")
    parser.add_argument("--optimizer-validation-config-sha256", help="full SHA256 of the private caller configuration")


def _prepare_references(args: argparse.Namespace) -> int:
    """Prepare an existing workload without resizing models or rewriting historical gates."""
    from transformers import AutoConfig

    from arctic_platform.client import CortexConfig
    from arctic_platform.correctness.harness.config import ArmDefinition
    from arctic_platform.correctness.harness.config import TestSpec
    from arctic_platform.correctness.harness.config import config_checksum
    from arctic_platform.correctness.harness.config import load_config
    from arctic_platform.correctness.harness.config import placement_widths
    from arctic_platform.correctness.harness.config import scaled_for_placement
    from arctic_platform.correctness.harness.execution import _client_backend
    from arctic_platform.correctness.harness.runner import execute
    from arctic_platform.correctness.harness.storage import CRITERIA
    from arctic_platform.correctness.harness.storage import require_git_records_dir

    selection = args.reference_tests or [args.test_id]
    if any(test_id not in CRITERIA for test_id in selection):
        raise ValueError("--prepare-references supports only the three HF single-GPU checks")
    args.reference_records_dir = require_git_records_dir(args.reference_records_dir)
    config = load_config(args.config)
    if not config.has_training:
        raise ValueError(
            f"{config.config_id}: correctness onboarding requires a training sub-job; this is inference-only"
        )
    spec_path = args.test_spec or Path(__file__).resolve().parents[1] / "specs" / f"{config.config_id}.json"
    spec = TestSpec.read(spec_path)
    if config.is_rl or spec.config_checksum != config_checksum(config) or spec.config_id != config.config_id:
        raise ValueError("reference preparation requires the matching reviewed SFT config and frozen spec")
    for test_id in selection:
        if test_id not in spec.applicable_tests:
            raise ValueError(f"{test_id} is not applicable to {config.config_id}")
    if args.local_gateway_full_model and selection != ["e2e-sft-train-validate"]:
        raise ValueError("full-model reference mode is only for E2E")
    _onboarding_preflight(args, config, selection)
    model = AutoConfig.from_pretrained(spec.model.cache_path, trust_remote_code=True)
    vocab_size = int(getattr(model, "text_config", model).vocab_size)
    configured = any(
        getattr(args, name, None) or os.environ.get(f"ARCTIC_CORTEX_{name.upper()}") for name in ("base_url", "host")
    )
    # Reference-only execution needs the Cortex record format, not a reachable target service.
    backend = _client_backend(args) if configured else CortexConfig(base_url="http://127.0.0.1:1")
    arms = [ArmDefinition(arm.name, arm.global_batch_size, arm.max_seq_len) for arm in spec.arms]
    first_two_only = all(test_id in CALIBRATED_TEST_IDS for test_id in selection)
    widths = (
        placement_widths(config.n_gpus, getattr(args, "gpu_pool", None) or config.n_gpus)
        if first_two_only
        else [config.n_gpus]
    )
    for width in widths:
        execute(
            config.at_gpu_width(width),
            spec,
            scaled_for_placement(arms, width // config.n_gpus),
            vocab_size=vocab_size,
            select=selection,
            reference_token_budget=args.reference_token_budget,
            workdir=(
                args.output_dir / f"gpu{width}" if first_two_only and args.output_dir is not None else args.output_dir
            ),
            prepare_references=True,
            reference_records_dir=args.reference_records_dir,
            reference_calibration_runs=args.reference_calibration_runs,
            reference_calibration_workers=args.reference_calibration_workers,
            client_backend=backend,
            local_gateway_full_model=args.local_gateway_full_model,
            peft_adapter=_shared_adapter(args, config),
        )
    return 0


def run(args: argparse.Namespace) -> int:
    from arctic_platform.correctness.harness.config import config_id
    from arctic_platform.correctness.harness.config import load_config
    from arctic_platform.correctness.harness.config import local_config_path
    from arctic_platform.correctness.harness.execution import _load_dense_checkpoint_allocation
    from arctic_platform.correctness.harness.execution import _load_inference_export_allocation
    from arctic_platform.correctness.harness.execution import _load_inference_initial_model_dir
    from arctic_platform.correctness.harness.registry import registered_tests

    for test_id in CALIBRATED_TEST_IDS:
        _reviewed_gate(args, test_id)
    if args.test_id == "all" and (getattr(args, "prepare_references", False) or args.probe_layers is not None):
        args.test_id = "single-step-grads"
    if args.test_id != "all" and not getattr(args, "prepare_references", False):
        _onboarding_kind(args.test_id)
    if getattr(args, "inference_export_allocation", None) is not None:
        args.inference_export_allocation = Path(args.inference_export_allocation).resolve()
    if getattr(args, "dense_checkpoint_allocation", None) is not None:
        args.dense_checkpoint_allocation = Path(args.dense_checkpoint_allocation).resolve()
    _load_dense_checkpoint_allocation(
        SimpleNamespace(**{**vars(args), "test": [args.test_id], "all_configs": False}),
        allow_automatic_gateway=True,
    )
    _load_inference_export_allocation(SimpleNamespace(**{**vars(args), "test": [args.test_id], "all_configs": False}))
    _load_inference_initial_model_dir(SimpleNamespace(**{**vars(args), "test": [args.test_id], "all_configs": False}))
    _optimizer_validation_bootstrap(args)
    if getattr(args, "local_cortex_fixture", False) and (
        args.probe_layers is not None
        or (
            getattr(args, "prepare_references", False)
            and (args.reference_tests or [args.test_id]) != ["e2e-sft-train-validate"]
        )
    ):
        raise ValueError(
            "local Cortex fixture selection is only for onboarding with final target validation "
            "or reduced E2E reference preparation"
        )
    topology = getattr(args, "inference_sampling_topology", None)
    if topology is not None and (
        getattr(args, "prepare_references", False)
        or args.probe_layers is not None
        or args.test_id != "inference-checkpoint-loss"
    ):
        raise ValueError("explicit inference sampling topology is only for final inference onboarding")
    reuse = getattr(args, "reuse_sizing", None)
    reuse_sha256 = getattr(args, "reuse_sizing_sha256", None)
    if (reuse is None) != (reuse_sha256 is None):
        raise ValueError("--reuse-sizing and --reuse-sizing-sha256 must be supplied together")
    if reuse is not None and (
        getattr(args, "prepare_references", False)
        or args.probe_layers is not None
        or args.test_id != "single-step-grads"
    ):
        raise ValueError("sizing reuse is only supported for gradient onboarding, not probes or reference prep")
    _validate_storage(args)
    args.config = local_config_path(args.config)
    config = load_config(args.config)
    if not config.has_training:
        raise ValueError(
            f"{config.config_id}: correctness onboarding requires a training sub-job; this is inference-only"
        )
    selection = args.reference_tests or (list(registered_tests()) if args.test_id == "all" else [args.test_id])
    from arctic_platform.correctness.harness.execution import _configure_e2e_model

    _configure_e2e_model(args, config, selection)
    if not config.is_rl and set(selection).intersection(CALIBRATED_TEST_IDS):
        validate_first_two_model_dtype(config)
    if args.reference_records_dir is not None:
        args.reference_records_dir = args.reference_records_dir.resolve()

    if getattr(args, "peft_adapter", None) is not None:
        if (
            args.test_id not in {"single-step-grads", "single-step-optimizer"}
            or getattr(args, "reference_tests", None)
            and not set(args.reference_tests) <= {"single-step-grads", "single-step-optimizer"}
            or not getattr(args, "prepare_references", False)
            and getattr(args, "backend", "onprem") != "onprem"
        ):
            raise ValueError("--peft-adapter requires on-prem first-two SFT onboarding or reference preparation")
        _onboarding_preflight(args, config)
        args.peft_adapter = _shared_adapter(args, config)
    if getattr(args, "prepare_references", False):
        if args.probe_layers is not None:
            raise ValueError("reference preparation cannot be combined with model sizing")
        selection = args.reference_tests or [args.test_id]
        label = selection[0] if len(selection) == 1 else "combined reference preparation"
        with _onboarding_test_time(args, label):
            return _prepare_references(args)
    if getattr(args, "reference_tests", None):
        raise ValueError("--reference-tests requires --prepare-references")
    if args.probe_layers is not None:
        if args.probe_output is None:
            raise ValueError("sizing worker requires --probe-output")
        args.checkout_root = _checkout_root(args.config)
        sys.path.insert(0, str(args.checkout_root))
        args.probe_output = args.probe_output.resolve()
        return _probe_worker(args)
    spec_path = Path(
        args.test_spec or Path(__file__).resolve().parents[1] / "specs" / f"{config_id(args.config)}.json"
    ).resolve()
    if args.test_id == "all" or not spec_path.exists():
        return _onboard_configuration(args)
    spec, summary = _onboarding_state(args, config, spec_path)
    completed = _completed_onboarding(args, spec, summary, args.test_id)
    if completed is not None:
        print(f"skip {args.test_id}: already onboarded for {config.config_id}", flush=True)
        results = {**summary.get("results", {}), args.test_id: completed}
        _save_onboarding_summary(args, config, spec_path, results, skipped_tests=[args.test_id])
        if hasattr(args, "_diagnostics_dir"):
            report = args._diagnostics_dir / "report.md"
            report.write_text(
                f"# Onboarding Report\n\nConfig: `{config.config_id}`\n\n"
                f"Skipped `{args.test_id}`: already onboarded for the matching frozen workload.\n\n"
                "No calibration or target validation was run in this attempt.\n",
                encoding="utf-8",
            )
            print(f"Report: {report}", flush=True)
        return _combined_references_after_explicit_check(args, config, spec_path, onboarded=False)
    # The request as given: _parent resolves options such as source_checkpoint in place.
    request = argparse.Namespace(**vars(args))
    with _onboarding_test_log(args) as test_log, _onboarding_test_time(args, args.test_id):
        try:
            options = _onboarding_options(args)
            runtime_identity = _onboarding_runtime_identity(_onboarding_runtime_sources())
            code = _parent(args)
        except Exception as exc:
            _save_onboarding_summary(
                args,
                config,
                spec_path,
                {
                    **summary.get("results", {}),
                    args.test_id: {
                        "status": "failed",
                        "reason": _failure_reason(exc, test_log),
                        "log": str(test_log) if test_log is not None else None,
                    },
                },
            )
            raise
        reason = None
        if code != 0:
            reason = f"Onboarding process exited {code}."
            if test_log is not None:
                reason += f"\nLast onboarding output:\n{_log_tail(test_log)}"
            reason += _failure_log_detail(test_log)
            _onboarding_failure(reason)
    spec, _ = _onboarding_state(args, config, spec_path)
    result = {
        "status": "onboarded" if code == 0 else "failed",
        "exit_code": code,
        "output_dir": str(getattr(args, "output_dir", None)),
        "elapsed_seconds": args._onboarding_times[args.test_id],
        "spec_identity": _onboarding_spec_identity(spec, args.test_id) if code == 0 else None,
        "options": options,
        "runtime_identity": runtime_identity if code == 0 else None,
    }
    if test_log is not None:
        result["log"] = str(test_log)
    if reason is not None:
        result["reason"] = reason
    _save_onboarding_summary(
        args, config, spec_path, {**summary.get("results", {}), args.test_id: result}, skipped_tests=[]
    )
    if code == 0:
        code = _combined_references_after_explicit_check(request, config, spec_path, onboarded=True)
    return code


def _prepare_combined_references(
    args: argparse.Namespace, spec_path: Path, references: list[str], output: Path | None
) -> tuple[str | None, str | None]:
    """Prepare the HF records a regression selecting all of ``references`` reads: (error, unsafe cleanup)."""
    from arctic_platform.correctness.harness.gateway import UnsafeCleanupError

    if output is None:
        output = Path(args.output_dir) if args.output_dir is not None else correctness_workdir("config-onboarding-")
    preparation = argparse.Namespace(
        **{
            **vars(args),
            "test_id": references[0],
            "test_spec": spec_path,
            "reference_tests": references,
            "output_dir": output / "combined-references",
        }
    )
    preparation_error = unsafe_cleanup = None
    with _onboarding_test_time(args, "combined reference preparation"):
        try:
            _prepare_references(preparation)
        except UnsafeCleanupError as exc:
            unsafe_cleanup = str(exc)
            preparation_error = f"unsafe worker cleanup: {exc}"
            traceback.print_exc()
            _onboarding_failure(f"combined reference preparation: {preparation_error}")
        except Exception as exc:
            preparation_error = str(exc)
            traceback.print_exc()
            _onboarding_failure(f"combined reference preparation: {exc}")
    return preparation_error, unsafe_cleanup


def _combined_references_after_explicit_check(
    args: argparse.Namespace, config, spec_path: Path, *, onboarded: bool
) -> int:
    """Leave an explicit first-step onboarding with the records a regression of both checks reads.

    Such a regression measures each case once for both checks, so its single-step-grads record has the optimizer
    identity (``with-optimizer/``), which neither single-check onboarding writes. Default-all onboarding prepares it
    after the second check; an explicit onboarding of either check prepares it once the other one is onboarded too,
    and retries it after a recorded failure, so per-check and default-all onboarding leave the same records.
    """
    spec, summary = _onboarding_state(args, config, spec_path)
    references = [
        test_id for test_id in CALIBRATED_TEST_IDS if _completed_onboarding(args, spec, summary, test_id) is not None
    ]
    if args.test_id not in references or len(references) < 2:
        return 0
    if not onboarded and summary.get("combined_reference_error") is None:
        return 0
    error, _ = _prepare_combined_references(args, spec_path, references, None)
    _save_onboarding_summary(
        args,
        config,
        spec_path,
        summary.get("results", {}),
        combined_reference_error=error,
        combined_reference_elapsed_seconds=args._onboarding_times.get("combined reference preparation"),
    )
    return int(error is not None)


def _onboard_configuration(args: argparse.Namespace) -> int:
    """Resolve a config-only onboarding request and retain each check's actual result."""
    from arctic_platform.correctness.harness.config import load_config
    from arctic_platform.correctness.harness.execution import _configure_e2e_model
    from arctic_platform.correctness.harness.gateway import UnsafeCleanupError
    from arctic_platform.correctness.harness.registry import onboarding_inapplicable_reason
    from arctic_platform.correctness.harness.registry import registered_tests
    from arctic_platform.correctness.harness.report import total_duration
    from arctic_platform.correctness.harness.storage import CRITERIA

    if not hasattr(args, "_onboarding_times"):
        args._onboarding_times = {}
    config = load_config(args.config)
    tests = registered_tests()
    requested = list(tests) if args.test_id == "all" else [args.test_id]
    selected = []
    results = {}
    for test_id in requested:
        reason = onboarding_inapplicable_reason(tests[test_id], config)
        if reason:
            results[test_id] = {"status": "inapplicable", "reason": reason}
            print(f"skip {test_id}: {reason}", flush=True)
        else:
            selected.append(test_id)
    selected.sort(
        key=lambda test_id: (
            (
                0
                if test_id == "single-step-grads"
                else 1 if test_id == "single-step-optimizer" else 3 if test_id == "checkpoint-resume-loss" else 2
            ),
            test_id,
        )
    )
    spec_path = (
        Path(args.test_spec).resolve()
        if args.test_spec is not None
        else Path(__file__).resolve().parents[1] / "specs" / f"{config.config_id}.json"
    )
    spec, previous = _onboarding_state(args, config, spec_path)
    retained = dict(previous.get("results", {}))
    pending = []
    skipped = []
    for test_id in selected:
        completed = _completed_onboarding(args, spec, previous, test_id)
        if completed is None:
            pending.append(test_id)
        else:
            results[test_id] = completed
            skipped.append(test_id)
            print(f"skip {test_id}: already onboarded for {config.config_id}", flush=True)
    selected = pending
    output = Path(args.output_dir) if args.output_dir is not None else None
    queue = list(selected)
    if (
        selected
        and not config.is_rl
        and not spec_path.exists()
        and any(test_id not in CALIBRATED_TEST_IDS for test_id in selected)
        and "single-step-grads" not in queue
    ):
        queue.insert(0, "single-step-grads")
        print("preparing the gradient fixture required by the selected check", flush=True)
    unsafe_cleanup = None
    for index, test_id in enumerate(queue, start=1):
        if unsafe_cleanup:
            results[test_id] = {"status": "not_run", "reason": f"unsafe worker cleanup: {unsafe_cleanup}"}
            continue
        child = argparse.Namespace(
            **{
                **vars(args),
                "test_id": test_id,
                "test_spec": spec_path,
                "output_dir": output / test_id if output is not None else None,
            }
        )
        if test_id == "single-step-grads" and test_id not in selected:
            # A full-model E2E request still builds its shared spec with a reduced gradient fixture.
            child.local_gateway_full_model = False
        if hasattr(args, "_diagnostics_dir"):
            child._diagnostics_dir = args._diagnostics_dir / test_id
        with _onboarding_test_log(child) as test_log, _onboarding_test_time(child, test_id):
            _stage(f"Onboarding {index}/{len(queue)}", test_id.replace("-", " "), f"Config: {config.config_id}")
            try:
                _configure_e2e_model(child, config, [test_id])
                options = _onboarding_options(child)
                runtime_identity = _onboarding_runtime_identity(_onboarding_runtime_sources())
                _onboarding_preflight(child, config, [test_id])
                if output is None:
                    output = correctness_workdir("config-onboarding-")
                child.output_dir = output / test_id
                code = _parent(child)
                results[test_id] = {
                    "status": "onboarded" if code == 0 else "failed",
                    "exit_code": code,
                    "output_dir": str(child.output_dir),
                }
                if code != 0:
                    reason = f"Onboarding process exited {code}."
                    if test_log is not None:
                        reason += f"\nLast onboarding output:\n{_log_tail(test_log)}"
                    results[test_id]["reason"] = reason + _failure_log_detail(test_log)
                    _onboarding_failure(f"{test_id}: {results[test_id]['reason']}")
            except UnsafeCleanupError as exc:
                unsafe_cleanup = str(exc)
                results[test_id] = {"status": "failed", "reason": _failure_reason(exc, test_log), "exit_code": 1}
                traceback.print_exc()
                _onboarding_failure(f"{test_id}: {results[test_id]['reason']}")
            except Exception as exc:
                results[test_id] = {"status": "failed", "reason": _failure_reason(exc, test_log), "exit_code": 1}
                traceback.print_exc()
                _onboarding_failure(f"{test_id}: {results[test_id]['reason']}")
        if test_log is not None:
            results[test_id]["log"] = str(test_log)
        results[test_id]["elapsed_seconds"] = args._onboarding_times[test_id]
        if results[test_id]["status"] == "onboarded":
            current_spec, _ = _onboarding_state(args, config, spec_path)
            results[test_id]["spec_identity"] = _onboarding_spec_identity(current_spec, test_id)
            results[test_id]["options"] = options
            results[test_id]["runtime_identity"] = runtime_identity
        _save_onboarding_summary(args, config, spec_path, {**retained, **results})
        current_spec, _ = _onboarding_state(args, config, spec_path)
        for completed_id in list(skipped):
            if _completed_onboarding(args, current_spec, {"results": results}, completed_id) is None:
                skipped.remove(completed_id)
                results.pop(completed_id)
                queue.append(completed_id)
                print(f"rebuilding {completed_id}: its frozen workload changed during onboarding", flush=True)
    references = [
        test_id
        for test_id in requested
        if test_id in CRITERIA and results[test_id]["status"] == "onboarded"
        # Full-model E2E references were prepared independently; do not replace them with reduced records.
        and not (
            test_id == "e2e-sft-train-validate" and results[test_id].get("options", {}).get("local_gateway_full_model")
        )
    ]
    preparation_error = previous.get("combined_reference_error")
    if (
        not unsafe_cleanup
        and len(references) > 1
        and (any(test_id in references for test_id in queue) or preparation_error)
    ):
        preparation_error, unsafe_cleanup = _prepare_combined_references(args, spec_path, references, output)
    summary = _save_onboarding_summary(
        args,
        config,
        spec_path,
        {**retained, **results},
        skipped_tests=skipped,
        combined_reference_error=preparation_error,
        combined_reference_elapsed_seconds=args._onboarding_times.get("combined reference preparation"),
    )
    destination = spec_path.with_suffix(".onboarding.json")
    print("\nOnboarding results:", flush=True)
    for test_id in requested:
        result = results[test_id]
        status = "already onboarded (skipped)" if test_id in skipped else result["status"]
        print(f"  {test_id}: {status}", flush=True)
        if result.get("reason"):
            print(f"    {result['reason']}", flush=True)
    counts = {
        status: sum(result["status"] == status for result in results.values())
        for status in ("onboarded", "failed", "inapplicable", "not_run")
    }
    tally = (
        f"{counts['onboarded'] - len(skipped)} succeeded, {counts['failed']} failed, "
        f"{len(skipped)} already onboarded, {counts['inapplicable']} inapplicable, {counts['not_run']} not run"
    )
    print(f"Summary: {tally}", flush=True)
    if hasattr(args, "_diagnostics_dir"):
        (args._diagnostics_dir / "onboarding.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        lines = ["# Onboarding Report", "", f"Config: `{config.config_id}`", "", f"Summary: {tally}", ""]
        for test_id, result in results.items():
            lines.extend(
                [
                    f"## {test_id}",
                    "",
                    f"Status: {result['status']}",
                    "",
                    (
                        "Onboarding time: not run (already onboarded)"
                        if test_id in skipped
                        else (
                            f"Onboarding time: {total_duration(result['elapsed_seconds'])}"
                            if "elapsed_seconds" in result
                            else "Onboarding time: not run"
                        )
                    ),
                    "",
                    result.get("reason", f"Exit code: {result.get('exit_code', 'not run')}"),
                    "",
                ]
            )
        if preparation_error:
            lines.extend(["## Combined Reference Failure", "", preparation_error, ""])
        if "combined reference preparation" in args._onboarding_times:
            lines.extend(
                [
                    (
                        "Combined reference preparation time: "
                        f"{total_duration(args._onboarding_times['combined reference preparation'])}"
                    ),
                    "",
                ]
            )
        lines.extend(
            [
                "## Retry",
                "",
                (
                    "Resolve the reported prerequisite or execution failure, then repeat the same onboarding command. "
                    "Completed phases are reused only while their inputs, environment and retained artifacts match. "
                    "Missing or changed artifacts are rebuilt; failed validation is never counted as completed."
                ),
                "",
                "Complete console output and tracebacks: [onboarding.log](onboarding.log)",
                "",
            ]
        )
        report_path = args._diagnostics_dir / "report.md"
        report_path.write_text("\n".join(lines), encoding="utf-8")
        print(f"Report: {report_path}", flush=True)
    print(f"onboarding summary: {destination}", flush=True)
    print(f"spec: {spec_path}" if spec_path.exists() else "no specification was published", flush=True)
    return int(preparation_error is not None or any(result["status"] == "failed" for result in results.values()))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Size, calibrate, and freeze one config-specific correctness test",
    )
    add_arguments(parser)
    return logged_run(parser.parse_args(argv))


def _reviewed_gate_argument(value: str) -> tuple[str, float]:
    try:
        test_id, raw = value.split("=", 1)
        gate = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected TEST=positive-finite-absolute-gate") from exc
    if test_id not in CALIBRATED_TEST_IDS or not math.isfinite(gate) or gate <= 0:
        raise argparse.ArgumentTypeError("reviewed gate requires a supported test and positive finite value")
    return test_id, gate


def _reviewed_gate(args: argparse.Namespace, test_id: str) -> float | None:
    gates = getattr(args, "reviewed_gate", None) or []
    if len(dict(gates)) != len(gates):
        raise ValueError("each test may have only one --reviewed-gate")
    return dict(gates).get(test_id)


def _onboarding_runtime_sources() -> dict:
    """Use the same capture/reference code and environment binding as phase retries."""
    root = Path(__file__).resolve().parents[1]
    versions = {}
    for name in ("torch", "transformers", "huggingface-hub", "peft", "deepspeed", "ray", "dss", "dss-client"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {
        "python": sys.executable,
        "dependencies": versions,
        "code": {
            str(path.relative_to(root)): _checkpoint_file_identity(path)
            for folder in ("onboarding", "harness", "reference", "checks")
            for path in sorted((root / folder).rglob("*.py"))
        },
    }


def _onboarding_runtime_identity(sources: dict) -> str:
    projection = {name: sources[name] for name in ("python", "dependencies", "code")}
    return hashlib.sha256(json.dumps(projection, sort_keys=True).encode()).hexdigest()


def _prepare_onboarding_fixture(args: argparse.Namespace, config) -> tuple[dict, int, int]:
    """Freeze shared model and inputs without declaring any check successfully onboarded."""
    from arctic_platform.correctness.harness.config import TestSpec
    from arctic_platform.correctness.harness.config import config_checksum

    full_layers, period, representative_layers = _model_shape(str(args.source_checkpoint))
    with _phase("Phase 1/3", "Representative Fixture Preparation"):
        if args.test_spec.exists():
            spec = TestSpec.read(args.test_spec)
            if spec.config_id != config.config_id or spec.config_checksum != config_checksum(config):
                raise ValueError("the existing fixture specification does not match the supplied configuration")
            selected = {
                "status": "fit",
                "layers": spec.model.num_hidden_layers,
                "peak_gib": spec.model.measured_reference_peak_gib or 0.0,
            }
            print(f"Reusing frozen model and inputs from {args.test_spec}", flush=True)
        else:
            if getattr(args, "reuse_sizing", None) is not None:
                selected = _resume_phase(args, "sizing", lambda: _reuse_sizing(args, representative_layers))
            else:
                selected = _resume_phase(args, "sizing", lambda: _run_probe(args, representative_layers))
            if selected["status"] == "oom":
                raise RuntimeError(f"the minimum representative configuration ({representative_layers} layers) OOMs")
            if selected["status"] != "fit":
                raise RuntimeError(
                    f"unexpected sizing status {selected['status']!r} for {representative_layers} layers"
                )
            _stage("Reference", "Fixture Preparation", "Writing the shared fixture specification and frozen inputs.")
            _resume_phase(args, "fixture", lambda: _write_initial_spec(args, selected, None))
            spec = TestSpec.read(args.test_spec)
            spec.applicable_tests = []
            spec.test_tolerances = {}
            spec.test_settings = {}
            spec.write(args.test_spec)
        print(f"phase 1/3 complete: selected={selected['layers']} layers peak={selected['peak_gib']:.3f} GiB")
    return selected, full_layers, period


def _run_optimizer_calibration(args: argparse.Namespace) -> Path:
    """Calibrate full-tensor optimizer deltas across a set of nondeterministic reference runs."""
    args.output_dir = require_data_fast_path(args.output_dir, label="optimizer calibration work directory")
    model_path = require_data_fast_path(args.optimizer_model_path, label="optimizer calibration model cache")

    from decimal import ROUND_CEILING
    from decimal import Decimal

    import torch
    from tqdm.auto import tqdm
    from transformers import AutoConfig

    from arctic_platform.correctness.checks.optimizer_state import max_pairwise_optimizer_delta
    from arctic_platform.correctness.harness.config import TestSpec
    from arctic_platform.correctness.harness.config import TestTolerance
    from arctic_platform.correctness.harness.config import config_checksum
    from arctic_platform.correctness.harness.config import load_config
    from arctic_platform.correctness.harness.report import reference_progress
    from arctic_platform.correctness.harness.runner import run_reference
    from arctic_platform.correctness.harness.sft import SEED
    from arctic_platform.correctness.harness.sft import build_synthetic_batch as build_batch
    from arctic_platform.correctness.harness.sft import save
    from arctic_platform.correctness.harness.sft import trained_token_ids

    config = load_config(args.config)
    spec = TestSpec.read(args.test_spec)
    if spec.config_checksum != config_checksum(config):
        raise ValueError("the existing spec does not match the config; onboard Test 1 before Test 2")
    gas1 = next((arm for arm in spec.arms if arm.name == "gas1"), None)
    if gas1 is None:
        raise ValueError("the existing spec has no gas1 case")
    model_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    vocab_size = getattr(model_config, "text_config", model_config).vocab_size
    batch = build_batch(
        gas1.name,
        gas1.global_batch_size,
        gas1.max_seq_len,
        vocab_size,
        seed=SEED,
        token_ids=trained_token_ids(str(model_path), vocab_size),
    )
    batch_path = args.output_dir / "optimizer-calibration-batch.pt"
    save(batch, batch_path)
    training = config.effective_training
    optimizer_config = config.training.get("optimizer")
    if not isinstance(optimizer_config, dict):
        raise ValueError("optimizer calibration requires an explicit optimizer config")
    adapter_path = _shared_adapter(args, config, model_path)

    lanes = reference_calibration_worker_count(
        getattr(args, "reference_calibration_workers", None), runs=CALIBRATION_RUNS
    )
    calibration_root = correctness_workdir("optimizer-calibration-")
    manifests: list[Path] = []
    worst_delta = 0.0
    worst_name = None
    losses = []
    peaks = []
    durations = []

    def one_run(run_index: int) -> tuple[int, float, dict]:
        run_dir = calibration_root / f"run-{run_index + 1:02d}"
        run_dir.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        result = run_reference(
            str(model_path),
            batch_path,
            run_dir / "result.json",
            token_budget=args.reference_token_budget,
            ce_chunk=2048,
            attn=config.reference_attention_implementation,
            fp32_lm_head=bool(training.get("fp32_lm_head", False)),
            fused_cross_entropy=training.get("fused_cross_entropy", False),
            matmul_precision=training.get("matmul_precision", "highest"),
            peft_config=training.get("peft_config"),
            peft_adapter_path=adapter_path,
            lm_head_token_chunk_size=config.lm_head_token_chunk_size,
            lm_head_vocab_chunk_size=training.get("fused_lm_head_vocab_chunk_size", 8192),
            optimizer_config=optimizer_config,
            learning_rate=1e-2,
            gradient_clipping=config.training.get("gradient_clipping"),
            optimizer_dtype=config.optimizer_dtype,
            optimizer_output_dir=run_dir / "states",
            cuda_device=run_index % lanes,
            deterministic=False,
            huggingface_loader=config.huggingface_loader,
        )
        return run_index, time.monotonic() - started, result

    try:
        completed: dict[int, tuple[float, dict]] = {}
        for start in range(0, CALIBRATION_RUNS, lanes):
            with ThreadPoolExecutor(max_workers=lanes) as pool:
                futures = {
                    pool.submit(one_run, index): index for index in range(start, min(start + lanes, CALIBRATION_RUNS))
                }
                for _, (index, elapsed, result) in reference_progress(
                    futures, label="Finding optimizer tolerance", total=CALIBRATION_RUNS, completed=len(completed)
                ):
                    completed[index] = (elapsed, result)
        for index in range(CALIBRATION_RUNS):
            elapsed, result = completed[index]
            durations.append(elapsed)
            losses.append(float(result["loss"]))
            peaks.append(float(result["peak_gib"]))
            manifests.append(Path(result["optimizer_state_manifest"]))
        parameter_count = len(json.loads(manifests[0].read_text())["parameters"])
        pair_count = CALIBRATION_RUNS * (CALIBRATION_RUNS - 1) // 2
        with tqdm(
            total=parameter_count, desc=f"Comparing {pair_count} reference pairs", unit="tensor", dynamic_ncols=True
        ) as progress:
            worst = max_pairwise_optimizer_delta(
                manifests,
                optimizer_config=optimizer_config,
                learning_rate=1e-2,
                progress=progress,
            )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if worst is not None:
            worst_delta = worst.delta_norm
            worst_name = f"{worst.name}::{worst.state}"
    finally:
        shutil.rmtree(calibration_root, ignore_errors=True)

    quantum = Decimal("0.001")
    computed_gate = GATE_SAFETY_FACTOR * worst_delta
    rounded_gate = (Decimal(str(computed_gate)) / quantum).to_integral_value(rounding=ROUND_CEILING) * quantum
    selected_gate = max(float(quantum), float(rounded_gate))
    tolerance = TestTolerance(
        absolute=selected_gate,
        calibration_runs=CALIBRATION_RUNS,
        raw_max_same_tensor_range=worst_delta,
        multiplier=GATE_SAFETY_FACTOR,
        computed_gate=computed_gate,
        worst_tensor=worst_name,
        status=(
            f"calibrated from {CALIBRATION_RUNS} nondeterministic optimizer-reference executions; 4x the maximum "
            "pairwise moment or update-residual delta, rounded upward in 1e-3 units"
        ),
    )
    spec.test_tolerances["single-step-optimizer"] = tolerance
    spec.test_settings["single-step-optimizer"] = {
        "model_cache_path": str(model_path),
        "num_hidden_layers": int(args.optimizer_layers),
        "reference_token_budget": args.reference_token_budget,
        "ce_chunk": 2048,
        "learning_rate": 1e-2,
        "optimizer_dtype": config.optimizer_dtype,
        "calibration_metric": (
            f"maximum pairwise full-tensor moment or update-residual L2 delta across {CALIBRATION_RUNS} runs"
        ),
    }
    if "single-step-optimizer" not in spec.applicable_tests:
        spec.applicable_tests.append("single-step-optimizer")
    spec.write(args.test_spec)

    output = getattr(args, "_diagnostics_dir", args.output_dir) / "optimizer-reference-repeatability.json"
    output.write_text(
        json.dumps(
            {
                "configuration": {
                    "test_id": "single-step-optimizer",
                    "case": gas1.name,
                    "global_batch_size": gas1.global_batch_size,
                    "max_seq_len": gas1.max_seq_len,
                    "model_cache_path": str(model_path),
                    "num_hidden_layers": int(args.optimizer_layers),
                    "reference_token_budget": args.reference_token_budget,
                    "runs": CALIBRATION_RUNS,
                    "learning_rate": 1e-2,
                    "optimizer_dtype": config.optimizer_dtype,
                    "deterministic_algorithms": False,
                    "flash_attention_deterministic": False,
                },
                "losses": losses,
                "peak_gib": peaks,
                "durations_seconds": durations,
                "tolerance": {
                    "raw_max_baseline_delta_norm": worst_delta,
                    "worst_tensor_and_state": worst_name,
                    "multiplier": GATE_SAFETY_FACTOR,
                    "computed_gate": computed_gate,
                    "rounding_quantum": float(quantum),
                    "minimum_gate": float(quantum),
                    "selected_gate": selected_gate,
                },
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print(f"optimizer raw variation: {worst_delta:.9e}", flush=True)
    print(f"optimizer selected gate: {selected_gate:.9e}", flush=True)
    return output


def _onboarding_spec_identity(spec: dict, test_id: str) -> str | None:
    """Adding another check must not invalidate this check's reviewed workload."""
    if (
        not isinstance(spec, dict)
        or test_id not in spec.get("applicable_tests", [])
        or not spec.get("config_checksum")
    ):
        return None
    fields = ("config_id", "config_checksum", "model", "arms", "attn_implementations", "param_name_map")
    projection = {name: spec.get(name) for name in fields}
    projection["test_tolerance"] = spec.get("test_tolerances", {}).get(test_id)
    projection["test_settings"] = spec.get("test_settings", {}).get(test_id)
    return hashlib.sha256(json.dumps(projection, sort_keys=True).encode()).hexdigest()


def _onboarding_options(args: argparse.Namespace) -> dict:
    names = (
        "tokens",
        "reference_token_budget",
        "source_checkpoint",
        "peft_adapter",
        "gpu_pool",
        "reviewed_gate",
        "backend",
        "host",
        "base_url",
        "checkpoint_training_gpus",
        "inference_sampling_topology",
        "inference_export_allocation",
        "inference_export_allocation_sha256",
        "inference_initial_model_dir",
        "dense_checkpoint_allocation",
        "dense_checkpoint_allocation_sha256",
        "local_gateway_full_model",
        "reference_records_dir",
    )
    return json.loads(json.dumps({name: getattr(args, name, None) for name in names}, default=str))


def _onboarding_state(args: argparse.Namespace, config, spec_path: Path) -> tuple[dict, dict]:
    from arctic_platform.correctness.harness.config import TestSpec
    from arctic_platform.correctness.harness.config import config_checksum

    spec = {}
    try:
        candidate = json.loads(TestSpec.read(spec_path).to_json())
        if candidate["config_id"] == config.config_id and candidate["config_checksum"] == config_checksum(config):
            spec = candidate
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    summary = {}
    try:
        candidate = json.loads(spec_path.with_suffix(".onboarding.json").read_text())
        if candidate["config_id"] == config.config_id and isinstance(candidate["results"], dict):
            summary = candidate
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return spec, summary


def _completed_onboarding(args: argparse.Namespace, spec: dict, summary: dict, test_id: str) -> dict | None:
    identity = _onboarding_spec_identity(spec, test_id)
    if identity is None:
        return None
    saved = summary.get("results", {}).get(test_id, {})
    if not isinstance(saved, dict):
        saved = {}
    if test_id == "e2e-sft-train-validate":
        from arctic_platform.correctness.harness.config import load_config
        from arctic_platform.correctness.harness.execution import _configure_e2e_model

        args = argparse.Namespace(**vars(args))
        _configure_e2e_model(args, load_config(args.config), [test_id])
    options = _onboarding_options(args)
    runtime_identity = _onboarding_runtime_identity(_onboarding_runtime_sources())
    if (
        saved.get("status") == "onboarded"
        and saved.get("exit_code") == 0
        and saved.get("spec_identity") == identity
        and saved.get("options") == options
        and saved.get("runtime_identity") == runtime_identity
    ):
        if getattr(args, "local_gateway_full_model", False):
            from arctic_platform.correctness.harness.config import TestSpec
            from arctic_platform.correctness.harness.config import load_config
            from arctic_platform.correctness.harness.execution import _client_backend
            from arctic_platform.correctness.models.original import _admission_path
            from arctic_platform.correctness.models.original import validate_local_full_model

            cfg = load_config(args.config)
            if not _admission_path(cfg, args.reference_records_dir).is_file():
                return None
            try:
                _configure_fixture_target(args, cfg, [test_id])
                validate_local_full_model(
                    _client_backend(args),
                    cfg,
                    TestSpec.read(
                        args.test_spec or Path(__file__).resolve().parents[1] / "specs" / f"{cfg.config_id}.json"
                    ),
                    records_dir=args.reference_records_dir,
                )
            except (OSError, ValueError, TypeError):
                return None
        return dict(saved)
    # Older explicit-check runs did not update the summary. Recover only a passing
    # validation whose original request binds the current runtime and frozen spec.
    if (
        saved.get("status") == "failed"
        or saved.get("spec_identity") is not None
        or saved.get("runtime_identity") is not None
        or not hasattr(args, "_resume_root")
        or any(options.values())
    ):
        return None
    relative = Path(spec["config_id"]) / test_id
    paths = set((args._resume_root / relative).glob("*/validation.json"))
    for log_root in {args._resume_root.parent, Path.cwd() / "work" / "logs"}:
        paths.update(log_root.glob(f"*/onboarding-state/{relative}/*/validation.json"))
    for path in sorted(paths):
        try:
            manifest = json.loads(path.with_name("request.json").read_text())
            request = manifest["request"]
            digest = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
            if (
                manifest["schema"] != "onboarding-resume-request-v1"
                or path.parent.name != digest
                or request["config"] != _checkpoint_file_identity(args.config)
                or request["options"]["test_id"] != test_id
                or _onboarding_runtime_identity(request) != runtime_identity
            ):
                continue
            phase = json.loads(path.read_text())
            if (
                phase["result"]["status"] == "pass"
                and _onboarding_spec_identity(json.loads(phase["spec"]), test_id) == identity
            ):
                return {
                    "status": "onboarded",
                    "exit_code": 0,
                    "spec_identity": identity,
                    "options": options,
                    "runtime_identity": runtime_identity,
                    "validation_checkpoint": str(path),
                }
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return None


def _save_onboarding_summary(args: argparse.Namespace, config, spec_path: Path, results: dict, **details) -> dict:
    _, previous = _onboarding_state(args, config, spec_path)
    summary = {
        **previous,
        "config_id": config.config_id,
        "config": str(args.config),
        "test_spec": str(spec_path),
        "results": results,
        **details,
    }
    destination = spec_path.with_suffix(".onboarding.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=destination.parent, prefix=f".{destination.name}-", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    if hasattr(args, "_diagnostics_dir"):
        (args._diagnostics_dir / "onboarding.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


if __name__ == "__main__":
    raise SystemExit(main())
