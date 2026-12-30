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

"""Stateless hosted correctness: recompute the HF answers every run instead of storing them.

``reference`` runs on a GPU machine. It derives the reduced model from the catalog recipe, calibrates the gate
from nondeterministic HF runs, records one deterministic HF run per arm, and writes one result file.

``compare`` runs on CPU. It rebuilds the same seeded inputs, checks they are the inputs the result file was
computed on, sends one hosted job per arm and image with the server-side layer cut, and judges the returned
gradient norms with the existing ``single-step-grads`` check. With a prod image it also says whether a failure
is new.

Neither command reads or writes ``specs/`` or ``reference_data/``, and neither needs a local gateway. Module
imports stay light so ``stateless-entries`` can read the covered entries without importing torch.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import socket
import sys
import time
from datetime import datetime
from datetime import timezone
from decimal import ROUND_CEILING
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

RESULT_SCHEMA = "arctic-platform-correctness-result-v1"
REPORT_SCHEMA = "arctic-platform-correctness-compare-v1"
INPUT_GENERATOR = "private-cpu-generator-v1"
CATALOG_PARENTS = ("cortex-training", "model-catalog", "models")
CE_CHUNK = 2048
GATE_QUANTUM = Decimal("0.001")
REQUIRED_ACCUMULATION_DTYPE = "fp32"

# The catalog entries this suite covers, relative to cortex-training/model-catalog/models, and the number of
# leading layers the server keeps (whole repeating blocks; ``reduce_config`` enforces that). Covering a new
# entry is one line here; nothing else is stored.
STATELESS_ENTRIES = {
    "qwen3-0.6b/standard/h200-training-full": {"tests": ("single-step-grads",), "num_hidden_layers": 4},
}

VERDICTS = ("pass", "new_regression", "known_failure", "fail", "error")
EXIT_CODES = {"pass": 0, "known_failure": 0, "new_regression": 1, "fail": 1, "error": 2}


class InputMismatch(ValueError):
    """The rebuilt inputs, recipe or reduced model are not the ones the result file was computed on."""


def stateless_listing() -> list[dict]:
    return [
        {
            "entry": entry,
            "recipe": f"model-catalog/models/{entry}.json",
            "tests": list(settings["tests"]),
            "num_hidden_layers": settings["num_hidden_layers"],
        }
        for entry, settings in sorted(STATELESS_ENTRIES.items())
    ]


def catalog_entry(path: str | Path) -> str:
    """The recipe's entry name; catalog import only recognizes recipes under cortex-training/model-catalog/models."""
    parts = Path(path).resolve().parts
    for index in range(len(parts) - len(CATALOG_PARENTS)):
        if parts[index : index + len(CATALOG_PARENTS)] == CATALOG_PARENTS:
            relative = parts[index + len(CATALOG_PARENTS) :]
            if relative and relative[-1].endswith(".json"):
                return "/".join((*relative[:-1], relative[-1][: -len(".json")]))
    raise ValueError(f"{path} is not a catalog recipe under {'/'.join(CATALOG_PARENTS)}/")


def _sha256_bytes(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def input_fingerprint(batch) -> str:
    """sha256 over the identities (shape, dtype, bytes) of the tensors both sides train on."""
    from .storage import batch_identity

    return hashlib.sha256(_canonical(batch_identity(batch))).hexdigest()


def require_explicit_accumulation(cfg) -> str:
    """Hosted runs must not depend on a server default for the dtype gradients accumulate in."""
    ds_config = cfg.training.get("ds_config") or {}
    dtype = (ds_config.get("data_types") or {}).get("grad_accum_dtype")
    if dtype != REQUIRED_ACCUMULATION_DTYPE:
        raise ValueError(
            f"{cfg.config_id}: the recipe must state ds_config.data_types.grad_accum_dtype: "
            f'"{REQUIRED_ACCUMULATION_DTYPE}" (found {dtype!r}); the HF reference accumulates in FP32 and the '
            "harness does not inject the setting"
        )
    return dtype


def checkpoint_revision(model_name: str) -> str | None:
    """The cached snapshot the config was read from, when the Hugging Face cache records one."""
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(model_name, "config.json")
    except Exception:
        return None
    if not isinstance(cached, str):
        return None
    parts = Path(cached).parts
    return parts[-2] if len(parts) >= 3 and parts[-3] == "snapshots" else None


def reduction_overrides(model_name: str, num_hidden_layers: int) -> dict:
    """The text-config edits the server applies to keep the first layers (``text_config_overrides``)."""
    from .cortex import server_reduced_overrides

    model = SimpleNamespace(source_checkpoint=model_name, num_hidden_layers=num_hidden_layers, vision_depth=2)
    return server_reduced_overrides(SimpleNamespace(model=model))


def prepare(config_path: str | Path, test: str, workdir: Path) -> SimpleNamespace:
    """Load the recipe, admit it, and rebuild the seeded arms both commands share."""
    from .config import ArmSpec
    from .config import arms_for
    from .config import correctness_microbatch_tokens
    from .config import load_config
    from .config import validate_first_two_model_dtype
    from .execution import _catalog_vocab_size
    from .sft import SEED
    from .sft import build_synthetic_batch
    from .sft import save

    entry = catalog_entry(config_path)
    settings = STATELESS_ENTRIES.get(entry)
    if settings is None:
        raise ValueError(f"{entry} is not covered; add it to STATELESS_ENTRIES in harness/stateless.py")
    if test not in settings["tests"]:
        raise ValueError(f"{entry} covers {', '.join(settings['tests'])}, not {test}")
    cfg = load_config(config_path)
    if cfg.is_rl:
        raise ValueError("stateless checks support supervised training recipes only")
    validate_first_two_model_dtype(cfg)
    accumulation = require_explicit_accumulation(cfg)
    layers = settings["num_hidden_layers"]
    # The vocabulary comes from the source checkpoint: cutting layers never changes it.
    vocab_size = _catalog_vocab_size(cfg.model_name)
    workdir.mkdir(parents=True, exist_ok=True)
    arms, batches, batch_paths = [], {}, {}
    for definition in arms_for(cfg.max_seq_len, cfg.n_gpus):
        batch = build_synthetic_batch(
            definition.name, definition.global_batch_size, definition.max_seq_len, vocab_size, seed=SEED
        )
        path = workdir / f"batch-{definition.name}.pt"
        save(batch, path)
        batches[definition.name], batch_paths[definition.name] = batch, path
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
    return SimpleNamespace(
        cfg=cfg,
        entry=entry,
        test=test,
        recipe_path=str(Path(config_path).resolve()),
        recipe_sha256=_sha256_bytes(config_path),
        num_hidden_layers=layers,
        accumulation_dtype=accumulation,
        vocab_size=vocab_size,
        seed=SEED,
        arms=arms,
        batches=batches,
        batch_paths=batch_paths,
        fingerprints={name: input_fingerprint(batch) for name, batch in batches.items()},
        workdir=workdir,
    )


def arm_record(prepared, arm) -> dict:
    return {
        "name": arm.name,
        "rows": arm.global_batch_size,
        "max_seq_len": arm.max_seq_len,
        "active_tokens": arm.active_tokens,
        "total_tokens": arm.total_tokens,
        "ap_microbatches": arm.ap_microbatches,
        "pad_fraction": arm.pad_fraction,
        "input_sha256": prepared.fingerprints[arm.name],
    }


def calibrated_gate(runs: dict[str, list[dict]]) -> dict:
    """Four times the widest same-tensor spread across nondeterministic runs, rounded up to 1e-3 (minimum 1e-3)."""
    from ..onboarding.onboard import GATE_SAFETY_FACTOR

    spread, worst_arm, worst_tensor, count = 0.0, None, None, None
    for arm, records in sorted(runs.items()):
        if count is None:
            count = len(records)
        if len(records) < 2 or len(records) != count:
            raise ValueError("calibration needs the same number (at least two) of runs for every arm")
        names = set(records[0]["grad_norms"])
        if any(set(record["grad_norms"]) != names for record in records):
            raise ValueError(f"calibration runs for {arm} disagree on the parameter set")
        for name in sorted(names):
            values = [float(record["grad_norms"][name]) for record in records]
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"calibration norm for {arm} {name} is not finite")
            delta = max(values) - min(values)
            if worst_tensor is None or delta > spread:
                spread, worst_arm, worst_tensor = delta, arm, name
    computed = GATE_SAFETY_FACTOR * spread
    absolute = max(
        GATE_QUANTUM,
        (Decimal(str(computed)) / GATE_QUANTUM).to_integral_value(rounding=ROUND_CEILING) * GATE_QUANTUM,
    )
    return {
        "absolute": float(absolute),
        "calibration_runs": count,
        "multiplier": GATE_SAFETY_FACTOR,
        "rounding_quantum": float(GATE_QUANTUM),
        "minimum_gate": float(GATE_QUANTUM),
        "raw_max_same_tensor_range": spread,
        "computed_gate": computed,
        "worst_arm": worst_arm,
        "worst_tensor": worst_tensor,
    }


def _package_versions() -> dict:
    import importlib.metadata

    versions = {}
    for package in ("arctic-platform", "torch", "transformers", "peft", "safetensors", "flash-attn", "liger-kernel"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _answer(record: dict) -> dict:
    return {
        "grad_norms": record["grad_norms"],
        "loss": record["loss"],
        "microbatches": record["microbatches"],
        "participation": record.get("participation"),
    }


def build_reference(args, *, run_hf=None) -> dict:
    """The result file body. ``run_hf(arm, model_path, batch_path, out_path, deterministic, device)`` is the HF
    runner; tests replace it."""
    from concurrent.futures import ThreadPoolExecutor

    from ..onboarding.synth_model import materialize_pretrained
    from .config import DEFAULT_REFERENCE_CALIBRATION_RUNS
    from .config import reference_calibration_worker_count
    from .storage import correctness_workdir

    started = _now()
    workdir = Path(args.workdir) if args.workdir else correctness_workdir("ap-correctness-reference-")
    prepared = prepare(args.config, args.test, workdir)
    cfg = prepared.cfg
    overrides = reduction_overrides(cfg.model_name, prepared.num_hidden_layers)
    model = materialize_pretrained(cfg.model_name, str(workdir / "model"), prepared.num_hidden_layers)
    runner = run_hf if run_hf is not None else _hf_runner(cfg)
    runs = args.calibration_runs if args.calibration_runs is not None else DEFAULT_REFERENCE_CALIBRATION_RUNS
    workers = reference_calibration_worker_count(None, runs=runs)
    calibration: dict[str, list[dict]] = {}
    for arm in prepared.arms:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(
                    runner,
                    arm,
                    model.cache_path,
                    prepared.batch_paths[arm.name],
                    workdir / f"ref-{arm.name}-calibration-{index}.json",
                    False,
                    index % workers,
                )
                for index in range(runs)
            ]
            calibration[arm.name] = [future.result() for future in futures]
    gate = calibrated_gate(calibration)
    answers = {}
    for arm in prepared.arms:
        record = runner(
            arm, model.cache_path, prepared.batch_paths[arm.name], workdir / f"ref-{arm.name}.json", True, 0
        )
        calibrated_names = set(calibration[arm.name][0]["grad_norms"])
        if set(record["grad_norms"]) != calibrated_names:
            raise ValueError(f"deterministic {arm.name} run reports different parameters than its calibration runs")
        answers[arm.name] = _answer(record)
    return {
        "schema": RESULT_SCHEMA,
        "check": prepared.test,
        "source": "hf-reference",
        "recipe": {"path": prepared.recipe_path, "entry": prepared.entry, "sha256": prepared.recipe_sha256},
        "config_id": cfg.config_id,
        "model_name": cfg.model_name,
        "checkpoint_revision": checkpoint_revision(cfg.model_name),
        "num_hidden_layers": prepared.num_hidden_layers,
        "text_config_overrides": overrides,
        "accumulation_dtype": prepared.accumulation_dtype,
        "inputs": {"generator": INPUT_GENERATOR, "seed": prepared.seed, "vocab_size": prepared.vocab_size},
        "arms": [arm_record(prepared, arm) for arm in prepared.arms],
        "gate": gate,
        "answers": answers,
        "provenance": {
            "packages": _package_versions(),
            "image_tag": os.environ.get("AP_CORRECTNESS_REFERENCE_IMAGE_TAG") or os.environ.get("IMAGE_TAG"),
            "hostname": socket.gethostname(),
            "started_at": started,
            "ended_at": _now(),
        },
    }


def _hf_runner(cfg):
    from ..reference.model_features import uses_mixer_packing
    from .config import correctness_microbatch_tokens
    from .runner import run_reference
    from .sft import SEED

    training = cfg.effective_training
    token_budget = correctness_microbatch_tokens(cfg.max_tokens_per_mb)

    def run(arm, model_path, batch_path, out_path, deterministic, device):
        return run_reference(
            model_path,
            batch_path,
            out_path,
            token_budget=token_budget,
            ce_chunk=CE_CHUNK,
            attn=cfg.reference_attention_implementation,
            fp32_lm_head=bool(training.get("fp32_lm_head", False)),
            seed=SEED,
            fused_cross_entropy=cfg.fused_cross_entropy,
            mixer_packing=uses_mixer_packing(model_path),
            matmul_precision=training.get("matmul_precision", "highest"),
            lm_head_token_chunk_size=cfg.lm_head_token_chunk_size,
            lm_head_vocab_chunk_size=training.get("fused_lm_head_vocab_chunk_size", 8192),
            cuda_device=device,
            deterministic=deterministic,
        )

    return run


def cmd_reference(args) -> int:
    out = Path(args.out)
    for root in _protected_roots():
        if out.resolve().is_relative_to(root):
            print(f"Cannot run reference: --out must be outside {root}", file=sys.stderr)
            return 2
    try:
        result = build_reference(args)
    except ValueError as exc:
        print(f"Cannot run reference: {exc}", file=sys.stderr)
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"Reference result: {out} (gate {result['gate']['absolute']:g})", flush=True)
    return 0


def _protected_roots() -> list[Path]:
    package = Path(__file__).resolve().parents[1]
    return [package / "specs", package / "reference_data"]


# Hosted side


@contextlib.contextmanager
def image_pin(tag: str | None):
    """Pin hosted jobs to one dss-backend tag through the transport's create-job debug option."""
    from .cortex import IMAGE_TAG_ENV

    previous = os.environ.get(IMAGE_TAG_ENV)
    if tag:
        os.environ[IMAGE_TAG_ENV] = tag
    else:
        os.environ.pop(IMAGE_TAG_ENV, None)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(IMAGE_TAG_ENV, None)
        else:
            os.environ[IMAGE_TAG_ENV] = previous


def hosted_payload(cfg, overrides: dict) -> dict:
    """The first-two training payload ``runner.execute`` sends, with the server keeping the reduced layers."""
    # TODO(stateless-handoff): this mirrors the first-two branch of runner.execute's payload_for; make execute call
    # this one builder so the two cannot drift.
    from .cortex import apply_server_reduction
    from .gateway import build_payload
    from .sft import SEED

    payload = build_payload(
        cfg.training,
        cfg.model_name,
        SEED,
        attn_implementation=cfg.attention_implementation,
        gradient_norms_per_param=True,
        weight_format=cfg.sub_job.get("weight_format"),
    )
    payload["training_config"]["debug"]["correctness_first_two"] = True
    payload["training_config"]["debug"].pop("optimizer_state_output_dir", None)
    if cfg.gpu_type is not None:
        payload["hardware"] = cfg.gpu_type.upper()
    apply_server_reduction(payload["training_config"], overrides)
    return payload


def find_config_report(status) -> dict | None:
    """The first ``config_report`` object anywhere in a job status response."""
    if isinstance(status, dict):
        report = status.get("config_report")
        if isinstance(report, dict):
            return report
        values = status.values()
    elif isinstance(status, list):
        values = status
    else:
        return None
    for value in values:
        found = find_config_report(value)
        if found is not None:
            return found
    return None


def _find_key(value, key):
    if isinstance(value, dict):
        if key in value and not isinstance(value[key], (dict, list)):
            return value[key]
        children = value.values()
    elif isinstance(value, list):
        children = value
    else:
        return None
    for child in children:
        found = _find_key(child, key)
        if found is not None:
            return found
    return None


def settings_check(report: dict | None, *, accumulation_dtype: str, num_hidden_layers: int) -> dict:
    """Compare the settings the job says it used with the ones the result file assumed."""
    if report is None:
        return {"status": "unavailable", "reason": "job status carries no config_report", "fields": {}}
    # Each setting may be reported under more than one name: DeepSpeed's own key, or the customer-facing one.
    expected = {
        "grad_accum_dtype": (accumulation_dtype, ("gradient_accumulation_dtype", "grad_accum_dtype")),
        "num_hidden_layers": (num_hidden_layers, ("num_hidden_layers",)),
    }
    fields, mismatched = {}, []
    for key, (want, names) in expected.items():
        got = next((value for value in (_find_key(report, name) for name in names) if value is not None), None)
        fields[key] = {"expected": want, "reported": got}
        if got is not None and str(got).lower() != str(want).lower():
            mismatched.append(key)
    missing = [key for key, row in fields.items() if row["reported"] is None]
    if mismatched:
        return {"status": "mismatch", "reason": f"job ran with different {', '.join(mismatched)}", "fields": fields}
    if missing:
        return {"status": "partial", "reason": f"config_report does not report {', '.join(missing)}", "fields": fields}
    return {"status": "match", "reason": "", "fields": fields}


def _scrub(value, secrets: list[str]):
    if isinstance(value, dict):
        return {key: _scrub(item, secrets) for key, item in value.items()}
    if isinstance(value, list):
        return [_scrub(item, secrets) for item in value]
    if isinstance(value, str):
        for secret in secrets:
            if secret:
                value = value.replace(secret, "<redacted>")
    return value


def run_hosted_arm(session, prepared, overrides: dict, arm, role: str, image_tag: str | None) -> dict:
    """One hosted job for one arm: send it, read the norms and status back, and always release it."""
    from .gateway import UnsafeCleanupError
    from .gateway import fwd_bwd_step
    from .gateway import pack
    from .gateway import running_job

    cfg = prepared.cfg
    record = {"role": role, "arm": arm.name, "image_tag": image_tag, "job_id": None, "sub_job_id": None}
    started = time.monotonic()
    try:
        payload = hosted_payload(cfg, overrides)
        body = pack(prepared.batches[arm.name], model_provider=str(cfg.training.get("model_provider", "huggingface")))
        with image_pin(image_tag):
            with running_job(session, payload) as job:
                transport = job.client.transport
                record["job_id"] = getattr(transport, "job_id", None)
                record["sub_job_id"] = job.job_id
                target = fwd_bwd_step(session, job, body, learning_rate=0.0)
                try:
                    record["status"] = transport._job()
                except Exception as exc:  # the norms are already in hand; a status read must not discard them
                    record["status_error"] = f"{type(exc).__name__}: {exc}"
        record["target"] = target
    except UnsafeCleanupError:
        raise
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    record["seconds"] = round(time.monotonic() - started, 1)
    return record


def comparable_answer(answer: dict, target) -> tuple[dict, str]:
    """The reference answer to judge a hosted target against, and how participation was handled.

    The participation inventory is captured by the harness's own worker overlay, which only exists when the
    harness owns the gateway; a stock hosted worker never returns one. When the reference marks every parameter
    active, the inventory only filters nothing out, so the check still compares every name, every finite norm and
    the gate without it. When the reference has inactive parameters, nothing is dropped and the check fails.
    """
    from .norms import validate_participation

    reference = answer.get("participation")
    if reference is None or getattr(target, "participation", None) is not None:
        return answer, "compared" if reference is not None else "not recorded on either side"
    parameters = validate_participation(reference)
    inactive = sorted(name for name, entry in parameters.items() if entry.get("state") != "active")
    if inactive:
        return (
            answer,
            (
                f"hosted job reported no participation inventory and the reference has {len(inactive)} inactive "
                "parameters, so it cannot be compared without one"
            ),
        )
    without = {key: value for key, value in answer.items() if key != "participation"}
    return (
        without,
        (
            "hosted job reported no participation inventory; the reference marks all "
            f"{len(parameters)} parameters active, so names, finite norms and the gate are compared without it"
        ),
    )


def target_summary(target) -> dict:
    """What the hosted job returned, kept in the report so a failure can be read without rerunning."""
    norms = dict(target.grad_norms)
    return {
        "avg_loss": target.avg_loss,
        "model_calls": target.model_calls,
        "packed_rows": target.packed_rows,
        "participation_reported": target.participation is not None,
        "grad_norm_count": len(norms),
        "grad_norms": norms,
    }


def judge(prepared, answers: dict, gate: float, arm, target):
    """The existing single-step-grads per-arm check on a hosted target and file answers."""
    from ..checks.fwd_bwd import _run_arm

    ctx = SimpleNamespace(
        config_id=prepared.cfg.config_id,
        arms=prepared.arms,
        spec=SimpleNamespace(tolerance_for=lambda test_id: gate),
        reference_for=lambda candidate: answers[candidate.name],
        target_for=lambda candidate: target,
    )
    return _run_arm(ctx, arm)


def classify(candidate: str, prod: str | None) -> str:
    """candidate/prod outcomes are ``pass``, ``fail`` or ``error``; prod is None when no prod image ran."""
    if candidate == "error":
        return "error"
    if candidate == "pass":
        return "pass"
    if prod == "pass":
        return "new_regression"
    if prod == "fail":
        return "known_failure"
    return "fail"


def overall_verdict(verdicts: list[str]) -> str:
    for verdict in ("error", "new_regression", "fail", "known_failure"):
        if verdict in verdicts:
            return verdict
    return "pass" if verdicts else "error"


def _result_row(result) -> dict:
    return {
        "outcome": result.outcome.name.lower(),
        "summary": result.summary,
        "reason": result.reason,
        "worst_name": result.worst_name,
        "metrics": result.metrics,
        "mismatches": [
            {"name": m.name, "target": m.target, "reference": m.reference, "abs_diff": m.abs_diff, "ratio": m.ratio}
            for m in (result.mismatches or [])[:10]
        ],
    }


def validate_result_file(result: dict, prepared, *, check_fingerprints: bool) -> list[str]:
    """Problems that make the comparison meaningless; each one is an error, not a fail."""
    problems = []
    if result.get("schema") != RESULT_SCHEMA:
        problems.append(f"result schema is {result.get('schema')!r}, expected {RESULT_SCHEMA!r}")
        return problems
    if result.get("check") != prepared.test:
        problems.append(f"result is for {result.get('check')!r}, not {prepared.test!r}")
    if (result.get("recipe") or {}).get("sha256") != prepared.recipe_sha256:
        problems.append("result was computed for a different recipe (recipe sha256 differs)")
    if result.get("model_name") != prepared.cfg.model_name:
        problems.append(f"result is for model {result.get('model_name')!r}, recipe trains {prepared.cfg.model_name!r}")
    if result.get("num_hidden_layers") != prepared.num_hidden_layers:
        problems.append(
            f"result kept {result.get('num_hidden_layers')} layers; this harness keeps {prepared.num_hidden_layers}"
        )
    if result.get("accumulation_dtype") != prepared.accumulation_dtype:
        problems.append(f"result assumed accumulation dtype {result.get('accumulation_dtype')!r}")
    rows = {row.get("name"): row for row in result.get("arms") or []}
    if set(rows) != {arm.name for arm in prepared.arms}:
        problems.append(f"result arms {sorted(rows)} differ from rebuilt arms {[a.name for a in prepared.arms]}")
        return problems
    for arm in prepared.arms:
        row = rows[arm.name]
        for key, value in (
            ("rows", arm.global_batch_size),
            ("max_seq_len", arm.max_seq_len),
            ("active_tokens", arm.active_tokens),
            ("total_tokens", arm.total_tokens),
        ):
            if row.get(key) != value:
                problems.append(f"{arm.name} {key} is {row.get(key)} in the result file, rebuilt {value}")
        if check_fingerprints and row.get("input_sha256") != prepared.fingerprints[arm.name]:
            problems.append(f"{arm.name} input fingerprint differs from the rebuilt inputs")
        if arm.name not in (result.get("answers") or {}):
            problems.append(f"result has no answers for {arm.name}")
    gate = (result.get("gate") or {}).get("absolute")
    if type(gate) not in {int, float} or not math.isfinite(gate) or gate <= 0:
        problems.append("result gate must be a positive finite number")
    return problems


def build_compare(args, *, session_factory=None) -> dict:
    """Run the comparison and return the report body. ``session_factory(workdir, prepared)`` opens the hosted
    session; tests replace it."""
    from .storage import correctness_workdir

    started = _now()
    result = json.loads(Path(args.result).read_text())
    test = args.test or result.get("check") or "single-step-grads"
    workdir = correctness_workdir("ap-correctness-compare-")
    prepared = prepare(args.config, test, workdir)
    check_fingerprints = not args.skip_input_fingerprint
    problems = validate_result_file(result, prepared, check_fingerprints=check_fingerprints)
    overrides = reduction_overrides(prepared.cfg.model_name, prepared.num_hidden_layers)
    if result.get("schema") == RESULT_SCHEMA and result.get("text_config_overrides") != overrides:
        problems.append("result file's text_config_overrides differ from the ones derived now")
    report = {
        "schema": REPORT_SCHEMA,
        "check": test,
        "config_id": prepared.cfg.config_id,
        "recipe": {"path": prepared.recipe_path, "entry": prepared.entry, "sha256": prepared.recipe_sha256},
        "result_file": {"path": str(Path(args.result).resolve()), "source": result.get("source")},
        "num_hidden_layers": prepared.num_hidden_layers,
        "text_config_overrides": overrides,
        "accumulation_dtype": prepared.accumulation_dtype,
        "image_tag": args.image_tag,
        "prod_image_tag": args.prod_image_tag,
        "input_fingerprint": {
            "checked": check_fingerprints,
            "rebuilt": prepared.fingerprints,
            "result": {row.get("name"): row.get("input_sha256") for row in result.get("arms") or []},
        },
        "gate": result.get("gate"),
        "problems": problems,
        "jobs": [],
        "arms": [],
        "started_at": started,
    }
    if not check_fingerprints:
        report["notes"] = ["input fingerprint check skipped (--skip-input-fingerprint); only for stand-in results"]
    if problems:
        report["verdict"] = "error"
        report["ended_at"] = _now()
        return report
    gate = float(result["gate"]["absolute"])
    answers = result["answers"]
    images = [("candidate", args.image_tag)]
    if args.prod_image_tag:
        images.append(("prod", args.prod_image_tag))
    outcomes: dict[tuple[str, str], dict] = {}
    opener = session_factory if session_factory is not None else _hosted_session(args)
    with opener(workdir, prepared) as session:
        for role, tag in images:
            for arm in prepared.arms:
                print(f"Hosted {role} {arm.name} on {tag or 'the deployment default image'}", flush=True)
                record = run_hosted_arm(session, prepared, overrides, arm, role, tag)
                target = record.pop("target", None)
                config_report = find_config_report(record.get("status"))
                settings = settings_check(
                    config_report,
                    accumulation_dtype=prepared.accumulation_dtype,
                    num_hidden_layers=prepared.num_hidden_layers,
                )
                row = {"job": record, "config_report": config_report, "settings": settings}
                if target is not None:
                    row["hosted"] = target_summary(target)
                if target is None:
                    row["outcome"], row["result"] = "error", None
                elif settings["status"] == "mismatch":
                    row["outcome"], row["result"] = "error", None
                    row["reason"] = settings["reason"]
                else:
                    answer, row["participation"] = comparable_answer(answers[arm.name], target)
                    judged = judge(prepared, {**answers, arm.name: answer}, gate, arm, target)
                    row["result"] = _result_row(judged)
                    row["outcome"] = "pass" if row["result"]["outcome"] == "pass" else "fail"
                outcomes[role, arm.name] = row
                report["jobs"].append(record)
                print(f"  {role} {arm.name}: {row['outcome']}", flush=True)
    for arm in prepared.arms:
        candidate = outcomes["candidate", arm.name]
        prod = outcomes.get(("prod", arm.name))
        report["arms"].append(
            {
                "arm": arm.name,
                "verdict": classify(candidate["outcome"], prod["outcome"] if prod else None),
                "candidate": candidate,
                "prod": prod,
            }
        )
    report["verdict"] = overall_verdict([row["verdict"] for row in report["arms"]])
    report["ended_at"] = _now()
    return report


def _hosted_session(args):
    @contextlib.contextmanager
    def open_session(workdir, prepared):
        from .execution import _client_backend
        from .gateway import gateway

        with gateway(workdir, prepared.cfg.n_gpus, backend=_client_backend(args)) as session:
            yield session

    return open_session


def render_markdown(report: dict) -> str:
    def cell(row):
        if row is None:
            return "not run"
        result = row.get("result")
        if result is None:
            reason = row.get("reason") or (row.get("job") or {}).get("error") or "no result"
            return f"ERROR: {reason}"
        metrics = result.get("metrics") or {}
        detail = f"{result['outcome'].upper()}: {result['summary']}"
        if "max_abs_diff" in metrics:
            detail += f"; max abs diff {metrics['max_abs_diff']:.6g}"
        if row.get("hosted"):
            detail += (
                f"; hosted returned {row['hosted']['grad_norm_count']} norms, loss {row['hosted']['avg_loss']:.6g}"
            )
        if result.get("reason"):
            detail += f" ({result['reason']})"
        return detail

    gate = report.get("gate") or {}
    lines = [
        f"# Stateless correctness compare: {report['config_id']}",
        "",
        f"- Verdict: **{report['verdict']}**",
        (
            f"- Check: `{report['check']}`; gate {gate.get('absolute')} (worst calibration tensor "
            f"{gate.get('worst_tensor')}, spread {gate.get('raw_max_same_tensor_range')})"
        ),
        f"- Recipe: `{report['recipe']['entry']}` (sha256 `{report['recipe']['sha256'][:12]}`)",
        f"- Result file: source `{report['result_file'].get('source')}`",
        (
            f"- Reduced model: first {report['num_hidden_layers']} layers kept by the server "
            f"(`text_config_overrides` {json.dumps(report['text_config_overrides'], sort_keys=True)})"
        ),
        (
            f"- Candidate image: `{report.get('image_tag') or 'deployment default'}`; prod image: "
            f"`{report.get('prod_image_tag') or 'not run'}`"
        ),
        f"- Input fingerprint: {'checked' if report['input_fingerprint']['checked'] else 'NOT checked (stand-in)'}",
    ]
    for note in report.get("notes") or []:
        lines.append(f"- Note: {note}")
    if report.get("problems"):
        lines += ["", "## Errors before any job was sent", ""]
        lines += [f"- {problem}" for problem in report["problems"]]
    if report.get("arms"):
        lines += ["", "## Arms", "", "| Arm | Verdict | Candidate | Prod |", "|---|---|---|---|"]
        for row in report["arms"]:
            lines.append(f"| {row['arm']} | {row['verdict']} | {cell(row['candidate'])} | {cell(row['prod'])} |")
        lines += [
            "",
            "## Settings the jobs report",
            "",
            "| Arm | Role | config_report | Detail |",
            "|---|---|---|---|",
        ]
        for row in report["arms"]:
            for role in ("candidate", "prod"):
                entry = row.get(role)
                if entry is None:
                    continue
                settings = entry["settings"]
                fields = ", ".join(
                    f"{key} expected {value['expected']} reported {value['reported']}"
                    for key, value in settings["fields"].items()
                )
                lines.append(f"| {row['arm']} | {role} | {settings['status']} | {settings['reason'] or fields} |")
        notes = [
            (row["arm"], role, row[role]["participation"])
            for row in report["arms"]
            for role in ("candidate", "prod")
            if row.get(role) and row[role].get("participation")
        ]
        if notes:
            lines += ["", "## Participation", "", "| Arm | Role | Handling |", "|---|---|---|"]
            lines += [f"| {arm} | {role} | {note} |" for arm, role, note in notes]
        lines += ["", "## Jobs", "", "| Role | Arm | Image | Job | Seconds | Error |", "|---|---|---|---|---|---|"]
        for job in report.get("jobs") or []:
            lines.append(
                f"| {job['role']} | {job['arm']} | `{job.get('image_tag') or 'default'}` | `{job.get('job_id')}` | "
                f"{job.get('seconds')} | {job.get('error') or ''} |"
            )
        worst = []
        for row in report["arms"]:
            result = (row["candidate"] or {}).get("result") or {}
            for mismatch in result.get("mismatches") or []:
                worst.append((row["arm"], mismatch))
        if worst:
            lines += ["", "## Candidate tensors over the gate", "", "| Arm | Tensor | Hosted | HF | Abs diff |"]
            lines.append("|---|---|---|---|---|")
            for arm, mismatch in worst:
                lines.append(
                    f"| {arm} | `{mismatch['name']}` | {mismatch['target']:.6g} | {mismatch['reference']:.6g} | "
                    f"{mismatch['abs_diff']:.6g} |"
                )
    return "\n".join(lines) + "\n"


def cmd_compare(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        report = build_compare(args)
    except InputMismatch as exc:
        print(f"Cannot compare: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"Cannot compare: {exc}", file=sys.stderr)
        return 2
    secrets = [value for value in (getattr(args, "host", None), os.environ.get("ARCTIC_CORTEX_HOST")) if value]
    report = _scrub(report, secrets)
    jobs = out / "jobs"
    jobs.mkdir(exist_ok=True)
    for job in report.get("jobs") or []:
        (jobs / f"{job['role']}-{job['arm']}.json").write_text(json.dumps(job, indent=2, sort_keys=True, default=str))
    (out / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n")
    (out / "report.md").write_text(render_markdown(report))
    print(f"Verdict: {report['verdict']}. Report: {out / 'report.md'}", flush=True)
    return EXIT_CODES[report["verdict"]]


def add_parsers(sub, add_connection_arguments) -> None:
    reference = sub.add_parser(
        "reference",
        help="on a GPU machine: compute the HF answers and gate for one catalog recipe and write a result file",
    )
    reference.add_argument("--config", required=True, help="catalog recipe under cortex-training/model-catalog/models")
    reference.add_argument(
        "--test", required=True, choices=sorted({t for s in STATELESS_ENTRIES.values() for t in s["tests"]})
    )
    reference.add_argument("--out", required=True, help="result JSON path; never under specs/ or reference_data/")
    reference.add_argument(
        "--workdir", help="scratch for the reduced model and HF outputs; default under /data-fast/tmp"
    )
    reference.add_argument(
        "--calibration-runs", type=int, help="nondeterministic HF runs per arm for the gate (default 8)"
    )
    reference.set_defaults(func=cmd_reference)
    compare = sub.add_parser(
        "compare", help="on CPU: send hosted jobs for one recipe and compare them with a reference result file"
    )
    compare.add_argument("--config", required=True, help="catalog recipe under cortex-training/model-catalog/models")
    compare.add_argument("--result", required=True, help="result file written by `reference`")
    compare.add_argument("--test", help="check id; default the result file's check")
    add_connection_arguments(compare, default_backend="cortex")
    compare.add_argument("--image-tag", help="candidate dss-backend tag; default the deployment's image")
    compare.add_argument("--prod-image-tag", help="prod dss-backend tag, to tell new regressions from known failures")
    compare.add_argument("--out", required=True, help="report directory (report.json, report.md, jobs/)")
    # TODO(stateless-handoff): only for stand-in result files built from older stored records; remove once every
    # result comes from `reference`.
    compare.add_argument(
        "--skip-input-fingerprint",
        action="store_true",
        help="do not require the result file's input fingerprints; only for stand-in results, and reported",
    )
    compare.set_defaults(func=cmd_compare)
