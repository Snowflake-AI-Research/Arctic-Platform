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


"""Correctness client and runtime transport contracts."""

from __future__ import annotations

import ast
import asyncio
import contextlib
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import traceback
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import ContextManager
from typing import Optional
from typing import Protocol
from urllib.parse import urlencode
from urllib.parse import urlsplit
from uuid import uuid4

from pydantic import BaseModel
from pydantic import StrictInt
from pydantic import model_validator
from typing_extensions import Self

from arctic_platform import wire
from arctic_platform._dependency_groups import require_any_dep_group
from arctic_platform.client import ArcticClient
from arctic_platform.client import ArcticClientConfig
from arctic_platform.client import CortexConfig
from arctic_platform.client.requests import list_checkpoints_request
from arctic_platform.client.transport import JobHandles
from arctic_platform.client.transport import Request
from arctic_platform.client.transports.cortex import CortexTransport
from arctic_platform.client.transports.cortex import _raise_for_status
from arctic_platform.client.transports.cortex import _Route
from arctic_platform.client.transports.cortex import _SendPolicy
from arctic_platform.correctness.harness.config import ReviewedClientConfig
from arctic_platform.correctness.harness.config import TestSpec
from arctic_platform.correctness.harness.config import hash_directory
from arctic_platform.correctness.harness.storage import correctness_environment
from arctic_platform.correctness.harness.storage import require_data_fast_path

# Transport

# Pins hosted jobs to one dss-backend base tag through the create-job debug options; the account must
# have Neutrino debug options enabled.
IMAGE_TAG_ENV = "AP_CORRECTNESS_IMAGE_TAG"


class UnsafeCleanupError(RuntimeError):
    """Owned resources may remain; do not start another correctness workload."""

    def __init__(self, message, *, owned_parent=None, owned_children=None, shutdown_error=None):
        super().__init__(message)
        self.owned_parent = owned_parent
        self.owned_children = dict(owned_children or {})
        self.shutdown_error = shutdown_error
        self.workload_error = None

    def preserve_workload(self, error):
        self.workload_error = error
        self.args = (f"Original workload failed: {type(error).__name__}: {error}; {self}",)


@dataclass(frozen=True)
class Checkpoint:
    """A saved checkpoint and the job that wrote it, in whatever spelling the issuing transport uses."""

    reference: str
    source_job: str


class TrainingJob(Protocol):
    """A running training job, reduced to the two operations a loss trajectory needs."""

    def fwd_bwd_step(self, body: bytes, *, learning_rate: float) -> float:
        """Run one request's forward-backward and then one optimizer step, and return the request's loss.

        ``body`` is a DSSST1 frame. The loss is the one the forward-backward reported, so it is measured
        before the step that follows it changes any parameter.
        """

    def save_resumable(self) -> Checkpoint:
        """Save model weights, optimizer moments and LR-scheduler position, and return what identifies them."""


class Transport(Protocol):
    """Somewhere jobs can be created, held open for as long as a check needs to create them."""

    def __enter__(self) -> "Transport": ...

    def __exit__(self, exc_type, exc_value, traceback) -> None: ...

    def job(self, *, resume_from: Optional[Checkpoint] = None) -> ContextManager[TrainingJob]:
        """One job running the config this transport was built for, and destroyed when the block exits.

        With ``resume_from`` the job initializes its weights, optimizer moments and scheduler position from
        that checkpoint instead of from the base model.
        """


def pack_microbatches(
    batch,
    microbatches: int,
    *,
    model_provider: str = "huggingface",
    loss_fn: str = "sft",
    processing_config=None,
) -> dict:
    """Pack an explicitly requested number of microbatches without changing the input config."""
    from arctic_platform.correctness.harness.gateway import pack

    body = pack(batch, model_provider=model_provider)
    body["processing"] = {"loss_fn": loss_fn}
    if processing_config is not None:
        body["processing"]["config"] = deepcopy(processing_config)
    if microbatches <= 1:
        return body
    if batch.rows < microbatches:
        raise ValueError(f"cannot split {batch.rows} row(s) into {microbatches} microbatches")
    base_rows, extra_rows = divmod(batch.rows, microbatches)
    tensors = body["batch"]
    splits = []
    start = 0
    for index in range(microbatches):
        end = start + base_rows + (index < extra_rows)
        splits.append({key: value[start:end].contiguous() for key, value in tensors.items()})
        start = end
    body["batch"] = splits
    return body


# Cortex


class CortexTrainingConfig(ReviewedClientConfig):
    """Keep DSS's extra creation fields outside the production config adapter."""

    hardware: str | None = None
    source_checkpoint_info: dict[str, str] | None = None
    inference_tensor_parallel_size: StrictInt | None = None
    initial_training_model_dir: str | None = None

    @classmethod
    def from_reviewed(cls, native: ArcticClientConfig, **updates) -> Self:
        raw = {**native.model_dump(), **updates}
        for key in ("training", "sampling"):
            if isinstance(raw.get(key), BaseModel):
                raw[key] = raw[key].model_dump()
        vllm = (raw.get("sampling") or {}).get("vllm", {})
        if "tensor_parallel_size" in vllm and "inference_tensor_parallel_size" not in updates:
            raw["inference_tensor_parallel_size"] = vllm["tensor_parallel_size"]
        return cls.model_validate(raw)

    @model_validator(mode="after")
    def _check_source(self) -> Self:
        if self.initial_training_model_dir is not None:
            from arctic_platform.correctness.harness.gateway import require_local_cortex_gateway
            from arctic_platform.correctness.harness.inference import validate_initial_training_model_dir

            if (
                not isinstance(self.backend, CortexConfig)
                or not self.training_gpus
                or self.sampling_gpus
                or self.log_prob_gpus
                or self.source_checkpoint_info is not None
            ):
                raise ValueError("initial training model directory requires training-only local Cortex")
            require_local_cortex_gateway(self.backend)
            validate_initial_training_model_dir(self.initial_training_model_dir)
        if self.training_gpus and self.sampling_gpus:
            formats = (self.training.weight_format, self.sampling.weight_format)
            if any(value is not None for value in formats) and (formats[0] or "vllm") != (formats[1] or "vllm"):
                raise ValueError("training and sampling weight formats must agree")
        inference = self.sampling.arctic_inference_config or {}
        allowed = {
            "num_replicas",
            "router_replay",
            "max_num_batched_tokens",
            "max_inflight_choices_per_replica",
            "multiplex_job_id",
            "peft_config",
            "semi_p",
            "model_options",
        }
        unsupported = set(inference) - allowed
        if unsupported:
            raise ValueError(f"unsupported Cortex inference fields: {sorted(unsupported)}")
        replicas = inference.get("num_replicas")
        if replicas is not None:
            if type(replicas) is not int or replicas <= 0:
                raise ValueError("explicit sampling replicas require a positive integer")
            if self.inference_tensor_parallel_size is None or self.sampling_gpus <= 0:
                raise ValueError("explicit sampling replicas require explicit tensor parallelism and sampling GPUs")
        replay = inference.get("router_replay")
        if replay is not None:
            if not isinstance(replay, dict) or set(replay) - {"enabled", "max_cache_bytes", "mode"}:
                raise ValueError("sampling router replay must contain only supported replay fields")
            if "enabled" in replay and type(replay["enabled"]) is not bool:
                raise ValueError("sampling router replay enabled must be a boolean")
            if "max_cache_bytes" in replay and (
                type(replay["max_cache_bytes"]) is not int or replay["max_cache_bytes"] <= 0
            ):
                raise ValueError("sampling router replay cache must be a positive integer")
            if replay.get("mode", "strict") != "strict":
                raise ValueError("sampling router replay mode must be strict")
        if self.inference_tensor_parallel_size is not None:
            if not isinstance(self.backend, CortexConfig) or self.inference_tensor_parallel_size <= 0:
                raise ValueError("explicit inference tensor parallelism requires a positive size and CortexConfig")
            pipeline = self.sampling.vllm.get("pipeline_parallel_size", 1)
            if type(pipeline) is not int or pipeline <= 0:
                raise ValueError("explicit inference pipeline parallelism requires a positive integer")
            expected_gpus = self.inference_tensor_parallel_size * pipeline
            if replicas is None:
                allocations = (self.sampling_gpus, self.log_prob_gpus)
                if not any(allocations) or any(size not in (0, expected_gpus) for size in allocations):
                    raise ValueError("inference allocation must equal tensor times pipeline parallelism")
            elif self.sampling_gpus != replicas * expected_gpus or self.log_prob_gpus not in (0, expected_gpus):
                raise ValueError("sampling allocation must equal replicas times tensor times pipeline parallelism")
            tensor = self.sampling.vllm.get("tensor_parallel_size")
            if type(tensor) is not int or tensor != self.inference_tensor_parallel_size:
                raise ValueError("explicit inference tensor parallelism differs from sampling configuration")
        if self.source_checkpoint_info is not None:
            if not isinstance(self.backend, CortexConfig):
                raise ValueError("source_checkpoint_info requires CortexConfig")
            source = self.source_checkpoint_info
            if set(source) != {"checkpoint_id", "source_job_id"} or not all(source.values()):
                raise ValueError("source_checkpoint_info requires checkpoint_id and source_job_id")
        return self

    def _cortex_training_sub_job(self) -> dict:
        sub = super()._cortex_training_sub_job()
        extra = deepcopy(self.training.ds_worker_config or {})
        activation = extra.pop("enable_gradient_checkpointing", None)
        if activation is not None:
            extra["activation_checkpointing"] = activation
        debug = dict(extra.get("debug") or {})
        debug.setdefault("full_determinism", self.training.full_determinism)
        extra["debug"] = debug
        sub["training_config"] = {**extra, **sub["training_config"]}
        if self.source_checkpoint_info is not None:
            sub["source_checkpoint_info"] = dict(self.source_checkpoint_info)
        if self.initial_training_model_dir is not None:
            sub["local_model_dir"] = self.initial_training_model_dir
        return sub

    def _cortex_inference_sub_job(self, job_type: str, n_gpus: int) -> dict:
        sub = super()._cortex_inference_sub_job(job_type, n_gpus)
        inference = deepcopy(self.sampling.arctic_inference_config or {})
        if job_type != "sampling":
            inference.pop("num_replicas", None)
            inference.pop("router_replay", None)
        for key, value in inference.items():
            if key in sub["inference_config"] and sub["inference_config"][key] != value:
                raise ValueError(f"conflicting Cortex inference field: {key}")
        sub["inference_config"] = {**inference, **sub["inference_config"]}
        if self.inference_tensor_parallel_size is not None:
            sub = deepcopy(sub)
            sub["inference_config"].setdefault("vllm_config", {})[
                "tensor_parallel_size"
            ] = self.inference_tensor_parallel_size
        if self.source_checkpoint_info is not None:
            sub["source_checkpoint_info"] = dict(self.source_checkpoint_info)
        return sub


class CorrectnessClient(ArcticClient):
    def __init__(self, config: ArcticClientConfig) -> None:
        if isinstance(config, ReviewedClientConfig) and isinstance(config.backend, CortexConfig):
            config = CortexTrainingConfig.from_reviewed(config)
        elif isinstance(config, ReviewedClientConfig):
            for role in ("training", "sampling", "log_prob"):
                if config.gpus_for(role) > 0:
                    config.to_onprem(role)
        if not isinstance(config, CortexTrainingConfig) or not isinstance(config.backend, CortexConfig):
            super().__init__(config)
            return
        require_any_dep_group("cortex")

        self.config = config
        self.transport = CorrectnessCortexTransport(config.backend)
        try:
            self.jobs = self.transport.initialize(config)
        except BaseException as error:
            self.__exit__(type(error), error, error.__traceback__)
            raise

    def __exit__(self, exc_type, exc_value, exc_traceback) -> None:
        try:
            self.shutdown()
        except BaseException as error:
            if exc_value is not None:
                error.add_note(
                    "Original workload traceback:\n"
                    + "".join(traceback.format_exception(exc_type, exc_value, exc_traceback))
                )
                if not isinstance(exc_value, Exception) and isinstance(error, Exception):
                    exc_value.add_note(f"Shutdown also failed: {type(error).__name__}: {error}")
                    raise exc_value.with_traceback(exc_traceback) from error
                if isinstance(error, UnsafeCleanupError):
                    error.preserve_workload(exc_value)
            raise


MANIFEST = "_neutrino_manifest.json"
TOKENIZER_JSON_SIDECARS = frozenset(
    {"tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json"}
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def describe_fixture(spec: TestSpec, root: Path) -> dict:
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f"reviewed reference checkpoint is absent: {root}")
    # Legacy reduced specs predate tokenizer sidecars; publication still binds every file below.
    if (
        hash_directory(root) != spec.model.content_hash
        and hash_directory(root, exclude_names=TOKENIZER_JSON_SIDECARS) != spec.model.content_hash
    ):
        raise ValueError("reference files do not match the reviewed spec's file-name/size hash")
    config = json.loads((root / "config.json").read_text())
    text = config.get("text_config", config)
    if text.get("num_hidden_layers") != spec.model.num_hidden_layers:
        raise ValueError("reference layer count does not match the reviewed spec")
    files = []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if path.name == MANIFEST or any(part in {".cache", ".git"} for part in rel.parts):
            continue
        if not path.is_file():
            continue
        files.append({"path": rel.as_posix(), "size_bytes": path.stat().st_size, "sha256": _sha256(path)})
    names = {item["path"] for item in files}
    if not any(name.endswith(".safetensors") for name in names) or "tokenizer_config.json" not in names:
        raise ValueError("reference checkpoint requires safetensors weights and tokenizer sidecars")
    digest = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    basename = re.sub(r"[^A-Za-z0-9_-]", "-", Path(spec.model.cache_path).name)
    return {
        "schema_version": 1,
        "config_id": spec.config_id,
        "reference_path": spec.model.cache_path,
        "reviewed_hash": spec.model.content_hash,
        "fixture_sha256": digest,
        "model_name": f"ap-correctness/{basename}-{digest}",
        "files": files,
    }


def prepare_fixture(spec: TestSpec, staging_root: Path) -> tuple[Path, dict]:
    staging_root = require_data_fast_path(staging_root, label="Cortex fixture staging")
    source = Path(spec.model.cache_path).resolve()
    if staging_root == source or source in staging_root.parents:
        raise ValueError("staging must be outside the reviewed reference checkpoint")
    binding = describe_fixture(spec, source)
    staging_root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="ap-cortex-fixture-", dir=staging_root))
    for item in binding["files"]:
        relative = Path(item["path"])
        destination = staging / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / relative, destination)
    if describe_fixture(spec, staging) != binding:
        raise ValueError("reference files changed while preparing publication")
    return staging, binding


def validate_publication(publication: dict, binding: dict) -> dict:
    """Check a publisher's file receipt without prescribing its stage or authentication."""
    stage_path = publication.get("stage_path")
    if (
        not isinstance(stage_path, str)
        or not stage_path.startswith("@")
        or not stage_path.endswith(f"/{binding['model_name']}")
        or publication.get("files") != binding["files"]
    ):
        raise ValueError("publication does not match the reference fixture")
    return {"stage_path": stage_path, "files": publication["files"]}


SERVER_REDUCED = "server-reduced"


def server_reduced_overrides(spec: TestSpec) -> dict:
    """The text-config changes that turn the source checkpoint into the reviewed reduced model.

    The server applies these at load time (``training_config.text_config_overrides``), so a hosted job trains
    the same truncated stack without a separately published copy. Only text-config edits can travel this way.
    """
    from transformers import AutoConfig

    from arctic_platform.correctness.onboarding.synth_model import reduce_config

    source = spec.model.source_checkpoint
    original = AutoConfig.from_pretrained(source, trust_remote_code=True)
    reduced, _, _ = reduce_config(source, spec.model.num_hidden_layers, spec.model.vision_depth)
    if hasattr(reduced, "vision_config") and reduced.vision_config.to_dict() != original.vision_config.to_dict():
        raise ValueError("server-reduced fixtures cannot reduce a vision tower through text_config_overrides")
    before = getattr(original, "text_config", original).to_dict()
    after = getattr(reduced, "text_config", reduced).to_dict()
    return {key: value for key, value in after.items() if before.get(key) != value}


def apply_server_reduction(training: dict, overrides: dict) -> None:
    """Ask the server for the reduced model through the route its loader reads.

    Dense loaders apply ``text_config_overrides``. The expert-parallel loaders refuse them and instead truncate the
    stack through ``prime_rl.debug.num_layers``, which also trims ``layer_types``, so only a layer cut fits there.
    """
    if (training.get("ep_size") or 1) <= 1:
        training["text_config_overrides"] = deepcopy(overrides)
        return
    layers = overrides.get("num_hidden_layers")
    other = sorted(set(overrides) - {"num_hidden_layers", "layer_types"})
    if type(layers) is not int or other:
        raise ValueError(f"an expert-parallel server-reduced fixture can only cut layers; it also changes {other}")
    prime = dict(training.get("prime_rl") or {})
    prime["debug"] = {**(prime.get("debug") or {}), "num_layers": layers}
    training["prime_rl"] = prime


def describe_server_reduced_fixture(spec: TestSpec) -> dict:
    overrides = server_reduced_overrides(spec)
    digest = hashlib.sha256(
        json.dumps([spec.model.source_checkpoint, overrides], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "schema_version": 1,
        "kind": SERVER_REDUCED,
        "config_id": spec.config_id,
        "reference_path": spec.model.cache_path,
        "reviewed_hash": spec.model.content_hash,
        "model_name": spec.model.source_checkpoint,
        "text_config_overrides": overrides,
        "fixture_sha256": digest,
        "publication": {"stage_path": f"server-reduced:{spec.model.source_checkpoint}"},
    }


def load_fixture(receipt: Path, spec: TestSpec) -> dict:
    binding = json.loads(Path(receipt).read_text())
    if binding.get("kind") == SERVER_REDUCED:
        expected = describe_server_reduced_fixture(spec)
        if any(binding.get(key) != expected[key] for key in ("schema_version", "config_id", "model_name")):
            raise ValueError("server-reduced binding does not match the reviewed spec")
        return expected
    publication = binding.get("publication")
    if not isinstance(publication, dict):
        raise ValueError("fixture binding has no successful publication receipt")
    actual = describe_fixture(spec, Path(spec.model.cache_path))
    if any(binding.get(key) != value for key, value in actual.items()):
        raise ValueError("reference files or model identity no longer match the published fixture")
    validate_publication(publication, actual)
    return binding


def load_local_fixture(backend: CortexConfig, spec: TestSpec) -> dict:
    """Validate local weights and gateway health without attesting the server backend."""
    import requests

    try:
        return _load_local_fixture(backend, spec)
    except (requests.RequestException, OSError) as exc:
        raise ValueError(f"local Cortex fixture verification failed: {type(exc).__name__}: {exc}") from exc


def _load_local_fixture(backend: CortexConfig, spec: TestSpec) -> dict:
    import requests

    parsed = urlsplit(backend.base_url or "")
    if (
        parsed.scheme != "http"
        or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
        or backend.host
        or backend.pat is not None
    ):
        raise ValueError("local Cortex fixture requires an unauthenticated loopback HTTP base URL")
    base_url = backend.base_url.rstrip("/")
    model_path = require_data_fast_path(spec.model.cache_path, label="local Cortex reference model")
    with requests.Session() as session:
        session.trust_env = False
        health = session.get(f"{base_url}/health", timeout=30, allow_redirects=False)
        if health.status_code != 200:
            raise ValueError("local gateway is not healthy")
        status = health.json()
        if not isinstance(status, dict) or status.get("status") != "OK":
            raise ValueError("local gateway is not healthy")
        binding = describe_fixture(spec, model_path)
    return {**binding, "model_name": str(model_path), "distribution": "local-gateway"}


def _fixture_inventory(root: Path, deadline: float) -> list[dict]:
    from . import inference as transfer

    if root != transfer._destination_parent(root) or not root.is_dir():
        raise ValueError("canonical FAST fixture directory required")
    files = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if path.is_symlink():
            raise ValueError("fixture must not contain symlinks")
        if path.name == MANIFEST or any(part in {".cache", ".git"} for part in relative.parts):
            continue
        if path.is_dir():
            continue
        if not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError("fixture must contain only regular files")
        files.append(
            {
                "path": transfer._relative_filename(relative.as_posix()),
                "size_bytes": path.stat().st_size,
                "sha256": transfer._regular_sha(path, deadline),
            }
        )
    return files


def _fixture_worker_argv(python: str, role: str, request: dict) -> list[str]:
    from . import inference
    from . import storage

    source_root = Path(__file__).resolve().parents[3]
    pins = {
        str(Path(module.__file__).resolve()): _sha256(Path(module.__file__))
        for module in (sys.modules[__name__], inference, storage)
    }
    code = (
        "import hashlib,pathlib,sys;"
        f"sys.path.insert(0,{str(source_root)!r});"
        f"assert all(hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()==h for p,h in {pins!r}.items());"
        "from arctic_platform.correctness.harness.cortex import _fixture_worker;"
        f"_fixture_worker({role!r},{request!r})"
    )
    return [python, "-B", "-c", code]


def _fixture_worker(role: str, request: dict) -> None:
    from . import inference as transfer

    budget = min(request["timeout_s"], request["deadline_epoch"] - time.time())
    deadline = time.monotonic() + budget
    transfer._local_remaining(deadline)
    if role == "send":
        transfer._stream_local_export(request["root"], request["binding"], deadline)
        return
    if role == "supervise":
        child = subprocess.Popen(
            _fixture_worker_argv(sys.executable, "receive", request),
            stdin=sys.stdin.buffer,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        try:
            output, error = child.communicate(timeout=transfer._local_remaining(deadline))
            if child.returncode or len(output) > transfer._LOCAL_METADATA_LIMIT:
                raise ValueError("fixture receiver failed: " + error.decode(errors="replace")[-8000:])
            result = json.loads(output, object_pairs_hook=transfer._unique_object)
        finally:
            transfer._stop_local_children([child])
    else:
        transfer._validate_local_node(request["node"], deadline)
        root = Path(request["root"])
        if root != transfer._destination_parent(root):
            raise ValueError("canonical FAST fixture destination required")
        if role == "inspect":
            result = {"files": _fixture_inventory(root, deadline) if root.exists() else None}
        elif role == "receive":
            binding = json.loads(
                sys.stdin.buffer.readline(transfer._LOCAL_METADATA_LIMIT + 1),
                object_pairs_hook=transfer._unique_object,
            )
            if binding != request["binding"]:
                raise ValueError("fixture stream binding differs")
            root.parent.mkdir(parents=True, exist_ok=True)
            root.mkdir(mode=0o700)
            names = set()
            for row in binding["files"]:
                name = transfer._relative_filename(row["path"])
                if (
                    name in names
                    or type(row["size_bytes"]) is not int
                    or row["size_bytes"] < 0
                    or re.fullmatch(r"[0-9a-f]{64}", row["sha256"]) is None
                ):
                    raise ValueError("invalid fixture file inventory")
                names.add(name)
                remaining = row["size_bytes"]
                digest = hashlib.sha256()
                with transfer._open_exclusive(root, name) as output:
                    while remaining:
                        transfer._local_remaining(deadline)
                        chunk = sys.stdin.buffer.read(min(1024**2, remaining))
                        if not chunk:
                            raise ValueError("truncated fixture stream")
                        output.write(chunk)
                        digest.update(chunk)
                        remaining -= len(chunk)
                    output.flush()
                    os.fsync(output.fileno())
                if digest.hexdigest() != row["sha256"]:
                    raise ValueError("fixture stream bytes differ")
            if sys.stdin.buffer.read(1) or _fixture_inventory(root, deadline) != binding["files"]:
                raise ValueError("persisted fixture bytes differ")
            result = {"files": binding["files"]}
        else:
            raise ValueError("unknown fixture transfer operation")
        transfer._validate_local_node(request["node"], deadline)
        result.update(node=request["node"], root=str(root), allocation_id=request["allocation_id"])
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


def distribute_local_fixture(spec: TestSpec, admission: dict, *, timeout_s: float = 1800.0) -> dict:
    """Stage the exact reviewed fixture on every same-job node before worker loading."""
    from . import inference as transfer

    if type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("finite positive fixture transfer deadline required")
    deadline = time.monotonic() + timeout_s
    hostfile_identity = {}
    nodes = transfer._validate_local_allocation(admission, deadline, hostfile_identity)
    root = Path(spec.model.cache_path)
    binding = describe_fixture(spec, root)
    if _fixture_inventory(root, deadline) != binding["files"]:
        raise ValueError("fixture inventory differs from reviewed binding")
    receipts = []
    for node in nodes[1:]:
        request = {
            "node": node,
            "root": str(root),
            "binding": binding,
            "allocation_id": admission["allocation_id"],
            "timeout_s": transfer._local_remaining(deadline),
            "deadline_epoch": time.time() + transfer._local_remaining(deadline),
        }
        with transfer._strict_ssh_argv(
            admission, node, shlex.join(_fixture_worker_argv(node["python"], "inspect", request)), deadline
        ) as argv:
            receipt = transfer._bounded_local_json(argv, deadline)
        expected = {
            "files": binding["files"],
            "node": node,
            "root": str(root),
            "allocation_id": admission["allocation_id"],
        }
        if receipt.get("files") is None:
            children = []
            with (
                transfer._strict_ssh_argv(
                    admission, node, shlex.join(_fixture_worker_argv(node["python"], "supervise", request)), deadline
                ) as argv,
                tempfile.TemporaryFile() as sender_error,
                tempfile.TemporaryFile() as receiver_error,
            ):
                try:
                    sender = subprocess.Popen(
                        _fixture_worker_argv(sys.executable, "send", request),
                        stdout=subprocess.PIPE,
                        stderr=sender_error,
                        start_new_session=True,
                    )
                    children.append(sender)
                    receiver = subprocess.Popen(
                        argv,
                        stdin=sender.stdout,
                        stdout=subprocess.PIPE,
                        stderr=receiver_error,
                        start_new_session=True,
                    )
                    children.append(receiver)
                    sender.stdout.close()
                    output, _ = receiver.communicate(timeout=transfer._local_remaining(deadline))
                    sender.wait(timeout=transfer._local_remaining(deadline))
                    if sender.returncode or receiver.returncode:
                        details = []
                        for error in (sender_error, receiver_error):
                            error.seek(max(0, error.tell() - 8000))
                            details.append(error.read().decode(errors="replace"))
                        raise RuntimeError("fixture transfer failed: " + "\n".join(details))
                    if len(output) > transfer._LOCAL_METADATA_LIMIT:
                        raise ValueError("fixture receipt exceeds metadata bound")
                    receipt = json.loads(output, object_pairs_hook=transfer._unique_object)
                finally:
                    transfer._stop_local_children(children)
        if receipt != expected:
            raise ValueError("worker fixture bytes or node identity differ")
        receipts.append(receipt)
    transfer._validate_local_allocation(admission, deadline, hostfile_identity)
    if describe_fixture(spec, root) != binding or _fixture_inventory(root, deadline) != binding["files"]:
        raise ValueError("head fixture changed during distribution")
    result = {
        "fixture_sha256": binding["fixture_sha256"],
        "allocation_id": admission["allocation_id"],
        "remote_receipts": receipts,
    }
    print("CORRECTNESS_FIXTURE_DISTRIBUTION " + json.dumps(result, sort_keys=True), flush=True)
    return result


LOCAL_NATIVE_FORWARD_ENV = "ARCTIC_CORRECTNESS_LOCAL_NATIVE_FORWARD"
LOCAL_CHECKPOINT_BRIDGE_ENV = "ARCTIC_CORRECTNESS_LOCAL_CHECKPOINT_BRIDGE"
_NATIVE_ROLES = {"training": "training", "sampling": "sampling", "log_prob": "log_probability"}


class _LocalLoadRoute(_Route):
    def submitted(self, request, reply):
        if not isinstance(reply, dict):
            raise RuntimeError("local checkpoint load returned malformed submission metadata")
        request_id = reply.get("request_id")
        if request_id is not None:
            if not isinstance(request_id, str) or not request_id:
                raise RuntimeError("local checkpoint load returned no valid request_id")
            return request_id
        from arctic_platform.correctness.harness.gateway import _local_load_metadata

        _local_load_metadata(reply, request.body["checkpoint_id"])
        return reply


def _creation_failure_detail(reason):
    """Decode the local gateway's structured detail, including SnowAPI's HTTPException repr."""
    if isinstance(reason, str):
        if len(reason) > 65536:
            return None
        start = reason.find("{")
        if start < 0:
            return None
        try:
            reason = json.loads(reason[start:])
        except ValueError:
            try:
                reason = ast.literal_eval(reason[start:])
            except (ValueError, SyntaxError, RecursionError):
                return None
        except RecursionError:
            return None
    if not isinstance(reason, dict):
        return None
    return reason.get("detail", reason)


def _creation_failure_traceback(text: str, child: str) -> str | None:
    marker = f"Failed to create job {child}"
    found = None
    for line in text.splitlines():
        try:
            record = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if not isinstance(record, dict):
            continue
        message = record.get("msg")
        if message == marker and isinstance(record.get("exc"), str):
            found = record["exc"]
        elif isinstance(message, str) and message.startswith(marker + "\n"):
            found = message[len(marker) + 1 :]
    if found is not None:
        return found
    # Interactive servers can use the human formatter instead of JSON records.
    match = re.search(rf"^.*{re.escape(marker)}\s*$", text, flags=re.MULTILINE)
    if match is None:
        return None
    tail = text[match.end() :].lstrip()
    end = re.search(r"^(?:\d{2}:\d{2}:\d{2}|\d{4}-\d{2}-\d{2}|\{).*", tail, flags=re.MULTILINE)
    return tail[: end.start() if end else len(tail)].strip() or None


def _local_creation_failure(reason, children: dict) -> str | None:
    detail = _creation_failure_detail(reason)
    if not isinstance(detail, dict):
        return None
    child = next((value for value in children.values() if detail.get("message") == f"job {value} failed"), None)
    zone, log_path = detail.get("zone_id"), detail.get("zone_log_path")
    if child is None or not isinstance(zone, str) or not re.fullmatch(r"[\w-]+", zone):
        return None
    if not isinstance(log_path, str):
        return None
    path = Path(log_path)
    if not path.is_absolute() or path.name != f"{zone}.log":
        return None
    try:
        if path.resolve() != path:
            return None
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid():
                return None
            stream.seek(max(0, info.st_size - (1 << 20)))
            text = stream.read(1 << 20).decode("utf-8", errors="replace")
    except (OSError, ValueError):
        return None
    remote_traceback = _creation_failure_traceback(text, child)
    if remote_traceback is None:
        return None
    remote_traceback = re.sub(r"\x1b\[[0-9;]*m", "", remote_traceback)
    causes = re.findall(r"^[\w.]+(?:Error|Exception):[^\n]*", remote_traceback, flags=re.MULTILINE)
    if not causes:
        return None
    return f"Remote server error: {causes[-1]}\nServer log: {path}\nRemote traceback:\n{remote_traceback}"


class CorrectnessCortexTransport(CortexTransport):
    def _is_local_gateway(self) -> bool:
        parsed = urlsplit(self.config.base_url or "")
        return parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost", "::1"}

    def _job(self) -> dict:
        job = super()._job()
        self._startup_status = job
        return job

    def _wait_running(self) -> None:
        self._startup_status = None
        try:
            super()._wait_running()
        except RuntimeError as exc:
            job = self._startup_status
            if self._is_local_gateway() and isinstance(job, dict):
                diagnostic = _local_creation_failure(job.get("reason"), self._native_children)
                if diagnostic is not None:
                    raise RuntimeError(f"{diagnostic}\n\n{exc}") from exc
            raise

    def initialize(self, client_config: CortexTrainingConfig) -> JobHandles:
        self.hardware = client_config.hardware
        self._native_gateway = os.environ.get(LOCAL_NATIVE_FORWARD_ENV) == "1"
        self._native_checkpoint_bridge = os.environ.get(LOCAL_CHECKPOINT_BRIDGE_ENV) == "1"
        self._native_children = {}
        self._native_bindings = {}
        self._local_shutdown_parent = None
        self._local_shutdown_children = {}
        if self._native_gateway or self._native_checkpoint_bridge:
            from arctic_platform.correctness.harness.gateway import require_local_cortex_gateway

            require_local_cortex_gateway(self.config)
            if JobHandles.from_config(client_config).any_set:
                raise ValueError(
                    "local native forward requires newly created, owned child jobs; reconnect is unsupported"
                )
            self._validate_native_api(client_config)
        jobs = super().initialize(client_config)
        if self._native_children:
            for role, gateway_role in _NATIVE_ROLES.items():
                token = getattr(jobs, role)
                if token is not None:
                    child = self._native_children.get(gateway_role)
                    if child is None or str(token) in self._native_bindings:
                        raise ValueError("local native forward received inconsistent child-job bindings")
                    self._native_bindings[str(token)] = (role, child)
        return jobs

    async def _local_session(self):
        import aiohttp

        if self._session is None:
            self._session = aiohttp.ClientSession(trust_env=False)
        return self._session

    async def _native_http(self, method: str, url: str, **kwargs) -> bytes:
        import aiohttp

        session = await self._local_session()
        # Auth headers go on each request, as in `_send`: the two share one session.
        # No refresh-and-retry here: this path runs only against the local gateway
        # (require_local_cortex_gateway), which sends no credentials that can expire.
        headers = {**(kwargs.pop("headers", None) or {}), **self._auth_headers()}
        async with session.request(
            method,
            url,
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=self.config.request_timeout),
            allow_redirects=False,
            **kwargs,
        ) as response:
            if response.status >= 400:
                await _raise_for_status(response)
            if response.status != 200:
                raise RuntimeError("local native gateway must return HTTP 200 without redirects")
            return await response.read()

    def _validate_native_api(self, client_config) -> None:
        payload = self._on_loop(self._native_http("GET", f"{self.config.base_url.rstrip('/')}/openapi.json")).result()
        document = json.loads(payload)
        paths = document.get("paths") if isinstance(document, dict) else None
        required = []
        if client_config.gpus_for("training") > 0:
            required.append("/forward")
        if client_config.gpus_for("log_prob") > 0:
            required.append("/log-probs")
        if self._native_checkpoint_bridge:
            required.extend(("/correctness/save-checkpoint", "/correctness/load-checkpoint"))
        for path in required:
            path_config = paths.get(path) if isinstance(paths, dict) else None
            operation = path_config.get("post") if isinstance(path_config, dict) else None
            parameters = operation.get("parameters", []) if isinstance(operation, dict) else []
            if not any(
                isinstance(param, dict)
                and param.get("name") == "job_id"
                and param.get("in") == "query"
                and param.get("required") is True
                for param in parameters
            ):
                raise RuntimeError(f"installed local gateway lacks supported POST {path}?job_id before job allocation")

    async def _send(self, method: str, url: str, **kwargs) -> dict:
        local_roles = None
        if self._is_local_gateway():
            kwargs["allow_redirects"] = False
            await self._local_session()
        if method == "POST" and url == self._prefix:
            payload = dict(kwargs["json"])
            if self._is_local_gateway():
                children = {}
                configs = []
                for sub in payload["sub_job_configs"]:
                    role = sub.get("job_type")
                    if role not in _NATIVE_ROLES.values() or role in children or sub.get("job_id") is not None:
                        raise ValueError("local gateway requires one fresh public job config per role")
                    child = str(uuid4())
                    children[role] = child
                    configs.append({**sub, "job_id": child})
                self._native_children = children
                payload["sub_job_configs"] = configs
            if getattr(self, "hardware", None) is not None:
                payload["hardware"] = self.hardware
            image_tag = correctness_environment(IMAGE_TAG_ENV)
            if image_tag and not self._is_local_gateway():
                debug = dict(payload.get("debug") or {})
                debug["job"] = {**(debug.get("job") or {}), "image_tag": image_tag}
                payload["debug"] = debug
            kwargs["json"] = payload
            if self._is_local_gateway():
                local_roles = [sub.get("job_type") for sub in payload["sub_job_configs"]]
                if (
                    not local_roles
                    or any(role not in _NATIVE_ROLES.values() for role in local_roles)
                    or len(set(local_roles)) != len(local_roles)
                ):
                    raise RuntimeError("local gateway create requires distinct supported child roles")
        result = await super()._send(method, url, **kwargs)
        if local_roles is not None:
            parent = result.get("job_id") if isinstance(result, dict) else None
            if not isinstance(parent, str) or not parent:
                raise RuntimeError("local gateway create returned no owned parent identity")
            segments = {gateway_role: role for role, gateway_role in _NATIVE_ROLES.items()}
            self._local_shutdown_parent = parent
            self._local_shutdown_children = {role: f"{parent}:{segments[role]}:0" for role in local_roles}
        return result

    def _native_request(self, request):
        if request.op in {"save", "load-checkpoint"}:
            from arctic_platform.correctness.harness.gateway import require_local_cortex_gateway

            require_local_cortex_gateway(self.config)
        binding = self._native_bindings.get(str(request.job_id))
        if self.job_id is None or binding is None:
            raise ValueError("local native request must target this client's owned child job")
        role, child = binding
        allowed = {"training"} if request.op in {"forward", "save", "load-checkpoint"} else {"log_prob", "sampling"}
        if role not in allowed:
            raise ValueError(f"local native {request.op} cannot target a {role} child job")
        if request.op == "save":
            body = request.body
            root = require_data_fast_path(body["path"], label="local checkpoint save")
            if (
                str(root) != body["path"]
                or body.get("checkpoint_type") not in {"resumable", "weights-only"}
                or body.get("checkpoint_id") is not None
                or body.get("stage_info") is not None
                or body.get("step") is not None
                or body.get("export_hf")
                or body.get("save_total_limit") is not None
            ):
                raise ValueError("local checkpoint save requires a canonical path and native save options")
            bridge = self._native_checkpoint_bridge and body["checkpoint_type"] == "resumable"
            route = "correctness/save-checkpoint" if bridge else "save-checkpoint"
            url = f"{self.config.base_url.rstrip('/')}/{route}?{urlencode({'job_id': child})}"
            return url, {"json": {"path": str(root), "checkpoint_type": body["checkpoint_type"]}}
        if request.op == "load-checkpoint":
            from arctic_platform.correctness.harness.gateway import require_local_checkpoint_id

            body = request.body
            if request.binary or not isinstance(body, dict) or set(body) - {"checkpoint_id", "stage_info"}:
                raise ValueError("native checkpoint load accepts checkpoint_id only, never paths or source jobs")
            if body.get("stage_info") is not None:
                raise ValueError("native checkpoint load must resolve this owned gateway's retained store")
            checkpoint_id = require_local_checkpoint_id(body.get("checkpoint_id"))
            url = f"{self.config.base_url.rstrip('/')}/correctness/load-checkpoint?{urlencode({'job_id': child})}"
            return url, {"json": {"checkpoint_id": checkpoint_id}}
        url = f"{self.config.base_url.rstrip('/')}/{request.op}?{urlencode({'job_id': child})}"
        body = {key: value for key, value in request.body.items() if value is not None}
        if request.op == "forward":
            return url, {"data": wire.dumps(body), "headers": {"Content-Type": "application/octet-stream"}}
        return url, {"json": body}

    def _native_result(self, request, payload):
        result = json.loads(payload) if request.op in {"save", "load-checkpoint"} else wire.loads(payload)
        if not isinstance(result, dict):
            raise ValueError("local native gateway response must be an object")
        child = self._native_bindings[str(request.job_id)][1]
        if "job_id" in result and result["job_id"] != child:
            raise ValueError("local native gateway response names a different child job")
        if request.op == "load-checkpoint":
            from arctic_platform.correctness.harness.gateway import NATIVE_STORE_SCHEMA
            from arctic_platform.correctness.harness.gateway import _local_load_metadata

            if result.get("correctness_native_store") != NATIVE_STORE_SCHEMA:
                raise RuntimeError("native checkpoint load returned no owned store identity")
            return _local_load_metadata(result, request.body["checkpoint_id"])
        return result

    def _uses_native_route(self, request) -> bool:
        if (
            request.op == "load-checkpoint"
            and getattr(self, "_native_checkpoint_bridge", False)
            and self._is_local_gateway()
            and isinstance(request.body, dict)
            and request.body.get("stage_info") is None
        ):
            return True
        # SnowAPI saves choose their own directory; only the native route accepts a local path.
        if request.op == "save" and request.body.get("path") is not None and self._is_local_gateway():
            return True
        return getattr(self, "_native_gateway", False) and request.op in {"forward", "log-probs"}

    def call(self, request) -> dict:
        if not self._uses_native_route(request):
            return super().call(request)
        url, kwargs = self._native_request(request)
        payload = self._on_loop(self._native_http("POST", url, **kwargs)).result()
        return self._native_result(request, payload)

    async def acall(self, request) -> dict:
        if not self._uses_native_route(request):
            return await super().acall(request)
        url, kwargs = self._native_request(request)
        payload = await asyncio.wrap_future(self._on_loop(self._native_http("POST", url, **kwargs)))
        return self._native_result(request, payload)

    def list_checkpoints(self) -> list[dict]:
        if self.job_id is None:
            raise RuntimeError("checkpoint catalog requires an initialized Cortex job")
        return self.call(list_checkpoints_request(self.job_id))

    def load_checkpoint(self, checkpoint_id: str, *, stage_info: dict | None = None) -> dict:
        return self.call(
            Request(
                "load-checkpoint",
                self.jobs.training,
                {"checkpoint_id": checkpoint_id, "stage_info": stage_info},
            )
        )

    def _submit(self, request, route=None):
        if request.op != "load-checkpoint" or not self._is_local_gateway():
            return super()._submit(request, route)
        from arctic_platform.correctness.harness.gateway import _local_load_metadata
        from arctic_platform.correctness.harness.gateway import _local_stage_info
        from arctic_platform.correctness.harness.gateway import require_local_checkpoint_id
        from arctic_platform.correctness.harness.gateway import require_local_cortex_gateway

        require_local_cortex_gateway(self.config)
        parent = getattr(self, "_local_shutdown_parent", None)
        token = None if parent is None else f"{parent}:training:0"
        if (
            parent is None
            or self.job_id != parent
            or getattr(self, "_local_shutdown_children", {}).get("training") != token
            or self.jobs.training != token
            or request.job_id != token
        ):
            raise ValueError("local checkpoint load requires this client's newly owned training child")
        body = request.body
        if request.binary or not isinstance(body, dict) or set(body) - {"checkpoint_id", "stage_info"}:
            raise ValueError(
                "local checkpoint load accepts checkpoint_id/stage_info only; no path, step or source_job_id"
            )
        checkpoint_id = require_local_checkpoint_id(body.get("checkpoint_id"))
        stage_info = _local_stage_info(body.get("stage_info"), checkpoint_id)
        canonical = Request(
            "load-checkpoint",
            request.job_id,
            {
                "checkpoint_id": checkpoint_id,
                "stage_info": stage_info,
            },
        )
        route = _LocalLoadRoute(
            method="POST",
            path="/{job}/load",
            poll=True,
            policy=_SendPolicy(max_retries=0),
            normalize=lambda result: _local_load_metadata(result, checkpoint_id),
        )
        url, sends = route.prepare(self._prefix, canonical)
        return route, self._on_loop(self._deliver(route, canonical, url, sends))

    def _shutdown_send(self, method: str, url: str, deadline: float) -> dict:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("local gateway owned-child cancellation deadline expired")
        policy = _SendPolicy(max_retries=0, timeout=remaining)
        result = self._on_loop(self._send(method, url, policy=policy)).result()
        if time.monotonic() >= deadline:
            raise TimeoutError("local gateway owned-child cancellation deadline expired")
        return result

    def _wait_local_cancelled(self, parent: str) -> None:
        timeout = self.config.poll_timeout
        interval = self.poll_interval
        if any(not math.isfinite(value) or value <= 0 for value in (timeout, interval, self.config.request_timeout)):
            raise ValueError("local gateway shutdown timeout and poll interval must be finite and positive")
        deadline = time.monotonic() + timeout
        if not math.isfinite(deadline):
            raise ValueError("local gateway shutdown deadline must be finite")
        expected = self._local_shutdown_children
        if not expected or self.job_id != parent:
            raise RuntimeError("local gateway shutdown has inconsistent owned parent/children")
        url = f"{self._prefix}/{parent}"
        self._shutdown_send("POST", f"{url}:cancel", deadline)
        while True:
            job = self._shutdown_send("GET", url, deadline)
            if not isinstance(job, dict) or job.get("job_id") != parent:
                raise RuntimeError("local gateway cancellation returned a different parent")
            if job.get("reason") or job.get("status") not in ("cancelled", "pending", "running"):
                raise RuntimeError(f"local gateway cancellation failed: {job!r}")
            children = job.get("sub_jobs")
            if not isinstance(children, list) or len(children) != len(expected):
                raise RuntimeError("local gateway cancellation has missing or unexpected owned children")
            seen = set()
            states = []
            for child in children:
                if not isinstance(child, dict):
                    raise RuntimeError("local gateway cancellation returned a malformed child")
                role = child.get("job_type")
                if (
                    not isinstance(role, str)
                    or role not in expected
                    or role in seen
                    or child.get("sub_job_id") != expected[role]
                ):
                    raise RuntimeError("local gateway cancellation returned duplicate or mismatched owned children")
                state = child.get("status")
                if child.get("reason") or state not in ("cancelled", "pending", "running"):
                    raise RuntimeError(f"local gateway child cancellation failed: {child!r}")
                seen.add(role)
                states.append(state)
            # Parent cancellation is only an ACK; each child must finish the awaited destroy.
            if job["status"] == "cancelled" and all(state == "cancelled" for state in states):
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"local gateway parent {parent} did not release its owned children")
            time.sleep(min(interval, remaining))

    def shutdown(self) -> None:
        primary = None
        try:
            parent = getattr(self, "_local_shutdown_parent", None)
            if parent is not None and self._is_local_gateway():
                self._wait_local_cancelled(parent)
            else:
                super().shutdown()
        except BaseException as error:
            primary = error
            if parent is not None:
                ownership = (
                    f"Local gateway cancellation was not verified for owned parent {parent!r}; "
                    f"owned children: {self._local_shutdown_children!r}"
                )
                error.add_note(ownership)
                if isinstance(error, Exception) and self._is_local_gateway():
                    primary = UnsafeCleanupError(
                        f"{ownership}; cancellation failed: {type(error).__name__}: {error}",
                        owned_parent=parent,
                        owned_children=self._local_shutdown_children,
                        shutdown_error=error,
                    )
                    raise primary from error
            raise
        finally:
            self.job_id = None
            self._native_children = {}
            self._native_bindings = {}
            self._local_shutdown_parent = None
            self._local_shutdown_children = {}
            try:
                self._on_loop(self._close_session()).result()
            except BaseException as error:
                if primary is None:
                    raise
                primary.add_note(f"HTTP session closure also failed: {type(error).__name__}: {error}")


@contextlib.contextmanager
def local_checkpoint_bridge():
    """Route resumable saves and loads through the owned correctness gateway's retained checkpoint catalog.

    A loopback DSS gateway's own save returns only a node-local FAST path and tag, which a later job cannot resolve, so
    cross-job resume on a local gateway needs the ``/correctness`` checkpoint routes that ``gateway.main`` installs.
    The transport refuses a gateway without those routes before allocating jobs. Child processes started inside the
    block inherit the setting.
    """
    names = (LOCAL_NATIVE_FORWARD_ENV, LOCAL_CHECKPOINT_BRIDGE_ENV)
    previous = {name: os.environ.get(name) for name in names}
    try:
        os.environ.update({name: "1" for name in names})
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
