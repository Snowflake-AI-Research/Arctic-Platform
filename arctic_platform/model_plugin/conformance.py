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

"""Plugin conformance: the checks a model plugin must pass before the training service admits it.

Every CPU tier here runs locally with ``python -m arctic_platform.model_plugin.conformance --plugin pkg:PLUGIN
--spec conformance.toml``; ``--device cuda`` runs the same tiers on GPUs, with the parallel tiers over NCCL. The
``rl_step`` tier uses the platform's GRPO loss, so it needs ``arctic-platform[rl]`` and is skipped without it. The
service reruns every tier at registration on the plugin's fixture, then runs the GPU tiers (sampler
log-probability parity and a real-weights step), which need the training runtime and vLLM.
"""

from __future__ import annotations

import argparse
import ast
import copy
import importlib.util
import json
import os
import re
import sys
import tempfile
import tomllib
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from functools import partial
from pathlib import Path
from typing import Any
from typing import Literal

import torch
import torch.distributed as dist
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import model_validator
from torch import nn

from arctic_platform.common.packing import IGNORE_INDEX
from arctic_platform.model_plugin.build import build
from arctic_platform.model_plugin.experts import ROUTER_REPLAY_FRESH
from arctic_platform.model_plugin.host import bind_layers
from arctic_platform.model_plugin.host import compute_logits
from arctic_platform.model_plugin.host import forward
from arctic_platform.model_plugin.host import next_token_labels
from arctic_platform.model_plugin.host import pack_sequences
from arctic_platform.model_plugin.host import prepare_model
from arctic_platform.model_plugin.host import token_logprobs
from arctic_platform.model_plugin.launch import DEFAULT_TIMEOUT
from arctic_platform.model_plugin.launch import spawn_ranks
from arctic_platform.model_plugin.marks import cast_model
from arctic_platform.model_plugin.marks import tensor_marks
from arctic_platform.model_plugin.marks import weight_sync_skipped
from arctic_platform.model_plugin.parallel import shard_sequence
from arctic_platform.model_plugin.plugin import ModelPlugin
from arctic_platform.model_plugin.plugin import load_plugin
from arctic_platform.model_plugin.recompute import apply_activation_checkpointing
from arctic_platform.model_plugin.weights import INDEX_FILE
from arctic_platform.model_plugin.weights import STAMP_PLUGIN
from arctic_platform.model_plugin.weights import _check_layer_pattern
from arctic_platform.model_plugin.weights import _safetensors_dtype
from arctic_platform.model_plugin.weights import checkpoint_files
from arctic_platform.model_plugin.weights import checkpoint_stamp
from arctic_platform.model_plugin.weights import iter_hf_weights
from arctic_platform.model_plugin.weights import load_hf_checkpoint
from arctic_platform.model_plugin.weights import load_hf_weights
from arctic_platform.model_plugin.weights import load_sharded_hf_checkpoint
from arctic_platform.model_plugin.weights import read_stamp
from arctic_platform.model_plugin.weights import require_declared_dtype
from arctic_platform.model_plugin.weights import save_hf_checkpoint
from arctic_platform.model_plugin.weights import tied_aliases


class Tolerances(BaseModel):
    """Absolute tolerances; every comparison uses ``rtol = 0``. Defaults suit an fp32 CPU fixture."""

    model_config = ConfigDict(extra="forbid")

    reference: float = Field(1e-5, ge=0)
    packing: float = Field(1e-5, ge=0)
    chunking: float = Field(
        1e-6,
        ge=0,
        description=(
            "Chunking reorders the sum behind the output projection's gradient, and short chunks can take a "
            "different GEMM kernel, so fp32 results agree to rounding, not bitwise."
        ),
    )
    parallel: float = Field(1e-5, ge=0)
    rl_step: float = Field(1e-5, ge=0)


class ConformanceSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fixture: dict[str, Any]
    options: dict[str, Any] = Field(default_factory=dict, description="The plugin's job options for the fixture.")
    seed: int = 0
    logprob_chunk: int = Field(
        4,
        ge=1,
        description="Tokens per log-probability chunk; small, so rows span chunks.",
    )
    sequence_lengths: list[int] = Field(default_factory=lambda: [5, 6, 5], min_length=2)
    sp_sizes: list[int] = Field(default_factory=lambda: [2])
    ep_sizes: list[int] = Field(default_factory=lambda: [2])
    tolerances: Tolerances = Field(default_factory=Tolerances)

    @model_validator(mode="after")
    def _check(self) -> ConformanceSpec:
        total = sum(self.sequence_lengths)
        row_starts = {sum(self.sequence_lengths[:i]) for i in range(len(self.sequence_lengths))}
        for size in self.sp_sizes:
            if total % size != 0:
                raise ValueError(f"total sequence length {total} must be divisible by every sp size, not {size}")
            # A row that starts on a shard boundary never needs its predecessor shard's tokens, which would let a
            # mixer that ignores state from the previous rank pass.
            shard_starts = {rank * total // size for rank in range(1, size)}
            if shard_starts <= row_starts:
                raise ValueError(f"with sp size {size}, at least one row must cross a shard boundary")
        return self


def load_conformance_spec(path: str | Path) -> ConformanceSpec:
    with open(path, "rb") as f:
        return ConformanceSpec.model_validate(tomllib.load(f))


Device = str | torch.device


class TierSkipped(Exception):
    """A tier that cannot run in this environment; the service, which has the full runtime, always runs it."""


@dataclass
class TierResult:
    """One tier's outcome. A failure carries the error, where in plugin code it was raised (``file:line in function``,
    empty when a comparison failed rather than plugin code), what the tier checks, and the full traceback.
    """

    tier: str
    status: Literal["PASS", "FAIL", "SKIP"]
    detail: str = ""
    location: str = ""
    hint: str = ""
    traceback: str = ""

    @property
    def passed(self) -> bool:
        return self.status == "PASS"


# What each tier checks and what usually fails it, printed under a failure (spec section 9 has the full table).
TIER_HINTS = {
    "load": (
        "the plugin imports, and its fixture config and model build; usually an import error or a fixture key"
        " the config class does not take"
    ),
    "static": (
        "the manifest is on contract, imports use only arctic_platform.model_plugin, and every module binds"
        " to the config; usually an undeclared layer type, a missing mixer or hook, or a module count that disagrees"
        " with ParallelismInfo"
    ),
    "reference_parity": (
        "the model's logits on each row equal reference_forward's; usually wrong math in the model or the reference"
    ),
    "packing": (
        "packed rows give the logits and gradients of each row alone; usually state that leaks across"
        " cu_seqlens boundaries"
    ),
    "logprob_chunking": "chunked log-probs equal one pass; usually a compute_logits that is not token-wise",
    "activation_checkpointing": (
        "recomputing layers changes no output, gradient or buffer; usually a side effect not guarded by in_recompute()"
    ),
    "meta_build": "a meta-device build equals a normal one; usually a computed buffer with no ap_init_buffers()",
    "dtype_marks": "fp32-marked tensors stay fp32 under bf16; usually a tensor replaced after marking",
    "checkpoint_and_sync": (
        "save and reload is exact and the sampler stream matches; usually converters that are not exact inverses"
    ),
    "rl_step": "a GRPO step on packed rows equals padded rows; usually masking or row-boundary bugs",
    "router_replay": "replayed routing reproduces the output; usually a route() that ignores routed",
    "weights_directory": (
        "the real weights directory matches the model; usually missing shards, a mismatched config or tokenizer"
    ),
    "sp": (
        "sequence-parallel ranks match the unsharded model; usually a core that ignores its shard (heads or"
        " SequenceWindow) or global cu_seqlens"
    ),
    "ep": "expert-parallel ranks match the unsharded model; usually experts_core not offsetting by shard.start",
    "rl_training": (
        "multi-step DeepSpeed ZeRO-1 GRPO training (DP x SP x EP) matches unsharded AdamW on loss and every parameter"
    ),
    "rl_training_zero3": (
        "multi-step DeepSpeed ZeRO-3 GRPO training matches unsharded AdamW on loss and every parameter"
    ),
    "production_adapter": (
        "the model loads through build_model(ModelSpec(loader='model_contract')) and matches across run_sft_pipeline "
        "(sft & sft_ce), run_pipeline (GRPO), and WeightExportContract"
    ),
    "peft_lora": (
        "LoRA adapters freeze base weights, preserve exact base logits at zero-init, train cleanly, and merge back "
        "into HF weights without drift"
    ),
    "bf16_flash_parity": (
        "CUDA BF16 FlashAttention varlen + vocab-tiled LM head match the eager SDPA/logit reference for values and"
        " grads"
    ),
    "production_sp_grpo": (
        "production run_sequence_parallel_grpo (ZeRO-2 mpu, odd-length alignment padding) matches unsharded"
        " run_pipeline on loss, every gradient, and global grad norm"
    ),
    "sampler_parity": (
        "vLLM launched via sampler_launch matches trainer log-probs before and after a GRPO step + live weight sync"
    ),
}


def _hint(tier: str) -> str:
    if tier in TIER_HINTS:
        return TIER_HINTS[tier]
    return " and ".join(TIER_HINTS[mode] for mode in ("sp", "ep") if mode in tier)


_PLATFORM_DIR = str(Path(__file__).resolve().parents[1])
_MODEL_IMPLEMENTATIONS_DIR = str(Path(__file__).resolve().parents[1] / "model" / "implementations")
_FRAME = re.compile(r'File "(?P<file>[^"]+)", line (?P<line>\d+), in (?P<function>\S+)')


def _is_plugin_file(path: str) -> bool:
    resolved = str(Path(path).resolve())
    if resolved.startswith(_MODEL_IMPLEMENTATIONS_DIR):
        return True
    return not resolved.startswith(_PLATFORM_DIR) and "site-packages" not in resolved and "/lib/python" not in resolved


def _plugin_location(frames: list[tuple[str, int, str]]) -> str:
    """The innermost frame in plugin code, as ``file:line in function``."""
    for path, line, function in reversed(frames):
        if _is_plugin_file(path):
            return f"{path}:{line} in {function}"
    return ""


def _failure(tier: str, error: BaseException) -> TierResult:
    full = "".join(traceback.format_exception(type(error), error, error.__traceback__))
    rank_traceback = re.search(r"-- Process (\d+) terminated with the following error:\n(.*)", str(error), re.S)
    if rank_traceback is not None:  # a spawned rank failed: report that rank's error and frames, not the spawn's
        rank, text = rank_traceback.groups()
        lines = [line for line in text.strip().splitlines() if line.strip()]
        frames = [(m["file"], int(m["line"]), m["function"]) for m in map(_FRAME.search, lines) if m is not None]
        return TierResult(
            tier,
            "FAIL",
            f"rank {rank}: {lines[-1]}",
            _plugin_location(frames),
            _hint(tier),
            full,
        )
    frames = [(frame.filename, frame.lineno or 0, frame.name) for frame in traceback.extract_tb(error.__traceback__)]
    detail = "".join(traceback.format_exception_only(type(error), error)).strip()
    return TierResult(tier, "FAIL", detail, _plugin_location(frames), _hint(tier), full)


def _check_fixture_keys(plugin: ModelPlugin, spec: ConformanceSpec) -> None:
    """Refuse fixture keys the config class does not define: a transformers config stores any keyword as an
    attribute, so a misspelt key would otherwise build a different model without a word.
    """
    try:
        defined = set(vars(plugin.config_class()))
    except Exception:  # a config class with required arguments: nothing to compare against
        return
    unknown = sorted(set(spec.fixture) - defined)
    if len(unknown) > 0:
        raise ValueError(f"[fixture] sets {unknown}, which {plugin.config_class.__name__} does not define")


def build_fixture(plugin: ModelPlugin, spec: ConformanceSpec, device: Device = "cpu") -> tuple[Any, nn.Module]:
    """The fixture config and model, prepared as the platform runs it (routing installed, no parallelism)."""
    torch.manual_seed(spec.seed)
    _check_fixture_keys(plugin, spec)
    config = plugin.config_class(**spec.fixture)
    model = cast_model(build(plugin, config, spec.options), torch.float32).to(device)
    prepare_model(model, plugin, config)
    return config, model


def _vocab_size(config: Any) -> int:
    """Text vocabulary size for standalone text configs and composite VLM configs (``text_config``)."""
    vocab = getattr(config, "vocab_size", None)
    if vocab is not None:
        return int(vocab)
    get_text = getattr(config, "get_text_config", None)
    if callable(get_text):
        vocab = getattr(get_text(), "vocab_size", None)
        if vocab is not None:
            return int(vocab)
    text_config = getattr(config, "text_config", None)
    if text_config is not None and getattr(text_config, "vocab_size", None) is not None:
        return int(text_config.vocab_size)
    raise ValueError(f"{type(config).__name__} defines no vocab_size")


def fixture_sequences(
    config: Any, spec: ConformanceSpec, offset: int = 0, device: Device = "cpu"
) -> list[torch.Tensor]:
    """The fixture's rows, drawn on CPU so they are the same on every device."""
    vocab_size = _vocab_size(config)
    generator = torch.Generator().manual_seed(spec.seed + 1000 + offset)
    return [
        torch.randint(0, vocab_size, (length,), generator=generator).to(device) for length in spec.sequence_lengths
    ]


def _hidden(output) -> torch.Tensor:
    return output[0] if isinstance(output, tuple) else output


def _logits(model: nn.Module, output) -> torch.Tensor:
    """Full logits of a forward's hidden states: the fixture is tiny, so they fit."""
    return compute_logits(model, _hidden(output))


def _assert_close(actual: torch.Tensor, expected: torch.Tensor, atol: float, what: str) -> None:
    diff = (actual.double() - expected.double()).abs().max().item() if actual.numel() > 0 else 0.0
    if actual.shape != expected.shape or not diff <= atol:
        raise AssertionError(f"{what}: shapes {tuple(actual.shape)} vs {tuple(expected.shape)}, max |diff| {diff}")


def _token_loss(model: nn.Module, output, labels: torch.Tensor, spec: ConformanceSpec) -> torch.Tensor:
    """Summed negative log-likelihood through the platform's chunked log-probabilities."""
    return -token_logprobs(model, _hidden(output), labels, chunk_size=spec.logprob_chunk).sum()


def _grads(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: param.grad.detach().clone() for name, param in model.named_parameters() if param.grad is not None}


PUBLIC_API = "arctic_platform.model_plugin"


def _plugin_sources(plugin: ModelPlugin) -> list[Path]:
    """The source files of the package (or single module) that defines the plugin's model."""
    top = plugin.build_model.__module__.split(".")[0]
    found = importlib.util.find_spec(top)
    if found is None:
        return []
    if found.submodule_search_locations:
        return sorted(path for root in found.submodule_search_locations for path in Path(root).rglob("*.py"))
    return [Path(found.origin)] if found.origin and found.origin.endswith(".py") else []


def private_imports(plugin: ModelPlugin) -> list[str]:
    """Every import of the platform other than its public API, ``arctic_platform.model_plugin`` itself, as
    ``file:line: module``. Only the package root is supported across releases; its submodules may change.
    """
    found = []
    for path in _plugin_sources(plugin):
        for node in ast.walk(ast.parse(path.read_text(), str(path))):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module is not None:
                modules = [node.module]
            elif isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            else:
                continue
            for module in modules:
                if module.split(".")[0] == "arctic_platform" and module != PUBLIC_API:
                    found.append(f"{path}:{node.lineno}: {module}")
    return found


def check_static(plugin: ModelPlugin, spec: ConformanceSpec) -> None:
    plugin.manifest.check_contract()
    if not plugin.manifest.is_builtin:
        private = private_imports(plugin)
        if len(private) > 0:
            raise AssertionError(
                f"import the platform only from {PUBLIC_API}; these imports use other modules: " + "; ".join(private)
            )
    config, model = build_fixture(plugin, spec)
    info = plugin.resolve_parallelism(config)
    bind_layers(model, plugin, info)
    if plugin.manifest.capabilities.sequence_parallel:  # here, rather than inside the sp tiers' ranks
        for mixer in plugin.layer_mixers().values():
            for size in spec.sp_sizes:
                mixer.validate_sp(info, size)
    if info.moe_layers and plugin.expert_layer is None:
        raise AssertionError("the config has expert layers but the plugin has no expert_layer")
    if plugin.manifest.capabilities.peft:
        from arctic_platform.model_plugin.marks import lora_target_modules

        if len(lora_target_modules(model)) == 0:
            raise AssertionError(
                "manifest declares capabilities.peft = true but the model marks no modules with mark(...,"
                " lora_target=True)"
            )


def check_reference_parity(plugin: ModelPlugin, spec: ConformanceSpec, device: Device = "cpu") -> None:
    if plugin.reference_forward is None:
        raise AssertionError("the plugin supplies no reference_forward")
    config, model = build_fixture(plugin, spec, device)
    with torch.no_grad():
        for index, sequence in enumerate(fixture_sequences(config, spec, device=device)):
            input_ids, position_ids = pack_sequences([sequence])
            actual = _logits(model, forward(model, input_ids, position_ids))
            expected = plugin.reference_forward(model, sequence)
            _assert_close(
                actual[0],
                expected,
                spec.tolerances.reference,
                f"sequence {index} vs reference",
            )


def check_packing(plugin: ModelPlugin, spec: ConformanceSpec, device: Device = "cpu") -> None:
    """Packed rows give the logits, loss and gradients of the same rows run one at a time."""
    config, model = build_fixture(plugin, spec, device)
    sequences = fixture_sequences(config, spec, device=device)
    separate = copy.deepcopy(model)

    input_ids, position_ids = pack_sequences(sequences)
    packed = forward(model, input_ids, position_ids)
    packed_logits = _logits(model, packed)
    _token_loss(model, packed, next_token_labels(input_ids, position_ids), spec).backward()

    start = 0
    for index, sequence in enumerate(sequences):
        row_ids, row_positions = pack_sequences([sequence])
        row = forward(separate, row_ids, row_positions)
        row_logits = _logits(separate, row)
        _token_loss(separate, row, next_token_labels(row_ids, row_positions), spec).backward()
        _assert_close(
            packed_logits[:, start : start + len(sequence)].detach(),
            row_logits.detach(),
            spec.tolerances.packing,
            f"row {index} packed vs alone",
        )
        start += len(sequence)
    expected = _grads(separate)
    for name, grad in _grads(model).items():
        _assert_close(grad, expected[name], spec.tolerances.packing, f"grad {name} packed vs rows")


def check_logprob_chunking(plugin: ModelPlugin, spec: ConformanceSpec, device: Device = "cpu") -> None:
    """Log-probabilities computed ``logprob_chunk`` tokens at a time, recomputed in backward, equal one pass over
    the whole row: values and every gradient, through the model's own ``compute_logits``.
    """
    config, chunked = build_fixture(plugin, spec, device)
    whole = copy.deepcopy(chunked)
    input_ids, position_ids = pack_sequences(fixture_sequences(config, spec, device=device))
    labels = next_token_labels(input_ids, position_ids)
    if spec.logprob_chunk >= input_ids.shape[1]:
        raise AssertionError(
            f"logprob_chunk {spec.logprob_chunk} must be shorter than the {input_ids.shape[1]}-token fixture"
        )
    values = {}
    for name, model, chunk in (
        ("chunked", chunked, spec.logprob_chunk),
        ("whole", whole, input_ids.shape[1]),
    ):
        values[name] = token_logprobs(model, forward(model, input_ids, position_ids), labels, chunk_size=chunk)
        values[name].sum().backward()
    _assert_close(
        values["chunked"].detach(),
        values["whole"].detach(),
        spec.tolerances.chunking,
        "chunked log-probs",
    )
    expected = _grads(whole)
    for name, grad in _grads(chunked).items():
        _assert_close(grad, expected[name], spec.tolerances.chunking, f"chunked grad {name}")


def check_meta_build(plugin: ModelPlugin, spec: ConformanceSpec, device: Device = "cpu") -> None:
    """Built on the meta device, allocated with ``to_empty``, re-initialized with ``ap_init_buffers`` and loaded from
    a checkpoint, the model equals one built normally: every buffer, checkpointed or not, and the logits.

    Also verifies that materializing a BF16 meta model casts on ``meta`` before allocating real storage so a large
    model never spikes to FP32 + BF16 memory during load.
    """
    from arctic_platform.model_plugin.build import materialize

    config, model = build_fixture(plugin, spec, device)
    meta_bf16 = build(plugin, config, spec.options, meta=True)
    marks = tensor_marks(meta_bf16)
    expected_bytes = sum(p.numel() * (4 if marks[n].dtype == "fp32" else 2) for n, p in meta_bf16.named_parameters())
    base_alloc = 0
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        base_alloc = torch.cuda.memory_allocated(device)
    mat = materialize(meta_bf16, device, torch.bfloat16)
    for name, param in mat.named_parameters():
        want = torch.float32 if marks[name].dtype == "fp32" else torch.bfloat16
        if param.dtype != want:
            raise AssertionError(f"meta materialize({name}): expected {want}, got {param.dtype}")
    if torch.device(device).type == "cuda" and expected_bytes > 4 * 1024 * 1024:
        peak_delta = torch.cuda.max_memory_allocated(device) - base_alloc
        if peak_delta > 2.2 * expected_bytes:
            raise AssertionError(
                f"BF16 meta materialize allocated {peak_delta} bytes (expected ~{expected_bytes}); "
                "must cast on meta before to_empty()"
            )
    del mat

    input_ids, position_ids = pack_sequences(fixture_sequences(config, spec, device=device))
    with tempfile.TemporaryDirectory() as path:
        save_hf_checkpoint(model, plugin, config, path)
        _, loaded = load_hf_checkpoint(plugin, path, options=spec.options, device=device)
    buffers = dict(loaded.named_buffers())
    for name, buffer in model.named_buffers():
        try:
            _assert_close(buffers[name], buffer, 0.0, f"buffer {name}")
        except AssertionError as error:
            raise AssertionError(f"{error} after a meta-device build: does its module implement ap_init_buffers?")
    with torch.no_grad():
        expected = _logits(model, forward(model, input_ids, position_ids))
        _assert_close(
            _logits(loaded, forward(loaded, input_ids, position_ids)),
            expected,
            0.0,
            "meta-built logits",
        )


def check_dtype_marks(plugin: ModelPlugin, spec: ConformanceSpec, device: Device = "cpu") -> None:
    """Under a bf16 build, tensors marked ``dtype="fp32"`` stay fp32 and the rest are bf16; a checkpoint, written
    from the same stream the sampler receives, carries those mixed dtypes and reloads every tensor exactly.
    """
    config, model = build_fixture(plugin, spec, device)
    cast_model(model, torch.bfloat16)
    marks = tensor_marks(model)
    tensors = dict(model.named_parameters()) | dict(model.named_buffers())
    for name, tensor in tensors.items():
        if tensor.is_floating_point():
            expected = torch.float32 if marks[name].dtype == "fp32" else torch.bfloat16
            if tensor.dtype != expected:
                raise AssertionError(f"{name} is {tensor.dtype} under a bf16 build, expected {expected}")
    with tempfile.TemporaryDirectory() as path:
        save_hf_checkpoint(model, plugin, config, path)
        _, loaded = load_hf_checkpoint(plugin, path, options=spec.options, device=device)
    reloaded = loaded.state_dict()
    for name, tensor in model.state_dict().items():
        if reloaded[name].dtype != tensor.dtype:
            raise AssertionError(f"{name} reloads as {reloaded[name].dtype}, saved as {tensor.dtype}")
        _assert_close(reloaded[name], tensor, 0.0, f"reloaded {name}")


def check_router_replay(plugin: ModelPlugin, spec: ConformanceSpec, device: Device = "cpu") -> None:
    """Replaying captured routing reproduces the forward, fresh ids fall back to the gate, and replay is honoured."""
    config, model = build_fixture(plugin, spec, device)
    info = plugin.resolve_parallelism(config)
    input_ids, position_ids = pack_sequences(fixture_sequences(config, spec, device=device))
    with torch.no_grad():
        hidden, routing = forward(model, input_ids, position_ids, return_routing=True)
        logits = _logits(model, hidden)
        if set(routing) != set(info.moe_layers):
            raise AssertionError(f"routing covers layers {sorted(routing)}, config declares {list(info.moe_layers)}")
        replayed = _logits(model, forward(model, input_ids, position_ids, routed_experts=routing))
        _assert_close(replayed, logits, 0.0, "replayed captured routing")
        fresh = {layer: torch.full_like(route, ROUTER_REPLAY_FRESH) for layer, route in routing.items()}
        _assert_close(
            _logits(model, forward(model, input_ids, position_ids, routed_experts=fresh)),
            logits,
            0.0,
            "fresh",
        )
        shifted = {layer: (route + 1) % info.num_experts for layer, route in routing.items()}
        moved = _logits(model, forward(model, input_ids, position_ids, routed_experts=shifted))
        if (moved - logits).abs().max().item() == 0.0:
            raise AssertionError("forcing different experts did not change the output: routed_experts is ignored")


def check_checkpoint_and_sync(plugin: ModelPlugin, spec: ConformanceSpec, device: Device = "cpu") -> None:
    """A saved Hugging Face checkpoint reloads to the same model, and the sampler stream is the checkpoint minus
    trainer-only tensors."""
    config, model = build_fixture(plugin, spec, device)
    input_ids, position_ids = pack_sequences(fixture_sequences(config, spec, device=device))
    stamp = {key: value for key, value in checkpoint_stamp(plugin).items() if key.startswith("arctic_plugin")}
    with torch.no_grad():
        expected = _logits(model, forward(model, input_ids, position_ids))
        for max_shard_bytes in (None, 4096):
            with tempfile.TemporaryDirectory() as path:
                save_hf_checkpoint(model, plugin, config, path, max_shard_bytes=max_shard_bytes)
                files = set(checkpoint_files(path).values())
                if max_shard_bytes is not None and (len(files) < 2 or not (Path(path) / INDEX_FILE).is_file()):
                    raise AssertionError("a sharded save must write several files and an index")
                if read_stamp(path) != stamp:
                    raise AssertionError(f"checkpoint stamp {read_stamp(path)} does not name this plugin {stamp}")
                _, reloaded = load_hf_checkpoint(plugin, path, options=spec.options, device=device)
                what = "reloaded checkpoint" + ("" if max_shard_bytes is None else " (sharded)")
                _assert_close(
                    _logits(reloaded, forward(reloaded, input_ids, position_ids)),
                    expected,
                    0.0,
                    what,
                )
    checkpoint = dict(iter_hf_weights(model, plugin, for_sampler=False))
    stream = dict(iter_hf_weights(model, plugin, for_sampler=True))
    skipped = weight_sync_skipped(model)
    if not set(stream) <= set(checkpoint):
        raise AssertionError(
            f"sampler stream has names not in the checkpoint: {sorted(set(stream) - set(checkpoint))}"
        )
    if len(skipped) == 0 and set(stream) != set(checkpoint):
        raise AssertionError(f"sampler stream drops {sorted(set(checkpoint) - set(stream))} with nothing marked skip")
    for name, tensor in stream.items():
        _assert_close(tensor, checkpoint[name], 0.0, f"stream tensor {name}")


def check_activation_checkpointing(plugin: ModelPlugin, spec: ConformanceSpec, device: Device = "cpu") -> None:
    """Recomputing checkpointed decoder layers changes no output, gradient or buffer: side effects run once."""
    config, model = build_fixture(plugin, spec, device)
    checkpointed = copy.deepcopy(model)
    apply_activation_checkpointing(checkpointed)
    input_ids, position_ids = pack_sequences(fixture_sequences(config, spec, device=device))
    labels = next_token_labels(input_ids, position_ids)
    logits = {}
    for name, candidate in (("plain", model), ("checkpointed", checkpointed)):
        output = forward(candidate, input_ids, position_ids)
        logits[name] = _logits(candidate, output)
        _token_loss(candidate, output, labels, spec).backward()
    _assert_close(
        logits["checkpointed"].detach(),
        logits["plain"].detach(),
        0.0,
        "checkpointed logits",
    )
    expected = _grads(model)
    for name, grad in _grads(checkpointed).items():
        _assert_close(grad, expected[name], 0.0, f"recomputed grad {name}")
    buffers = dict(model.named_buffers())
    for name, buffer in checkpointed.named_buffers():
        _assert_close(buffer, buffers[name], 0.0, f"buffer {name} after recompute")


def check_weights_directory(plugin: ModelPlugin, path: str | Path) -> None:
    """A real weights directory is servable: config, every tensor's name and shape, and the tokenizer.

    Shapes are checked on the meta device, so this runs on a laptop even for a large model.
    """
    from safetensors import safe_open
    from transformers import AutoTokenizer

    path = Path(path)
    raw = json.loads((path / "config.json").read_text())
    if raw.get("model_type") not in plugin.manifest.hf_model_types:
        raise AssertionError(
            f"config.json model_type {raw.get('model_type')!r} is not in {plugin.manifest.hf_model_types}"
        )
    sampler = plugin.manifest.sampler
    architecture = (raw.get("architectures") or [None])[0]
    if sampler is not None and architecture != sampler.vllm_architecture:
        raise AssertionError(f"config.json architectures[0] {architecture!r} is not {sampler.vllm_architecture!r}")
    stamp = read_stamp(path)
    if STAMP_PLUGIN in stamp and stamp[STAMP_PLUGIN] != plugin.manifest.name:
        raise AssertionError(f"checkpoint was written by plugin {stamp[STAMP_PLUGIN]}")

    config = plugin.config_class.from_pretrained(path)
    plugin.resolve_parallelism(config)
    meta_model = build(plugin, config, meta=True)
    aliases = tied_aliases(meta_model)
    expected = {name: tuple(t.shape) for name, t in meta_model.state_dict().items() if name not in aliases}
    files = checkpoint_files(path)
    for file in set(files.values()):
        if not file.is_file():
            raise AssertionError(f"the checkpoint index names {file.name}, which is missing")
    by_layer: dict[int, dict[str, torch.Tensor]] = {}
    for file in set(files.values()):
        with safe_open(str(file), framework="pt") as f:
            for name in f.keys():
                if plugin.is_passthrough(name, config):
                    continue
                header = f.get_slice(name)
                layer = plugin.manifest.checkpoint.layer_of(name)
                tensor = torch.empty(
                    header.get_shape(),
                    dtype=_safetensors_dtype(header.get_dtype()),
                    device="meta",
                )
                by_layer.setdefault(layer, {})[name] = tensor
    require_declared_dtype(plugin, path, {name for name in files if plugin.is_passthrough(name, config)})
    _check_layer_pattern(by_layer.get(-1, {}))
    found: dict[str, tuple[int, ...]] = {}
    problems: list[str] = []
    for index, layer in sorted(by_layer.items()):
        if plugin.convert_layer_to_prime is not None:
            try:
                layer = plugin.convert_layer_to_prime(layer, index, config)
            except ValueError as error:  # the converter's own shape and index checks
                problems.append(f"layer {index} does not convert: {error}")
                continue
        found.update({aliases.get(name, name): tuple(tensor.shape) for name, tensor in layer.items()})
    if len(problems) > 0:
        raise AssertionError(f"{len(problems)} tensor problems, first: {problems[:5]}")
    problems += [f"missing {name}" for name in sorted(set(expected) - set(found))]
    problems += [f"unexpected {name}" for name in sorted(set(found) - set(expected))]
    problems += [
        f"{name}: checkpoint {found[name]} vs model {expected[name]}"
        for name in sorted(set(found) & set(expected))
        if found[name] != expected[name]
    ]
    if len(problems) > 0:
        raise AssertionError(f"{len(problems)} tensor problems, first: {problems[:5]}")

    try:
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
    except Exception as error:
        raise AssertionError(f"the tokenizer does not load without remote code: {error}") from error
    if tokenizer.eos_token_id is None:
        raise AssertionError("the tokenizer defines no EOS token")
    vocab_size = _vocab_size(config)
    if len(tokenizer) > vocab_size:
        raise AssertionError(f"the tokenizer has {len(tokenizer)} tokens but the model only {vocab_size}")


def check_rl_step(plugin: ModelPlugin, spec: ConformanceSpec, device: Device = "cpu") -> None:
    """A GRPO step on packed rows matches the same step on padded rows: loss and every gradient."""
    try:
        from arctic_platform.rl.processors.grpo import grpo_loss
    except ImportError as error:
        raise TierSkipped(f"needs the platform's GRPO loss: {error}") from error

    config, model = build_fixture(plugin, spec, device)
    padded_model = copy.deepcopy(model)
    sequences = fixture_sequences(config, spec, device=device)
    generator = torch.Generator().manual_seed(spec.seed + 7)

    input_ids, position_ids = pack_sequences(sequences)
    labels = next_token_labels(input_ids, position_ids)
    packed = token_logprobs(
        model,
        forward(model, input_ids, position_ids),
        labels,
        chunk_size=spec.logprob_chunk,
    )
    advantages = torch.randn(packed.shape, generator=generator).to(device)
    old = packed.detach() + 0.01 * torch.randn(packed.shape, generator=generator).to(device)
    mask = labels != IGNORE_INDEX
    packed_loss, _ = grpo_loss(
        dict(logprobs=packed),
        dict(old_log_probs_shifted=old, advantages=advantages, loss_mask=mask),
        {},
        {},
        str(device),
    )
    packed_loss.backward()

    width = max(len(sequence) for sequence in sequences)
    rows = len(sequences)
    padded_old = torch.zeros(rows, width, device=device)
    padded_advantages = torch.zeros(rows, width, device=device)
    padded_mask = torch.zeros(rows, width, dtype=torch.bool, device=device)
    rows_logprobs = []
    start = 0
    for row, sequence in enumerate(sequences):
        row_ids, row_positions = pack_sequences([sequence])
        row_labels = next_token_labels(row_ids, row_positions)
        hidden = forward(padded_model, row_ids, row_positions)
        rows_logprobs.append(token_logprobs(padded_model, hidden, row_labels, chunk_size=spec.logprob_chunk)[0])
        stop = start + len(sequence)
        padded_old[row, : len(sequence)] = old[0, start:stop]
        padded_advantages[row, : len(sequence)] = advantages[0, start:stop]
        padded_mask[row, : len(sequence)] = mask[0, start:stop]
        start = stop
    padded = torch.stack([torch.nn.functional.pad(lp, (0, width - len(lp))) for lp in rows_logprobs])
    padded_loss, _ = grpo_loss(
        dict(logprobs=padded),
        dict(
            old_log_probs_shifted=padded_old,
            advantages=padded_advantages,
            loss_mask=padded_mask,
        ),
        {},
        {},
        str(device),
    )
    padded_loss.backward()
    _assert_close(
        packed_loss.detach(),
        padded_loss.detach(),
        spec.tolerances.rl_step,
        "GRPO loss packed vs padded",
    )
    expected = _grads(padded_model)
    for name, grad in _grads(model).items():
        _assert_close(grad, expected[name], spec.tolerances.rl_step, f"GRPO grad {name}")


def _parallel_worker(
    rank: int,
    size: int,
    init_file: str,
    target: str,
    spec_json: str,
    mode: str,
    path: list[str],
    device_type: str,
):
    sys.path[:] = path
    torch.set_num_threads(1)
    device = torch.device(device_type, rank) if device_type == "cuda" else torch.device(device_type)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl" if device.type == "cuda" else "gloo",
        init_method=f"file://{init_file}",
        world_size=size,
        rank=rank,
        timeout=timedelta(seconds=120),
        device_id=device if device.type == "cuda" else None,
    )
    try:
        plugin = load_plugin(target)
        spec = ConformanceSpec.model_validate_json(spec_json)
        _parallel_checks(plugin, spec, mode, rank, size, device)
        # Every rank finishes before any tears down: a rank that exits while its peer's gloo threads still talk to it
        # can abort that peer at exit ("terminate called without an active exception").
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _parallel_checks(
    plugin: ModelPlugin,
    spec: ConformanceSpec,
    mode: str,
    rank: int,
    size: int,
    device: Device = "cpu",
) -> None:
    group = dist.group.WORLD
    atol = spec.tolerances.parallel
    config, baseline = build_fixture(plugin, spec, device)
    model = copy.deepcopy(baseline)
    sp_group = group if mode in ("sp", "sp+ep") else None
    ep_group = group if mode in ("ep", "sp+ep") else None
    prepare_model(model, plugin, config, sp_group=sp_group, ep_group=ep_group)
    if mode == "sp+ep":
        # The production layout: recompute then reruns the sequence and expert collectives inside backward.
        apply_activation_checkpointing(model)
    expert_names = {
        f"{path}.{name}"
        for path, module in model.named_modules()
        if plugin.expert_layer is not None and plugin.expert_layer.is_instance(module)
        for name in plugin.expert_layer.expert_parameters(module)
    }

    # Sequence-parallel ranks hold shards of the same rows; pure expert parallelism gives each rank its own rows.
    sequences = fixture_sequences(config, spec, offset=rank if mode == "ep" else 0, device=device)
    input_ids, position_ids = pack_sequences(sequences)
    labels = next_token_labels(input_ids, position_ids)

    unsharded = forward(baseline, input_ids, position_ids)
    baseline_logits = _logits(baseline, unsharded)
    _token_loss(baseline, unsharded, labels, spec).backward()
    output = forward(model, input_ids, position_ids, sp_group=sp_group)
    logits = _logits(model, output)
    _token_loss(model, output, shard_sequence(labels, sp_group), spec).backward()
    _assert_close(
        logits.detach(),
        shard_sequence(baseline_logits.detach(), sp_group),
        atol,
        f"{mode} logits",
    )

    sharded = expert_names if ep_group is not None else set()
    expected = _grads(baseline)
    for name, grad in _grads(model).items():
        reference = expected[name]
        if mode == "ep":
            # Each rank's baseline saw only its own rows; summing over ranks gives the step's gradient.
            dist.all_reduce(reference, group=group)
        if name in sharded:
            # Expert gradients already hold every rank's tokens, routed here by combine_tokens' backward.
            per_rank = reference.shape[0] // size
            reference = reference[rank * per_rank : (rank + 1) * per_rank]
        else:
            # Replicated weights: each rank holds a partial gradient that data/sequence parallelism sums.
            dist.all_reduce(grad, group=group)
        _assert_close(grad, reference, atol, f"{mode} grad {name}")

    if ep_group is not None:
        exported = dict(iter_hf_weights(model, plugin, for_sampler=True, ep_group=ep_group))
        unsharded = dict(iter_hf_weights(baseline, plugin, for_sampler=True))
        if set(exported) != set(unsharded):
            raise AssertionError(f"{mode} export names differ: {sorted(set(exported) ^ set(unsharded))[:5]}")
        for name, tensor in unsharded.items():
            _assert_close(exported[name], tensor, 0.0, f"{mode} exported {name}")

        # A sharded load allocates only this rank's experts, and gives exactly the model prepare_model sharded.
        with tempfile.TemporaryDirectory() as path:
            save_hf_checkpoint(baseline, plugin, config, path)
            _, loaded, _ = load_sharded_hf_checkpoint(
                plugin,
                path,
                sp_group=sp_group,
                ep_group=ep_group,
                options=spec.options,
                device=device,
            )
        expected_params = dict(model.named_parameters())
        for name, param in loaded.named_parameters():
            _assert_close(
                param.detach(),
                expected_params[name].detach(),
                0.0,
                f"{mode} sharded load {name}",
            )
        for name in expert_names:
            local, full = loaded.get_parameter(name), baseline.get_parameter(name)
            if local.shape[0] * size != full.shape[0]:
                raise AssertionError(f"{mode} sharded load allocated {tuple(local.shape)} of {name}, not 1/{size}")


def check_parallel(
    plugin_target: str,
    spec: ConformanceSpec,
    mode: str,
    size: int,
    device: Device = "cpu",
    timeout: float = DEFAULT_TIMEOUT,
) -> None:
    """Run ``mode`` ('sp', 'ep' or 'sp+ep') on ``size`` ranks and compare with the unsharded model.

    On CPU the ranks are gloo processes; with ``device="cuda"`` each rank drives its own GPU over NCCL.
    """
    kind = torch.device(device).type
    if kind == "cuda" and torch.cuda.device_count() < size:
        raise TierSkipped(f"needs {size} GPUs, found {torch.cuda.device_count()}")
    with tempfile.TemporaryDirectory() as directory:
        spawn_ranks(
            _parallel_worker,
            args=(
                size,
                str(Path(directory) / "rendezvous"),
                plugin_target,
                spec.model_dump_json(),
                mode,
                list(sys.path),
                kind,
            ),
            nprocs=size,
            timeout=timeout,
        )


TRAINING_LR = 1e-3


def _training_batch(config: Any, spec: ConformanceSpec, replicas: int, step: int, device):
    """Every data-parallel replica's packed rows for one step, packed together, with GRPO inputs drawn on CPU so
    every rank draws the same: per-token advantages and a seed for the sampler's log-prob noise.
    """
    rows = [
        fixture_sequences(config, spec, offset=1000 * step + replica, device=device) for replica in range(replicas)
    ]
    lengths = [sum(len(sequence) for sequence in replica) for replica in rows]
    input_ids, position_ids = pack_sequences([sequence for replica in rows for sequence in replica])
    labels = next_token_labels(input_ids, position_ids)
    generator = torch.Generator().manual_seed(spec.seed + 31 * step)
    advantages = torch.randn(labels.shape, generator=generator).to(device)
    noise = 0.01 * torch.randn(labels.shape, generator=generator).to(device)
    return input_ids, position_ids, labels, advantages, noise, lengths


def _grpo(logprobs, old, advantages, mask, num_tokens: int, dp_size: int, device):
    from arctic_platform.rl.processors.grpo import grpo_loss

    batch = dict(old_log_probs_shifted=old, advantages=advantages, loss_mask=mask)
    config = dict(batch_num_tokens=num_tokens, dp_size=dp_size)
    return grpo_loss(dict(logprobs=logprobs), batch, {}, config, str(device))[0]


def _training_worker(
    rank: int,
    world: int,
    sp: int,
    ep: int,
    stage: int,
    steps: int,
    init_file: str,
    target: str,
    spec_json: str,
    path: list[str],
) -> None:
    sys.path[:] = path
    import deepspeed
    from deepspeed.utils import groups

    from arctic_platform.model_plugin.deepspeed_engine import initialize_deepspeed

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world))  # DeepSpeed reads them
    deepspeed.init_distributed(
        "nccl",
        auto_mpi_discovery=False,
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=300),
    )
    try:
        plugin = load_plugin(target)
        spec = ConformanceSpec.model_validate_json(spec_json)
        atol = spec.tolerances.parallel
        config, reference = build_fixture(plugin, spec, device)
        sp_group = None
        for start in range(0, world, sp):  # every rank creates every group, in the same order
            group = dist.new_group(list(range(start, start + sp)))
            if start <= rank < start + sp:
                sp_group = group
        ep_group = None
        if ep > 1:
            groups._create_expert_and_data_parallel(ep)
            ep_group = groups._get_expert_parallel_group(f"ep_size_{ep}")
        ds_config = dict(
            train_micro_batch_size_per_gpu=1,
            zero_optimization=dict(stage=stage),
            optimizer=dict(
                type="AdamW",
                params=dict(lr=TRAINING_LR, weight_decay=0.0, torch_adam=True),
            ),
            gradient_clipping=0.0,
            zero_allow_untested_optimizer=True,
        )
        # The trained model comes from a checkpoint of the reference, through the sharded load: each rank allocates
        # only its experts (EP) or its partition of every parameter (ZeRO-3).
        with tempfile.TemporaryDirectory() as checkpoint:
            save_hf_checkpoint(reference, plugin, config, checkpoint)
            _, model, binding = load_sharded_hf_checkpoint(
                plugin,
                checkpoint,
                sp_group=sp_group if sp > 1 else None,
                ep_group=ep_group,
                zero3_config=ds_config if stage == 3 else None,
                options=spec.options,
                device=device,
            )
        if stage == 3:  # each rank holds only its partition of every parameter
            for name, param in model.named_parameters():
                if not hasattr(param, "ds_id") or param.ds_tensor.numel() > -(-param.ds_numel // world):
                    raise AssertionError(f"ZeRO-3 load left {name} unpartitioned on rank {rank}")
        apply_activation_checkpointing(model)  # the production layout: recompute reruns the collectives
        engine, *_ = initialize_deepspeed(model, binding, config=ds_config)
        optimizer = torch.optim.AdamW(reference.parameters(), lr=TRAINING_LR, weight_decay=0.0)
        replicas, replica = world // sp, rank // sp
        local_sp = sp_group if sp > 1 else None
        has_experts = len(binding.experts) > 0
        for step in range(steps):
            input_ids, position_ids, labels, advantages, noise, lengths = _training_batch(
                config, spec, replicas, step, device
            )
            mask = labels != IGNORE_INDEX
            num_tokens = int(mask.sum())

            # The unsharded reference trains on every replica's rows at once. Its routing stands in for the
            # sampler's: the sharded model replays it (router replay), so both route every token alike.
            if has_experts:
                hidden, routing = forward(reference, input_ids, position_ids, return_routing=True)
            else:
                hidden, routing = forward(reference, input_ids, position_ids), None
            logprobs = token_logprobs(reference, hidden, labels, chunk_size=spec.logprob_chunk)
            old = logprobs.detach() + noise  # the sampler's log-probs, slightly off the trainer's
            reference_loss = _grpo(logprobs, old, advantages, mask, num_tokens, 1, device)
            reference_loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            # This rank's replica, sharded across its sequence-parallel group.
            start, stop = sum(lengths[:replica]), sum(lengths[: replica + 1])
            mine = slice(start, stop)
            routed = None if routing is None else {layer: ids[mine] for layer, ids in routing.items()}
            hidden = forward(
                engine,
                input_ids[:, mine],
                position_ids[:, mine],
                sp_group=local_sp,
                routed_experts=routed,
            )
            shard = partial(shard_sequence, group=local_sp)
            logprobs = token_logprobs(
                engine.module,
                hidden,
                shard(labels[:, mine]),
                chunk_size=spec.logprob_chunk,
            )
            # DeepSpeed averages gradients over all ranks: the global token count and dp_size = world make the sum
            # over ranks the reference's token mean.
            loss = _grpo(
                logprobs,
                shard(old[:, mine]),
                shard(advantages[:, mine]),
                shard(mask[:, mine]),
                num_tokens,
                world,
                device,
            )
            engine.backward(loss)
            engine.step()

            total = loss.detach().clone()
            dist.all_reduce(total)
            _assert_close(total / world, reference_loss.detach(), atol, f"step {step} loss")
            ep_rank = groups._get_expert_parallel_rank(f"ep_size_{ep}") if ep > 1 else 0
            expected = dict(reference.named_parameters())
            for name, param in engine.module.named_parameters():
                target_param = expected[name].detach()
                if getattr(param, "allreduce", True) is False:  # this rank's block of experts
                    per_rank = target_param.shape[0] // ep
                    target_param = target_param[ep_rank * per_rank : (ep_rank + 1) * per_rank]
                with deepspeed.zero.GatheredParameters([param], enabled=hasattr(param, "ds_id")):
                    _assert_close(
                        param.detach(),
                        target_param,
                        atol,
                        f"rank {rank} {name} after step {step}",
                    )
        dist.barrier()
    finally:
        dist.destroy_process_group()


def check_rl_training(
    plugin_target: str,
    spec: ConformanceSpec,
    sp: int,
    ep: int = 1,
    world: int = 4,
    steps: int = 3,
    stage: int = 1,
    timeout: float = DEFAULT_TIMEOUT,
) -> None:
    """``steps`` GRPO steps under DeepSpeed (ZeRO ``stage``, AdamW) on ``world`` GPUs, ``world / sp`` data-parallel
    replicas of ``sp`` sequence-parallel ranks, with ``ep``-way expert parallelism and activation checkpointing,
    replaying the unsharded model's routing. The trained model is loaded from a checkpoint with
    :func:`~arctic_platform.model_plugin.weights.load_sharded_hf_checkpoint`, so each rank allocates only its share. After every step the loss and every parameter must equal the same steps
    of the unsharded model on all replicas' rows: optimizer state, gradient reduction over data, sequence and
    expert-data parallelism, and router replay over several steps."""
    try:
        import deepspeed  # noqa: F401

        from arctic_platform.rl.processors.grpo import grpo_loss  # noqa: F401
    except ImportError as error:
        raise TierSkipped(f"needs DeepSpeed and the platform's GRPO loss: {error}") from error
    if torch.cuda.device_count() < world:
        raise TierSkipped(f"needs {world} GPUs, found {torch.cuda.device_count()}")
    if world % sp != 0 or world % ep != 0:
        raise ValueError(f"world {world} must divide by sp {sp} and ep {ep}")
    with tempfile.TemporaryDirectory() as directory:
        spawn_ranks(
            _training_worker,
            args=(
                world,
                sp,
                ep,
                stage,
                steps,
                str(Path(directory) / "rendezvous"),
                plugin_target,
                spec.model_dump_json(),
                list(sys.path),
            ),
            nprocs=world,
            timeout=timeout,
        )


def check_production_adapter(
    plugin_target: str,
    plugin: ModelPlugin,
    spec: ConformanceSpec,
    device: Device = "cpu",
) -> None:
    """Loading through ``build_model(ModelSpec(loader='model_contract'))`` integrates cleanly with production
    ``run_sft_pipeline`` (``sft`` and ``sft_ce``), ``run_pipeline`` (GRPO), and ``WeightExportContract``.
    """
    try:
        from arctic_platform.common.packing import cu_seqlens_from_position_ids
        from arctic_platform.model.config import ModelSpec
        from arctic_platform.model.factory import build_model
        from arctic_platform.model.loaders.contract import ContractModelAdapter
        from arctic_platform.model.weight_export import weight_export_contract
        from arctic_platform.rl.processors import run_pipeline
        from arctic_platform.sft.processor import run_sft_pipeline
    except ImportError as error:
        raise TierSkipped(f"requires the platform training/RL stack: {error}") from error

    config, model = build_fixture(plugin, spec, device)
    seqs = fixture_sequences(config, spec, device=device)
    input_ids, position_ids = pack_sequences(seqs)
    labels = next_token_labels(input_ids, position_ids)
    with torch.no_grad():
        expected_lp = token_logprobs(
            model,
            forward(model, input_ids, position_ids),
            labels,
            chunk_size=spec.logprob_chunk,
        )

    with tempfile.TemporaryDirectory() as path:
        save_hf_checkpoint(model, plugin, config, path)
        loaded = build_model(
            ModelSpec(
                model_path_or_name=path,
                dtype="float32",
                loader="model_contract",
                loader_options={
                    "plugin_target": plugin_target,
                    "fused_lm_head_token_chunk_size": spec.logprob_chunk,
                    "plugin_options": dict(spec.options),
                },
            ),
            parallel_groups={"device": torch.device(device)},
        )
        adapter = loaded.model
        if not isinstance(adapter, ContractModelAdapter):
            raise AssertionError(f"expected ContractModelAdapter, got {type(adapter).__name__}")

        row = seqs[0].unsqueeze(0)
        row_pos = torch.arange(row.shape[1], device=device).unsqueeze(0)
        row_labels = next_token_labels(row, row_pos)
        with torch.no_grad():
            expected_row_nll = (
                -token_logprobs(
                    model,
                    forward(model, row, row_pos),
                    row_labels,
                    chunk_size=spec.logprob_chunk,
                ).sum()
                / (row_labels != IGNORE_INDEX).sum()
            ).item()
        for loss_fn, cfg in (
            ("sft", {}),
            ("sft_ce", {"logits_optimization": "compute"}),
        ):
            out = run_sft_pipeline(
                adapter,
                {"input_ids": row, "position_ids": row_pos, "labels": row.clone()},
                {},
                {"loss_fn": loss_fn, "config": cfg},
                device=str(device),
                backward=False,
            )
            if abs(out["avg_loss"] - expected_row_nll) > max(spec.tolerances.packing, 1e-4):
                raise AssertionError(
                    f"run_sft_pipeline({loss_fn}) loss {out['avg_loss']} vs expected {expected_row_nll}"
                )

        mask = (labels != IGNORE_INDEX).float()
        rl_out = run_pipeline(
            adapter,
            (),
            {
                "input_ids": input_ids,
                "position_ids": position_ids,
                "labels": labels,
                "dss_compute_logprobs": True,
                "loss_mask": mask,
                "advantages": torch.ones_like(mask),
                "old_log_probs_shifted": expected_lp.detach() + 0.01,
            },
            {
                "cu_seqlens": cu_seqlens_from_position_ids(position_ids),
                "dp_size": 1,
                "batch_num_tokens": int(mask.sum().item()),
            },
            {
                "post": ["compute_logprobs"],
                "loss_fn": "grpo",
                "config": {"loss_agg_mode": "token-mean"},
            },
            str(device),
            backward=False,
            pack=False,
            return_tensors=True,
        )
        _assert_close(
            rl_out["batch"]["logprobs"],
            expected_lp,
            max(spec.tolerances.packing, 1e-4),
            "production run_pipeline logprobs",
        )

        contract = weight_export_contract(adapter)
        if contract is None or contract.hf is None or contract.vllm is None:
            raise AssertionError("ContractModelAdapter did not register WeightExportContract(hf, vllm)")
        got_vllm = dict(contract.vllm(adapter)())
        want_vllm = dict(iter_hf_weights(model, plugin, for_sampler=True))
        if set(got_vllm) != set(want_vllm):
            raise AssertionError(f"WeightExportContract keys differ: {sorted(set(got_vllm) ^ set(want_vllm))[:5]}")


def check_peft_lora(plugin: ModelPlugin, spec: ConformanceSpec, device: Device = "cpu") -> None:
    """LoRA adapters freeze base weights, match base logits at zero-init, train cleanly, and merge back cleanly."""
    from arctic_platform.model_plugin.peft import apply_lora
    from arctic_platform.model_plugin.peft import iter_merged_hf_weights
    from arctic_platform.model_plugin.peft import save_lora_adapter
    from arctic_platform.model_plugin.peft import unwrap_contract_model

    config, base = build_fixture(plugin, spec, device)
    seqs = fixture_sequences(config, spec, device=device)
    input_ids, position_ids = pack_sequences(seqs)
    labels = next_token_labels(input_ids, position_ids)
    with torch.no_grad():
        base_logits = _logits(base, forward(base, input_ids, position_ids))

    peft_model = apply_lora(copy.deepcopy(base), plugin, {"r": 4, "lora_alpha": 8, "lora_dropout": 0.0}).to(device)
    lora_params = [p for n, p in peft_model.named_parameters() if "lora_" in n]
    base_params = [p for n, p in peft_model.named_parameters() if "lora_" not in n]
    if len(lora_params) == 0:
        raise AssertionError("apply_lora created no LoRA parameters")
    if any(p.requires_grad for p in base_params):
        raise AssertionError("apply_lora left base parameters trainable")

    with torch.no_grad():
        peft_logits0 = _logits(
            unwrap_contract_model(peft_model),
            forward(peft_model, input_ids, position_ids),
        )
    _assert_close(
        peft_logits0,
        base_logits,
        spec.tolerances.reference,
        "zero-init LoRA vs base logits",
    )

    opt = torch.optim.AdamW(lora_params, lr=1e-2)
    opt.zero_grad()
    loss = _token_loss(
        unwrap_contract_model(peft_model),
        forward(peft_model, input_ids, position_ids),
        labels,
        spec,
    )
    loss.backward()
    if any(p.grad is not None for p in base_params):
        raise AssertionError("frozen base parameter received a gradient under LoRA")
    if not any(p.grad is not None and p.grad.abs().max().item() > 0 for p in lora_params):
        raise AssertionError("LoRA parameters received zero gradients")
    opt.step()

    with torch.no_grad():
        trained_logits = _logits(
            unwrap_contract_model(peft_model),
            forward(peft_model, input_ids, position_ids),
        )
    if (trained_logits - base_logits).abs().max().item() == 0:
        raise AssertionError("LoRA step did not change model logits")

    merged = build(plugin, config, spec.options).to(device=device, dtype=torch.float32)
    prepare_model(merged, plugin, config)
    load_hf_weights(merged, plugin, iter_merged_hf_weights(peft_model, plugin, for_sampler=True))
    with torch.no_grad():
        merged_logits = _logits(merged, forward(merged, input_ids, position_ids))
    _assert_close(merged_logits, trained_logits, 1e-4, "merged LoRA export vs live PEFT logits")

    with tempfile.TemporaryDirectory() as path:
        saved = save_lora_adapter(peft_model, path)
        if not (saved / "adapter_config.json").is_file():
            raise AssertionError("save_lora_adapter did not write adapter_config.json")


def check_bf16_flash_parity(plugin: ModelPlugin, spec: ConformanceSpec, device: Device = "cuda") -> None:
    """CUDA BF16 fast paths (FlashAttention varlen + vocab-tiled LM head) match eager SDPA/logit reference."""
    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        raise TierSkipped("requires CUDA")
    config, fast_model = build_fixture(plugin, spec, device)
    fast_model = cast_model(fast_model, torch.bfloat16)
    eager_model = copy.deepcopy(fast_model)
    input_ids, position_ids = pack_sequences(fixture_sequences(config, spec, device=device))
    labels = next_token_labels(input_ids, position_ids)

    fast_lp = token_logprobs(
        fast_model,
        forward(fast_model, input_ids, position_ids),
        labels,
        chunk_size=spec.logprob_chunk,
    )
    (-fast_lp.sum()).backward()

    prev_attn = os.environ.get("AP_PLUGIN_EAGER_ATTENTION")
    prev_lp = os.environ.get("AP_PLUGIN_EAGER_LOGPROBS")
    os.environ["AP_PLUGIN_EAGER_ATTENTION"] = "1"
    os.environ["AP_PLUGIN_EAGER_LOGPROBS"] = "1"
    try:
        eager_lp = token_logprobs(
            eager_model,
            forward(eager_model, input_ids, position_ids),
            labels,
            chunk_size=spec.logprob_chunk,
        )
        (-eager_lp.sum()).backward()
    finally:
        if prev_attn is None:
            os.environ.pop("AP_PLUGIN_EAGER_ATTENTION", None)
        else:
            os.environ["AP_PLUGIN_EAGER_ATTENTION"] = prev_attn
        if prev_lp is None:
            os.environ.pop("AP_PLUGIN_EAGER_LOGPROBS", None)
        else:
            os.environ["AP_PLUGIN_EAGER_LOGPROBS"] = prev_lp

    _assert_close(fast_lp.detach(), eager_lp.detach(), 5e-2, "CUDA BF16 fast vs eager logprobs")
    eager_grads = _grads(eager_model)
    for name, grad in _grads(fast_model).items():
        _assert_close(grad, eager_grads[name], 5e-2, f"CUDA BF16 fast vs eager grad {name}")


def _prod_sp_grpo_worker(
    rank: int,
    world: int,
    sp_size: int,
    rendezvous: str,
    plugin_target: str,
    spec_json: str,
    ckpt: str,
    extra_sys_path: list[str],
) -> None:
    import deepspeed
    from deepspeed.utils import safe_get_full_grad

    from arctic_platform.model.config import ModelSpec
    from arctic_platform.model.config import ParallelismConfig
    from arctic_platform.model.factory import build_model
    from arctic_platform.model.implementations.gpu.sp import utils as sp_utils
    from arctic_platform.model.parallel.groups import setup_parallel_groups
    from arctic_platform.rl.processors import run_pipeline

    for entry in extra_sys_path:
        if entry not in sys.path:
            sys.path.insert(0, entry)
    spec = ConformanceSpec.model_validate_json(spec_json)
    load_plugin(plugin_target)
    torch.cuda.set_device(rank)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    deepspeed.init_distributed(
        dist_backend="nccl",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world,
        auto_mpi_discovery=False,
    )
    try:
        mpu, sp_group, _, sp_rank = setup_parallel_groups(sp_size, ep_size=1, world_size=world, gpus_per_node=world)
        sp_ranks = list(dist.get_process_group_ranks(sp_group))
        sp_info = {
            "rank": rank,
            "world_size": world,
            "sp_size": sp_size,
            "sp_rank": sp_rank,
            "sp_ranks": sp_ranks,
        }

        ref_model = build_model(
            ModelSpec(
                model_path_or_name=ckpt,
                dtype="float32",
                loader="model_contract",
                loader_options={
                    "plugin_target": plugin_target,
                    "activation_checkpointing": True,
                    "fused_lm_head_token_chunk_size": spec.logprob_chunk,
                    "plugin_options": dict(spec.options),
                },
            ),
            parallel_groups={"device": torch.device(f"cuda:{rank}")},
        ).model
        sp_model = build_model(
            ModelSpec(
                model_path_or_name=ckpt,
                dtype="float32",
                loader="model_contract",
                parallelism=ParallelismConfig(sequence_parallel=sp_size),
                loader_options={
                    "plugin_target": plugin_target,
                    "activation_checkpointing": True,
                    "fused_lm_head_token_chunk_size": spec.logprob_chunk,
                    "plugin_options": dict(spec.options),
                },
            ),
            parallel_groups={
                "sp_group": sp_group,
                "device": torch.device(f"cuda:{rank}"),
            },
        ).model
        engine, *_ = deepspeed.initialize(
            model=sp_model,
            optimizer=torch.optim.AdamW(sp_model.parameters(), lr=1e-3),
            mpu=mpu,
            config={
                "train_micro_batch_size_per_gpu": 1,
                "gradient_accumulation_steps": 1,
                "gradient_clipping": 0,
                "sequence_parallel_size": sp_size,
                "zero_allow_untested_optimizer": True,
                "zero_optimization": {"stage": 2, "reduce_scatter": True},
            },
        )
        sp_utils.verify_sequence_parallel_reduction(engine, sp_info=sp_info, sp_group=sp_group)
        engine.set_gradient_accumulation_boundary(True)

        vocab = _vocab_size(ref_model.config)
        gen = torch.Generator().manual_seed(spec.seed + 77)
        ids = torch.randint(0, vocab, (world, 6), generator=gen).to(f"cuda:{rank}")
        attn = torch.ones((world, 6), dtype=torch.long, device=f"cuda:{rank}")
        loss_mask = torch.ones((world, 6), dtype=torch.float32, device=f"cuda:{rank}")
        loss_mask[:, -1] = 0.0
        attn[0, 5] = 0  # odd valid token count -> exercises SP alignment padding tail
        loss_mask[0, 4:] = 0.0
        adv = torch.linspace(-1.0, 1.0, world * 6, device=f"cuda:{rank}").view(world, 6)
        old_lp = torch.full((world, 6), -3.5, dtype=torch.float32, device=f"cuda:{rank}")
        full = {
            "input_ids": ids,
            "attention_mask": attn,
            "loss_mask": loss_mask,
            "advantages": adv,
            "old_log_probs_shifted": old_lp,
        }

        active = int(loss_mask.sum().item())
        singleton = {
            "rank": 0,
            "world_size": 1,
            "sp_size": 1,
            "sp_rank": 0,
            "sp_ranks": [0],
        }
        _, packed, _, cu, _ = sp_utils.prepare_token_partition(full, sp_info=singleton)
        processing = {
            "post": ["compute_logprobs"],
            "loss_fn": "grpo",
            "config": {"loss_agg_mode": "token-mean"},
        }

        class _Ref:
            def __init__(self, m):
                self.module = m

            def train(self):
                return self.module.train()

            def eval(self):
                return self.module.eval()

            def __call__(self, *a, **kw):
                return self.module(*a, **kw)

            def backward(self, loss, *, scale_wrt_gas):
                loss.backward()

        baseline = run_pipeline(
            _Ref(ref_model),
            (),
            {**packed, "dss_compute_logprobs": True},
            {"cu_seqlens": cu, "dp_size": 1, "batch_num_tokens": active},
            processing,
            f"cuda:{rank}",
            pack=False,
            backward=True,
        )
        dp_size = world // sp_size
        replica = sp_ranks[0] // sp_size
        rows = world // dp_size
        shard_batch = {k: v[replica * rows : (replica + 1) * rows] for k, v in full.items()}
        cand = sp_utils.run_sequence_parallel_grpo(
            engine,
            shard_batch,
            {"dp_size": dp_size, "batch_num_tokens": active},
            processing,
            f"cuda:{rank}",
            sp_info=sp_info,
            sp_group=sp_group,
        )
        avg_loss = torch.tensor(cand["avg_loss"] / world, device=f"cuda:{rank}")
        dist.all_reduce(avg_loss)
        atol = max(spec.tolerances.parallel, 1e-4)
        _assert_close(
            avg_loss,
            torch.tensor(baseline["avg_loss"], device=f"cuda:{rank}"),
            atol,
            "prod SP GRPO loss",
        )
        for (name, param), (_, exp) in zip(sp_model.named_parameters(), ref_model.named_parameters()):
            _assert_close(safe_get_full_grad(param), exp.grad, atol, f"prod SP GRPO grad {name}")
        dist.barrier()
    finally:
        dist.destroy_process_group()


def check_production_sp_grpo(
    plugin_target: str,
    spec: ConformanceSpec,
    sp_size: int,
    timeout: float = DEFAULT_TIMEOUT,
) -> None:
    """Production ``run_sequence_parallel_grpo`` + ZeRO-2 ``mpu`` with odd unaligned tokens on GPUs."""
    world = max(sp_size, 2)
    if torch.cuda.device_count() < world:
        raise TierSkipped(f"needs {world} GPUs, found {torch.cuda.device_count()}")
    plugin = load_plugin(plugin_target)
    config, model = build_fixture(plugin, spec, "cpu")
    with tempfile.TemporaryDirectory() as directory:
        ckpt = Path(directory) / "ckpt"
        save_hf_checkpoint(model, plugin, config, ckpt)
        spawn_ranks(
            _prod_sp_grpo_worker,
            args=(
                world,
                sp_size,
                str(Path(directory) / "rendezvous"),
                plugin_target,
                spec.model_dump_json(),
                str(ckpt),
                list(sys.path),
            ),
            nprocs=world,
            timeout=timeout,
        )


def _vllm_load_weights(model, *, weights):
    return set(model.load_weights(weights))


def _sampler_fixture_spec(spec: ConformanceSpec) -> ConformanceSpec:
    """Ensure tiny CPU fixtures satisfy vLLM CUDA attention kernel minimums (``head_dim >= 64``, ``vocab_size >= 256``)."""
    fixture = copy.deepcopy(dict(spec.fixture))
    cfg = fixture["text_config"] if isinstance(fixture.get("text_config"), dict) else fixture
    n_heads = int(cfg.get("num_attention_heads", 4))
    hidden = int(cfg.get("hidden_size", 64))
    head_dim = int(cfg.get("head_dim", hidden // max(n_heads, 1)))
    if head_dim < 64:
        if "head_dim" in cfg:
            cfg["head_dim"] = 64
        cfg["hidden_size"] = max(hidden, 64 * n_heads)
    if int(cfg.get("vocab_size", 256)) < 256:
        cfg["vocab_size"] = 256
    if int(cfg.get("max_position_embeddings", 256)) < 256:
        cfg["max_position_embeddings"] = 256
    return spec.model_copy(update={"fixture": fixture})


def check_sampler_parity(plugin: ModelPlugin, spec: ConformanceSpec) -> None:
    """Boot vLLM via ``sampler_launch``, assert trainer-vs-vLLM log-prob parity, run a GRPO step, and live-sync."""
    if not torch.cuda.is_available():
        raise TierSkipped("requires CUDA")
    try:
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast
        from vllm import LLM
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        from arctic_platform.model_plugin.admission import JobRequest
        from arctic_platform.model_plugin.sampler import sampler_launch
        from arctic_platform.rl.processors.grpo import grpo_loss
    except ImportError as error:
        raise TierSkipped(f"needs vLLM and RL extras: {error}") from error

    if plugin.manifest.sampler is None:
        raise TierSkipped("manifest declares no [sampler]")
    spec = _sampler_fixture_spec(spec)
    config, model = build_fixture(plugin, spec, "cuda")
    model = cast_model(model, torch.bfloat16)
    vocab = _vocab_size(config)
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "ckpt"
        save_hf_checkpoint(model, plugin, config, ckpt)
        tok_vocab = {f"t{i}": i for i in range(vocab)}
        tok = Tokenizer(WordLevel(tok_vocab, unk_token="t0"))
        tok.pre_tokenizer = Whitespace()
        PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="t0", eos_token="t1").save_pretrained(ckpt)

        inf_opts: dict[str, Any] = {
            "max_model_len": 256,
            "gpu_memory_utilization": 0.2,
            "enforce_eager": True,
        }
        if plugin.manifest.media is not None:
            inf_opts["language_model_only"] = True
        launch = sampler_launch(plugin, JobRequest(job_type="sampling", inference=inf_opts))
        prev_env = {k: os.environ.get(k) for k in launch.env}
        os.environ.update(launch.env)
        os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
        try:
            llm = LLM(
                model=str(ckpt),
                dtype="bfloat16",
                disable_log_stats=True,
                **launch.engine_args,
            )
        finally:
            for k, v in prev_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        try:
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            prompts = [seq.tolist() for seq in fixture_sequences(config, spec, device="cpu")]
            for step in range(2):
                outs = llm.generate(
                    [TokensPrompt(prompt_token_ids=p) for p in prompts],
                    SamplingParams(
                        temperature=1.0,
                        max_tokens=6,
                        min_tokens=6,
                        logprobs=0,
                        seed=step,
                    ),
                    use_tqdm=False,
                )
                rows, plens, slps = [], [], []
                for p, o in zip(prompts, outs):
                    toks = list(o.outputs[0].token_ids)
                    rows.append(torch.tensor(p + toks, device="cuda"))
                    plens.append(len(p))
                    slps.append(
                        torch.tensor(
                            [lp[t].logprob for t, lp in zip(toks, o.outputs[0].logprobs)],
                            device="cuda",
                        )
                    )
                input_ids, position_ids = pack_sequences(rows)
                labels = next_token_labels(input_ids, position_ids)
                mask = torch.zeros_like(labels, dtype=torch.bool)
                old = torch.zeros(labels.shape, device="cuda")
                start = 0
                for row, plen, slp in zip(rows, plens, slps):
                    span = slice(start + plen - 1, start + len(row) - 1)
                    mask[0, span] = True
                    old[0, span] = slp
                    start += len(row)
                model.eval()
                with torch.no_grad():
                    tlp = token_logprobs(
                        model,
                        forward(model, input_ids, position_ids),
                        labels,
                        chunk_size=spec.logprob_chunk,
                    )
                _assert_close(tlp[mask], old[mask], 0.1, f"step {step} trainer vs vLLM logprobs")
                if step == 1:
                    break
                model.train()
                opt.zero_grad()
                lp = token_logprobs(
                    model,
                    forward(model, input_ids, position_ids),
                    labels,
                    chunk_size=spec.logprob_chunk,
                )
                loss, _ = grpo_loss(
                    {"logprobs": lp},
                    {
                        "old_log_probs_shifted": old,
                        "advantages": torch.ones_like(old),
                        "loss_mask": mask,
                    },
                    {"num_tokens": int(mask.sum().item())},
                    {},
                    "cuda",
                )
                loss.backward()
                opt.step()
                weights = [(k, v.detach().cpu()) for k, v in iter_hf_weights(model, plugin, for_sampler=True)]
                llm.apply_model(partial(_vllm_load_weights, weights=weights))
                llm.reset_prefix_cache()
        finally:
            del llm
            torch.cuda.empty_cache()


def _tiers(
    plugin_target: str,
    plugin: ModelPlugin,
    config: Any,
    spec: ConformanceSpec,
    weights,
    device: Device,
    timeout: float,
    *,
    vllm: bool = False,
) -> list[tuple[str, Callable[[], None]]]:
    capabilities = plugin.manifest.capabilities
    has_experts = len(plugin.resolve_parallelism(config).moe_layers) > 0
    parallel = partial(check_parallel, plugin_target, spec, device=device, timeout=timeout)
    tiers: list[tuple[str, Callable[[], None]]] = [
        ("static", lambda: check_static(plugin, spec)),
        ("reference_parity", lambda: check_reference_parity(plugin, spec, device)),
        ("packing", lambda: check_packing(plugin, spec, device)),
        ("logprob_chunking", lambda: check_logprob_chunking(plugin, spec, device)),
        (
            "activation_checkpointing",
            lambda: check_activation_checkpointing(plugin, spec, device),
        ),
        ("meta_build", lambda: check_meta_build(plugin, spec, device)),
        ("dtype_marks", lambda: check_dtype_marks(plugin, spec, device)),
        (
            "checkpoint_and_sync",
            lambda: check_checkpoint_and_sync(plugin, spec, device),
        ),
        ("rl_step", lambda: check_rl_step(plugin, spec, device)),
        (
            "production_adapter",
            lambda: check_production_adapter(plugin_target, plugin, spec, device),
        ),
    ]
    if capabilities.peft:
        tiers.append(("peft_lora", lambda: check_peft_lora(plugin, spec, device)))
    if weights is not None:
        tiers.append(("weights_directory", partial(check_weights_directory, plugin, weights)))
    if capabilities.router_replay and has_experts:
        tiers.append(("router_replay", lambda: check_router_replay(plugin, spec, device)))
    if capabilities.sequence_parallel:
        tiers += [(f"sp{size}", partial(parallel, "sp", size)) for size in spec.sp_sizes]
    if capabilities.expert_parallel and has_experts:
        tiers += [(f"ep{size}", partial(parallel, "ep", size)) for size in spec.ep_sizes]
    if capabilities.sequence_parallel and capabilities.expert_parallel and has_experts:
        both = sorted(set(spec.sp_sizes) & set(spec.ep_sizes))
        tiers += [(f"sp{size}+ep{size}", partial(parallel, "sp+ep", size)) for size in both]
    if torch.device(device).type == "cuda":
        tiers.append(("bf16_flash_parity", lambda: check_bf16_flash_parity(plugin, spec, device)))
        sp = spec.sp_sizes[0] if capabilities.sequence_parallel and spec.sp_sizes else 1
        ep = spec.ep_sizes[0] if capabilities.expert_parallel and has_experts and spec.ep_sizes else 1
        tiers.append(
            (
                "rl_training",
                partial(check_rl_training, plugin_target, spec, sp, ep, timeout=timeout),
            )
        )
        if not has_experts:  # DeepSpeed does not support ZeRO-3 with mixture of experts
            tiers.append(
                (
                    "rl_training_zero3",
                    partial(
                        check_rl_training,
                        plugin_target,
                        spec,
                        sp,
                        stage=3,
                        timeout=timeout,
                    ),
                )
            )
            if capabilities.sequence_parallel and sp > 1:
                tiers.append(
                    (
                        "production_sp_grpo",
                        partial(
                            check_production_sp_grpo,
                            plugin_target,
                            spec,
                            sp,
                            timeout=timeout,
                        ),
                    )
                )
        if vllm and capabilities.sampling:
            tiers.append(("sampler_parity", lambda: check_sampler_parity(plugin, spec)))
    return tiers


def run_conformance(
    plugin_target: str,
    spec: ConformanceSpec,
    weights: str | Path | None = None,
    device: Device = "cpu",
    *,
    only: list[str] | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    vllm: bool = False,
) -> list[TierResult]:
    """Every applicable tier on ``device``, or the ``only`` ones; with ``weights``, also check that real weights
    directory. A plugin that cannot be loaded or built reports one failing ``load`` tier. Parallel tiers fail after
    ``timeout`` seconds."""
    try:
        plugin = load_plugin(plugin_target)
        config, _ = build_fixture(plugin, spec)
        tiers = _tiers(plugin_target, plugin, config, spec, weights, device, timeout, vllm=vllm)
    except Exception as error:
        return [_failure("load", error)]
    if only is not None:
        unknown = sorted(set(only) - {name for name, _ in tiers})
        if len(unknown) > 0:
            raise ValueError(f"no tiers {unknown} for this plugin; it has {[name for name, _ in tiers]}")
        tiers = [(name, check) for name, check in tiers if name in only]

    results = []
    for name, check in tiers:
        try:
            check()
            results.append(TierResult(name, "PASS"))
        except TierSkipped as skipped:
            results.append(TierResult(name, "SKIP", str(skipped)))
        except Exception as error:  # a failing tier is reported, then the next tier runs
            results.append(_failure(name, error))
    return results


def list_tiers(
    plugin_target: str,
    spec: ConformanceSpec,
    weights=None,
    device: Device = "cpu",
    *,
    vllm: bool = False,
) -> list[str]:
    plugin = load_plugin(plugin_target)
    config = plugin.config_class(**spec.fixture)
    return [
        name
        for name, _ in _tiers(
            plugin_target,
            plugin,
            config,
            spec,
            weights,
            device,
            DEFAULT_TIMEOUT,
            vllm=vllm,
        )
    ]


def format_results(results: list[TierResult], *, show_traceback: bool = False) -> str:
    """The text report: one line per tier, and under a failure where it was raised and what the tier checks."""
    width = max(len(result.tier) for result in results)
    indent = " " * (width + 8)
    lines = []
    for result in results:
        lines.append(f"{result.tier:<{width}}  {result.status}  {result.detail}".rstrip())
        if result.status != "FAIL":
            continue
        if result.location:
            lines.append(f"{indent}at {result.location}")
        if result.hint:
            lines.append(f"{indent}checks: {result.hint}")
        if show_traceback and result.traceback:
            lines += [f"{indent}{line}" for line in result.traceback.rstrip().splitlines()]
    counts = {status: sum(result.status == status for result in results) for status in ("PASS", "FAIL", "SKIP")}
    lines.append(f"{counts['PASS']} passed, {counts['FAIL']} failed, {counts['SKIP']} skipped")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plugin", required=True, help="'module:attribute' of the ModelPlugin")
    parser.add_argument("--spec", required=True, help="path to the plugin's conformance.toml")
    parser.add_argument(
        "--weights",
        help="a real Hugging Face weights directory to check (shapes only, no GPU)",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="'cpu' (gloo ranks) or 'cuda' (one GPU per rank, NCCL)",
    )
    parser.add_argument(
        "--tier",
        action="append",
        help="run only this tier; repeat for several (see --list-tiers)",
    )
    parser.add_argument(
        "--list-tiers",
        action="store_true",
        help="print the tiers this plugin has, then exit",
    )
    parser.add_argument("--json", action="store_true", help="print results as JSON, one object per tier")
    parser.add_argument(
        "--traceback",
        action="store_true",
        help="print the full traceback under each failure",
    )
    parser.add_argument(
        "--vllm",
        action="store_true",
        help="also run the GPU sampler_parity tier via vLLM (requires --device cuda)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        help="seconds before a parallel tier's ranks are killed",
    )
    args = parser.parse_args(argv)
    spec = load_conformance_spec(args.spec)
    if args.list_tiers:
        print("\n".join(list_tiers(args.plugin, spec, args.weights, args.device, vllm=args.vllm)))
        return 0
    results = run_conformance(
        args.plugin,
        spec,
        weights=args.weights,
        device=args.device,
        only=args.tier,
        timeout=args.timeout,
        vllm=args.vllm,
    )
    if args.json:
        print(json.dumps([vars(result) for result in results], indent=2))
    else:
        print(format_results(results, show_traceback=args.traceback))
    return 1 if any(result.status == "FAIL" for result in results) else 0


if __name__ == "__main__":
    sys.exit(main())
