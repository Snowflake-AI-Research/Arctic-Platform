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
"""Merge a generation-tower LoRA adapter into a Cosmos3 checkpoint and write its Diffusers transformer.

The source is a checkpoint in the published Cosmos3 layout: a root ``config.json`` and
``model.safetensors.index.json``, a ``transformer/`` component (``config.json`` and
``diffusion_pytorch_model*.safetensors``, with ``diffusion_pytorch_model.safetensors.index.json`` when sharded),
``vision_encoder/`` and the tokenizer files. The ``transformer/`` tensors already carry the Diffusers
``Cosmos3OmniTransformer`` names (``layers.<i>.self_attn.add_q_proj.weight``, ``proj_in.weight``, ...), which are
the names the Diffusers converter writes and vLLM-Omni loads, so the export keeps every name and every shard.

The adapter is a PEFT LoRA adapter saved against that transformer: ``adapter_config.json`` and
``adapter_model.safetensors`` with ``base_model.model.<module>.lora_A.weight`` / ``.lora_B.weight`` per targeted
module, for example ``base_model.model.layers.0.self_attn.add_q_proj``.

Each targeted weight becomes ``W + scale * (B @ A)`` with ``scale = lora_alpha / r`` (``lora_alpha / sqrt(r)``
for rsLoRA). The product and the sum are accumulated in float32 (float64 for a float64 weight) and the finished
weight is cast once to the weight's own dtype, the policy of the reference dense export, so a bf16 checkpoint and
a bf16 adapter merge to the same bits the reference writes. Every other tensor is copied unchanged and the source
directory is only read.

An adapter whose modules, shapes or options do not match the source is refused with a ``ValueError`` before
anything is written.

Command line::

    python -m arctic_platform.generation.export SRC_DIR ADAPTER_DIR OUT_DIR
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import tempfile
from collections.abc import Iterable
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn

import torch
from safetensors import safe_open
from safetensors.torch import save_file

TRANSFORMER_SUBFOLDER = "transformer"
TRANSFORMER_CONFIG = "config.json"
TRANSFORMER_WEIGHTS = "diffusion_pytorch_model.safetensors"
TRANSFORMER_INDEX = "diffusion_pytorch_model.safetensors.index.json"

ADAPTER_CONFIG = "adapter_config.json"
ADAPTER_WEIGHTS = "adapter_model.safetensors"
ADAPTER_KEY_PREFIX = "base_model.model."
LORA_A_SUFFIX = ".lora_A.weight"
LORA_B_SUFFIX = ".lora_B.weight"

# PEFT options that change what the saved tensors mean. The merge below implements plain LoRA (and rsLoRA scaling);
# an adapter that uses any of these is refused instead of being merged as if it were plain LoRA.
_UNSUPPORTED_TRUE_OPTIONS = ("use_dora", "fan_in_fan_out", "use_qalora")
_UNSUPPORTED_NONEMPTY_OPTIONS = (
    "rank_pattern",
    "alpha_pattern",
    "modules_to_save",
    "target_parameters",
    "layer_replication",
)
# Initializers that rewrite the base weights at training time (PiSSA, OLoRA, CorDA, LoftQ, ...): their adapters were
# trained against a modified base, so merging them into the published base would be wrong. The default random
# initializers leave the base untouched.
_BASE_PRESERVING_INITIALIZERS = (True, False, "gaussian")


@dataclass(frozen=True)
class LoraAdapter:
    """A PEFT LoRA adapter read from disk: its scale and its A/B pair per targeted module name."""

    rank: int
    alpha: float
    scale: float
    config: Mapping
    factors: Mapping[str, tuple[torch.Tensor, torch.Tensor]]


def _fail(message: str) -> NoReturn:
    raise ValueError(f"Cannot export the LoRA adapter to Diffusers: {message}")


def _transformer_shards(transformer_dir: Path) -> dict[str, str]:
    """Map every source transformer tensor name to the shard file holding it, checking the index against the shards."""
    index_path = transformer_dir / TRANSFORMER_INDEX
    single_path = transformer_dir / TRANSFORMER_WEIGHTS
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text()).get("weight_map")
        if not isinstance(weight_map, dict) or len(weight_map) == 0:
            _fail(f"{index_path} has no weight_map")
        for filename in sorted(set(weight_map.values())):
            shard = transformer_dir / filename
            if Path(filename).name != filename or not shard.is_file():
                _fail(f"{index_path} names shard {filename!r}, which is not a file in {transformer_dir}")
            with safe_open(str(shard), framework="pt", device="cpu") as handle:
                stored = set(handle.keys())
            indexed = {name for name, owner in weight_map.items() if owner == filename}
            if stored != indexed:
                _fail(
                    f"shard {shard} does not hold exactly the tensors its index assigns to it "
                    f"(unindexed: {sorted(stored - indexed)[:5]}, missing: {sorted(indexed - stored)[:5]})"
                )
        return dict(weight_map)
    if single_path.is_file():
        with safe_open(str(single_path), framework="pt", device="cpu") as handle:
            return {name: TRANSFORMER_WEIGHTS for name in handle.keys()}
    _fail(f"{transformer_dir} has neither {TRANSFORMER_INDEX} nor {TRANSFORMER_WEIGHTS}")
    raise AssertionError("unreachable")


def _tensor_shapes(transformer_dir: Path, weight_map: Mapping[str, str]) -> dict[str, tuple[tuple[int, ...], str]]:
    """Read every tensor's shape and dtype from the shard headers, without loading the data."""
    shapes: dict[str, tuple[tuple[int, ...], str]] = {}
    for filename in sorted(set(weight_map.values())):
        with safe_open(str(transformer_dir / filename), framework="pt", device="cpu") as handle:
            for name in handle.keys():
                tensor_slice = handle.get_slice(name)
                shapes[name] = (tuple(tensor_slice.get_shape()), tensor_slice.get_dtype())
    return shapes


def _matches(patterns, module: str) -> bool:
    """PEFT's ``target_modules`` / ``exclude_modules`` rule: a string is a full-match regex, a list names modules
    exactly or by a ``.``-separated suffix."""
    if isinstance(patterns, str):
        return re.fullmatch(patterns, module) is not None
    return any(module == pattern or module.endswith("." + pattern) for pattern in patterns)


def _is_set(value) -> bool:
    if value is None or value is False:
        return False
    if isinstance(value, (list, tuple, dict, str)):
        return len(value) != 0
    return True


def check_lora_config(config: Mapping) -> tuple[int, float, float]:
    """Check a PEFT LoRA adapter config (``adapter_config.json`` as a mapping) for what the merge implements; return
    its rank, alpha and scale (``lora_alpha / r``, or ``lora_alpha / sqrt(r)`` with rsLoRA)."""
    peft_type = config.get("peft_type")
    if peft_type != "LORA":
        _fail(f"peft_type is {peft_type!r}; only 'LORA' adapters can be merged")
    for option in _UNSUPPORTED_TRUE_OPTIONS:
        if config.get(option) is True:
            _fail(f"{option}=true is not supported")
    for option in _UNSUPPORTED_NONEMPTY_OPTIONS:
        if _is_set(config.get(option)):
            _fail(f"{option}={config[option]!r} is not supported")
    init_lora_weights = config.get("init_lora_weights", True)
    if init_lora_weights not in _BASE_PRESERVING_INITIALIZERS:
        _fail(
            f"init_lora_weights={init_lora_weights!r} changes the base weights at training time; only adapters "
            "initialized with True, False or 'gaussian' can be merged into the original base"
        )
    bias = config.get("bias", "none")
    if bias not in (None, "none"):
        _fail(f"bias={bias!r} is not supported; only bias='none' adapters can be merged")
    if config.get("lora_bias") is True:
        _fail("lora_bias=true is not supported")

    rank = config.get("r")
    alpha = config.get("lora_alpha")
    if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
        _fail(f"r must be a positive integer, got {rank!r}")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or alpha <= 0:
        _fail(f"lora_alpha must be a positive number, got {alpha!r}")
    alpha = float(alpha)
    scale = alpha / math.sqrt(rank) if config.get("use_rslora") is True else alpha / rank

    target_modules = config.get("target_modules")
    if isinstance(target_modules, str):
        if target_modules == "all-linear":
            _fail("target_modules='all-linear' does not name the targeted modules; list them explicitly")
    elif not isinstance(target_modules, list) or len(target_modules) == 0:
        _fail(f"target_modules must be a non-empty list or a regex string, got {target_modules!r}")
    return rank, alpha, scale


def read_lora_adapter(adapter_dir: str | os.PathLike) -> LoraAdapter:
    """Read and validate a PEFT LoRA adapter directory; the tensors are loaded on CPU."""
    adapter_dir = Path(adapter_dir)
    config_path = adapter_dir / ADAPTER_CONFIG
    weights_path = adapter_dir / ADAPTER_WEIGHTS
    if not config_path.is_file():
        _fail(f"{config_path} is missing")
    if not weights_path.is_file():
        _fail(f"{weights_path} is missing (only safetensors adapters are supported)")
    config = json.loads(config_path.read_text())
    if not isinstance(config, dict):
        _fail(f"{config_path} is not a JSON object")
    rank, alpha, scale = check_lora_config(config)
    target_modules = config.get("target_modules")

    halves: dict[str, dict[str, torch.Tensor]] = {}
    with safe_open(str(weights_path), framework="pt", device="cpu") as handle:
        for key in handle.keys():
            if not key.startswith(ADAPTER_KEY_PREFIX):
                _fail(f"adapter tensor {key!r} does not start with {ADAPTER_KEY_PREFIX!r}")
            if key.endswith(LORA_A_SUFFIX):
                module, half = key[len(ADAPTER_KEY_PREFIX) : -len(LORA_A_SUFFIX)], "A"
            elif key.endswith(LORA_B_SUFFIX):
                module, half = key[len(ADAPTER_KEY_PREFIX) : -len(LORA_B_SUFFIX)], "B"
            else:
                _fail(f"adapter tensor {key!r} is neither a lora_A nor a lora_B weight")
            halves.setdefault(module, {})[half] = handle.get_tensor(key)
    if len(halves) == 0:
        _fail(f"{weights_path} holds no LoRA tensors")

    factors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for module, pair in sorted(halves.items()):
        if set(pair) != {"A", "B"}:
            _fail(f"module {module!r} has only lora_{''.join(sorted(pair))} in the adapter")
        lora_a, lora_b = pair["A"], pair["B"]
        if not (lora_a.is_floating_point() and lora_b.is_floating_point()):
            _fail(f"module {module!r} has non-floating LoRA factors ({lora_a.dtype}, {lora_b.dtype})")
        if lora_a.dim() != 2 or lora_b.dim() != 2 or lora_a.shape[0] != rank or lora_b.shape[1] != rank:
            _fail(
                f"module {module!r} has lora_A {tuple(lora_a.shape)} and lora_B {tuple(lora_b.shape)}, "
                f"which are not [r, in] and [out, r] for r={rank}"
            )
        if not _matches(target_modules, module):
            _fail(f"module {module!r} is in the adapter but not selected by target_modules={target_modules!r}")
        factors[module] = (lora_a, lora_b)
    return LoraAdapter(rank=rank, alpha=alpha, scale=scale, config=config, factors=factors)


@torch.no_grad()
def merge_lora_weight(weight: torch.Tensor, lora_a: torch.Tensor, lora_b: torch.Tensor, scale: float) -> torch.Tensor:
    """``weight + scale * (lora_b @ lora_a)``, accumulated in float32 (float64 for a float64 weight) and cast once
    to ``weight.dtype``. The inputs are not modified."""
    accumulation_dtype = torch.float64 if weight.dtype == torch.float64 else torch.float32
    delta = lora_b.to(accumulation_dtype) @ lora_a.to(accumulation_dtype)
    return (weight.to(accumulation_dtype) + scale * delta).to(dtype=weight.dtype)


def _merge_targets(
    adapter: LoraAdapter, shapes: Mapping[str, tuple[tuple[int, ...], str]]
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Check the adapter's modules against the source and return its factors keyed by source tensor name."""
    config = adapter.config
    target_modules = config["target_modules"]
    exclude_modules = config.get("exclude_modules")
    modules = {name[: -len(".weight")] for name, (shape, _) in shapes.items() if name.endswith(".weight")}

    targets: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for module, (lora_a, lora_b) in adapter.factors.items():
        weight_name = module + ".weight"
        if weight_name not in shapes:
            _fail(f"adapter module {module!r} has no {weight_name!r} in the source transformer")
        if _is_set(exclude_modules) and _matches(exclude_modules, module):
            _fail(f"adapter module {module!r} is excluded by exclude_modules={exclude_modules!r}")
        shape, dtype = shapes[weight_name]
        if len(shape) != 2 or dtype not in ("F32", "F16", "BF16", "F64"):
            _fail(f"{weight_name!r} is a {dtype} tensor of shape {shape}, not a linear weight")
        expected = (shape[0], shape[1])
        got = (lora_b.shape[0], lora_a.shape[1])
        if got != expected:
            _fail(f"adapter module {module!r} merges to {got} but {weight_name!r} is {expected}")
        targets[weight_name] = (lora_a, lora_b)

    # PEFT wraps every module target_modules selects, so a complete adapter carries a pair for each of them. With
    # layers_to_transform the selection also depends on the layer index, so only the inclusion above is checked.
    if not _is_set(config.get("layers_to_transform")):
        selected = {
            module
            for module in modules
            if _matches(target_modules, module)
            and not (_is_set(exclude_modules) and _matches(exclude_modules, module))
            and len(shapes[module + ".weight"][0]) == 2
        }
        missing = sorted(selected - set(adapter.factors))
        if len(missing) != 0:
            _fail(
                f"target_modules={target_modules!r} selects {len(missing)} source modules the adapter has no "
                f"factors for, starting with {missing[:5]}"
            )
    # A target_modules entry that matches nothing (a shared list such as the Diffusers "to_out.0") is accepted, as
    # PEFT accepts it: every module it does select in the source is covered by the check above.
    return targets


def _check_paths(src: Path, adapter: Path, out: Path) -> None:
    resolved_out = out.resolve()
    for other, what in ((src.resolve(), "source"), (adapter.resolve(), "adapter")):
        if resolved_out == other or other in resolved_out.parents or resolved_out in other.parents:
            _fail(f"the output directory {out} overlaps the {what} directory {other}")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        _fail(f"the output directory {out} already exists and is not empty")


def _write_index(path: Path, weight_map: Mapping[str, str], total_size: int) -> None:
    index = dict(metadata=dict(total_size=total_size), weight_map=dict(sorted(weight_map.items())))
    path.write_text(json.dumps(index, indent=2) + "\n")


def _apply_default_modes(directory: Path) -> None:
    """Give the staged output the modes a plain ``mkdir`` / ``open`` would: ``mkdtemp`` creates it 0700."""
    umask = os.umask(0)
    os.umask(umask)
    directory.chmod(0o777 & ~umask)
    for path in directory.iterdir():
        path.chmod(0o666 & ~umask)


def export_diffusers(src_dir: str | os.PathLike, adapter_dir: str | os.PathLike, out_dir: str | os.PathLike) -> None:
    """Merge the LoRA adapter at ``adapter_dir`` into the transformer of the checkpoint at ``src_dir`` and write the
    Diffusers transformer directory ``out_dir`` (``config.json``, the shards under the source's names and, when the
    source is sharded, its index). ``out_dir`` must be absent or empty; ``src_dir`` and ``adapter_dir`` are only
    read. Raises ``ValueError`` when the adapter does not match the source."""
    src, adapter_path, out = Path(src_dir), Path(adapter_dir), Path(out_dir)
    transformer_dir = src / TRANSFORMER_SUBFOLDER
    if not (transformer_dir / TRANSFORMER_CONFIG).is_file():
        _fail(f"{transformer_dir / TRANSFORMER_CONFIG} is missing; the source is not a Diffusers-layout checkpoint")
    _check_paths(src, adapter_path, out)

    weight_map = _transformer_shards(transformer_dir)
    shapes = _tensor_shapes(transformer_dir, weight_map)
    adapter = read_lora_adapter(adapter_path)
    targets = _merge_targets(adapter, shapes)

    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out.name}.", dir=out.parent))
    try:
        shutil.copyfile(transformer_dir / TRANSFORMER_CONFIG, staging / TRANSFORMER_CONFIG)
        total_size = 0
        for filename in sorted(set(weight_map.values())):
            with safe_open(str(transformer_dir / filename), framework="pt", device="cpu") as handle:
                metadata = handle.metadata()
                tensors = {}
                for name in handle.keys():
                    tensor = handle.get_tensor(name)
                    if name in targets:
                        lora_a, lora_b = targets[name]
                        tensor = merge_lora_weight(tensor, lora_a, lora_b, adapter.scale)
                    tensors[name] = tensor.contiguous()
                    total_size += tensor.numel() * tensor.element_size()
            save_file(tensors, str(staging / filename), metadata=metadata if metadata else {"format": "pt"})
            del tensors
        if (transformer_dir / TRANSFORMER_INDEX).is_file():
            _write_index(staging / TRANSFORMER_INDEX, weight_map, total_size)
        _apply_default_modes(staging)
        if out.exists():
            out.rmdir()
        os.replace(staging, out)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m arctic_platform.generation.export",
        description="Merge a generation-tower LoRA adapter and write the Diffusers transformer directory.",
    )
    parser.add_argument("src_dir", help="checkpoint in the published Cosmos3 layout (with transformer/)")
    parser.add_argument("adapter_dir", help="PEFT LoRA adapter (adapter_config.json, adapter_model.safetensors)")
    parser.add_argument("out_dir", help="output Diffusers transformer directory (absent or empty)")
    args = parser.parse_args(None if argv is None else list(argv))
    export_diffusers(args.src_dir, args.adapter_dir, args.out_dir)


if __name__ == "__main__":
    main()
