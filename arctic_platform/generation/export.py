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

The adapter is a PEFT LoRA adapter: ``adapter_config.json`` and ``adapter_model.safetensors`` with
``base_model.model.<module>.lora_A.weight`` / ``.lora_B.weight`` per targeted module. Its modules are named one of two
ways, and one adapter uses one of them:

- as the source transformer names them, for an adapter saved against the Diffusers transformer, for example
  ``base_model.model.layers.0.self_attn.add_q_proj``;
- as the model the ``cosmos3_generator`` loader builds names them, for an adapter trained through that loader
  (``PeftModel.save_pretrained``), for example ``base_model.model.model.language_model.layers.0.self_attn.q_proj_moe_gen``.
  Each such module must be a generation-tower module; it merges into the weight of its Diffusers name
  (:mod:`arctic_platform.generation.names`, here ``layers.0.self_attn.add_q_proj.weight``).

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
from collections.abc import Iterator
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from arctic_platform.generation import names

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
_LINEAR_DTYPES = ("F32", "F16", "BF16", "F64")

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


# Every refusal of this module starts with this; a caller that reports it under its own prefix strips it.
FAIL_PREFIX = "Cannot export the LoRA adapter to Diffusers: "


def _fail(message: str) -> None:
    raise ValueError(FAIL_PREFIX + message)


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


def module_to_checkpoint_weight(module: str) -> str | None:
    """The Diffusers checkpoint weight of a module of the model the ``cosmos3_generator`` loader builds
    (``model.language_model.layers.0.self_attn.q_proj_moe_gen`` -> ``layers.0.self_attn.add_q_proj.weight``), or None
    when it is not a generation-tower module. Every path that maps a trained LoRA module onto the Diffusers
    transformer uses this one translation."""
    training = names.parameter_to_training_name(module + ".weight")
    return None if training is None else names.training_to_checkpoint_name(training)


def _adapter_targets(
    config: Mapping, modules: Mapping[str, tuple[int, int]], shapes: Mapping[str, tuple[tuple[int, ...], str]]
) -> dict[str, str]:
    """The source (Diffusers) weight each adapter module merges into, checked against the source.

    ``modules`` maps each adapter module to the ``(out, in)`` shape its ``lora_B @ lora_A`` has. A module named as the
    source transformer names it merges into that weight; any other module must be a generation-tower module of the
    training model, and merges into the weight of its Diffusers name. One adapter uses one of the two spellings."""
    target_modules = config["target_modules"]
    exclude_modules = config.get("exclude_modules")
    targets: dict[str, str] = {}
    spellings: set[str] = set()
    for module, got in modules.items():
        if module + ".weight" in shapes:
            weight_name = module + ".weight"
            spellings.add("source")
        else:
            weight_name = module_to_checkpoint_weight(module)
            if weight_name is None:
                _fail(
                    f"adapter module {module!r}: the source transformer has no {module + '.weight'!r}, and it is "
                    "not a generation-tower module of the training model"
                )
            if weight_name not in shapes:
                _fail(
                    f"adapter module {module!r} merges into {weight_name!r}, which the source transformer does not"
                    " hold"
                )
            spellings.add("training")
        if _is_set(exclude_modules) and _matches(exclude_modules, module):
            _fail(f"adapter module {module!r} is excluded by exclude_modules={exclude_modules!r}")
        shape, dtype = shapes[weight_name]
        if len(shape) != 2 or dtype not in _LINEAR_DTYPES:
            _fail(f"{weight_name!r} is a {dtype} tensor of shape {shape}, not a linear weight")
        if tuple(got) != (shape[0], shape[1]):
            _fail(f"adapter module {module!r} merges to {tuple(got)} but {weight_name!r} is {tuple(shape)}")
        if weight_name in targets.values():
            _fail(f"two adapter modules merge into {weight_name!r}")
        targets[module] = weight_name
    if len(spellings) > 1:
        _fail(
            "the adapter names some modules as the source transformer does and others as the training model does; "
            "an adapter uses one of the two"
        )

    # PEFT wraps every module target_modules selects, so a complete adapter carries a pair for each of them: every
    # selected linear module of the source, or, for a training-model adapter, every selected generation-tower module.
    # With layers_to_transform the selection also depends on the layer index, so only the inclusion above is checked.
    if not _is_set(config.get("layers_to_transform")):
        merged = set(targets.values())
        missing = []
        for weight_name, (shape, _) in sorted(shapes.items()):
            if not weight_name.endswith(".weight") or len(shape) != 2 or weight_name in merged:
                continue
            if spellings == {"training"}:
                parameter = names.checkpoint_to_parameter_name(weight_name)
                if parameter is None:
                    continue
                module = parameter[: -len(".weight")]
            else:
                module = weight_name[: -len(".weight")]
            if _matches(target_modules, module) and not (
                _is_set(exclude_modules) and _matches(exclude_modules, module)
            ):
                missing.append(module)
        if missing:
            _fail(
                f"target_modules={target_modules!r} selects {len(missing)} modules the adapter has no factors for, "
                f"starting with {missing[:5]}"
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


@contextmanager
def staged_output(out: Path) -> Iterator[Path]:
    """A staging directory beside ``out`` (absent or empty) that becomes ``out`` by one rename once the block
    finishes; on any failure it is removed and ``out`` is left as it was."""
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out.name}.", dir=out.parent))
    try:
        yield staging
        # mkdtemp creates the directory 0700 and safetensors writes its files 0600; give the tree the modes a plain
        # mkdir / open would.
        umask = os.umask(0)
        os.umask(umask)
        for path in staging.rglob("*"):
            path.chmod((0o777 if path.is_dir() else 0o666) & ~umask)
        staging.chmod(0o777 & ~umask)
        if out.exists():
            out.rmdir()
        os.replace(staging, out)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def write_transformer(
    transformer_dir: Path,
    weight_map: Mapping[str, str],
    out_dir: Path,
    *,
    merges: Mapping[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    scale: float = 1.0,
    replacements: Mapping[str, torch.Tensor] | None = None,
) -> None:
    """Write the transformer at ``transformer_dir`` (``config.json``, its shards and, when sharded, its index) into the
    existing directory ``out_dir`` under the source's file and tensor names, shard by shard. A tensor named in
    ``merges`` gets its LoRA pair merged in (:func:`merge_lora_weight`, ``scale``); one named in ``replacements`` is
    that tensor, cast to the stored dtype; every other tensor is copied unchanged."""
    merges = merges or {}
    replacements = replacements or {}
    shutil.copyfile(transformer_dir / TRANSFORMER_CONFIG, out_dir / TRANSFORMER_CONFIG)
    total_size = 0
    for filename in sorted(set(weight_map.values())):
        with safe_open(str(transformer_dir / filename), framework="pt", device="cpu") as handle:
            metadata = handle.metadata()
            tensors = {}
            for name in handle.keys():
                tensor = handle.get_tensor(name)
                if name in merges:
                    lora_a, lora_b = merges[name]
                    tensor = merge_lora_weight(tensor, lora_a, lora_b, scale)
                elif name in replacements:
                    tensor = replacements[name].detach().to(device="cpu", dtype=tensor.dtype)
                tensors[name] = tensor.contiguous()
                total_size += tensor.numel() * tensor.element_size()
        save_file(tensors, str(out_dir / filename), metadata=metadata if metadata else {"format": "pt"})
        del tensors
    if (transformer_dir / TRANSFORMER_INDEX).is_file():
        _write_index(out_dir / TRANSFORMER_INDEX, weight_map, total_size)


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
    modules = {module: (lora_b.shape[0], lora_a.shape[1]) for module, (lora_a, lora_b) in adapter.factors.items()}
    targets = _adapter_targets(adapter.config, modules, shapes)
    merges = {targets[module]: factors for module, factors in adapter.factors.items()}

    with staged_output(out) as staging:
        write_transformer(transformer_dir, weight_map, staging, merges=merges, scale=adapter.scale)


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
