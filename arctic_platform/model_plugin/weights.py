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

"""Hugging Face weight streams: checkpoints, and the trainer-to-sampler weight sync of an RL step."""

from __future__ import annotations

import copy
import json
import logging
import re
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Set as AbstractSet
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch import nn

from arctic_platform.model_plugin.build import build
from arctic_platform.model_plugin.build import materialize
from arctic_platform.model_plugin.experts import EXPERT_PARALLEL_SIZE_ATTR
from arctic_platform.model_plugin.manifest import CheckpointSpec
from arctic_platform.model_plugin.marks import weight_sync_skipped
from arctic_platform.model_plugin.plugin import ModelPlugin

# On a loaded model: the checkpoint file holding each pass-through tensor, to copy into every export.
PASSTHROUGH_ATTR = "_ap_passthrough"
CHECKPOINT_FILE = "model.safetensors"
INDEX_FILE = "model.safetensors.index.json"
STAMP_PLUGIN = "arctic_plugin"
STAMP_VERSION = "arctic_plugin_version"
STAMP_CONTRACT = "arctic_plugin_contract"

logger = logging.getLogger(__name__)

# Trainer names always follow the default checkpoint naming, model.layers.<i>.
_LAYER = re.compile(CheckpointSpec.model_fields["layer_pattern"].default)
# A checkpoint name that looks like it belongs to a decoder layer.
_LOOKS_LAYERED = re.compile(r"(^|\.)layers\.\d+\.")


def layer_index(name: str) -> int:
    """The decoder layer a trainer parameter belongs to, or -1 for embeddings, final norm and head."""
    match = _LAYER.match(name)
    return int(match.group(1)) if match else -1


def tied_aliases(model: nn.Module) -> dict[str, str]:
    """Every later name of a tied parameter, mapped to its first name: ``{"lm_head.weight": "model.embed_tokens.weight"}``
    for tied embeddings. Checkpoints carry a tied tensor once, under its first name, as Hugging Face's do.
    """
    first: dict[int, str] = {}
    aliases = {}
    for name, param in model.named_parameters(remove_duplicate=False):
        if id(param) in first:
            aliases[name] = first[id(param)]
        else:
            first[id(param)] = name
    return aliases


def _full_tensor(tensor: torch.Tensor, ep_group) -> torch.Tensor:
    ep_size = getattr(tensor, EXPERT_PARALLEL_SIZE_ATTR, 1)
    tensor = tensor.detach()
    if ep_size == 1:
        return tensor
    if ep_group is None or dist.get_world_size(ep_group) != ep_size:
        raise ValueError(f"an expert tensor sharded {ep_size} ways needs its expert-parallel group to export")
    parts = [torch.empty_like(tensor) for _ in range(ep_size)]
    dist.all_gather(parts, tensor.contiguous(), group=ep_group)
    return torch.cat(parts, dim=0)


def iter_hf_weights(
    model: nn.Module, plugin: ModelPlugin, *, for_sampler: bool, ep_group=None
) -> Iterator[tuple[str, torch.Tensor]]:
    """Full tensors under Hugging Face names, one decoder layer at a time.

    Handles both unsharded/ZeRO-0/1/2 models and ZeRO-3 partitioned models (gathering one decoder layer at a time via
    ``deepspeed.zero.GatheredParameters``), plus expert-parallel shards over ``ep_group``. Every rank must iterate.
    ``for_sampler`` drops tensors marked ``weight_sync=False``. Every tensor keeps its own dtype.
    """
    skipped = (weight_sync_skipped(model) if for_sampler else set()) | set(tied_aliases(model))
    has_zero3 = any(hasattr(param, "ds_id") for param in model.parameters())
    if has_zero3:
        import deepspeed

        by_layer: dict[int, list[tuple[str, torch.Tensor]]] = {}
        for name, tensor in model.state_dict(keep_vars=True).items():
            if name in skipped:
                continue
            by_layer.setdefault(layer_index(name), []).append((name, tensor))
        for index in sorted(by_layer, key=lambda i: (i < 0, i)):
            items = by_layer[index]
            zero3_params = [t for _, t in items if hasattr(t, "ds_id")]
            with deepspeed.zero.GatheredParameters(zero3_params, enabled=len(zero3_params) > 0):
                layer = {name: _full_tensor(tensor, ep_group).clone() for name, tensor in items}
            if plugin.convert_layer_to_hf is not None:
                layer = plugin.convert_layer_to_hf(layer, index, model.config)
            yield from layer.items()
        return

    groups: dict[int, dict[str, torch.Tensor]] = {}
    for name, tensor in model.state_dict(keep_vars=True).items():
        if name in skipped:
            continue
        groups.setdefault(layer_index(name), {})[name] = _full_tensor(tensor, ep_group)
    for index in sorted(groups, key=lambda i: (i < 0, i)):
        layer = groups[index]
        if plugin.convert_layer_to_hf is not None:  # index -1: tensors outside decoder layers
            layer = plugin.convert_layer_to_hf(layer, index, model.config)
        yield from layer.items()


def _local_experts(model: nn.Module, layer: dict[str, torch.Tensor], ep_group) -> dict[str, torch.Tensor]:
    """``layer`` with each expert-parallel tensor cut to this rank's block of experts (dim 0)."""
    if ep_group is None:
        return layer
    rank = dist.get_rank(ep_group)
    params = dict(model.named_parameters())
    out = {}
    for name, tensor in layer.items():
        size = getattr(params.get(name), EXPERT_PARALLEL_SIZE_ATTR, 1)
        if size > 1:
            per_rank = tensor.shape[0] // size
            tensor = tensor[rank * per_rank : (rank + 1) * per_rank]
        out[name] = tensor
    return out


def _load_layers(
    model: nn.Module,
    plugin: ModelPlugin,
    layers: Iterable[tuple[int, dict[str, torch.Tensor]]],
    ep_group=None,
) -> None:
    """Load one decoder layer at a time, so peak extra memory is one layer. Every trainer tensor must be set; a tied
    tensor is set by any of its names. With ``ep_group``, expert tensors are cut to this rank's experts first.
    """
    expected = set(model.state_dict())
    aliases = tied_aliases(model)
    loaded: set[str] = set()
    for index, layer in layers:
        if plugin.convert_layer_to_prime is not None:
            layer = plugin.convert_layer_to_prime(layer, index, model.config)
        layer = _local_experts(model, layer, ep_group)
        unexpected = set(layer) - expected
        if len(unexpected) > 0:
            raise ValueError(f"checkpoint tensors match no trainer tensor: {sorted(unexpected)}")
        model.load_state_dict(layer, strict=False)
        loaded.update(aliases.get(name, name) for name in layer)
    missing = expected - set(aliases) - loaded
    if len(missing) > 0:
        raise ValueError(f"checkpoint does not set trainer tensors: {sorted(missing)}")


def load_hf_weights(model: nn.Module, plugin: ModelPlugin, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
    """Load Hugging Face-named tensors into a freshly built, unsharded trainer model. Every tensor must be set."""
    groups: dict[int, dict[str, torch.Tensor]] = {}
    for name, tensor in weights:
        groups.setdefault(plugin.manifest.checkpoint.layer_of(name), {})[name] = tensor
    _load_layers(model, plugin, groups.items())


def checkpoint_stamp(plugin: ModelPlugin) -> dict[str, str]:
    """Safetensors metadata recording which plugin wrote a checkpoint."""
    manifest = plugin.manifest
    return {
        "format": "pt",
        STAMP_PLUGIN: manifest.name,
        STAMP_VERSION: manifest.version,
        STAMP_CONTRACT: manifest.contract,
    }


def _safetensors_dtype(name: str) -> torch.dtype:
    """A safetensors header dtype as a torch dtype, for meta-device shape checks."""
    return {
        "F8_E4M3": torch.float8_e4m3fn,
        "F8_E5M2": torch.float8_e5m2,
        "F8_E8M0": torch.float8_e8m0fnu,
        "U8": torch.uint8,
        "I8": torch.int8,
        "I32": torch.int32,
        "I64": torch.int64,
        "BOOL": torch.bool,
        **_SAFETENSORS_FLOAT_DTYPES,
    }.get(name, torch.float32)


def _shards(weights: dict[str, torch.Tensor], max_shard_bytes: int | None) -> list[dict[str, torch.Tensor]]:
    shards: list[dict[str, torch.Tensor]] = [{}]
    size = 0
    for name, tensor in weights.items():
        nbytes = tensor.numel() * tensor.element_size()
        if max_shard_bytes is not None and len(shards[-1]) > 0 and size + nbytes > max_shard_bytes:
            shards.append({})
            size = 0
        shards[-1][name] = tensor
        size += nbytes
    return shards


def save_hf_checkpoint(
    model: nn.Module,
    plugin: ModelPlugin,
    config: Any,
    path: str | Path,
    *,
    ep_group=None,
    max_shard_bytes: int | None = None,
) -> None:
    """Write ``config.json`` and safetensors under Hugging Face names, streaming shards of at most
    ``max_shard_bytes`` with a ``model.safetensors.index.json``, each stamped with the contract that wrote it.

    With ``max_shard_bytes`` set, each shard is flushed to disk as decoder layers stream in, keeping host memory
    bounded to one shard plus one decoder layer even for 60B-800B models.
    """
    from safetensors import safe_open
    from safetensors.torch import save_file

    has_zero3 = any(hasattr(param, "ds_id") for param in model.parameters())
    if ep_group is not None:
        is_writer = dist.get_rank(ep_group) == 0
    elif has_zero3 and dist.is_available() and dist.is_initialized():
        is_writer = dist.get_rank() == 0
    else:
        is_writer = True

    path = Path(path)
    base_model = model.get_base_model() if callable(getattr(model, "get_base_model", None)) else model
    passthrough_files: dict[str, str] = dict(getattr(base_model, PASSTHROUGH_ATTR, {}))
    stamp = checkpoint_stamp(plugin)

    # When exporting in-place over the directory holding pass-through source files, read them before overwriting.
    resolved_target = path.resolve()
    in_place_passthrough = is_writer and any(
        Path(src).resolve().parent == resolved_target for src in passthrough_files.values()
    )
    preloaded_passthrough = _read_tensors(passthrough_files) if in_place_passthrough else None

    if is_writer:
        path.mkdir(parents=True, exist_ok=True)
        sampler = plugin.manifest.sampler
        if sampler is not None and not getattr(config, "architectures", None):
            config = copy.copy(config)
            config.architectures = [sampler.vllm_architecture]
        config.save_pretrained(path)

    # Stream tensors into bounded shards (or one shard when max_shard_bytes is None).
    shard_buf: dict[str, torch.Tensor] = {}
    shard_bytes = 0
    total_bytes = 0
    temp_shards: list[tuple[Path, list[str]]] = []

    def _flush() -> None:
        nonlocal shard_buf, shard_bytes
        if not shard_buf:
            return
        idx = len(temp_shards) + 1
        tmp_path = path / f".tmp-shard-{idx:05d}.safetensors"
        save_file(shard_buf, str(tmp_path), metadata=stamp)
        temp_shards.append((tmp_path, list(shard_buf.keys())))
        shard_buf = {}
        shard_bytes = 0

    def _push(name: str, tensor: torch.Tensor) -> None:
        nonlocal shard_bytes, total_bytes
        cpu_t = tensor.detach().cpu().contiguous()
        nbytes = cpu_t.numel() * cpu_t.element_size()
        if max_shard_bytes is not None and len(shard_buf) > 0 and shard_bytes + nbytes > max_shard_bytes:
            _flush()
        shard_buf[name] = cpu_t
        shard_bytes += nbytes
        total_bytes += nbytes

    if callable(getattr(model, "merge_adapter", None)) and callable(getattr(model, "unmerge_adapter", None)):
        from arctic_platform.model_plugin.peft import iter_merged_hf_weights

        weight_iter = iter_merged_hf_weights(model, plugin, for_sampler=False, ep_group=ep_group)
    else:
        weight_iter = iter_hf_weights(model, plugin, for_sampler=False, ep_group=ep_group)
    for name, tensor in weight_iter:
        if is_writer:
            _push(name, tensor)
    if not is_writer:
        return

    if preloaded_passthrough is not None:
        for name, tensor in preloaded_passthrough.items():
            _push(name, tensor)
    elif passthrough_files:
        by_file: dict[str, list[str]] = {}
        for name, src in passthrough_files.items():
            by_file.setdefault(src, []).append(name)
        for src, names in sorted(by_file.items()):
            with safe_open(src, framework="pt") as f:
                for name in names:
                    _push(name, f.get_tensor(name))
    _flush()

    weight_map: dict[str, str] = {}
    if len(temp_shards) == 1:
        tmp_path, keys = temp_shards[0]
        final_path = path / CHECKPOINT_FILE
        tmp_path.replace(final_path)
        weight_map = dict.fromkeys(keys, CHECKPOINT_FILE)
    else:
        n_shards = len(temp_shards)
        for number, (tmp_path, keys) in enumerate(temp_shards, start=1):
            file_name = f"model-{number:05d}-of-{n_shards:05d}.safetensors"
            tmp_path.replace(path / file_name)
            weight_map.update(dict.fromkeys(keys, file_name))
        index = {
            "metadata": {"total_size": total_bytes, **stamp},
            "weight_map": weight_map,
        }
        (path / INDEX_FILE).write_text(json.dumps(index, indent=2) + "\n")
    # Later exports copy pass-through tensors from this one, so the source checkpoint need not outlive the run.
    setattr(
        base_model,
        PASSTHROUGH_ATTR,
        {name: str(path / weight_map[name]) for name in passthrough_files},
    )


def _read_tensors(files: dict[str, str]) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    tensors = {}
    for file in sorted(set(files.values())):
        with safe_open(file, framework="pt") as f:
            tensors.update({name: f.get_tensor(name) for name, source in files.items() if source == file})
    return tensors


def checkpoint_files(path: str | Path) -> dict[str, Path]:
    """The file holding each tensor of a single-file or sharded Hugging Face checkpoint."""
    from safetensors import safe_open

    path = Path(path)
    if (path / INDEX_FILE).is_file():
        weight_map = json.loads((path / INDEX_FILE).read_text())["weight_map"]
        return {name: path / file_name for name, file_name in weight_map.items()}
    single = path / CHECKPOINT_FILE
    if not single.is_file():
        raise FileNotFoundError(f"{path} has neither {CHECKPOINT_FILE} nor {INDEX_FILE}")
    with safe_open(str(single), framework="pt") as f:
        return dict.fromkeys(f.keys(), single)


def read_stamp(path: str | Path) -> dict[str, str]:
    """The plugin stamp of a checkpoint, or ``{}`` if it was not written by a plugin."""
    from safetensors import safe_open

    first = next(iter(sorted(set(checkpoint_files(path).values()))))
    with safe_open(str(first), framework="pt") as f:
        metadata = f.metadata() or {}
    return {key: value for key, value in metadata.items() if key.startswith("arctic_plugin")}


def iter_checkpoint_layers(
    path: str | Path, layer_of, skip: AbstractSet[str] = frozenset()
) -> Iterator[tuple[int, dict[str, torch.Tensor]]]:
    """A checkpoint's tensors one decoder layer at a time, reading only that layer from disk, except ``skip``.
    ``layer_of(name)`` gives a checkpoint name's decoder layer, or -1."""
    from safetensors import safe_open

    by_layer: dict[int, dict[str, Path]] = {}
    for name, file in checkpoint_files(path).items():
        if name not in skip:
            by_layer.setdefault(layer_of(name), {})[name] = file
    _check_layer_pattern(by_layer.get(-1, {}))
    with ExitStack() as stack:
        handles: dict[Path, Any] = {}
        for index in sorted(by_layer, key=lambda i: (i < 0, i)):
            layer = {}
            for name, file in by_layer[index].items():
                if file not in handles:
                    handles[file] = stack.enter_context(safe_open(str(file), framework="pt"))
                layer[name] = handles[file].get_tensor(name)
            yield index, layer


# Safetensors dtypes of quantized storage: FP8 codes and FP8 scales (MXFP4 packs its codes in uint8 with E8M0 scales).
_QUANTIZED_DTYPES = {"F8_E4M3", "F8_E5M2", "F8_E8M0"}

_SAFETENSORS_FLOAT_DTYPES = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
}


def _check_layer_pattern(outside: Iterable[str]) -> None:
    """Refuse decoder-layer-looking names outside every decoder layer: a layer_pattern that does not match the
    checkpoint would otherwise load the whole model as one group, and the converter would see no layer index.
    """
    layered = sorted(name for name in outside if _LOOKS_LAYERED.search(name))
    if len(layered) > 0:
        raise ValueError(
            f"checkpoint tensors {layered[:3]} look like decoder-layer tensors but do not match [checkpoint] "
            "layer_pattern; declare the checkpoint's layer naming, or pass them through"
        )


def require_declared_dtype(plugin: ModelPlugin, path: str | Path, skip: set[str]) -> None:
    """Refuse a quantized source checkpoint unless the manifest declares the dtype to train in."""
    if plugin.manifest.checkpoint.dtype is not None:
        return
    quantized = _quantized_tensors(path, skip)
    if len(quantized) > 0:
        raise ValueError(
            f"{path} stores quantized tensors ({quantized[:3]}...); declare [checkpoint] dtype for the model to "
            "train in, and dequantize them in convert_layer_to_prime"
        )


def _quantized_tensors(path: str | Path, skip: AbstractSet[str]) -> list[str]:
    from safetensors import safe_open

    found: list[str] = []
    by_file: dict[Path, list[str]] = {}
    for name, file in checkpoint_files(path).items():
        if name not in skip:
            by_file.setdefault(file, []).append(name)
    for file, names in by_file.items():
        with safe_open(str(file), framework="pt") as f:
            found += [name for name in names if f.get_slice(name).get_dtype() in _QUANTIZED_DTYPES]
    return found


def checkpoint_dtype(path: str | Path, skip: AbstractSet[str] = frozenset()) -> torch.dtype | None:
    """The floating dtype holding most of a checkpoint's elements, read from safetensors headers; ``None`` if the
    checkpoint has no floating tensors."""
    from safetensors import safe_open

    elements: dict[torch.dtype, int] = {}
    by_file: dict[Path, list[str]] = {}
    for name, file in checkpoint_files(path).items():
        if name not in skip:
            by_file.setdefault(file, []).append(name)
    for file, names in by_file.items():
        with safe_open(str(file), framework="pt") as f:
            for name in names:
                tensor = f.get_slice(name)
                dtype = _SAFETENSORS_FLOAT_DTYPES.get(tensor.get_dtype())
                if dtype is not None:
                    shape = tensor.get_shape()
                    elements[dtype] = elements.get(dtype, 0) + (torch.Size(shape).numel())
    return max(elements, key=elements.__getitem__) if len(elements) > 0 else None


def load_sharded_hf_checkpoint(
    plugin: ModelPlugin,
    path: str | Path,
    *,
    sp_group=None,
    ep_group=None,
    ep_group_name: str | None = None,
    ep_comm_backend: str | None = None,
    zero3_config: dict | None = None,
    options: Any = None,
    device: str | torch.device = "cpu",
):
    """Load a checkpoint into a model prepared for ``sp_group`` and ``ep_group``, allocating only this rank's share.

    With expert parallelism, the model is built on the meta device and prepared there
    (:func:`~arctic_platform.model_plugin.host.prepare_model` shards its experts), so allocating it costs this rank's
    experts plus the replicated weights, not the whole model; each expert tensor is cut to this rank's block before
    it is loaded. With ``zero3_config``, a DeepSpeed config with ZeRO stage 3, the model is built under
    ``deepspeed.zero.Init``, which partitions every parameter across the ranks as it is created, and each tensor is
    loaded into its partitions. DeepSpeed does not support ZeRO-3 with mixture of experts, so the two are exclusive.

    The checkpoint is read one decoder layer at a time. Returns ``(config, model, binding)``; every rank must call it.
    """
    from arctic_platform.model_plugin.host import prepare_model

    if zero3_config is not None:
        if ep_group is not None:
            raise ValueError(
                "ZeRO-3 cannot partition an expert-parallel model: DeepSpeed does not support MoE with it"
            )
        return _load_zero3(
            plugin,
            path,
            sp_group=sp_group,
            zero3_config=zero3_config,
            options=options,
            device=device,
        )
    config, model, dtype, passthrough = _checkpoint_model(plugin, path, options)
    binding = prepare_model(
        model,
        plugin,
        config,
        sp_group=sp_group,
        ep_group=ep_group,
        ep_group_name=ep_group_name,
        ep_comm_backend=ep_comm_backend,
    )
    model = materialize(model, device, dtype)
    layers = iter_checkpoint_layers(path, plugin.manifest.checkpoint.layer_of, skip=set(passthrough))
    _load_layers(model, plugin, layers, ep_group=ep_group)
    setattr(model, PASSTHROUGH_ATTR, passthrough)
    return config, model, binding


def _load_zero3(
    plugin: ModelPlugin,
    path: str | Path,
    *,
    sp_group,
    zero3_config: dict,
    options: Any,
    device,
):
    import deepspeed

    from arctic_platform.model_plugin.host import prepare_model
    from arctic_platform.model_plugin.marks import tensor_marks

    config, _, dtype, passthrough = _checkpoint_model(plugin, path, options)
    with (
        torch.device(device),
        deepspeed.zero.Init(config_dict_or_path=zero3_config, dtype=dtype),
    ):
        model = build(plugin, config, options)
    marks = tensor_marks(model)
    fp32 = sorted(name for name, _ in model.named_parameters() if marks[name].dtype == "fp32")
    if dtype != torch.float32 and len(fp32) > 0:
        raise ValueError(
            f"ZeRO-3 casts every parameter to {dtype}; fp32-marked parameters are not supported: {fp32[:3]}"
        )
    binding = prepare_model(model, plugin, config, sp_group=sp_group)
    expected = set(model.state_dict())
    aliases = tied_aliases(model)
    tensors = dict(model.named_parameters()) | dict(model.named_buffers())
    loaded: set[str] = set()
    is_writer = dist.get_rank() == 0
    for index, layer in iter_checkpoint_layers(path, plugin.manifest.checkpoint.layer_of, skip=set(passthrough)):
        if plugin.convert_layer_to_prime is not None:
            layer = plugin.convert_layer_to_prime(layer, index, config)
        unexpected = set(layer) - expected
        if len(unexpected) > 0:
            raise ValueError(f"checkpoint tensors match no trainer tensor: {sorted(unexpected)}")
        for name in sorted(layer):  # every rank in the same order: gathering is a collective
            target = tensors[aliases.get(name, name)]
            if hasattr(target, "ds_id"):  # a ZeRO-3 parameter: gather it, write it on one rank, re-partition
                with deepspeed.zero.GatheredParameters([target], modifier_rank=0):
                    if is_writer:
                        target.data.copy_(layer[name])
            else:
                target.data.copy_(layer[name])
            loaded.add(aliases.get(name, name))
    missing = expected - set(aliases) - loaded
    if len(missing) > 0:
        raise ValueError(f"checkpoint does not set trainer tensors: {sorted(missing)}")
    setattr(model, PASSTHROUGH_ATTR, passthrough)
    return config, model, binding


def _checkpoint_model(plugin: ModelPlugin, path: str | Path, options: Any):
    """The checkpoint's config, its model built on the meta device, the dtype to allocate it in, and its pass-through
    tensors."""
    stamp = read_stamp(path)
    if STAMP_PLUGIN in stamp and stamp[STAMP_PLUGIN] != plugin.manifest.name:
        raise ValueError(f"{path} was written by plugin {stamp[STAMP_PLUGIN]}, not {plugin.manifest.name}")
    if stamp.get(STAMP_VERSION, plugin.manifest.version) != plugin.manifest.version:
        logger.info(
            "loading %s, written by %s %s, with version %s",
            path,
            stamp[STAMP_PLUGIN],
            stamp[STAMP_VERSION],
            plugin.manifest.version,
        )
    config = plugin.config_class.from_pretrained(path)
    passthrough = {
        name: str(file) for name, file in checkpoint_files(path).items() if plugin.is_passthrough(name, config)
    }
    require_declared_dtype(plugin, path, set(passthrough))
    declared = plugin.manifest.checkpoint.dtype
    if declared is not None:
        # The trainer holds dequantized weights, so the config must not claim quantized ones (exports included).
        config.__dict__.pop("quantization_config", None)
    # A large pass-through tower must not set the model's dtype.
    dtype = getattr(torch, declared) if declared is not None else checkpoint_dtype(path, skip=set(passthrough))
    return config, build(plugin, config, options, meta=True), dtype, passthrough


def load_hf_checkpoint(
    plugin: ModelPlugin,
    path: str | Path,
    *,
    options: Any = None,
    device: str | torch.device = "cpu",
) -> tuple[Any, nn.Module]:
    """Build the trainer model from ``config.json`` on the meta device, allocate it on ``device`` in the dtype the
        checkpoint stores, and load the checkpoint into it layer by layer. Building on the meta device is what the
    platform does at scale; this helper then allocates the whole model on ``device``. For models that do not fit on
    one device, :func:`load_sharded_hf_checkpoint` allocates only each rank's share.

        Building in the stored dtype makes a save and reload exact: loading bf16 tensors into an fp32 model would
        compute in fp32 and change the logits. Tensors marked ``dtype="fp32"`` stay fp32, as they were saved.
    """
    config, model, dtype, passthrough = _checkpoint_model(plugin, path, options)
    model = materialize(model, device, dtype)
    layers = iter_checkpoint_layers(path, plugin.manifest.checkpoint.layer_of, skip=set(passthrough))
    _load_layers(model, plugin, layers)
    setattr(model, PASSTHROUGH_ATTR, passthrough)
    return config, model
