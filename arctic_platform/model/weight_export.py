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
"""Model checkpoint and sampler-weight export contracts."""

from __future__ import annotations

import contextlib
import glob
import json
import logging
import os
from collections.abc import Callable
from collections.abc import Collection
from collections.abc import Hashable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from tempfile import TemporaryDirectory
from typing import Any
from typing import Literal
from weakref import WeakKeyDictionary

import torch
import torch.nn as nn

from arctic_platform.debug.weight_sync import maybe_bind_broadcast_trainer_inventory
from arctic_platform.debug.weight_sync import maybe_cleanup_broadcast_export
from arctic_platform.debug.weight_sync import maybe_complete_broadcast_trainer_inventory

WeightFormat = Literal["hf", "vllm", "lora"]
WeightIterator = Iterator[tuple[str, torch.Tensor]]
WeightIteratorBuilder = Callable[[nn.Module], Callable[..., WeightIterator]]

PEFT_ADAPTER_DIRNAME = "default"

logger = logging.getLogger(__name__)


class CollectiveWeightExportError(RuntimeError):
    """A shared export failure with no remaining live-weight gathers.

    Raise only after every rank has received the failure at a safe stream boundary.
    """


@dataclass(frozen=True)
class WeightExportContract:
    """Family-owned builders for full HF and direct-vLLM weight streams."""

    hf: WeightIteratorBuilder | None = None
    vllm: WeightIteratorBuilder | None = None


_WEIGHT_EXPORTS: WeakKeyDictionary[nn.Module, WeightExportContract] = WeakKeyDictionary()


def register_weight_export(model: nn.Module, contract: WeightExportContract) -> None:
    _WEIGHT_EXPORTS[model] = contract


def transfer_weight_export(source: nn.Module, target: nn.Module) -> None:
    contract = _WEIGHT_EXPORTS.get(source)
    if contract is not None:
        _WEIGHT_EXPORTS[target] = contract


def weight_export_contract(model: nn.Module) -> WeightExportContract | None:
    return _WEIGHT_EXPORTS.get(model)


@dataclass(frozen=True)
class HeldParameters:
    """Parameters a model keeps outside their owners' ``_parameters`` (``moe/dense_shard.py``: shards of them).

    ``named_parameters(model)`` lists ``model``'s parameters as the model without that holding lists them, names and
    order, with a placeholder for each held one; a placeholder holds no data. ``materialize(tensors)`` is a context
    inside which the placeholders among ``tensors`` hold their whole values (it may fill them on the exporting rank
    only); it is collective: every rank enters it with the same tensors in the same order. ``unit(tensor)``, when
    given, names the unit a placeholder is materialized with (``moe/dense_shard.py``: its sharded module), ``None``
    for a tensor the model does not hold: an export that walks the parameters materializes the placeholders of one
    unit together. Without it, each placeholder is materialized alone.
    """

    named_parameters: Callable[[nn.Module], Iterator[tuple[str, torch.Tensor]]]
    materialize: Callable[[Sequence[torch.Tensor]], AbstractContextManager[None]]
    unit: Callable[[torch.Tensor], Hashable | None] | None = None


_HELD_PARAMETERS: WeakKeyDictionary[nn.Module, HeldParameters] = WeakKeyDictionary()


def register_held_parameters(model: nn.Module, held: HeldParameters) -> None:
    _HELD_PARAMETERS[model] = held


def export_named_parameters(model: nn.Module) -> Iterator[tuple[str, torch.Tensor]]:
    """``model.named_parameters()`` as the weight export sees them: a model's held parameters (``HeldParameters``)
    appear under their own names, as placeholders whose data is read only inside ``materialized_parameters``."""
    held = _HELD_PARAMETERS.get(model)
    return held.named_parameters(model) if held is not None else model.named_parameters()


@contextlib.contextmanager
def materialized_parameters(model: nn.Module, tensors: Sequence[torch.Tensor]) -> Iterator[None]:
    """Inside, the placeholders among ``tensors`` (from ``export_named_parameters``) hold their values on the exporting
    rank. Collective: every rank passes the same tensors in the same order. A no-op for a model that holds none."""
    held = _HELD_PARAMETERS.get(model)
    if held is None:
        yield
        return
    with held.materialize(tensors):
        yield


def _materialized(model: nn.Module, named: Sequence[tuple[str, torch.Tensor]]) -> Iterator[tuple[str, torch.Tensor]]:
    """``named`` (from ``export_named_parameters``) in order, each held placeholder yielded while it holds its value.

    Consecutive tensors whose placeholders belong to one ``HeldParameters.unit`` are materialized together (tensors
    the model does not hold join the run around them), and each run's values are dropped before the next run is
    gathered: rank 0 holds one unit's whole values at a time. Collective, as ``materialized_parameters``.
    """
    held = _HELD_PARAMETERS.get(model)
    if held is None:
        yield from named
        return
    unit = held.unit
    runs: list[list[tuple[str, torch.Tensor]]] = []
    key = None
    for name, tensor in named:
        if unit is None:  # each placeholder alone
            runs.append([(name, tensor)])
            continue
        tensor_key = unit(tensor)
        if not runs or (tensor_key is not None and key is not None and tensor_key != key):
            runs.append([])
            key = None
        runs[-1].append((name, tensor))
        if tensor_key is not None:
            key = tensor_key
    for run in runs:
        with materialized_parameters(model, [tensor for _, tensor in run]):
            yield from run


def supports_weight_format(model: nn.Module, weight_format: WeightFormat) -> bool:
    if weight_format == "lora":
        return is_peft_model(model)
    contract = weight_export_contract(model)
    if contract is not None:
        if getattr(contract, weight_format) is not None:
            return True
        if weight_format == "vllm":
            return False
    return not _has_ep_sharded_parameters(model)


def strip_activation_checkpoint_segments(name: str) -> str:
    return name.replace("._checkpoint_wrapped_module", "")


_FUSED_EXPERT_WEIGHT_NAMES = frozenset({"w1", "w2", "w3"})


def hf_export_parameter_name(name: str) -> str | None:
    """Return the unwrapped HF name, or ``None`` for adapter tensors."""
    if "lora_" in name:
        return None
    name = strip_activation_checkpoint_segments(name)
    parts = [part for part in name.split(".") if part != "base_layer"]
    if (
        len(parts) >= 2
        and parts[-1] == "weight"
        and parts[-2] in _FUSED_EXPERT_WEIGHT_NAMES
        and (len(parts) < 3 or parts[-3] == "experts")
    ):
        parts = parts[:-1]
    name = ".".join(parts)
    if name.startswith("base_model.model."):
        name = name[len("base_model.model.") :]
    return name


def hf_checkpoint_name_map(model: nn.Module) -> dict[str, str]:
    """Map exported parameter names onto the names ``save_pretrained`` writes.

    Transformers renames checkpoint keys on load (for example, Transformers 5
    drops Siglip's ``vision_model`` segment). Weight sync streams live
    parameters, so it must apply the same reverse renames that saving does.
    Only names that change are returned. Names consumed by a tensor converter
    are left alone because they do not map one-to-one.
    """
    names = (hf_export_parameter_name(name) for name, _ in export_named_parameters(model))
    return _hf_checkpoint_names(model, [name for name in names if name is not None])


def _hf_checkpoint_names(model: nn.Module, export_names: Sequence[str]) -> dict[str, str]:
    """``hf_checkpoint_name_map`` for ``export_names`` (exported names of any of the model's tensors)."""
    from transformers import PreTrainedModel
    from transformers.core_model_loading import PrefixChange
    from transformers.core_model_loading import WeightConverter
    from transformers.core_model_loading import WeightRenaming
    from transformers.core_model_loading import rename_source_key

    base = pretrained_module_for_hf_save(model)
    if not isinstance(base, PreTrainedModel):
        return {}
    conversions = getattr(base, "_weight_conversions", None)
    if conversions is None:
        from transformers.conversion_mapping import get_model_conversion_mapping

        # Without load-time history Transformers cannot tell whether a removed
        # prefix existed, so ``save_pretrained`` drops prefix changes too.
        conversions = [
            conversion
            for conversion in get_model_conversion_mapping(base, add_legacy=False)
            if not isinstance(conversion, PrefixChange)
        ]
    if not conversions:
        return {}

    reverse = [conversion.reverse_transform() for conversion in conversions[::-1]]
    renamings = [transform for transform in reverse if isinstance(transform, WeightRenaming)]
    converters = [transform for transform in reverse if isinstance(transform, WeightConverter)]
    names: dict[str, str] = {}
    for export_name in export_names:
        checkpoint_name, converter_pattern = rename_source_key(export_name, renamings, converters, reverse=True)
        if converter_pattern is None and checkpoint_name != export_name:
            names[export_name] = checkpoint_name
    return names


def read_checkpoint_weight_names(checkpoint_dir: str) -> set[str]:
    """Tensor names in an HF checkpoint directory, or empty if unreadable.

    Only the index or safetensors headers are read.
    """
    for index_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index_path = os.path.join(checkpoint_dir, index_name)
        if os.path.exists(index_path):
            try:
                with open(index_path) as handle:
                    return set(json.load(handle)["weight_map"])
            except (OSError, ValueError, KeyError):
                return set()

    shards = sorted(glob.glob(os.path.join(checkpoint_dir, "*.safetensors")))
    if not shards:
        return set()
    try:
        from safetensors import safe_open

        names: set[str] = set()
        for shard in shards:
            with safe_open(shard, framework="pt") as handle:
                names.update(handle.keys())
        return names
    except Exception:  # noqa: BLE001 - best-effort probe
        return set()


_HF_SYNC_NAME_MAPS: WeakKeyDictionary[nn.Module, tuple[str | None, dict[str, str]]] = WeakKeyDictionary()


def hf_sync_name_map(model: nn.Module, checkpoint_dir: str | None = None) -> dict[str, str]:
    """Renames that put generic ``weight_format="hf"`` names in the checkpoint's layout.

    Starts from :func:`hf_checkpoint_name_map`. With ``checkpoint_dir``, a rename
    is kept only if the checkpoint has the target name, and a partial translation
    raises: the hf receiver drops unmatched names silently. Cached per model.
    """
    cached = _HF_SYNC_NAME_MAPS.get(model)
    if cached is not None and cached[0] == checkpoint_dir:
        return cached[1]

    names = hf_checkpoint_name_map(model)
    saved = read_checkpoint_weight_names(checkpoint_dir) if checkpoint_dir else set()
    if saved:
        renames: dict[str, str] = {}
        unmapped: list[str] = []
        for name, _ in export_named_parameters(model):
            export_name = hf_export_parameter_name(name)
            if export_name is None:
                continue
            target = names.get(export_name, export_name)
            if target in saved:
                if target != export_name:
                    renames[export_name] = target
            # Tied-embedding checkpoints omit lm_head.
            elif export_name not in saved and export_name != "lm_head.weight":
                unmapped.append(export_name)
        if renames and unmapped:
            raise RuntimeError(
                f"weight_format='hf' name translation is incomplete: {len(renames)} parameter(s) map onto "
                f"{checkpoint_dir} but {len(unmapped)} do not (e.g. {', '.join(unmapped[:10])}). Was the model "
                "loaded with from_pretrained?"
            )
        names = renames
    if names:
        logger.info(
            "weight sync: translating %d parameter name(s) into the HF checkpoint layout (e.g. %s -> %s)",
            len(names),
            *next(iter(names.items())),
        )
    _HF_SYNC_NAME_MAPS[model] = (checkpoint_dir, names)
    return names


def requires_hf_weight_sync(model: nn.Module, checkpoint_dir: str | None = None) -> bool:
    """Whether direct vLLM copy would drop tensors, so sync must use ``weight_format="hf"``."""
    if getattr(model, "_requires_hf_weight_sync", False):
        return True
    contract = weight_export_contract(model)
    if contract is not None and contract.vllm is not None:
        return False
    if contract is not None and contract.hf is not None:
        # A family export with no direct vLLM layout (GLM-5.2 / 5.3's MoE adapter): iter_model_weights refuses
        # weight_format="vllm" for it, so a full-weight sync has to stream the HF-named tensors.
        return True
    # Composite VLMs (Gemma 4) load without renames, but vLLM serves model.language_model.* as language_model.model.*.
    for name, _ in export_named_parameters(model):
        export_name = hf_export_parameter_name(name)
        if export_name is not None and export_name.startswith("model.language_model."):
            return True
    return bool(hf_sync_name_map(model, checkpoint_dir))


def is_peft_model(model: Any) -> bool:
    peft_config = getattr(model, "peft_config", None)
    if isinstance(peft_config, dict) and peft_config:
        return True
    try:
        from peft import PeftModel

        return isinstance(model, PeftModel)
    except ImportError:
        return False


def is_peft_adapter_tensor_name(name: str) -> bool:
    return "lora_" in name or "modules_to_save" in name


def pretrained_module_for_hf_save(model: Any) -> Any:
    get_base = getattr(model, "get_base_model", None)
    return get_base() if callable(get_base) else model


def _family_model_for_export(model: nn.Module) -> nn.Module:
    """Return the model export builders were written against.

    HF and direct-vLLM builders read class methods such as ``convert_layer_to_hf``
    from ``type(model)``. Those methods live on the family model. A PEFT wrapper
    does not define them, and instance forwarding does not satisfy the lookup.
    """
    if not is_peft_model(model):
        return model
    return pretrained_module_for_hf_save(model)


def pretrained_config_of(model: Any) -> Any:
    candidates: list[Any] = []
    get_base = getattr(model, "get_base_model", None)
    if callable(get_base):
        candidates.append(get_base())
    inner = getattr(model, "base_model", None)
    if inner is not None:
        candidates.append(getattr(inner, "model", inner))
    candidates.append(model)
    for candidate in candidates:
        config = getattr(candidate, "config", None)
        if config is not None and hasattr(config, "save_pretrained") and not getattr(config, "peft_type", None):
            return config
    return getattr(model, "config", None)


def hf_export_config(model: Any, source_config: dict) -> dict:
    """The source checkpoint's ``config.json`` as an HF export of ``model``'s weights needs it.

    A model dequantized at load (``dequantize_checkpoint``: published FP8 / MXFP4 weights trained in BF16) has no
    ``quantization_config`` of its own and exports BF16 tensors, so the export's config leaves the source's out: a
    server reading it would build quantized parameters and copy the BF16 weights into them unscaled. A model that
    kept its quantization (packed experts frozen under LoRA) keeps the source's. ``source_config`` is not modified.
    """
    config = json.loads(json.dumps(source_config))
    if getattr(pretrained_config_of(model), "quantization_config", None) is None:
        config.pop("quantization_config", None)
        text_config = config.get("text_config")
        if isinstance(text_config, dict):
            text_config.pop("quantization_config", None)
    return config


def iter_hf_source_tensors(
    model: nn.Module, source_model_dir: str, *, skip: Collection[str] = ()
) -> Iterator[tuple[str, torch.Tensor]]:
    """Source checkpoint tensors an HF export of ``model`` carries over unchanged, as ``(name, tensor)``.

    These are the published tensors under the family's ``hf_export_source_prefixes`` (DeepSeek-V4.1: the vision
    tower, aligner and image embeddings, which the text model drops at load but vLLM always builds), read from
    ``source_model_dir`` one tensor at a time. Names in ``skip`` (the ones the export already wrote) are left out;
    ``skip`` is read when the first tensor is requested, so an export can pass the set it is still filling.
    """
    prefixes = tuple(getattr(type(_family_model_for_export(model)), "hf_export_source_prefixes", ()) or ())
    if not prefixes:
        return
    from safetensors import safe_open

    index = os.path.join(source_model_dir, "model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index) as f:
            weight_map = json.load(f)["weight_map"]
    else:
        single = os.path.join(source_model_dir, "model.safetensors")
        if not os.path.isfile(single):
            raise FileNotFoundError(f"no safetensors checkpoint in {source_model_dir!r} to copy {prefixes} from")
        with safe_open(single, framework="pt") as f:
            weight_map = dict.fromkeys(f.keys(), "model.safetensors")
    by_file: dict[str, list[str]] = {}
    for name, file in sorted(weight_map.items()):
        if name.startswith(prefixes) and name not in skip:
            by_file.setdefault(file, []).append(name)
    for file, names in sorted(by_file.items()):
        with safe_open(os.path.join(source_model_dir, file), framework="pt") as f:
            for name in names:
                yield name, f.get_tensor(name)


def checkpoint_peft_adapter_dir(model_dir: str) -> str | None:
    if not model_dir:
        return None
    path = os.path.join(model_dir, PEFT_ADAPTER_DIRNAME)
    if os.path.isfile(os.path.join(path, "adapter_config.json")):
        return path
    return None


def _is_ep_sharded_parameter(parameter: Any) -> bool:
    return getattr(parameter, "group_name", None) is not None and getattr(parameter, "allreduce", True) is False


def _has_ep_sharded_parameters(model: nn.Module) -> bool:
    """Expert-parallel parameters among those the export sees (``export_named_parameters``): a model's held
    parameters count by their placeholders, never by the node shards that hold them (``moe/dense_shard.py``)."""
    return any(_is_ep_sharded_parameter(parameter) for _, parameter in export_named_parameters(model))


def _expert_parallel_group(parameter: Any):
    import deepspeed.utils.groups as ds_groups

    return ds_groups._get_expert_parallel_group(parameter.group_name)


def wait_for_export_collective(tensor: torch.Tensor) -> None:
    """Block until the collective that sends ``tensor`` has completed on this rank.

    An NCCL collective returns once it is queued, and its watchdog timeout starts counting then. A rank that only
    contributes shards to the master's export would queue every collective of the export at once while the master
    converts and sends layer by layer, so any export longer than the group timeout aborts the job.
    """
    if tensor.is_cuda:
        torch.cuda.current_stream(tensor.device).synchronize()


def _gather_ep_shards(parameter: Any) -> list[torch.Tensor]:
    import torch.distributed as dist

    group = _expert_parallel_group(parameter)
    local = parameter.data.contiguous()
    shards = [torch.empty_like(local) for _ in range(dist.get_world_size(group=group))]
    dist.all_gather(shards, local, group=group)
    wait_for_export_collective(local)
    return shards


def _gather_ep_expert_lora(parameter: Any, *, kind: str, rank: int) -> torch.Tensor:
    """Gather an EP-sharded expert LoRA factor in PEFT's global ``ParamWrapper`` layout.

    ``lora_A`` is ``[experts * r, in]`` (expert-major), so the rank shards stack. ``lora_B`` is ``[out, r * experts]``
    with the expert index fastest, so each rank's experts interleave into the global tensor.
    """
    from arctic_platform.model.implementations.moe.expert_placement import cat_expert_shards

    shards = _gather_ep_shards(parameter)
    if kind == "A":
        return cat_expert_shards(parameter, shards)
    return cat_expert_shards(parameter, [shard.view(shard.shape[0], rank, -1) for shard in shards], dim=2).flatten(1)


def gather_peft_adapter_state_dict(
    model: nn.Module, *, rank: int, is_zero3: bool, keep_checkpoint_wrappers: bool = False
) -> dict[str, torch.Tensor]:
    """Gather adapter tensors on rank zero, stripping checkpoint wrappers by default.

    ``keep_checkpoint_wrappers`` preserves live module names for PEFT's adapter selection during saving.
    """
    adapter_parameters = [
        (name, parameter) for name, parameter in model.named_parameters() if is_peft_adapter_tensor_name(name)
    ]
    if is_zero3:
        ep_parameters = [parameter for _, parameter in adapter_parameters if _is_ep_sharded_parameter(parameter)]
        if ep_parameters:
            raise NotImplementedError(
                "LoRA adapter checkpoints do not support ZeRO-3 with expert-parallel sharded adapters."
            )
        import deepspeed

        parameters = [parameter for _, parameter in adapter_parameters]
        if not parameters:
            return {}
        with deepspeed.zero.GatheredParameters(parameters, modifier_rank=0):
            if rank != 0:
                return {}
            return {
                name if keep_checkpoint_wrappers else strip_activation_checkpoint_segments(name): (
                    parameter.detach().cpu().contiguous()
                )
                for name, parameter in adapter_parameters
            }

    output: dict[str, torch.Tensor] = {}
    for name, parameter in adapter_parameters:
        export_name = name if keep_checkpoint_wrappers else strip_activation_checkpoint_segments(name)
        if _is_ep_sharded_parameter(parameter):
            import torch.distributed as dist

            if not dist.is_initialized():
                raise RuntimeError(f"EP-sharded LoRA parameter {name!r} needs a process group")
            kind = "B" if "lora_B" in export_name.split(".") else "A"
            gathered = _gather_ep_expert_lora(parameter, kind=kind, rank=_peft_adapter_rank(model, name))
            if rank == 0:
                output[export_name] = gathered.detach().cpu().contiguous()
        elif rank == 0:
            output[export_name] = parameter.detach().cpu().contiguous()
    return output


def save_peft_adapters(model: nn.Module, checkpoint_dir: str, *, is_zero3: bool = False) -> None:
    """Collectively write a PEFT adapter pack under ``checkpoint_dir/default``.

    The layout is ``PeftModel.save_pretrained``'s: the ``default`` adapter in that directory, any other adapter in a
    subdirectory named after it.
    """
    if not is_peft_model(model):
        return
    import torch.distributed as dist
    from safetensors import safe_open
    from safetensors.torch import save_file

    rank = dist.get_rank() if dist.is_initialized() else 0
    state = gather_peft_adapter_state_dict(model, rank=rank, is_zero3=is_zero3, keep_checkpoint_wrappers=True)
    if rank != 0:
        return
    adapter_dir = os.path.join(checkpoint_dir, PEFT_ADAPTER_DIRNAME)
    os.makedirs(adapter_dir, exist_ok=True)
    model.save_pretrained(adapter_dir, state_dict=state, safe_serialization=True, save_embedding_layers=False)
    # The sampler loads this pack into vLLM as is, so families whose served module names differ rename here.
    family = type(_family_model_for_export(model))
    rename = getattr(family, "vllm_lora_name", None) or (lambda name: name)
    # Families whose served MoE takes expert LoRA per expert ({parameter: served projection}) get their
    # target_parameters LoRAs (PEFT's 3-D layout) written as {experts}.{e}.{projection}.lora_{A,B}.weight.
    expert_projections = getattr(family, "vllm_lora_expert_projections", None) or {}
    wrappers = _param_wrappers(model)
    # PEFT must select against live wrapped names before we make the pack portable.
    for adapter_name in model.peft_config:
        output_dir = adapter_dir if adapter_name == "default" else os.path.join(adapter_dir, adapter_name)
        weights_path = os.path.join(output_dir, "adapter_model.safetensors")
        with safe_open(weights_path, framework="pt") as handle:
            metadata = handle.metadata()
            saved_names = list(handle.keys())
            portable = {}
            renamed = False
            stacked_left = False  # a tensor still in PEFT's 3-D expert layout
            for name in saved_names:
                unwrapped = strip_activation_checkpoint_segments(name)
                module_name, _, leaf = unwrapped.rpartition(".lora_")
                parameter_name, num_experts = wrappers.get(module_name, (None, 0))
                projection = expert_projections.get(parameter_name) if num_experts > 1 else None
                if projection is None:
                    exports = {rename(_parameter_lora_name(unwrapped, wrappers)): handle.get_tensor(name)}
                    stacked_left = stacked_left or num_experts > 1
                else:
                    kind = leaf.split(".", 1)[0]
                    rank = _peft_adapter_rank(model, f"lora_{kind}.{adapter_name}.weight")
                    stacked = _reshape_expert_lora_for_ep(handle.get_tensor(name), kind, rank, label=unwrapped)
                    experts = _unnested(module_name)
                    exports = {
                        rename(f"{experts}.{expert}.{projection}.lora_{kind}.weight"): stacked[expert].clone()
                        for expert in range(stacked.shape[0])
                    }
                for export_name, tensor in exports.items():
                    renamed = renamed or export_name != unwrapped
                    if export_name in portable:
                        raise ValueError(f"PEFT checkpoint names collide after unwrapping: {export_name}")
                    portable[export_name] = tensor
        if len(portable) == 0:
            raise ValueError(f"PEFT saved an empty adapter: {adapter_name}")
        if list(portable) == saved_names:
            continue
        with TemporaryDirectory(prefix=".adapter-", dir=output_dir) as temporary_dir:
            temporary_path = os.path.join(temporary_dir, "adapter_model.safetensors")
            save_file(portable, temporary_path, metadata=metadata)
            os.replace(temporary_path, weights_path)
        if renamed:
            _rewrite_adapter_target_modules(output_dir, portable, drop_target_parameters=not stacked_left)


def _param_wrappers(model: nn.Module) -> dict[str, tuple[str, int]]:
    """``{module name without activation-checkpoint segments: (parameter name, experts)}`` of every PEFT
    ``ParamWrapper`` (a ``target_parameters`` LoRA) in ``model``; nested wrappers of one module end in
    ``.base_layer``, and ``experts`` is 1 for a parameter that is not an expert stack."""
    try:
        from peft.tuners.lora.layer import ParamWrapper
    except ImportError:
        return {}
    return {
        strip_activation_checkpoint_segments(name): (module.parameter_name, module.num_experts)
        for name, module in model.named_modules()
        if isinstance(module, ParamWrapper)
    }


def _unnested(module_name: str) -> str:
    while module_name.endswith(".base_layer"):
        module_name = module_name.removesuffix(".base_layer")
    return module_name


def _parameter_lora_name(name: str, wrappers: dict[str, tuple[str, int]]) -> str:
    """``{module}.lora_{A,B}.weight`` of a LoRA on a parameter of a module that is not an expert stack (e.g. a shared
    expert's w1, through target_parameters) as ``{module}.{parameter}.lora_{A,B}.weight``. PEFT names it after its
    wrapper, one ``.base_layer`` deeper for each later parameter targeted on the module (a shared expert's w1 / w2 /
    w3 are ``shared_expert.base_layer.base_layer`` / ``shared_expert.base_layer`` / ``shared_expert``), which no
    served module is; families rename ``{module}.{parameter}`` to their served projection. Other names unchanged."""
    module_name, _, leaf = name.rpartition(".lora_")
    parameter_name, num_experts = wrappers.get(module_name, (None, 0))
    if parameter_name in (None, "weight") or num_experts != 1:
        return name
    return f"{_unnested(module_name)}.{parameter_name}.lora_{leaf}"


def _rewrite_adapter_target_modules(
    output_dir: str, names: Iterable[str], *, drop_target_parameters: bool = False
) -> None:
    config_path = os.path.join(output_dir, "adapter_config.json")
    with open(config_path) as f:
        config = json.load(f)
    config["target_modules"] = sorted(
        {name.split(".lora_", 1)[0].rsplit(".", 1)[-1] for name in names if ".lora_" in name}
    )
    if drop_target_parameters:
        # The expert LoRAs are per-expert modules now; the sampler reads target_parameters as the 3-D layout.
        config.pop("target_parameters", None)
    with TemporaryDirectory(prefix=".adapter-", dir=output_dir) as temporary_dir:
        temporary_path = os.path.join(temporary_dir, "adapter_config.json")
        with open(temporary_path, "w") as f:
            json.dump(config, f, indent=2, sort_keys=True)
        os.replace(temporary_path, config_path)


def save_hf_pretrained(model: nn.Module, output_dir: str) -> None:
    """Write an unmerged HF base checkpoint on the calling rank.

    Refuses a model that holds parameters outside their data (``HeldParameters``: ``moe/frozen_held.py``'s frozen
    holdings), which the calling rank alone cannot gather: write its HF tree from ``iter_model_weights`` on every rank.
    """
    base = pretrained_module_for_hf_save(model)
    if _HELD_PARAMETERS.get(base) is not None or _HELD_PARAMETERS.get(model) is not None:
        raise NotImplementedError(
            f"save_hf_pretrained writes on one rank, and {type(base).__name__} holds parameters outside their data "
            "that only every rank together can gather: write its HF tree from iter_model_weights(model, 'hf', "
            "include_skipped=True) on every rank"
        )
    if not is_peft_model(model):
        base.save_pretrained(output_dir, safe_serialization=True, max_shard_size="4GB")
        return
    state = {
        export_name: parameter.detach().cpu().contiguous()
        for name, parameter in model.named_parameters()
        if (export_name := hf_export_parameter_name(name)) is not None
    }
    base.save_pretrained(
        output_dir,
        state_dict=state,
        safe_serialization=True,
        max_shard_size="4GB",
    )


def save_exported_state_dict(state_dict: dict[str, torch.Tensor], output_dir: str) -> None:
    """Write an exported HF state dict using AP's sharded safetensors layout."""
    from pathlib import Path

    from arctic_platform.model.implementations.moe.weights import save_state_dict

    save_state_dict(state_dict, Path(output_dir), save_sharded=True)


def validate_lora_sync_trainable_parameters(model: nn.Module) -> None:
    from arctic_platform.model.patches.peft import is_peft_lora_param

    unsupported = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and not is_peft_lora_param(name, parameter)
    ]
    if unsupported:
        raise NotImplementedError(
            "LoRA weight export supports only trainable lora_A/lora_B parameters. "
            f"Unsupported trainable parameters: {unsupported[:8]}"
        )


def validate_full_weight_sync_source(model: nn.Module, weight_format: WeightFormat) -> None:
    """Refuse full-weight synchronization when the model trains LoRA adapters."""
    from arctic_platform.model.patches.peft import is_peft_lora_param

    adapters = [name for name, parameter in model.named_parameters() if is_peft_lora_param(name, parameter)]
    if adapters:
        raise ValueError(
            f"weight_format={weight_format!r} cannot sync a model with {len(adapters)} trainable LoRA parameter(s) "
            f"(e.g. {adapters[0]}): the sampler serves adapters through its LoRA manager, so they would reach no "
            "parameter and the sampler would keep the base model. Sync a PEFT model with weight_format='lora'."
        )


def _peft_lora_parameter_to_vllm_name(name: str) -> str:
    parts = strip_activation_checkpoint_segments(name).split(".")
    if len(parts) >= 3 and parts[-1] == "weight" and parts[-3] in ("lora_A", "lora_B"):
        parts = parts[:-2] + parts[-1:]
    return ".".join(parts)


_EXPERT_W_TO_VLLM_PROJ = {
    "w1": "gate_proj",
    "w2": "down_proj",
    "w3": "up_proj",
}


def _reshape_expert_lora_for_ep(local: torch.Tensor, kind: str, rank: int, *, label: str) -> torch.Tensor:
    if kind not in ("A", "B"):
        raise ValueError(f"kind must be 'A' or 'B', got {kind!r} ({label})")
    if local.ndim != 2:
        raise ValueError(f"expected expert LoRA to be 2-D flat, got {tuple(local.shape)} ({label})")
    if kind == "A":
        if local.shape[0] % rank:
            raise ValueError(f"lora_A dim0={local.shape[0]} not divisible by r={rank} ({label})")
        return local.view(local.shape[0] // rank, rank, local.shape[1])
    if local.shape[1] % rank:
        raise ValueError(f"lora_B dim1={local.shape[1]} not divisible by r={rank} ({label})")
    return local.view(local.shape[0], rank, local.shape[1] // rank).permute(2, 0, 1).contiguous()


def _expert_lora_vllm_key(experts_prefix: str, weight_name: str, kind: str) -> str:
    if weight_name not in _EXPERT_W_TO_VLLM_PROJ:
        raise ValueError(f"unknown expert LoRA parameter {weight_name!r}")
    if kind not in ("A", "B"):
        raise ValueError(f"kind must be 'A' or 'B', got {kind!r}")
    return f"{experts_prefix}.{weight_name}.lora_{kind}.weight"


def _peft_adapter_rank(model: nn.Module, parameter_name: str | None = None) -> int:
    """``r`` of the adapter that owns ``parameter_name``, or of the only adapter when the name is omitted."""
    peft_config = getattr(model, "peft_config", None)
    if isinstance(peft_config, dict) and peft_config:
        if parameter_name is not None:
            parts = parameter_name.split(".")
            for index, part in enumerate(parts[:-1]):
                adapter_name = parts[index + 1]
                if part in ("lora_A", "lora_B") and adapter_name in peft_config:
                    rank = getattr(peft_config[adapter_name], "r", None)
                    if rank is not None and int(rank) > 0:
                        return int(rank)
        if len(peft_config) == 1 or parameter_name is None:
            rank = getattr(next(iter(peft_config.values())), "r", None)
            if rank is not None and int(rank) > 0:
                return int(rank)
    raise RuntimeError(f"LoRA export requires model.peft_config[*].r for {parameter_name or 'the adapter'}")


def _iter_param_wrapper_expert_loras(model: nn.Module):
    try:
        from peft.tuners.lora.layer import ParamWrapper
    except ImportError:
        return
    for module_name, module in model.named_modules():
        if not isinstance(module, ParamWrapper):
            continue
        weight_name = getattr(module, "parameter_name", None)
        if weight_name not in _EXPERT_W_TO_VLLM_PROJ:
            continue
        experts_prefix = module_name.replace(".base_layer", "")
        if not (experts_prefix.endswith(".experts") or experts_prefix == "experts"):
            continue
        for kind, bucket in (("A", module.lora_A), ("B", module.lora_B)):
            if not bucket:
                continue
            for adapter_name, layer in bucket.items():
                weight = getattr(layer, "weight", None)
                if weight is None:
                    continue
                rank = _peft_adapter_rank(model, f"lora_{kind}.{adapter_name}.weight")
                yield experts_prefix, weight_name, kind, weight, rank


def iter_lora_weights(
    model: nn.Module,
    *,
    is_master: bool,
    is_zero3: bool,
) -> WeightIterator:
    """Yield vLLM LoRA tensors; every rank participates in EP gathers."""
    if is_zero3:
        raise NotImplementedError("weight_format='lora' does not support ZeRO-3")
    if not is_peft_model(model):
        raise ValueError("weight_format='lora' requires a PEFT model")
    validate_lora_sync_trainable_parameters(model)

    from arctic_platform.model.implementations.moe.expert_placement import cat_expert_shards
    from arctic_platform.model.patches.peft import is_peft_lora_param

    # Families whose module tree differs from the served checkpoint rename adapter tensors here.
    rename = getattr(type(_family_model_for_export(model)), "vllm_lora_name", None) or (lambda name: name)
    expert_parameter_ids: set[int] = set()
    for (
        experts_prefix,
        weight_name,
        kind,
        parameter,
        lora_rank,
    ) in _iter_param_wrapper_expert_loras(model):
        expert_parameter_ids.add(id(parameter))
        prefix = strip_activation_checkpoint_segments(experts_prefix).replace(".base_layer", "")
        label = f"{prefix}.{weight_name}.lora_{kind}"
        local = _reshape_expert_lora_for_ep(parameter.data.contiguous(), kind, lora_rank, label=label)
        if _is_ep_sharded_parameter(parameter):
            import torch.distributed as dist

            group = _expert_parallel_group(parameter)
            assert not is_master or dist.get_rank(group=group) == 0
            shards = [torch.empty_like(local) for _ in range(dist.get_world_size(group=group))]
            dist.all_gather(shards, local, group=group)
            if is_master:
                yield (
                    rename(_expert_lora_vllm_key(prefix, weight_name, kind)),
                    cat_expert_shards(parameter, shards).contiguous(),
                )
            else:
                wait_for_export_collective(local)
        elif is_master:
            yield rename(_expert_lora_vllm_key(prefix, weight_name, kind)), local

    wrappers = _param_wrappers(model)
    for name, parameter in model.named_parameters():
        if not is_peft_lora_param(name, parameter) or id(parameter) in expert_parameter_ids:
            continue
        export_name = rename(_parameter_lora_name(_peft_lora_parameter_to_vllm_name(name), wrappers))
        if _is_ep_sharded_parameter(parameter):
            import torch.distributed as dist

            group = _expert_parallel_group(parameter)
            assert not is_master or dist.get_rank(group=group) == 0
            local = parameter.data.contiguous()
            shards = [torch.empty_like(local) for _ in range(dist.get_world_size(group=group))]
            dist.all_gather(shards, local, group=group)
            if is_master:
                yield export_name, cat_expert_shards(parameter, shards)
            else:
                wait_for_export_collective(local)
        elif is_master:
            yield export_name, parameter.data


def _iter_generic_weights(
    model: nn.Module,
    weight_format: WeightFormat,
    *,
    is_master: bool,
    is_zero3: bool,
    include_skipped: bool,
    checkpoint_dir: str | None,
) -> WeightIterator:
    """``model``'s parameters as the model holds them, its held ones (``moe/dense_shard.py``'s node shards) whole: the
    unsharded model's export, names and order, gathered onto rank 0 one sharded module at a time. ``include_skipped``
    (``"hf"``, a weights-only checkpoint) adds the persistent buffers ``save_pretrained`` writes."""
    named = list(export_named_parameters(model))
    if any(_is_ep_sharded_parameter(parameter) for _, parameter in named):
        raise RuntimeError("EP-sharded models require an AP weight-export contract")
    names = hf_sync_name_map(model, checkpoint_dir) if weight_format == "hf" else {}
    for name, parameter in _materialized(model, named):
        if weight_format == "hf":
            export_name = hf_export_parameter_name(name)
            if export_name is None:
                continue
            export_name = names.get(export_name, export_name)
        else:
            export_name = strip_activation_checkpoint_segments(name)

        if is_zero3 and hasattr(parameter, "ds_id"):
            import deepspeed

            with deepspeed.zero.GatheredParameters(parameter):
                tensor = parameter.data.clone() if is_master else None
        else:
            tensor = parameter.data
        if is_master:
            assert tensor is not None
            yield export_name, tensor
        # Not kept while the next sharded module is gathered: a held tensor is a view of its module's whole buffer.
        del tensor
    if weight_format == "hf" and include_skipped:
        # Checkpoint state the model loaded with and no optimizer changes (Gemma 4's per-layer ``layer_scalar``): a
        # weights-only checkpoint without it would serve its default instead. The weight sync leaves it out.
        buffers = [
            (export_name, buffer)
            for name, buffer in _persistent_buffers(model)
            if (export_name := hf_export_parameter_name(name)) is not None
        ]
        buffer_names = _hf_checkpoint_names(model, [export_name for export_name, _ in buffers])
        if is_master:
            for export_name, buffer in buffers:
                yield buffer_names.get(export_name, export_name), buffer


def _persistent_buffers(model: nn.Module) -> Iterator[tuple[str, torch.Tensor]]:
    """The buffers ``model.state_dict()`` holds, by name."""
    for name, buffer in model.named_buffers():
        module_name, _, buffer_name = name.rpartition(".")
        if buffer_name not in model.get_submodule(module_name)._non_persistent_buffers_set:
            yield name, buffer


@maybe_cleanup_broadcast_export
def iter_model_weights(
    model: nn.Module,
    weight_format: WeightFormat,
    *,
    is_master: bool,
    is_zero3: bool,
    include_skipped: bool = False,
    checkpoint_dir: str | None = None,
) -> WeightIterator:
    """Yield model weights on ``is_master``; every rank must iterate in lockstep for the gathers.

    Models without a family contract stream ``named_parameters()``: unchanged for
    ``"vllm"`` (direct copy), and in the checkpoint's layout for ``"hf"`` (see
    :func:`hf_sync_name_map`, which uses ``checkpoint_dir`` when given). Their held
    parameters (``moe/dense_shard.py``'s node shards) come whole, as the unsharded
    model's, and ``include_skipped`` adds the persistent buffers.

    ``include_skipped=True`` exports the unmerged PEFT base for a weights-only checkpoint.
    Other full-weight streams refuse trainable LoRA adapters; synchronize those with ``weight_format="lora"``.
    For checkpoint streams, coordinated sidecar failures raise only on the writer;
    peers terminate before any further gathers. The checkpoint caller must propagate
    the writer's status collectively after draining the stream. Ordinary export or
    collective failures still raise locally and require caller-owned group abort.
    """
    if weight_format not in ("hf", "vllm", "lora"):
        raise ValueError(f"weight_format must be 'hf', 'vllm', or 'lora'; got {weight_format!r}")
    if include_skipped and weight_format != "hf":
        raise ValueError("include_skipped is only supported for weight_format='hf'")
    if weight_format != "lora" and not include_skipped:
        validate_full_weight_sync_source(model, weight_format)
    maybe_bind_broadcast_trainer_inventory(model, is_master=is_master, is_zero3=is_zero3)
    if weight_format == "lora":
        yield from iter_lora_weights(model, is_master=is_master, is_zero3=is_zero3)
        maybe_complete_broadcast_trainer_inventory(model, is_master=is_master)
        return

    contract = weight_export_contract(model)
    builder = getattr(contract, weight_format) if contract is not None else None
    if builder is not None:
        if is_zero3:
            raise NotImplementedError(f"weight_format={weight_format!r} does not support ZeRO-3")
        iterator = builder(_family_model_for_export(model))
        try:
            yield from (iterator(include_skipped=True) if weight_format == "hf" and include_skipped else iterator())
        except CollectiveWeightExportError:
            if is_master or not include_skipped:
                raise
            # The failure was shared before/after all live gathers. Let checkpoint
            # peers reach the caller's shared writer-status barrier.
            return
        maybe_complete_broadcast_trainer_inventory(model, is_master=is_master)
        return

    if weight_format == "vllm" and contract is not None:
        raise ValueError("this model does not provide direct vLLM weight export")
    yield from _iter_generic_weights(
        model,
        weight_format,
        is_master=is_master,
        is_zero3=is_zero3,
        include_skipped=include_skipped,
        checkpoint_dir=checkpoint_dir,
    )
    maybe_complete_broadcast_trainer_inventory(model, is_master=is_master)
