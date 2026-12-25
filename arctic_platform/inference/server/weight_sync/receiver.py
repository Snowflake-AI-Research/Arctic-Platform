"""WeightSyncExtension — vLLM worker extension for receiving weights.

Registered via ``--worker-extension-cls arctic_platform.inference.server.weight_sync.WeightSyncExtension``

Provides two entry points:
  1. ``sync_weights()``      — for the main (base) model.
  2. ``sync_spec_weights()`` — for the spec (drafter) model.

Each lazily creates / reuses a persistent ``NCCLEngine`` and receives
weight tensors via NCCL.  Loading strategies for the base model:
  - **direct_zero_copy** (BF16, TP=1): receive straight into parameter views
  - **direct** (BF16, TP=1, fallback): bucket receive + copy into param views
  - **fp8**: bucket receive + FP8 in-place quantization
  - **batched**: bucket receive + model.load_weights for TP slicing

Spec (drafter) weight sync defaults to the **hotswap** strategy (continue
serving while syncing) because the drafter model is small enough that sync
completes quickly, and updating spec weights never affects the base model's
output correctness — at worst, speculative acceptance rate degrades
transiently.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable

import torch

from arctic_platform.common.peft import normalize_lora_peft_config
from arctic_platform.common.weight_checksum import tensor_l2_sq as _tensor_l2_sq
from arctic_platform.debug.weight_sync import maybe_admit_broadcast_receiver
from arctic_platform.debug.weight_sync import maybe_bind_broadcast_loader
from arctic_platform.debug.weight_sync import maybe_bind_fp8_updater
from arctic_platform.debug.weight_sync import maybe_broadcast_receiver_result
from arctic_platform.debug.weight_sync import maybe_current_broadcast_verifier
from arctic_platform.debug.weight_sync import maybe_lora_built_receiver_result
from arctic_platform.debug.weight_sync import maybe_observe_broadcast_load
from arctic_platform.debug.weight_sync import maybe_observe_broadcast_tensor
from arctic_platform.debug.weight_sync import maybe_observe_fp8_tensor
from arctic_platform.debug.weight_sync import maybe_observe_fused_expert_loras
from arctic_platform.debug.weight_sync import maybe_observe_lora_build
from arctic_platform.debug.weight_sync import maybe_record_built_lora_factors
from arctic_platform.debug.weight_sync import maybe_record_lora_remapping
from arctic_platform.inference.server import engine_step_profile
from arctic_platform.inference.utils import require_supported_vllm_version

logger = logging.getLogger(__name__)


def _omitted_tower_matcher(model) -> Callable[[str], bool] | None:
    if not isinstance(model, torch.nn.Module):
        return None
    try:
        from vllm.model_executor.models.utils import StageMissingLayer
    except ImportError:
        return None

    prefixes = tuple(
        name + "."
        for name, module in model.named_modules()
        if name and isinstance(module, StageMissingLayer)
        and module.stage_name.endswith("_tower")
    )
    if not prefixes:
        return None

    from arctic_platform.inference.server.weight_sync.utils import _is_lora_adapter_name

    mapper = getattr(model, "hf_to_vllm_mapper", None)
    map_name = getattr(mapper, "map_name", None) or getattr(mapper, "_map_name", None)

    def is_omitted(name: str) -> bool:
        if _is_lora_adapter_name(name):
            return False
        if name.startswith(prefixes):
            return True
        mapped = map_name(name) if callable(map_name) else None
        return isinstance(mapped, str) and mapped.startswith(prefixes)

    return is_omitted


def _ignore_omitted_weight(name, tensor) -> None:
    pass


def maybe_record_omitted_weight(verifier, name, tensor) -> None:
    with maybe_observe_broadcast_tensor(verifier, _ignore_omitted_weight, name, tensor):
        pass
    if verifier is not None:
        verifier.received[name]["omitted_tower"] = True


def _weight_sync_names_are_strict() -> bool:
    return os.environ.get("ARCTIC_WEIGHT_SYNC_STRICT_NAMES", "1") != "0"


def _w13_interleaved(w13_layout: str | None) -> bool:
    """Whether a sync's fused ``experts.w13_weight`` rows are the checkpoint's interleaved gate/up, as its sender says.

    ``"halves"`` is vLLM's [gate | up]; ``None`` says nothing, which the expert loader takes as [gate | up] and an
    MXFP8 parameter without a loader refuses. Inkling 2's loader takes a w13 as its own interleaved form unless the
    sender says ``"halves"``; elsewhere ``model.llm.*`` names default to interleaved unless the sender says otherwise.
    """
    if w13_layout not in (None, "halves", "interleaved"):
        raise ValueError(f"w13_layout must be 'interleaved', 'halves' or None; got {w13_layout!r}")
    return w13_layout == "interleaved"


def _loads_through_inkling2(model) -> bool:
    """Whether *model* is vLLM's Inkling 2, whose own loader takes only a whole checkpoint: every receive into it goes
    through the batched path's ``Inkling2SyncLoader``, whatever the sampler's quantization or the wire format."""
    if type(model).__name__ != "Inkling2ForConditionalGeneration":
        return False
    from arctic_platform.inference.server.weight_sync.inkling2 import is_inkling2_model

    return is_inkling2_model(model)


def _form_name(dtype) -> str:
    """How a refusal names a received expert tensor's form: ``bf16 (bfloat16)``, ``mxfp8 (float8_e4m3fn)``, ..."""
    name = str(dtype).removeprefix("torch.")
    short = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32", "float8_e4m3fn": "mxfp8", "uint8": "mxfp8 scale"}
    return f"{short[name]} ({name})" if name in short else name


def _rank_holds_part_of_the_model(extension) -> bool:
    """Whether vLLM places some of this model's parameters only on other ranks of the replica.

    Expert parallelism leaves experts another rank owns, and pipeline parallelism leaves layers another stage owns,
    out of ``model.load_weights`` on this rank. Under tensor parallelism alone every rank holds a shard of every
    parameter, so a source with no destination is a dropped tensor.
    """
    parallel = getattr(extension, "parallel_config", None)
    expert_parallel = bool(getattr(parallel, "enable_expert_parallel", False))
    return expert_parallel or getattr(parallel, "pipeline_parallel_size", 1) > 1


def _model_parameter_l2(
    model,
    device,
    loaded_destinations: set[str] | None = None,
    *,
    collect: bool = False,
) -> tuple[
    float,
    float | None,
    dict[str, float] | None,
    dict[str, float] | None,
]:
    """Measure the full model and an optional unique destination subset."""
    full_l2_sq = torch.zeros((), dtype=torch.float64, device=device)
    loaded_l2_sq = (
        torch.zeros((), dtype=torch.float64, device=device)
        if loaded_destinations is not None
        else None
    )
    names: list[str] = []
    values: list[torch.Tensor] = []
    found: set[str] = set()

    for name, parameter in model.named_parameters():
        value = _tensor_l2_sq(parameter)
        full_l2_sq.add_(value)
        if collect:
            names.append(name)
            values.append(value)
        if loaded_destinations is not None and name in loaded_destinations:
            loaded_l2_sq.add_(value)
            found.add(name)

    if loaded_destinations is not None:
        found.update(name for name, _ in model.named_buffers() if name in loaded_destinations)
    missing = loaded_destinations - found if loaded_destinations is not None else set()
    if missing:
        sample = sorted(missing)[:8]
        raise RuntimeError(
            f"Weight sync resolved destination names that are not model parameters or registered buffers: {sample}"
        )

    param_l2 = None
    loaded_param_l2 = None
    if collect:
        param_l2 = dict(
            zip(names, torch.stack(values).tolist() if values else [])
        )
        if loaded_destinations is not None:
            loaded_param_l2 = {
                name: value
                for name, value in param_l2.items()
                if name in loaded_destinations
            }
    return (
        full_l2_sq.item(),
        loaded_l2_sq.item() if loaded_l2_sq is not None else None,
        param_l2,
        loaded_param_l2,
    )


def _canonicalize_fused_moe_destination(name: str, param_names: set[str]) -> str:
    """Map FusedMoE wire / load_weights names onto runtime Parameter names.

    vLLM MiniMax (and Qwen MoE) store experts at ``experts.routed_experts.w13_weight``,
    but ``model.load_weights`` reports ``experts.w13_weight``. Destination
    validation compares against ``named_parameters()`` and would otherwise fail.
    """
    if name in param_names:
        return name
    for short, long in (
        (".experts.w13_weight", ".experts.routed_experts.w13_weight"),
        (".experts.w2_weight", ".experts.routed_experts.w2_weight"),
    ):
        if short in name:
            alt = name.replace(short, long, 1)
            if alt in param_names:
                return alt
    return name


def _canonicalize_destinations(
    destinations: list[str], param_names: set[str]
) -> list[str]:
    return sorted(
        {
            _canonicalize_fused_moe_destination(name, param_names)
            for name in destinations
        }
    )


def _shard_duplicating_mappers(model) -> list:
    """Every ``hf_to_vllm_mapper`` in ``model`` that loads one source into several shards.

    vLLM marks those with a list of shard ids (Gemma 4 ``attention_k_eq_v`` loads K into K and V). Inner models
    apply their own mapper inside ``load_weights``, so the root's alone is not enough.
    """
    seen: set[int] = set()
    mappers = []
    for _, module in model.named_modules():
        mapper = getattr(module, "hf_to_vllm_mapper", None)
        if mapper is None or id(mapper) in seen:
            continue
        seen.add(id(mapper))
        stacked = getattr(mapper, "orig_to_new_stacked", None) or {}
        if any(isinstance(shard_ids, list) for _, shard_ids in stacked.values()):
            mappers.append(mapper)
    return mappers


def _value_transformed_sources(
    model, source_to_destinations: dict[str, list[str]], source_norms: dict
) -> list[str]:
    """Sources the loader stored transformed, which the post-load norm check cannot compare.

    vLLM's Mamba-2 loader stores ``A = -exp(A_log)`` for the ``A_log`` it receives, so the parameter's
    norm no longer equals the sent tensor's although the load is right. A source that alone fills a
    parameter of its own size whose norm then differs is such a load; it is left out of both sides of
    the check (and logged), while a dropped or misrouted tensor still shows.
    """
    writers: dict[str, list[str]] = {}
    for name, destinations in source_to_destinations.items():
        for destination in destinations:
            writers.setdefault(destination, []).append(name)
    params = dict(model.named_parameters())
    transformed = []
    for name, destinations in source_to_destinations.items():
        if name not in source_norms or len(destinations) != 1 or len(writers[destinations[0]]) != 1:
            continue
        param = params.get(destinations[0])
        source_l2_sq, copies, numel = source_norms[name]
        if param is None or copies != 1 or param.numel() != numel:
            continue
        loaded_l2_sq = _tensor_l2_sq(param.detach())
        if not torch.isclose(loaded_l2_sq, source_l2_sq.to(loaded_l2_sq.device), rtol=5e-2, atol=1e-6):
            transformed.append(name)
    if transformed:
        logger.info(
            "Weight sync: %d source tensor(s) are stored transformed (e.g. %s -> %s) and are left out of "
            "the post-load norm check",
            len(transformed),
            transformed[0],
            source_to_destinations[transformed[0]][0],
        )
    return transformed


def _loaded_copies(mappers: list, name: str) -> int:
    copies = 1
    for mapper in mappers:
        copies *= max(1, sum(1 for _ in mapper.apply([(name, torch.empty(0))])))
    return copies


def _loaded_destination_names(
    source_to_destinations: dict[str, list[str]],
) -> set[str]:
    return {
        destination
        for destinations in source_to_destinations.values()
        for destination in destinations
    }


def _split_glm53_indexer_weight(model, name: str, tensor: torch.Tensor):
    """Expand a fused wire weight when vLLM stores the two indexer projections separately."""
    suffix = ".indexer.wk_weights_proj.weight"
    if not name.endswith(suffix):
        return None

    from arctic_platform.inference.server.weight_sync.utils import _canonical_name
    from vllm.models.glm5next.common.attention import Indexer

    source = _canonical_name(name)
    mapper = getattr(model, "hf_to_vllm_mapper", None)
    map_name = getattr(mapper, "map_name", None) or getattr(mapper, "_map_name", None)
    mapped = map_name(source) if callable(map_name) else source
    if not isinstance(mapped, str) or not mapped.endswith(suffix):
        return None
    try:
        indexer = model.get_submodule(mapped.removesuffix(".wk_weights_proj.weight"))
    except AttributeError:
        return None
    if not isinstance(indexer, Indexer):
        return None
    fused = getattr(indexer, "wk_weights_proj", None)
    wk = getattr(getattr(indexer, "wk", None), "weight", None)
    gate = getattr(getattr(indexer, "weights_proj", None), "weight", None)
    if (isinstance(getattr(fused, "weight", None), torch.nn.Parameter)
            or not isinstance(wk, torch.nn.Parameter) or not isinstance(gate, torch.nn.Parameter)):
        return None
    if wk.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        return None
    expected = (wk.shape[0] + gate.shape[0], *wk.shape[1:])
    if tuple(gate.shape[1:]) != tuple(wk.shape[1:]) or tuple(tensor.shape) != expected:
        raise ValueError(f"{name}: expected fused indexer shape {expected}, got {tuple(tensor.shape)}")
    parameter_names = {id(param): key for key, param in model.named_parameters()}
    if id(wk) not in parameter_names or id(gate) not in parameter_names:
        return None
    wk_weight, gate_weight = tensor.split((wk.shape[0], gate.shape[0]), dim=0)
    base = source.removesuffix("wk_weights_proj.weight")
    weights = [(base + "wk.weight", wk_weight), (base + "weights_proj.weight", gate_weight)]
    return weights, {parameter_names[id(wk)], parameter_names[id(gate)]}


def _load_sync_weight(model, name: str, tensor: torch.Tensor):
    split = _split_glm53_indexer_weight(model, name, tensor)
    loaded = model.load_weights(split[0] if split is not None else [(name, tensor)])
    if split is not None:
        destinations = {loaded} if isinstance(loaded, str) else set(loaded or ())
        if not split[1].issubset(destinations):
            raise RuntimeError(f"{name}: indexer loader omitted destinations {sorted(split[1] - destinations)}")
    return loaded


def _served_lm_module_prefix(model) -> str:
    """Prefix under which ``model`` registers its decoder layers: ``model.`` for
    dense LMs, ``language_model.model.`` for multimodal wrappers (e.g.
    ``Qwen3_5MoeForConditionalGeneration``)."""
    if model is None:
        return "model."
    try:
        for name, _ in model.named_modules():
            i = name.find("layers.")
            if i > 0 and name[:i].endswith("model."):
                return name[:i]
    except Exception:
        pass
    return "model."


def _remap_lora_key(name: str, served_prefix: str) -> str:
    """Normalize one synced LoRA key to the served model's modules: strip
    DeepSpeed AC wraps, then remap the trainer LM root to ``served_prefix``.

    Dense PEFT emits ``base_model.model.model.layers.…``. Multimodal / MoE
    trainers (e.g. Qwen3.6) often wrap a nest and emit
    ``base_model.model.model.language_model.layers.…``. Served wrappers use
    ``language_model.model.layers.…``, so both trainer roots must map onto
    ``served_prefix``; matching ``model.`` before ``model.language_model.``
    would double the nest and bind the adapter to zero modules (silent no-op).
    No-op for dense LMs (``served_prefix`` is ``model.``).
    """
    name = name.replace("._checkpoint_wrapped_module", "")
    if served_prefix == "model.":
        return name
    head = "base_model.model." if name.startswith("base_model.model.") else ""
    body = name[len(head):]
    # Longer trainer root first so ``model.language_model.`` is not
    # partially rewritten via the ``model.`` branch.
    for trainer_root in ("model.language_model.", "model."):
        if body.startswith(trainer_root):
            body = served_prefix + body[len(trainer_root):]
            break
    return head + body


_FUSED_EXPERT_PROJS = ("w1", "w2", "w3")


def _pack_fused_expert_loras(lora_model) -> int:
    """Collapse stacked ``experts.w{1,2,3}`` into one ``pack_moe_stacked`` entry.

    Trainer broadcasts one 3-D tensor per projection instead of one 2-D
    tensor per expert. ``add_adapter`` then finds the packed ``...experts``
    key and skips the per-expert ``pack_moe`` expansion.
    """
    from vllm.lora.lora_weights import PackedLoRALayerWeights

    grouped: dict[str, dict[str, tuple[str, object]]] = {}
    for name, lora in lora_model.loras.items():
        for proj in _FUSED_EXPERT_PROJS:
            suffix = f".experts.{proj}"
            if name.endswith(suffix):
                experts_mod = name[: -len(f".{proj}")]
            elif name == f"experts.{proj}":
                experts_mod = "experts"
            else:
                continue
            grouped.setdefault(experts_mod, {})[proj] = (name, lora)
            break

    packed = 0
    for experts_mod, parts in grouped.items():
        missing = [p for p in _FUSED_EXPERT_PROJS if p not in parts]
        if missing:
            have = sorted(parts)
            raise RuntimeError(
                "Fused expert LoRA for "
                f"{experts_mod!r} is missing {missing}; have {have}"
            )
        lora_model.loras[experts_mod] = PackedLoRALayerWeights.pack_moe_stacked(
            [parts[p][1] for p in _FUSED_EXPERT_PROJS],
            experts_mod,
        )
        for proj in _FUSED_EXPERT_PROJS:
            lora_model.loras.pop(parts[proj][0], None)
        packed += 1
    return packed


def _build_lora_model(
    lora_int_id: int,
    tensors: "dict[str, torch.Tensor]",
    lora_config: dict,
    device: torch.device,
    dtype,
    model=None,
):
    """Build a vLLM ``LoRAModel`` from received adapter tensors + a small config.

    ``lora_config`` is validated before weight transfer begins.

    MoE: tag ``is_3d_lora_weight`` only for PEFT 3D gate_up/down keys; leave
    False for stacked ``experts.w{1,2,3}`` (``pack_moe_stacked``) and for
    per-expert 2D ``gate_proj|down_proj|up_proj`` (``pack_moe``).
    """
    from vllm.lora.lora_model import LoRAModel
    from vllm.lora.peft_helper import PEFTHelper

    # Central point for all LoRA key rewriting: strip AC wraps and remap the LM
    # root to the served model's namespace (see ``_remap_lora_key``).
    prefix = _served_lm_module_prefix(model)
    maybe_record_lora_remapping(tensors, prefix, _remap_lora_key)
    tensors = {
        _remap_lora_key(name, prefix): tensor for name, tensor in tensors.items()
    }

    # Dropout affects training only. target_parameters is represented by the
    # received tensor names and vLLM's mixed-MoE LoRA mode, not PEFTHelper.
    peft_helper = PEFTHelper.from_dict(
        {
            "peft_type": lora_config["peft_type"],
            "task_type": lora_config["task_type"],
            "r": lora_config["r"],
            "lora_alpha": lora_config["lora_alpha"],
            "bias": lora_config["bias"],
            "target_modules": lora_config["target_modules"],
        }
    )
    # Unstacked mapper keeps PEFT names (q_a_proj, …) for PackedLoRA packing.
    # vLLM 0.29 renamed get_unstacked_mapper to get_rename_mapper.
    weights_mapper = None
    if model is not None:
        hf_to_vllm_mapper = getattr(model, "hf_to_vllm_mapper", None)
        if hf_to_vllm_mapper is not None:
            weights_mapper = hf_to_vllm_mapper.get_rename_mapper()
    lora_skip_prefixes = (
        getattr(model, "lora_skip_prefixes", None) if model is not None else None
    )
    lora_model = LoRAModel.from_lora_tensors(
        lora_model_id=lora_int_id,
        tensors=tensors,
        peft_helper=peft_helper,
        device=str(device),
        dtype=dtype,
        weights_mapper=weights_mapper,
        skip_prefixes=lora_skip_prefixes,
    )
    maybe_record_built_lora_factors(lora_model, weights_mapper, lora_skip_prefixes)
    with maybe_observe_fused_expert_loras(lora_model):
        packed_layers = _pack_fused_expert_loras(lora_model)
    if packed_layers:
        logger.info(
            "Packed %d fused expert LoRA layer(s) via pack_moe_stacked",
            packed_layers,
        )
    if is_3d_lora_weight(tensors):
        lora_model.is_3d_lora_weight = True
    return lora_model


def is_3d_lora_weight(names) -> bool:
    """Whether adapter tensor ``names`` are PEFT 3D MoE ones, for ``LoRARequest.is_3d_lora_weight``.

    3D only for single-nest experts.base_layer (not ParamWrapper nests / 2D).
    """
    names = list(names)
    has_double_base_nest = any(".base_layer.base_layer." in name for name in names)
    has_3d_gate_up = any(".experts.base_layer." in name for name in names)
    has_per_expert_2d = any(
        (".experts." in name)
        and any(f".{p}." in name for p in ("gate_proj", "down_proj", "up_proj"))
        for name in names
    )
    return has_3d_gate_up and not has_double_base_nest and not has_per_expert_2d


def _unbound_lora_modules(adapter_manager, lora_model) -> list[str]:
    """Modules of ``lora_model`` that no served LoRA layer of ``adapter_manager`` reads."""
    if not lora_model.loras:
        return []
    return sorted(set(lora_model.loras) - set(adapter_manager.modules))


def _experts_without_lora(model) -> list[tuple[str, str]]:
    """``(module, expert precision)`` for each served MoE whose experts set ``supports_lora`` False."""
    found = []
    for name, module in model.named_modules() if model is not None else ():
        experts = getattr(module, "experts", None)
        if isinstance(experts, torch.nn.Module) and getattr(experts, "supports_lora", True) is False:
            if hasattr(experts, "nvfp4"):
                precision = "NVFP4" if experts.nvfp4 else "MXFP8"
            else:
                weight = getattr(experts, "w13_weight", None)
                precision = str(getattr(weight, "dtype", "unknown")).removeprefix("torch.")
            found.append((name, precision))
    return found


def _install_lora_adapter(adapter_manager, lora_model, lora_int_id: int) -> tuple[bool, bool]:
    """Register and activate one adapter, failing if vLLM rejects either step."""
    added = bool(adapter_manager.add_adapter(lora_model))
    if not added:
        raise RuntimeError(
            f"vLLM failed to add synced LoRA adapter id {lora_int_id}"
        )
    activated = bool(adapter_manager.activate_adapter(lora_int_id))
    if not activated:
        raise RuntimeError(
            f"vLLM failed to activate synced LoRA adapter id {lora_int_id}"
        )
    return added, activated


def _refuse_synced_host_resident_params(model) -> None:
    """Fail the sync if it wrote a parameter semi_p keeps out of its CRIU image.

    semi_p's ``host_weights`` moves large pinned host parameters (DeepSeek-V4.1's
    Engram tables) into mappings it empties at the dump and refills from the
    dump-time weight set at every restore, and tags each with
    ``_semip_verify_unchanged``, which raises if the parameter's storage or
    contents changed since it was moved.  Updating those tables by weight sync
    is not supported; ``SEMIP_THIN_PINNED_PARAMS=0`` leaves them where vLLM put
    them.  Costs one checksum of each tagged parameter (a GPU read over PCIe,
    about 0.5 s for DeepSeek's 23.6 GiB per rank) and nothing on other models.
    """
    for _, param in model.named_parameters():
        verify = getattr(param, "_semip_verify_unchanged", None)
        if verify is not None:
            verify()


def _refresh_cached_weight_copies(model) -> int:
    """Refresh GLM's cached convolution and indexer weights in place after sync."""
    _refuse_synced_host_resident_params(model)
    refreshed = 0
    with torch.inference_mode():
        for module in model.modules():
            merged = getattr(module, "_merged_conv_weight", None)
            if merged is not None:
                convs = (module.q_conv1d, module.k_conv1d, module.v_conv1d)
                merged.copy_(torch.cat([c.weight.view(c.weight.size(0), c.weight.size(2)) for c in convs]))
                refreshed += 1
            head_gate = getattr(module, "_wp_fp32", None)
            if head_gate is not None:
                head_gate.copy_(module.wk_weights_proj.weight[module.head_dim :].t())
                refreshed += 1
            fused = getattr(module, "wk_weights_proj", None)
            refresh = getattr(module, "refresh_derived_weights", None)
            if getattr(fused, "_gate_weight_fp32", None) is not None and callable(refresh):
                refresh()
                refreshed += 1
    return refreshed


class _RecordingViews(dict):
    """Parameter views that report each name looked up, for a receive that names nothing it wrote."""

    def __init__(self, views: dict[str, torch.Tensor], on_get):
        super().__init__(views)
        self._on_get = on_get

    def get(self, key, default=None):
        view = super().get(key, default)
        if view is not None:
            self._on_get(key)
        return view


class _ExpertKernelLayouts:
    """Redo the kernel layout vLLM gives routed-expert weights after loading, for the layers a sync rewrote.

    Some MoE backends re-lay out ``w13_weight`` / ``w2_weight`` in place after loading and keep their checkpoint
    shapes (vLLM 0.35 ``convert_to_unquantized_kernel_format``: FlashInfer TRT-LLM shuffles rows into its block
    layout, FlashInfer CUTLASS swaps the halves of ``w13``, FlashInfer CuTe-DSL interleaves them, AITER shuffles).
    A sync writes checkpoint-layout bytes into that storage, which the kernel then reads as scrambled experts; a
    sum of squares cannot tell. On a clean exit, each layer the sync wrote reruns its own
    ``process_weights_after_loading``, which converts in place, so captured CUDA graphs keep their addresses. That
    is only right once the sync rewrote every local expert of both weights: converting rows still in kernel layout
    would permute them twice. A layer on a backend whose layout the receiver cannot redo fails the sync, and a layer
    placed by EPLB is refused before anything is written (:meth:`refuse_eplb`).

    Loads through the experts' ``weight_loader`` are tracked; report whole-parameter writes with :meth:`wrote`::

        with _ExpertKernelLayouts(model, device) as layouts:
            view.copy_(tensor)
            layouts.wrote(parameter_name)

    With ``deferred=True`` a clean exit only checks what the sync wrote, and :meth:`redo` converts it later, so a
    weight-sync verifier can compare the checkpoint-layout bytes the loaders wrote first.
    """

    # Backend enum names, from vLLM 0.35 ``convert_to_unquantized_kernel_format`` and the FP8 experts'
    # ``prepare_fp8_weights``.
    _KEPT = frozenset({"TRITON", "BATCHED_TRITON", "XPU"})
    _REDONE = frozenset({"FLASHINFER_TRTLLM", "FLASHINFER_CUTLASS", "FLASHINFER_CUTEDSL", "AITER"})
    _FP8_RELAID = frozenset(
        {
            "FLASHINFER_TRTLLM", "FLASHINFER_CUTLASS", "FLASHINFER_MOE_EP_CUTEDSL", "MARLIN", "HUMMING", "AITER",
            "AITER_MXFP8", "CPU", "CPU_W8A8",
        }
    )

    def __init__(self, model, device, *, deferred: bool = False):
        self._device = torch.device(device)
        self._deferred = deferred
        self._layers: list[dict] = []
        self._by_name: dict[str, tuple[dict, str]] = {}
        self._written: list[dict] = []
        self.relaid_out = 0
        if not isinstance(model, torch.nn.Module):
            return
        for name, module in model.named_modules():
            backend = self._relaid_backend(module)
            if backend is not None:
                self._layers.append(
                    dict(name=name, module=module, backend=backend, experts={}, whole=set(), loaders={}, own=None)
                )
        if not self._layers:
            return
        by_param = {
            id(getattr(layer["module"], key)): (layer, key)
            for layer in self._layers
            for key in ("w13_weight", "w2_weight")
        }
        for name, param in model.named_parameters():
            if id(param) in by_param:
                self._by_name[name] = by_param[id(param)]

    @classmethod
    def _relaid_backend(cls, module) -> str | None:
        """The backend name if vLLM re-lays out *module*'s expert weights after loading, else ``None``."""
        if not (
            hasattr(module, "w13_weight")
            and hasattr(module, "w2_weight")
            and hasattr(module, "_map_global_expert_id_to_local_expert_id")
            and callable(getattr(module, "weight_loader", None))
        ):
            return None
        method = getattr(module, "quant_method", None)
        method = getattr(method, "old_quant_method", method)  # vLLM's LoRA wrapper keeps the real method here
        unquantized = getattr(method, "unquantized_backend", None)
        if unquantized is not None:
            return None if unquantized.name in cls._KEPT else unquantized.name
        fp8 = getattr(method, "fp8_backend", None)
        if fp8 is not None and fp8.name in cls._FP8_RELAID:
            return f"FP8 {fp8.name}"
        return None

    def _tracking_loader(self, layer: dict, loader):
        module = layer["module"]

        def weight_loader(param, loaded_weight, weight_name, shard_id, expert_id, *args, **kwargs):
            result = loader(param, loaded_weight, weight_name, shard_id, expert_id, *args, **kwargs)
            key = "w13_weight" if param is module.w13_weight else "w2_weight" if param is module.w2_weight else None
            local = module._map_global_expert_id_to_local_expert_id(expert_id)
            if key is not None and result is not False and local != -1:
                layer["experts"].setdefault((key, shard_id), set()).add(local)
            return result

        return weight_loader

    @staticmethod
    def _eplb_slots(module) -> int | None:
        """The redundant expert slots of *module* if EPLB places its experts, else ``None``."""
        config = getattr(module, "moe_config", None)
        physical = getattr(config, "num_experts", None)
        logical = getattr(config, "num_logical_experts", None)
        redundant = physical - logical if isinstance(physical, int) and isinstance(logical, int) else 0
        if redundant or getattr(getattr(config, "moe_parallel_config", None), "enable_eplb", False) is True:
            return redundant
        return None

    def refuse_eplb(self) -> None:
        """Fail, before anything is written, if EPLB places the experts of a layer whose layout must be redone.

        vLLM sizes ``w13_weight`` / ``w2_weight`` by physical slots, replicas included, and EPLB moves logical experts
        between slots at runtime. A sync places checkpoint experts by their initial slots, so it cannot rewrite every
        local slot, and redoing the layout of the rest would permute them twice.
        """
        placed = [(layer, slots) for layer in self._layers if (slots := self._eplb_slots(layer["module"])) is not None]
        if placed:
            layer, slots = placed[0]
            raise RuntimeError(
                f"Weight sync does not support EPLB on routed-expert layers whose kernel layout it must redo: "
                f"{len(placed)} layer(s), e.g. {layer['name']} ({layer['backend']}, {slots} redundant expert slot(s)). "
                "A sync places checkpoint experts by their initial slots, not where EPLB replicated or moved them. "
                "Nothing was written; start the engine without EPLB."
            )

    def __enter__(self) -> _ExpertKernelLayouts:
        self.refuse_eplb()
        for layer in self._layers:
            module = layer["module"]
            loader = module.weight_loader
            tracking = self._tracking_loader(layer, loader)
            for name, param in module.named_parameters(recurse=False):
                if getattr(param, "weight_loader", None) == loader:
                    layer["loaders"][name] = param.weight_loader
                    param.weight_loader = tracking
            layer["own"] = module.__dict__.get("weight_loader")
            module.weight_loader = tracking
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        for layer in self._layers:
            module = layer["module"]
            for name, loader in layer["loaders"].items():
                getattr(module, name).weight_loader = loader
            if layer["own"] is None:
                del module.weight_loader
            else:
                module.weight_loader = layer["own"]
        if exc_type is None:
            self._finish()
        return False

    def wrote(self, name: str | None) -> None:
        """Record that a sync overwrote the whole parameter *name* in checkpoint layout."""
        hit = self._by_name.get(name)
        if hit is not None:
            layer, key = hit
            layer["whole"].add(key)

    def recording(self, views: dict[str, torch.Tensor], writer) -> dict[str, torch.Tensor]:
        """*views* reporting each lookup as a write to ``writer.get_destination(name)``."""
        if not self._layers:
            return views
        return _RecordingViews(views, lambda name: self.wrote(writer.get_destination(name)))

    def refuse(self, path: str) -> None:
        """Fail a load *path* that cannot track what it writes, if any expert layout needs redoing."""
        if self._layers:
            sample = ", ".join(f"{layer['name']} ({layer['backend']})" for layer in self._layers[:3])
            raise RuntimeError(
                f"{path} weight sync cannot redo the kernel layout vLLM gives {len(self._layers)} routed-expert "
                f"layer(s) after loading, e.g. {sample}; start the engine with moe_backend='triton'"
            )

    @staticmethod
    def _missing(layer: dict) -> list[str]:
        module = layer["module"]
        experts = module.w13_weight.shape[0]
        gated = getattr(getattr(module, "moe_config", None), "is_act_and_mul", True)
        missing = []
        for key, shards in (("w13_weight", ("w1", "w3") if gated else ("w1",)), ("w2_weight", ("w2",))):
            if key in layer["whole"]:
                continue
            for shard in shards:
                written = len(layer["experts"].get((key, shard), ()))
                if written < experts:
                    missing.append(f"{key} {shard} {written}/{experts}")
        return missing

    def _finish(self) -> None:
        written = [layer for layer in self._layers if layer["whole"] or layer["experts"]]
        refused = [layer for layer in written if layer["backend"] not in self._REDONE]
        if refused:
            sample = ", ".join(f"{layer['name']} ({layer['backend']})" for layer in refused[:3])
            raise RuntimeError(
                f"Weight sync wrote checkpoint-layout experts into {len(refused)} routed-expert layer(s) whose MoE "
                f"backend re-lays them out after loading, which the receiver cannot redo, e.g. {sample}; the "
                "inference model now serves scrambled experts. Start the engine with moe_backend='triton'."
            )
        partial = [(layer, missing) for layer in written if (missing := self._missing(layer))]
        if partial:
            sample = "; ".join(f"{layer['name']}: {', '.join(missing)}" for layer, missing in partial[:3])
            raise RuntimeError(
                f"Weight sync rewrote only some local experts of {len(partial)} routed-expert layer(s) whose kernel "
                f"layout it must redo, so it cannot convert them without permuting the rest twice: {sample}"
            )
        self._written = written
        if not self._deferred:
            self.redo()

    def redo(self) -> int:
        """Redo the kernel layout of the layers the sync wrote, once; returns how many."""
        written, self._written = self._written, []
        if written and self._device.type == "cuda":
            torch.cuda.synchronize(self._device)  # engines may write on their own streams
        for layer in written:
            self._redo(layer)
        self.relaid_out += len(written)
        if written:
            logger.info(
                "Redid the %s kernel layout of %d routed-expert layer(s) after weight sync",
                ", ".join(sorted({layer["backend"] for layer in written})),
                len(written),
            )
        return len(written)

    def _redo(self, layer: dict) -> None:
        module = layer["module"]
        addresses = (module.w13_weight.data_ptr(), module.w2_weight.data_ptr())
        samples = [
            (expert, module.w13_weight[expert].clone(), module.w2_weight[expert].clone())
            for expert in sorted({0, module.w13_weight.shape[0] - 1})
        ]
        with torch.no_grad():
            module.quant_method.process_weights_after_loading(module)
        if (module.w13_weight.data_ptr(), module.w2_weight.data_ptr()) != addresses:
            raise RuntimeError(
                f"Redoing the expert layout of {layer['name']} moved its weights; captured CUDA graphs still read "
                "the old storage"
            )
        self._check_layout(layer, samples)

    @staticmethod
    def _check_layout(layer: dict, samples: list) -> None:
        """Compare sampled experts, element by element, with vLLM's conversion of what the sync wrote."""
        from vllm.model_executor.layers.fused_moe.oracle.unquantized import convert_to_unquantized_kernel_format

        module = layer["module"]
        method = getattr(module.quant_method, "old_quant_method", module.quant_method)
        for expert, w13, w2 in samples:
            expected_w13, expected_w2 = convert_to_unquantized_kernel_format(
                method.unquantized_backend, module.moe_config, w13[None], w2[None]
            )
            if not (
                torch.equal(module.w13_weight[expert], expected_w13.reshape(w13.shape))
                and torch.equal(module.w2_weight[expert], expected_w2.reshape(w2.shape))
            ):
                raise RuntimeError(
                    f"Expert {expert} of {layer['name']} does not hold the {layer['backend']} kernel layout of the "
                    "weights the sync wrote"
                )


def _ensure_engine_process_vllm_patches() -> None:
    require_supported_vllm_version("WeightSyncExtension")

    from arctic_platform.inference.vllm.router_replay import (
        ensure_router_replay_vllm_patches,
    )
    from arctic_platform.inference.vllm.xgrammar_stop_mask import (
        ensure_xgrammar_stop_mask_fix,
    )

    ensure_router_replay_vllm_patches()
    ensure_xgrammar_stop_mask_fix()


_ensure_engine_process_vllm_patches()


def _memory_before(device) -> dict[str, int]:
    """Reset the peak counters and read this GPU's memory as a load starts (see ``_build_result``)."""
    torch.cuda.reset_peak_memory_stats(device)
    free, _ = torch.cuda.mem_get_info(device)
    return dict(
        allocated=torch.cuda.memory_allocated(device), reserved=torch.cuda.memory_reserved(device), free=free,
    )


class WeightSyncExtension:
    """vLLM worker extension for NCCL weight sync.

    Usage:
        --worker-extension-cls arctic_platform.inference.server.weight_sync.WeightSyncExtension
    """

    def _arl_cuda_sync(self) -> dict:
        torch.cuda.synchronize(self.device)
        return {"status": "ok"}

    # These never raise: one rank's exception would leave the other ranks' replies unread by collective_rpc.
    def start_engine_step_profile(self, start_step: int, num_steps: int) -> bool:
        try:
            return engine_step_profile.start(self, start_step, num_steps)
        except Exception:
            logger.warning("engine step profile: could not start the trace on rank %d", self.rank, exc_info=True)
            return False

    def take_engine_step_profile(self) -> dict[str, bytes] | None:
        try:
            return engine_step_profile.take(self)
        except Exception:
            logger.warning("engine step profile: could not collect trace files on rank %d", self.rank, exc_info=True)
            return {}

    def ack_engine_step_profile(self, names: list[str]) -> bool:
        try:
            engine_step_profile.ack(self, names)
            return True
        except Exception:
            logger.warning("engine step profile: could not remove acknowledged files on rank %d", self.rank,
                           exc_info=True)
            return False

    def cleanup_router_replay_shm(self) -> dict:
        return {
            "status": "unsupported",
            "reason": "vllm_0_23plus_uses_routed_experts_manager",
        }

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    def _get_or_create_engine(
        self,
        master_addr: str,
        master_port: int,
        bucket_size: int,
        reverse: bool,
        *,
        engine_attr: str,
        key_attr: str,
        label: str = "",
    ):
        """Return a (possibly cached) NCCLEngine for the given config.

        *engine_attr* / *key_attr* are the instance attribute names used
        to cache the engine and its key, allowing separate engines for
        base and spec models.
        """
        from vllm.distributed.parallel_state import get_world_group
        from arctic_platform.inference.server.weight_sync.engine import NCCLEngine

        tp_rank = get_world_group().rank
        my_port = master_port + tp_rank
        engine_key = (master_addr, my_port)

        engine = getattr(self, engine_attr, None)
        if engine is None or getattr(self, key_attr, None) != engine_key:
            if engine is not None:
                engine.destroy()
            logger.info(
                "Creating %sNCCLEngine rank=1 ws=2 port=%d tp_rank=%d bucket=%dMB",
                label, my_port, tp_rank, bucket_size // (1024 * 1024),
            )
            engine = NCCLEngine(
                master_addr=master_addr,
                master_port=my_port,
                rank=1,
                world_size=2,
                device=self.device,
                bucket_size=bucket_size,
                reverse=reverse,
            )
            setattr(self, engine_attr, engine)
            setattr(self, key_attr, engine_key)

        return engine

    def _build_result(self, start: float, mem_before: dict[str, int], path: str, loaded: int) -> dict:
        """Synchronize CUDA and return timing / memory metrics.

        Allocated and reserved bytes come from PyTorch's caching allocator; the device's free bytes also count
        memory outside it (CUDA context, NCCL, other processes). Free bytes at the peak are not sampled.
        """
        torch.cuda.synchronize(self.device)
        peak_mem = torch.cuda.max_memory_allocated(self.device)
        mem_after = torch.cuda.memory_allocated(self.device)
        free_after, total = torch.cuda.mem_get_info(self.device)
        elapsed = time.time() - start

        return {
            "status": "done",
            "params_loaded": loaded,
            "elapsed": elapsed,
            "update_path": path,
            "mem_before_bytes": mem_before["allocated"],
            "mem_peak_bytes": peak_mem,
            "mem_after_bytes": mem_after,
            "mem_extra_bytes": peak_mem - mem_before["allocated"],
            "mem_reserved_before_bytes": mem_before["reserved"],
            "mem_reserved_peak_bytes": torch.cuda.max_memory_reserved(self.device),
            "mem_reserved_after_bytes": torch.cuda.memory_reserved(self.device),
            "device_free_before_bytes": mem_before["free"],
            "device_free_after_bytes": free_after,
            "device_total_bytes": total,
        }

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def sync_weights(
        self,
        master_addr: str,
        master_port: int,
        rank_offset: int,
        world_size: int,
        bucket_size: int = 256 * 1024 * 1024,
        engine_only: bool = False,
        direct_mode: bool = False,
        reverse: bool = False,
        w13_layout: str | None = None,
    ) -> dict:
        """Receive weights via NCCL and load them into the model.

        On the first call, a persistent ``NCCLEngine`` is created (NCCL
        rendezvous blocks until the sender also creates its engine).
        Subsequent calls with the same config reuse the existing engine.

        If *engine_only* is True, only the NCCL rendezvous is performed.
        If *direct_mode* is True, per-weight send/recv is used (BF16 TP=1).
        ``w13_layout="interleaved"`` says the sender's fused ``experts.w13_weight`` rows are the checkpoint's
        interleaved gate/up, ``"halves"`` that they are vLLM's [gate | up] (see :func:`_w13_interleaved`). Unsaid,
        the expert loader takes a w13 as [gate | up], and an MXFP8 parameter without a loader refuses it.

        Every TP rank receives the full model, and ``recv_l2_sq`` is the sum of
        squares of the full tensors this rank received. The zero-copy path
        writes straight into (possibly padded) parameter views and does not
        name what it received, so it reports no ``recv_l2_sq``.
        """
        from vllm.distributed.parallel_state import (
            get_tensor_model_parallel_world_size,
        )

        _ExpertKernelLayouts(self.model_runner.model, self.device).refuse_eplb()
        engine = self._get_or_create_engine(
            master_addr, master_port, bucket_size, reverse,
            engine_attr="_ws_engine", key_attr="_ws_engine_key",
        )

        if engine_only:
            return {"status": "engine_ready", "rank": 1, "world_size": 2}

        start = time.time()
        model = self.model_runner.model
        mem_before = _memory_before(self.device)

        tp = get_tensor_model_parallel_world_size()
        self._sync_w13_interleaved = _w13_interleaved(w13_layout)
        self._sync_w13_halves = w13_layout == "halves"

        recv_l2_sq: float | None = None
        applied_source_l2_sq: float | None = None
        skipped_source_names: list[str] | None = None
        if _loads_through_inkling2(model):
            path = "batched"
            (
                loaded,
                recv_l2_sq,
                applied_source_l2_sq,
                _,
                skipped_source_names,
            ) = self._load_batched(model, engine)
        elif self.model_config.quantization:
            path = "fp8"
            loaded, recv_l2_sq = self._load_fp8(model, engine)
        elif tp == 1 and direct_mode:
            path = "direct_zero_copy"
            loaded = self._load_direct_zero_copy(model, engine)
        elif tp == 1:
            path = "direct"
            (
                loaded,
                recv_l2_sq,
                applied_source_l2_sq,
                _,
                skipped_source_names,
            ) = self._load_direct(model, engine)
        else:
            path = "batched"
            (
                loaded,
                recv_l2_sq,
                applied_source_l2_sq,
                _,
                skipped_source_names,
            ) = self._load_batched(model, engine)
        refreshed = _refresh_cached_weight_copies(model)

        result = self._build_result(start, mem_before, path, loaded)
        result["cached_weight_copies_refreshed"] = refreshed
        if recv_l2_sq is not None:
            result["recv_l2_sq"] = recv_l2_sq
        if applied_source_l2_sq is not None:
            result["applied_source_l2_sq"] = applied_source_l2_sq
            result["skipped_source_count"] = len(skipped_source_names or ())
        return result

    # ------------------------------------------------------------------
    # Loading strategies
    # ------------------------------------------------------------------

    def _load_fp8(self, model, engine, layouts=None, *, w13_interleaved: bool | None = None) -> tuple[int, float]:
        from arctic_platform.inference.server.weight_sync.utils import _FP8InplaceUpdater
        from arctic_platform.inference.server.weight_sync.utils import _is_lora_adapter_name

        if w13_interleaved is None:
            w13_interleaved = getattr(self, "_sync_w13_interleaved", False)
        # Only a receive whose sender names the layout passes it, so the updater keeps the base's arguments otherwise.
        if w13_interleaved:
            layout = {"w13_interleaved": True}
        elif getattr(self, "_sync_w13_halves", False):
            layout = {"w13_halves": True}
        else:
            layout = {}

        updater = _FP8InplaceUpdater(
            model,
            self.model_config.dtype,
            self.device,
            source_config=getattr(self.model_config, "hf_config", None),
            **layout,
        )
        verifier = maybe_current_broadcast_verifier()
        replay = maybe_bind_fp8_updater(
            verifier,
            updater,
            lambda: _FP8InplaceUpdater(
                model,
                self.model_config.dtype,
                self.device,
                source_config=getattr(self.model_config, "hf_config", None),
                **layout,
            ),
        )
        loaded = 0
        recv_l2_sq = torch.zeros((), dtype=torch.float64, device=self.device)
        is_omitted = _omitted_tower_matcher(model)
        received_dtypes: dict[str, torch.dtype] = {}
        with layouts or _ExpertKernelLayouts(model, self.device):
            for name, tensor in engine.receive_weights():
                recv_l2_sq.add_(_tensor_l2_sq(tensor))
                received_dtypes[name] = tensor.dtype
                if is_omitted is not None and is_omitted(name):
                    maybe_record_omitted_weight(verifier, name, tensor)
                    loaded += 1
                    del tensor
                    continue
                try:
                    with maybe_observe_fp8_tensor(verifier, updater, replay, name, tensor):
                        updater.feed(name, tensor)
                except Exception as exc:
                    raise RuntimeError(
                        f"FP8 weight sync failed for {name!r} with shape "
                        f"{tuple(tensor.shape)} and dtype {tensor.dtype}: {exc}"
                    ) from exc
                loaded += 1
                del tensor  # a rebuilt oversized tensor must not outlive its load
        unplaced = list(updater.unplaced)
        if unplaced:
            adapters = [name for name in unplaced if _is_lora_adapter_name(name)]
            sample = "\n".join(f"  - {n}" for n in unplaced[:10])
            more = f"\n  ... and {len(unplaced) - 10} more" if len(unplaced) > 10 else ""
            message = (
                f"Weight sync (_load_fp8) received {len(unplaced)}/{loaded} tensor(s) that reached no vLLM "
                f"parameter; the inference model keeps stale values for them.\n\nSample names:\n{sample}{more}"
            )
            if adapters:
                message += (
                    f"\n\n{len(adapters)} of them are LoRA adapter tensors, which have no full-weight destination: "
                    "vLLM serves adapters through its LoRA manager, which weight_format='lora' loads."
                )
            from arctic_platform.inference.server.weight_sync.utils import _MXFP8_EXPERT_LEAVES

            experts = [name for name in unplaced if name.removesuffix("_scale").endswith(_MXFP8_EXPERT_LEAVES)]
            if experts and getattr(getattr(updater, "_mxfp8_experts", None), "active", False):
                forms = sorted({_form_name(received_dtypes.get(name)) for name in experts})
                message += (
                    f"\n\nThis is an mxfp8 sampler and {len(experts)} of them are expert tensors in the "
                    f"{', '.join(forms)} form that no MXFP8 parameter took: a w13 is placed only in the layout its "
                    "sender names (model.llm.* names or w13_layout='interleaved' for the checkpoint's rows, "
                    "w13_layout='halves' for vLLM's [gate | up]); send the mxfp8 checkpoint form (model.llm.* E4M3 values with UE8M0 "
                    "*_scale) or pass w13_layout."
                )
            raise RuntimeError(message)
        if updater.pending:
            raise RuntimeError(f"FP8 updater has {updater.pending} incomplete modules; inference weights remain stale")
        return loaded, recv_l2_sq.item()

    def _load_direct_zero_copy(self, model, engine) -> int:
        """True zero-copy: receive each weight directly into its parameter view.

        Uses ``engine.receive_weights_direct()`` so that NCCL writes bytes
        straight into the model's parameter storage — no intermediate buffers
        or copies.  Requires BF16, TP=1.
        """
        from arctic_platform.inference.server.weight_sync.utils import _DirectParamWriter

        writer = _DirectParamWriter(model, self.device)
        param_views: dict[str, torch.Tensor] = {}
        for name in writer.all_keys():
            v = writer.get_view(name)
            if v is not None:
                param_views[name] = v

        is_omitted = _omitted_tower_matcher(model)
        with _ExpertKernelLayouts(model, self.device) as layouts:
            views = layouts.recording(param_views, writer)
            result = (
                engine.receive_weights_direct(views, is_omitted=is_omitted)
                if is_omitted is not None else engine.receive_weights_direct(views)
            )
        orphan_count = int(result.get("orphan", 0))
        if orphan_count:
            raise AssertionError(
                "Weight sync (_load_direct_zero_copy) received "
                f"{orphan_count}/{result.get('params_loaded', 0)} tensor(s) "
                "whose names do not match any vLLM parameter view"
            )
        return result.get("params_loaded", 0)

    def _load_direct(
        self,
        model,
        engine,
        layouts=None,
    ) -> tuple[int, float, float, dict[str, list[str]], list[str]]:
        """Bucket path for TP=1 non-quantized models.

        Uses the model loader for mapped names, otherwise pre-computed views.
        Returns the received count, all-byte and applied-source squared-L2
        norms, canonical destination mapping, and skipped names. Mapped loaders
        retain nonlocal expert/pipeline sources; unresolved local names fail.
        """
        if getattr(model, "hf_to_vllm_mapper", None) is not None:
            return self._load_batched(model, engine, layouts)

        from arctic_platform.inference.server.weight_sync.utils import _DirectParamWriter

        writer = _DirectParamWriter(model, self.device)
        verifier = maybe_current_broadcast_verifier()
        maybe_bind_broadcast_loader(verifier, writer)
        loaded = 0
        orphans: list[str] = []
        skipped_source_names: list[str] = []
        is_omitted = _omitted_tower_matcher(model)
        source_to_destinations: dict[str, list[str]] = {}
        recv_l2_sq = torch.zeros((), dtype=torch.float64, device=self.device)
        applied_source_l2_sq = torch.zeros((), dtype=torch.float64, device=self.device)
        with layouts or _ExpertKernelLayouts(model, self.device) as layouts:
            for name, tensor in engine.receive_weights():
                source_l2_sq = _tensor_l2_sq(tensor)
                recv_l2_sq.add_(source_l2_sq)
                if is_omitted is not None and is_omitted(name):
                    maybe_record_omitted_weight(verifier, name, tensor)
                    skipped_source_names.append(name)
                    loaded += 1
                    del tensor
                    continue
                view = writer.get_view(name)
                destination = writer.get_destination(name)
                if view is not None and destination is not None:
                    with maybe_observe_broadcast_tensor(verifier, lambda _, value: view.copy_(value), name, tensor):
                        view.copy_(tensor)
                    layouts.wrote(destination)
                    source_to_destinations[name] = [destination]
                    applied_source_l2_sq.add_(source_l2_sq)
                elif _split_glm53_indexer_weight(model, name, tensor) is not None:
                    with maybe_observe_broadcast_tensor(verifier, lambda source, value: _load_sync_weight(model, source, value), name, tensor):
                        destinations = _load_sync_weight(model, name, tensor)
                    source_to_destinations[name] = sorted(set(destinations))
                    applied_source_l2_sq.add_(source_l2_sq)
                else:
                    orphans.append(name)
                loaded += 1
                del tensor  # a rebuilt oversized tensor must not outlive its load

        if orphans:
            sample = "\n".join(f"  - {n}" for n in orphans[:10])
            more = (
                f"\n  ... and {len(orphans) - 10} more"
                if len(orphans) > 10 else ""
            )
            raise AssertionError(
                f"Weight sync (_load_direct) received {len(orphans)}/{loaded} "
                f"tensor(s) whose names do not match any vLLM parameter view -- "
                f"they were dropped on the floor, which corrupts the inference "
                f"model.\n\n"
                f"Sample orphan names:\n{sample}{more}\n\n"
            )
        received_value = recv_l2_sq.item()
        return (
            loaded,
            received_value,
            applied_source_l2_sq.item(),
            source_to_destinations,
            skipped_source_names,
        )

    def _load_batched(
        self,
        model,
        engine,
        layouts=None,
        *,
        w13_interleaved: bool | None = None,
    ) -> tuple[int, float, float, dict[str, list[str]], list[str]]:
        """Batched path for TP>1 models (including FP8+TP>1) and HF-named sync.

        Each received tensor is a full (un-sharded) weight, except that a fused
        MoE tensor larger than the bucket arrives in consecutive blocks of whole
        experts, so no rank allocates it whole.  Most params are handed to
        ``model.load_weights``, which does TP slicing, HF -> vLLM-internal
        name/shape conversion, and quantization.

        The vLLM-*fused* families that ``model.load_weights`` cannot place when
        fed already-fused names (Gated DeltaNet ``in_proj_qkvz``/``in_proj_ba``
        and FusedMoE ``experts.w13_weight``/``w2_weight``) are intercepted by
        :class:`_ShardAwareFusedWriter`, which drives each param's own
        ``weight_loader`` to shard correctly.  Non-fused names fall through
        untouched, so the HF-named (``weight_format="hf"``) path is unaffected.
        On an MXFP8 sampler, expert tensors the loader does not place go to
        :class:`_MXFP8ExpertFallback`, which loads them in place or refuses them.

        Returns the received count, all-byte and applied-parameter-source
        squared-L2 norms, canonical destination mapping, and skipped sources.
        Registered buffers are loaded and mapped but excluded from parameter norms.

        A source with no destination fails after the receive completes, as in :meth:`_load_direct`, unless this rank
        holds only part of the model (see :func:`_rank_holds_part_of_the_model`); there it is returned as skipped.
        """
        from arctic_platform.inference.server.weight_sync.utils import _is_lora_adapter_name
        from arctic_platform.inference.server.weight_sync.utils import _ShardAwareFusedWriter

        writer = _ShardAwareFusedWriter(model, self.device)
        if w13_interleaved is None:
            w13_interleaved = getattr(self, "_sync_w13_interleaved", False)
        w13_halves = not w13_interleaved and getattr(self, "_sync_w13_halves", False)
        # vLLM's Inkling 2 loader takes only a whole checkpoint; this one loads the synced subset.
        inkling2 = None
        if type(model).__name__ == "Inkling2ForConditionalGeneration":
            from arctic_platform.inference.server.weight_sync.inkling2 import Inkling2SyncLoader
            from arctic_platform.inference.server.weight_sync.inkling2 import is_inkling2_model

            inkling2 = Inkling2SyncLoader(model, w13_halves=w13_halves) if is_inkling2_model(model) else None
        mxfp8_experts = None  # built on the first expert source
        refuse_unplaced = not _rank_holds_part_of_the_model(self)
        verifier = maybe_current_broadcast_verifier()
        maybe_bind_broadcast_loader(verifier, writer)
        duplicating_mappers = _shard_duplicating_mappers(model)
        source_to_destinations: dict[str, list[str]] = {}
        skipped_source_names: list[str] = []
        is_omitted = _omitted_tower_matcher(model)
        param_names = {pname for pname, _ in model.named_parameters()}
        recv_l2_sq = torch.zeros((), dtype=torch.float64, device=self.device)
        applied_source_l2_sq = torch.zeros(
            (), dtype=torch.float64, device=self.device
        )
        source_norms: dict[str, tuple[torch.Tensor, int, int]] = {}
        rows_received: dict[str, int] = {}

        def loads_row_blocks(name: str) -> bool:
            # MXFP8 experts sent under the checkpoint's names (model.llm.*) come in blocks of whole experts too.
            if inkling2 is not None:
                return inkling2.loads_row_blocks(name)
            checkpoint = name.startswith("model.llm.")
            return writer.loads_row_blocks(name) or (
                checkpoint and writer.is_mxfp8_expert("model." + name.removeprefix("model.llm."))
            )

        with layouts or _ExpertKernelLayouts(model, self.device):
            for name, tensor in engine.receive_weights(loads_row_blocks):
                source_l2_sq = _tensor_l2_sq(tensor)
                recv_l2_sq.add_(source_l2_sq)
                if is_omitted is not None and is_omitted(name):
                    maybe_record_omitted_weight(verifier, name, tensor)
                    skipped_source_names.append(name)
                    del tensor
                    continue
                destination = writer.destination_name(name)
                copies = 1
                mxfp8_source = inkling2 is None and name.removesuffix("_scale").endswith(
                    (".mlp.experts.w13_weight", ".mlp.experts.w2_weight")
                )
                if mxfp8_source and mxfp8_experts is None:
                    from arctic_platform.inference.server.weight_sync.utils import _MXFP8ExpertFallback

                    mxfp8_experts = _MXFP8ExpertFallback(
                        model, w13_interleaved=w13_interleaved, w13_halves=w13_halves
                    )
                if inkling2 is not None:
                    first_row = rows_received.get(name, 0)
                    rows_received[name] = first_row + tensor.shape[0]
                    # Not replayed by the broadcast verifier: the loader stages experts across calls.
                    destinations = inkling2.load(name, tensor, first_row)
                elif mxfp8_source and mxfp8_experts.takes(name, writer):
                    # Experts bound for an MXFP8 parameter go to the fallback first: it de-interleaves the checkpoint's
                    # w13 for the expert loader, where the fused writer would split the rows in halves and a BF16 load
                    # by name could leave the scales stale. Blocks of whole experts arrive as for the writer.
                    first_row = rows_received.get(name, 0)
                    rows_received[name] = first_row + tensor.shape[0]
                    destinations = mxfp8_experts.load(
                        name, tensor, refuse=refuse_unplaced, writer=writer, first_row=first_row
                    )
                elif destination is not None:
                    first_row = rows_received.get(name, 0)
                    rows_received[name] = first_row + tensor.shape[0]
                    with maybe_observe_broadcast_tensor(verifier, writer.feed, name, tensor):
                        writer.feed(name, tensor, first_row)
                    destinations = [destination]
                else:
                    copies = _loaded_copies(duplicating_mappers, name)
                    with maybe_observe_broadcast_tensor(verifier, lambda source, value: _load_sync_weight(model, source, value), name, tensor):
                        loaded_names = _load_sync_weight(model, name, tensor)
                    if isinstance(loaded_names, str):
                        destinations = [loaded_names]
                    else:
                        destinations = sorted(set(loaded_names or ()))
                destinations = _canonicalize_destinations(destinations, param_names)
                if destinations:
                    source_to_destinations[name] = destinations
                    if any(destination in param_names for destination in destinations):
                        applied_source_l2_sq.add_(source_l2_sq * copies)
                        # A fused MoE tensor received in row blocks adds up over its blocks.
                        seen_l2_sq, _, seen_numel = source_norms.get(name, (0.0, copies, 0))
                        source_norms[name] = (seen_l2_sq + source_l2_sq, copies, seen_numel + tensor.numel())
                else:
                    skipped_source_names.append(name)
                del tensor  # a rebuilt oversized tensor must not outlive its load
            if inkling2 is not None:
                inkling2.finish()
        loaded = len(source_to_destinations) + len(skipped_source_names)
        unexpected = [name for name in skipped_source_names if is_omitted is None or not is_omitted(name)]
        if unexpected and not _rank_holds_part_of_the_model(self):
            sample = "\n".join(f"  - {n}" for n in unexpected[:10])
            more = f"\n  ... and {len(unexpected) - 10} more" if len(unexpected) > 10 else ""
            message = (
                f"Weight sync (_load_batched) received {len(unexpected)}/{loaded} tensor(s) whose names "
                "have no destination in the model loader -- they were dropped on the floor, which corrupts the "
                f"inference model.\n\nSample orphan names:\n{sample}{more}"
            )
            adapters = [name for name in unexpected if _is_lora_adapter_name(name)]
            if adapters:
                message += (
                    f"\n\n{len(adapters)} of them are LoRA adapter tensors, which have no full-weight destination: "
                    "vLLM serves adapters through its LoRA manager, which weight_format='lora' loads."
                )
            if mxfp8_experts is None:
                from arctic_platform.inference.server.weight_sync.utils import _MXFP8ExpertFallback

                mxfp8_experts = _MXFP8ExpertFallback(
                    model, w13_interleaved=w13_interleaved, w13_halves=w13_halves
                )
            if mxfp8_experts.active:
                message += (
                    "\n\nThis is an mxfp8 sampler: its loader reported no destination for these names; send them as "
                    "the mxfp8 checkpoint names them (model.llm.*)."
                )
            raise AssertionError(message)
        for name in _value_transformed_sources(model, source_to_destinations, source_norms):
            source_l2_sq, copies, _ = source_norms[name]
            applied_source_l2_sq.sub_(source_l2_sq * copies)
            del source_to_destinations[name]
        if unexpected:
            logger.warning(
                "Weight sync skipped %d/%d received source tensor(s) because "
                "model.load_weights reported no destination on this rank",
                len(unexpected),
                loaded,
            )
        return (
            loaded,
            recv_l2_sq.item(),
            applied_source_l2_sq.item(),
            source_to_destinations,
            skipped_source_names,
        )

    def weight_export_layout(self) -> str | None:
        """The export layout a trainer's full-weight sync to this sampler should use (``"mxfp8"`` for Inkling 2
        MXFP8 experts), read from the served model; ``None`` when the model sets none (see
        :func:`~arctic_platform.inference.server.weight_sync.inkling2.served_expert_layout`)."""
        from arctic_platform.inference.server.weight_sync.inkling2 import served_expert_layout

        return served_expert_layout(self.model_runner.model)

    # ------------------------------------------------------------------
    # Broadcast-mode weight sync (single world_size > 2 NCCL group)
    # ------------------------------------------------------------------

    def _get_or_create_broadcast_engine(
        self,
        master_addr: str,
        master_port: int,
        rank: int,
        world_size: int,
        bucket_size: int,
    ):
        from arctic_platform.inference.server.weight_sync.broadcast import BroadcastNCCLEngine

        key = (master_addr, master_port, rank, world_size)
        engine = getattr(self, "_ws_bcast_engine", None)
        if engine is None or getattr(self, "_ws_bcast_engine_key", None) != key:
            if engine is not None:
                engine.destroy()
            engine = BroadcastNCCLEngine(
                master_addr=master_addr, master_port=master_port,
                rank=rank, world_size=world_size,
                device=self.device, bucket_size=bucket_size,
            )
            self._ws_bcast_engine = engine
            self._ws_bcast_engine_key = key
        return engine

    def sync_weights_broadcast(
        self,
        master_addr: str,
        master_port: int,
        rank_offset: int,
        world_size: int,
        bucket_size: int = 256 * 1024 * 1024,
        engine_only: bool = False,
        weight_format: str = "vllm",
        w13_layout: str | None = None,
    ) -> dict:
        """Join the broadcast group and load weights from rank 0.

        ``weight_format`` selects how received tensors are written into the
        running vLLM model:

        - ``"vllm"`` (default): tensor names match
          ``vllm_model.named_parameters()``
        - ``"hf"``: tensor names match the HuggingFace checkpoint layout

        ``w13_layout`` is the sender's layout of a fused ``experts.w13_weight``: ``"interleaved"`` (the checkpoint's
        gate/up rows interleaved) or ``"halves"`` (vLLM's [gate | up]); see :func:`_w13_interleaved`. The format
        alone says nothing about it: unsaid, the expert loader takes a w13 as [gate | up], and Inkling 2's loader as
        its own interleaved form.

        When ``envs.ARCTIC_INFERENCE_DUMP_PARAM_L2`` is set, the result also
        includes full-model and loaded-only per-parameter L2 values, the
        source-to-destination mapping, and skipped source names.
        """
        from vllm.distributed.parallel_state import (
            get_tensor_model_parallel_world_size,
            get_world_group,
        )

        if weight_format not in ("vllm", "hf"):
            raise ValueError(
                f"weight_format must be 'vllm' or 'hf'; got {weight_format!r}"
            )

        maybe_admit_broadcast_receiver(self, engine_only=engine_only)
        model = self.model_runner.model
        # The verifier compares the checkpoint-layout bytes the loaders wrote, so the layout is redone after it.
        layouts = _ExpertKernelLayouts(model, self.device, deferred=True)
        layouts.refuse_eplb()
        rank = rank_offset + get_world_group().rank
        engine = self._get_or_create_broadcast_engine(
            master_addr, master_port, rank, world_size, bucket_size,
        )

        if engine_only:
            return {
                "status": "engine_ready", "rank": rank, "world_size": world_size,
                "weight_format": weight_format,
            }

        start = time.time()
        mem_before = _memory_before(self.device)

        # Opt-in weight-sync correctness diagnostic, env-gated (default off).
        from arctic_platform.inference import envs
        dump_param_l2 = envs.ARCTIC_INFERENCE_DUMP_PARAM_L2
        loaded_destination_validation_applicable = not bool(
            self.model_config.quantization
        )

        model_l2_sq_before, _, _, _ = _model_parameter_l2(model, self.device)

        recv_l2_sq: float | None = None
        applied_source_l2_sq: float | None = None
        source_to_destinations: dict[str, list[str]] | None = None
        skipped_source_names: list[str] | None = None
        self._sync_w13_interleaved = _w13_interleaved(w13_layout)
        self._sync_w13_halves = w13_layout == "halves"
        if weight_format == "hf" or _loads_through_inkling2(model):
            path = "batched"
            with maybe_observe_broadcast_load(self, model, engine) as verifier:
                (
                    loaded,
                    recv_l2_sq,
                    applied_source_l2_sq,
                    source_to_destinations,
                    skipped_source_names,
                ) = self._load_batched(model, engine, layouts)
        elif self.model_config.quantization:
            path = "fp8"
            with maybe_observe_broadcast_load(self, model, engine) as verifier:
                loaded, recv_l2_sq = self._load_fp8(model, engine, layouts)
        elif get_tensor_model_parallel_world_size() == 1:
            path = "direct"
            with maybe_observe_broadcast_load(self, model, engine) as verifier:
                (
                    loaded,
                    recv_l2_sq,
                    applied_source_l2_sq,
                    source_to_destinations,
                    skipped_source_names,
                ) = self._load_direct(model, engine, layouts)
        else:
            path = "batched"
            with maybe_observe_broadcast_load(self, model, engine) as verifier:
                (
                    loaded,
                    recv_l2_sq,
                    applied_source_l2_sq,
                    source_to_destinations,
                    skipped_source_names,
                ) = self._load_batched(model, engine, layouts)
        refreshed = _refresh_cached_weight_copies(model)

        if (
            loaded_destination_validation_applicable
            and source_to_destinations is not None
        ):
            loaded_destinations = _loaded_destination_names(source_to_destinations)
            (
                model_l2_sq_after,
                loaded_model_l2_sq_after,
                param_l2_after,
                loaded_param_l2_after,
            ) = _model_parameter_l2(
                model,
                self.device,
                loaded_destinations,
                collect=dump_param_l2,
            )
        else:
            # Quantized sync is outside loaded-destination validation.
            loaded_destinations = None
            loaded_model_l2_sq_after = None
            (
                model_l2_sq_after,
                _,
                param_l2_after,
                loaded_param_l2_after,
            ) = _model_parameter_l2(
                model,
                self.device,
                collect=dump_param_l2,
            )

        loaded_destination_trace_collected = bool(
            dump_param_l2
            and loaded_destination_validation_applicable
            and source_to_destinations is not None
            and skipped_source_names is not None
        )

        result = self._build_result(start, mem_before, path, loaded)
        result["cached_weight_copies_refreshed"] = refreshed
        result["weight_format"] = weight_format
        result["model_l2_sq_before"] = model_l2_sq_before
        result["model_l2_sq_after"] = model_l2_sq_after
        result["loaded_destination_validation_applicable"] = (
            loaded_destination_validation_applicable
        )
        result["loaded_destination_trace_collected"] = (
            loaded_destination_trace_collected
        )
        if loaded_destinations is not None:
            result["loaded_model_l2_sq_after"] = loaded_model_l2_sq_after
            result["loaded_parameter_count"] = len(loaded_destinations)
            result["applied_source_l2_sq"] = applied_source_l2_sq
            result["skipped_source_count"] = len(skipped_source_names or ())
        if dump_param_l2:
            result["param_l2"] = param_l2_after
        if loaded_destination_trace_collected:
            result["loaded_param_l2"] = loaded_param_l2_after
            result["source_to_destinations"] = source_to_destinations
            result["skipped_source_names"] = skipped_source_names
        if recv_l2_sq is not None:
            result["recv_l2_sq"] = recv_l2_sq
        maybe_broadcast_receiver_result(result, verifier, rank=rank)
        layouts.redo()
        return result

    # ------------------------------------------------------------------
    # LoRA adapter weight sync (broadcast)
    # ------------------------------------------------------------------

    def _lora_adapter_manager(self):
        """vLLM's ``LoRAModelManager``. Present only when the engine started with
        ``enable_lora`` (sampling job set ``inference_config.peft_config``).
        """
        lora_manager = getattr(self.model_runner, "lora_manager", None)
        if lora_manager is None:
            raise RuntimeError(
                "LoRA sync called but the engine wasn't started with LoRA "
                "enabled. Set inference_config.peft_config on the sampling job."
            )
        adapter_manager = getattr(lora_manager, "_adapter_manager", None)
        if adapter_manager is None:
            raise RuntimeError("vLLM LoRA manager not created (model not loaded yet?).")
        return adapter_manager

    def served_lora_names(self, names: list[str]) -> list[str]:
        """Rename trainer adapter tensors the way LoRA weight sync does before building a ``LoRAModel``."""
        prefix = _served_lm_module_prefix(getattr(self.model_runner, "model", None))
        return [_remap_lora_key(name, prefix) for name in names]

    def unbound_lora_modules(self, lora_int_id: int) -> list[str]:
        """Modules of a registered adapter that no served LoRA layer will read."""
        adapter_manager = self._lora_adapter_manager()
        lora_model = adapter_manager.get_adapter(lora_int_id)
        if lora_model is None:
            raise RuntimeError(f"LoRA adapter id {lora_int_id} is not registered")
        return _unbound_lora_modules(adapter_manager, lora_model)

    def served_expert_lora_support(self) -> dict:
        """The served model and its MoE modules whose experts take no LoRA, as ``(module, precision)`` pairs."""
        model = getattr(self.model_runner, "model", None)
        model_config = getattr(self, "model_config", None)
        return {
            "model": getattr(model_config, "served_model_name", None) or getattr(model_config, "model", None),
            "architecture": type(model).__name__ if model is not None else None,
            "experts_without_lora": _experts_without_lora(model),
        }

    def sync_lora_weights_broadcast(
        self,
        master_addr: str,
        master_port: int,
        rank_offset: int,
        world_size: int,
        lora_int_id: int,
        lora_name: str,
        lora_config: dict,
        bucket_size: int = 256 * 1024 * 1024,
        engine_only: bool = False,
        staging: str = "cpu",
        evict_first: bool = True,
    ) -> dict:
        """Receive adapter tensors, build a ``LoRAModel`` under ``lora_int_id``,
        and inject it into the resident LoRA manager (no disk round-trip).
        Serving still needs a matching ``LoRARequest`` (see ``_active_lora_request``).

        The stable adapter id is removed and repopulated on every sync, matching
        vLLM's in-place LoRA reload semantics without loading from disk.
        ``evict_first=False`` (hotswap) replaces the adapter after receive.
        """
        from vllm.distributed.parallel_state import get_world_group

        lora_config = normalize_lora_peft_config(
            lora_config, location="lora_config"
        )
        if staging not in {"cpu", "gpu"}:
            raise ValueError(
                f"lora_sync_staging must be 'cpu' or 'gpu', got {staging!r}"
            )
        rank = rank_offset + get_world_group().rank
        engine = self._get_or_create_broadcast_engine(
            master_addr, master_port, rank, world_size, bucket_size,
        )

        if engine_only:
            return {
                "status": "engine_ready", "rank": rank, "world_size": world_size,
                "weight_format": "lora",
            }

        start = time.time()

        adapter_manager = self._lora_adapter_manager()
        replaced = False
        if evict_first:
            replaced = bool(adapter_manager.remove_adapter(lora_int_id))
            torch.cuda.empty_cache()

        mem_before = _memory_before(self.device)

        # receive_weights() yields views into reusable NCCL buffers. Keep a
        # permanent copy before the next bucket reuses them. CPU staging avoids
        # the pack_moe GPU peak; GPU staging is faster when enough HBM is free.
        pin_memory = False
        if staging == "cpu":
            try:
                from vllm.utils.platform_utils import is_pin_memory_available
                pin_memory = bool(is_pin_memory_available())
            except ImportError:
                pass
        tensors: dict[str, torch.Tensor] = {}
        recv_l2_sq = torch.zeros((), dtype=torch.float64, device=self.device)
        for name, tensor in engine.receive_weights():
            recv_l2_sq.add_(_tensor_l2_sq(tensor))
            if staging == "cpu":
                dest = torch.empty(
                    tensor.shape,
                    dtype=tensor.dtype,
                    device="cpu",
                    pin_memory=pin_memory,
                )
                dest.copy_(tensor)
                tensors[name] = dest
            else:
                tensors[name] = tensor.detach().clone()

        n_tensors = len(tensors)
        with maybe_observe_lora_build(tensors) as build_evidence:
            lora_model = _build_lora_model(
                lora_int_id=lora_int_id,
                tensors=tensors,
                lora_config=lora_config,
                device="cpu" if staging == "cpu" else self.device,
                dtype=self.model_config.dtype,
                model=getattr(self.model_runner, "model", None),
            )
        del tensors

        if not evict_first:
            replaced = bool(adapter_manager.remove_adapter(lora_int_id))
        added, activated = _install_lora_adapter(
            adapter_manager, lora_model, lora_int_id,
        )

        result = self._build_result(start, mem_before, "lora", n_tensors)
        result["weight_format"] = "lora"
        result["lora_int_id"] = lora_int_id
        result["lora_name"] = lora_name
        result["lora_added"] = bool(added)
        result["lora_activated"] = bool(activated)
        result["lora_replaced"] = replaced
        result["lora_removed_int_ids"] = [lora_int_id] if replaced else []
        result["lora_sync_staging"] = staging
        result["lora_evict_first"] = evict_first
        result["is_3d_lora_weight"] = bool(getattr(lora_model, "is_3d_lora_weight", False))
        # vLLM's activate_adapter binds only wrapped modules and drops the rest without an error. A module another
        # rank serves (pipeline stages) is unbound here, so the replica fails the sync on the ranks' intersection.
        result["lora_unbound_modules"] = _unbound_lora_modules(adapter_manager, lora_model)
        result["recv_l2_sq"] = recv_l2_sq.item()

        # Free 2×bucket staging; keep the NCCL communicator for the next sync.
        engine.release_staging_buffers()
        maybe_lora_built_receiver_result(result, build_evidence, manager=adapter_manager, lora_int_id=lora_int_id, rank=rank, world_size=world_size)
        return result

    # ------------------------------------------------------------------
    # Spec (drafter) model weight sync
    # ------------------------------------------------------------------

    def sync_spec_weights(
        self,
        master_addr: str,
        master_port: int,
        rank_offset: int,
        world_size: int,
        bucket_size: int = 256 * 1024 * 1024,
        engine_only: bool = False,
        reverse: bool = False,
    ) -> dict:
        """Receive weights via NCCL and load them into the drafter model.

        Mirrors :meth:`sync_weights` but targets the spec (drafter) model.
        Uses a separate NCCL engine instance so it can operate on a
        different port/connection.

        Spec weight sync defaults to the **hotswap** strategy: weights are
        received and loaded while inference continues uninterrupted.  This
        is safe because the drafter model is small (sync completes quickly)
        and updating it never affects the base model's output correctness —
        at worst, speculative acceptance rate degrades transiently.
        """
        spec_model = self.model_runner.get_draft_model()
        if spec_model is None:
            raise RuntimeError(
                "sync_spec_weights called but no drafter model is loaded"
            )

        engine = self._get_or_create_engine(
            master_addr, master_port, bucket_size, reverse,
            engine_attr="_ws_spec_engine", key_attr="_ws_spec_engine_key",
            label="spec ",
        )

        if engine_only:
            return {"status": "engine_ready", "rank": 1, "world_size": 2}

        start = time.time()
        mem_before = _memory_before(self.device)

        all_weights = [(n, t.cpu()) for n, t in engine.receive_weights()]
        loaded = len(all_weights)
        with _ExpertKernelLayouts(spec_model, self.device):
            spec_model.load_weights(all_weights)
        refreshed = _refresh_cached_weight_copies(spec_model)

        result = self._build_result(start, mem_before, "batched", loaded)
        result["cached_weight_copies_refreshed"] = refreshed
        return result

    # ------------------------------------------------------------------
    # Colocated CUDA IPC / shared-file load, and the sampler weight norm
    # ------------------------------------------------------------------

    def _validate_weight_sync_names(self, model, sender_names, *, context: str = "") -> None:
        """Raise when the sender's HF param names do not match this model."""
        from arctic_platform.inference.server.weight_sync.utils import _name_is_non_synced
        from arctic_platform.inference.server.weight_sync.utils import compute_expected_hf_param_names

        sender_set = {n for n in sender_names if not _name_is_non_synced(n)}
        ctx = f" [{context}]" if context else ""
        try:
            expected_set = compute_expected_hf_param_names(model)
        except Exception as exc:
            # A derivation failure leaves the names unchecked, so it answers to the
            # same strict setting as a mismatch.
            msg = f"Weight-sync name check could not derive expected param names{ctx}: {exc}"
            if not _weight_sync_names_are_strict():
                logger.warning("%s\n(non-strict mode: continuing unchecked)", msg)
                return
            raise RuntimeError(msg) from exc

        unexpected = sender_set - expected_set
        missing = expected_set - sender_set
        if not unexpected and not missing:
            logger.info(
                "weight-sync names validated context=%s sender=%d expected=%d",
                context or "?",
                len(sender_set),
                len(expected_set),
            )
            return

        parts = [f"Weight-sync param name mismatch{ctx}:"]
        if unexpected:
            sample = sorted(unexpected)[:10]
            extra = "" if len(unexpected) <= len(sample) else f" ... (+{len(unexpected) - len(sample)} more)"
            parts.append(
                f"  Sender shipped {len(unexpected)} names the model does not expect: {', '.join(sample)}{extra}"
            )
        if missing:
            sample = sorted(missing)[:10]
            extra = "" if len(missing) <= len(sample) else f" ... (+{len(missing) - len(sample)} more)"
            parts.append(
                f"  Model expects {len(missing)} names the sender did not ship: {', '.join(sample)}{extra}"
            )
        parts.append(f"  (sender_count={len(sender_set)}, expected_count={len(expected_set)})")
        msg = "\n".join(parts)
        if not _weight_sync_names_are_strict():
            logger.warning("%s\n(non-strict mode: continuing despite mismatch)", msg)
            return
        raise RuntimeError(msg)

    def load_weights_cuda_ipc(self, ipc_payload: dict) -> dict:
        """Load weights from CUDA IPC handles (zero-copy, same GPU).

        ``recv_l2_sq`` is the sum of squares of the full tensors the handles
        opened, taken before ``model.load_weights`` shards or quantizes them.
        """
        import base64
        import pickle

        start = time.time()
        model = self.model_runner.model
        mem_before = _memory_before(self.device)

        names = ipc_payload["names"]
        self._validate_weight_sync_names(model, names, context="cuda_ipc")
        handles_list = pickle.loads(base64.b64decode(ipc_payload["ipc_handles_pickled"]))

        device_index = torch.cuda.current_device()
        physical_gpu_id = str(torch.cuda.get_device_properties(device_index).uuid)
        self._offloaded_state = {}

        loaded = 0
        missing = []
        recv_l2_sq = torch.zeros((), dtype=torch.float64, device=self.device)
        with _ExpertKernelLayouts(model, self.device):
            for name, handle_dict in zip(names, handles_list):
                if physical_gpu_id not in handle_dict:
                    missing.append(name)
                    continue
                func, args = handle_dict[physical_gpu_id]
                args_list = list(args)
                args_list[6] = device_index
                src_tensor = func(*args_list)
                recv_l2_sq.add_(_tensor_l2_sq(src_tensor))
                model.load_weights([(name, src_tensor)])
                loaded += 1

        if loaded != len(names):
            raise RuntimeError(
                f"CUDA IPC weight sync incomplete on GPU {physical_gpu_id}: "
                f"loaded {loaded}/{len(names)} tensors "
                f"({len(missing)} had no IPC handle for this GPU, e.g. {missing[:5]}). "
                "This usually indicates a GPU UUID / placement mismatch between sender and receiver."
            )

        refreshed = _refresh_cached_weight_copies(model)
        torch.cuda.synchronize()
        result = self._build_result(start, mem_before, "cuda_ipc", loaded)
        result["cached_weight_copies_refreshed"] = refreshed
        result["recv_l2_sq"] = recv_l2_sq.item()
        return result

    def load_weights_cuda_ipc_chunk(self, ipc_payload: dict, validate_names=None) -> dict:
        """Load one CUDA IPC chunk. Validate the full name set only on the last chunk.

        ``recv_l2_sq`` covers this chunk only. The caller streaming the chunks
        adds them up into the sync's total.
        """
        import base64
        import pickle

        start = time.time()
        model = self.model_runner.model
        _ExpertKernelLayouts(model, self.device).refuse("Streamed CUDA IPC")
        self._offloaded_state = {}

        names = ipc_payload["names"]
        handles_list = pickle.loads(base64.b64decode(ipc_payload["ipc_handles_pickled"]))
        device_index = torch.cuda.current_device()
        physical_gpu_id = str(torch.cuda.get_device_properties(device_index).uuid)

        loaded = 0
        missing = []
        recv_l2_sq = torch.zeros((), dtype=torch.float64, device=self.device)
        for name, handle_dict in zip(names, handles_list):
            if physical_gpu_id not in handle_dict:
                missing.append(name)
                continue
            func, args = handle_dict[physical_gpu_id]
            args_list = list(args)
            args_list[6] = device_index
            src_tensor = func(*args_list)
            recv_l2_sq.add_(_tensor_l2_sq(src_tensor))
            model.load_weights([(name, src_tensor)])
            loaded += 1

        if missing:
            raise RuntimeError(
                f"CUDA IPC streaming sync: {len(missing)} param(s) had no IPC handle for GPU "
                f"{physical_gpu_id} (e.g. {missing[:5]})."
            )
        result = {}
        if validate_names is not None:
            self._validate_weight_sync_names(model, validate_names, context="cuda_ipc_stream")
            # The caller passes validate_names with the last chunk only.
            result["cached_weight_copies_refreshed"] = _refresh_cached_weight_copies(model)

        torch.cuda.synchronize()
        return {
            "loaded": loaded,
            "names": names,
            "elapsed_s": time.time() - start,
            "recv_l2_sq": recv_l2_sq.item(),
            **result,
        }

    def load_weights_from_shm_path(self, path: str) -> dict:
        """Load weights from a shared-memory file path."""
        weights = torch.load(path, map_location="cpu", weights_only=True)
        return self._load_cpu_weights_into_model(weights)

    def _load_cpu_weights_into_model(self, weights: list) -> dict:
        """``recv_l2_sq`` squares each full tensor on the GPU, before ``model.load_weights``."""
        start = time.time()
        model = self.model_runner.model
        mem_before = _memory_before(self.device)
        self._validate_weight_sync_names(model, (name for name, _ in weights), context="cpu_to_gpu")
        self._offloaded_state = {}

        loaded = 0
        recv_l2_sq = torch.zeros((), dtype=torch.float64, device=self.device)
        with _ExpertKernelLayouts(model, self.device):
            for name, cpu_tensor in weights:
                tensor = cpu_tensor.to(self.device)
                recv_l2_sq.add_(_tensor_l2_sq(tensor))
                model.load_weights([(name, tensor)])
                loaded += 1

        refreshed = _refresh_cached_weight_copies(model)
        torch.cuda.synchronize()
        result = self._build_result(start, mem_before, "cpu_to_gpu", loaded)
        result["cached_weight_copies_refreshed"] = refreshed
        result["recv_l2_sq"] = recv_l2_sq.item()
        return result

    def compute_weight_norm(self) -> dict:
        """Partial sum of squares of this TP rank's live parameters (debug only).

        Weight-sync correctness is the transport checksum (``recv_l2_sq`` against
        the trainer's ``sent_l2_sq``), which squares the full tensors before vLLM
        shards them. This walk is what vLLM holds after placement.

        ``tp_size`` rides along so the caller that adds these up can tell whether the
        total is a whole model. A rank's parameters carry no usable mark of whether
        a tensor is sharded or replicated: ``BasevLLMParameter`` stamps the TP world
        size on every parameter it builds, including ``ReplicatedLinear`` weights
        that each rank keeps whole, and ``FusedMoE`` reports ``tp_size=1`` under
        expert parallelism while each rank owns a different set of experts.
        """
        from vllm.distributed.parallel_state import get_tensor_model_parallel_world_size

        quantization = self.model_config.quantization
        if quantization:
            return {
                "error_code": "weight_norm_unavailable",
                "error": (
                    f"weight norm is not defined for a {quantization}-quantized sampler: its "
                    "packed weights and scales do not square to the trainer's weights"
                ),
                "disable": True,
            }
        model = self.model_runner.model
        sq_sum = torch.zeros((), dtype=torch.float64, device=self.device)
        num_params = 0
        for _, param in model.named_parameters():
            # `_tensor_l2_sq` lands on the parameter's device, which is not this one
            # once a parameter has been offloaded to the host.
            sq_sum.add_(_tensor_l2_sq(param).to(sq_sum.device))
            num_params += 1
        return {
            "sq_sum": sq_sum.item(),
            "num_params": num_params,
            "tp_size": get_tensor_model_parallel_world_size(),
        }

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close_weight_sync(self) -> dict:
        """Destroy persistent NCCLEngine instances."""
        for attr, key_attr in [
            ("_ws_engine", "_ws_engine_key"),
            ("_ws_spec_engine", "_ws_spec_engine_key"),
            ("_ws_bcast_engine", "_ws_bcast_engine_key"),
        ]:
            engine = getattr(self, attr, None)
            if engine is not None:
                engine.destroy()
                setattr(self, attr, None)
                setattr(self, key_attr, None)
        return {"status": "ok"}
