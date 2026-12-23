"""Full-weight sync into vLLM's Inkling 2 (``Inkling2ForConditionalGeneration``).

vLLM's ``Inkling2ForConditionalGeneration.load_weights`` loads a whole checkpoint: it raises ``Missing checkpoint
tensors`` unless one call holds every parameter, so a sync (which streams a few tensors at a time) cannot use it.
:class:`Inkling2SyncLoader` loads any subset through the same renames (``_renames``), shard rules (``_shards``) and
per-parameter ``weight_loader`` as that method, without the completeness check.

Routed experts (``Inkling2Experts``, MXFP8 E4M3 values with UE8M0 ``*_scale`` block scales) arrive as blocks of whole
global experts. Only this rank's experts are kept, in a staging buffer of this rank's size (never the whole tensor);
once a layer's four expert tensors are complete they are written where the forward reads them:

- Hopper: ``process_weights_after_loading`` moved the experts into ``experts.humming`` (Humming's layout) and emptied
  the parameters. The staged experts are repacked by vLLM's ``HummingExperts`` and copied into the existing Humming
  tensors in place, so captured CUDA graphs keep reading valid addresses.
- Blackwell (and SM120 without Humming): the parameters are what the kernels read; the staged experts go through the
  module's own loaders (row shuffle and scale swizzle), into the same storage.

BF16 experts (the trainer's ``"bf16"`` export layout) are quantized on receive one block of local experts at a time.

A routed ``w13`` arrives in the checkpoint's interleaved gate/up rows, Inkling 2's form in both export layouts, unless
its sender declares vLLM's [gate | up] halves (``w13_halves``, a sync's ``w13_layout="halves"``); those are
re-interleaved on receive.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Callable

import torch
from torch import nn

_EXPERT = re.compile(r"^(?P<prefix>.+\.mlp\.experts)\.(?P<leaf>w13_weight|w2_weight)(?P<scale>_scale)?$")
_LEAVES = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")


def is_inkling2_model(model: nn.Module) -> bool:
    """Whether *model* is vLLM's Inkling 2 (its checkpoint renames and shard rules, and its routed experts)."""
    return (
        type(model).__name__ == "Inkling2ForConditionalGeneration"
        and isinstance(getattr(type(model), "_renames", None), tuple)
        and isinstance(getattr(type(model), "_shards", None), dict)
    )


def _is_inkling2_experts(module: nn.Module) -> bool:
    return type(module).__name__ == "Inkling2Experts" and hasattr(module, "shapes") and hasattr(module, "humming")


def served_expert_layout(model: nn.Module) -> str | None:
    """The export layout a trainer should send this sampler's routed experts in.

    ``"mxfp8"`` when every Inkling 2 expert layer serves MXFP8: the trainer then sends the checkpoint form (E4M3
    values with UE8M0 scales), so nothing is quantized on receive. ``None`` otherwise, which keeps the trainer's
    default: a model without Inkling 2 experts syncs as before, and NVFP4 experts (which no full-weight sync loads)
    are refused by :class:`Inkling2SyncLoader` naming the tensor.
    """
    experts = [module for module in model.modules() if _is_inkling2_experts(module)]
    if not experts or any(module.nvfp4 for module in experts):
        return None
    return "mxfp8"


class Inkling2SyncLoader:
    """Loads a partial set of Inkling 2 tensors into vLLM's model (see the module docstring).

    ``load(name, tensor, first_row)`` returns the parameter names it wrote (or staged); ``finish()`` raises if a
    layer's experts arrived only in part.
    """

    def __init__(self, model: nn.Module, *, w13_halves: bool = False):
        if not is_inkling2_model(model):
            raise TypeError(f"{type(model).__name__} is not vLLM's Inkling2ForConditionalGeneration")
        self._model = model
        self._w13_halves = w13_halves
        self._params: dict[str, nn.Parameter] = dict(model.named_parameters())
        self._renames = type(model)._renames
        self._shards = type(model)._shards
        num_layers = model.text_config.num_hidden_layers
        self._layer_limits = {"layers": num_layers, "attn_queries": num_layers - 1, "mlp_queries": num_layers}
        self._experts: dict[str, nn.Module] = {
            name: module for name, module in model.named_modules() if _is_inkling2_experts(module)
        }
        self._staged: dict[str, dict[str, torch.Tensor]] = {}
        self._rows: dict[str, Counter] = {}

    # -- names --------------------------------------------------------------------------------------------------

    def _vllm_name(self, name: str) -> tuple[str, int | None]:
        for old, new in self._renames:
            name = name.replace(old, new)
        for old, (new, shard) in self._shards.items():
            if old in name:
                return name.replace(old, new), shard
        return name, None

    def _beyond_layers(self, name: str) -> bool:
        """A layer the served model does not have (truncated models skip the rest, as vLLM's loader does)."""
        m = re.search(r"\.(layers|attn_queries|mlp_queries)\.(\d+)(?:\.|$)", name)
        return m is not None and int(m.group(2)) >= self._layer_limits[m.group(1)]

    def expert_target(self, name: str) -> tuple[str, str] | None:
        """``(experts module name, leaf)`` of a routed-expert tensor name, in either export layout."""
        if name.startswith("model.visual."):
            return None
        m = _EXPERT.match(self._vllm_name(name)[0])
        if m is None or m.group("prefix") not in self._experts:
            return None
        return m.group("prefix"), m.group("leaf") + (m.group("scale") or "")

    def loads_row_blocks(self, name: str) -> bool:
        """Expert tensors are taken in blocks of whole experts, so none is rebuilt whole on the receiver."""
        return self.expert_target(name) is not None

    # -- loading ------------------------------------------------------------------------------------------------

    def load(self, name: str, tensor: torch.Tensor, first_row: int = 0) -> list[str]:
        target = self.expert_target(name)
        if target is not None:
            return self._load_experts(name, tensor, first_row, *target)
        if first_row:
            raise ValueError(f"Inkling 2 weight sync: {name}: only expert tensors arrive in row blocks")
        if name.startswith("model.visual."):
            return self._load_visual(name, tensor)
        vllm_name, shard = self._vllm_name(name)
        param = self._params.get(vllm_name)
        if param is None:
            if self._beyond_layers(vllm_name):
                return []
            raise ValueError(f"Inkling 2 weight sync: {name}: no parameter {vllm_name} in the served model")
        if param.dtype != tensor.dtype:
            # The trainer's dtype may differ from the checkpoint's (a bf16-trained fp32 router bias); the served
            # parameter keeps its own. Only a float bound for a 16/32-bit float parameter converts: a raw cast into an
            # fp8 (quantized) or integer parameter would drop its scales.
            convertible = param.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
            if not (convertible and tensor.dtype.is_floating_point and tensor.element_size() > 1):
                raise ValueError(
                    f"Inkling 2 weight sync: {name}: received {tensor.dtype}, the served {vllm_name} is {param.dtype}"
                )
            tensor = tensor.to(param.dtype)
        from vllm.model_executor.model_loader.weight_utils import default_weight_loader

        loader: Callable[..., None] = getattr(param, "weight_loader", default_weight_loader)
        with torch.no_grad():
            if shard is None:
                loader(param, tensor)
            else:
                loader(param, tensor, shard)
        return [vllm_name]

    def _load_visual(self, name: str, tensor: torch.Tensor) -> list[str]:
        visual = getattr(self._model, "visual", None)
        if visual is None:
            return []
        local = name.removeprefix("model.visual.")
        with torch.no_grad():
            loaded = visual.load_weights([(local, tensor)])
        if not loaded:
            # The vision loader reports a fused qkv only once all three shards arrive; each shard wrote it.
            for proj in ("q_proj", "k_proj", "v_proj"):
                if f".self_attn.{proj}." in local:
                    loaded = {local.replace(proj, "qkv_proj")}
        return sorted(f"visual.{n}" for n in loaded)

    def _load_experts(self, name: str, tensor: torch.Tensor, first_row: int, prefix: str, leaf: str) -> list[str]:
        module = self._experts[prefix]
        if module.nvfp4:
            raise ValueError(
                f"Inkling 2 weight sync: {name}: the served {prefix} are NVFP4; a full-weight sync loads MXFP8 experts "
                "only"
            )
        projection = leaf.removesuffix("_scale")
        n, k = module.shapes[0 if projection == "w13_weight" else 1]
        is_scale = leaf.endswith("_scale")
        bf16 = not is_scale and tensor.dtype in (torch.bfloat16, torch.float16, torch.float32)
        expected = torch.uint8 if is_scale else torch.float8_e4m3fn
        if tensor.dtype != expected and not bf16:
            raise ValueError(
                f"Inkling 2 weight sync: {name}: received {tensor.dtype}, the MXFP8 experts take "
                f"{'UE8M0 (uint8) block scales' if is_scale else 'E4M3 values (or BF16, quantized on receive)'}"
            )
        row_shape = (n, k // 32) if is_scale else (n, k)
        if tuple(tensor.shape[1:]) != row_shape:
            raise ValueError(
                f"Inkling 2 weight sync: {name}: expert shape {tuple(tensor.shape[1:])}, the served {prefix}.{leaf} "
                f"takes {row_shape} per expert"
            )
        total = module.num_experts * module.ep_size
        if first_row + tensor.shape[0] > total:
            raise ValueError(
                f"Inkling 2 weight sync: {name}: rows {first_row}..{first_row + tensor.shape[0]} exceed the "
                f"{total} experts of {prefix}"
            )
        start = module.ep_rank * module.num_experts
        lo, hi = max(first_row, start), min(first_row + tensor.shape[0], start + module.num_experts)
        leaves = [leaf, leaf + "_scale"] if bf16 else [leaf]
        if hi > lo:
            local = tensor[lo - first_row : hi - first_row]
            if self._w13_halves and projection == "w13_weight":
                local = _interleave_halves(local)
            if bf16:
                from arctic_platform.common.mxfp8 import encode_mxfp8

                # One block of local experts at a time: the fp32 temporaries are this block's, not the tensor's.
                values = local.new_empty(local.shape, dtype=torch.float8_e4m3fn)
                scales = local.new_empty((*local.shape[:-1], k // 32), dtype=torch.uint8)
                for e in range(local.shape[0]):
                    values[e], scales[e] = encode_mxfp8(local[e])
                writes = {leaf: values, leaf + "_scale": scales}
            else:
                writes = {leaf: local}
            for key, value in writes.items():
                self._stage(module, prefix, key)[lo - start : hi - start].copy_(value, non_blocking=True)
                self._rows.setdefault(prefix, Counter())[key] += hi - lo
            if all(self._rows[prefix][key] >= module.num_experts for key in _LEAVES):
                self._apply(prefix)
        return [f"{prefix}.{key}" for key in leaves]

    def _stage(self, module: nn.Module, prefix: str, key: str) -> torch.Tensor:
        staged = self._staged.setdefault(prefix, {})
        if key not in staged:
            n, k = module.shapes[0 if key.startswith("w13") else 1]
            shape = (module.num_experts, n, k // 32 if key.endswith("_scale") else k)
            dtype = torch.uint8 if key.endswith("_scale") else torch.float8_e4m3fn
            staged[key] = torch.empty(shape, dtype=dtype, device=module.expert_bounds.device)
        return staged[key]

    def _apply(self, prefix: str) -> None:
        """Write a layer's complete staged experts where its forward reads them."""
        module = self._experts[prefix]
        staged = self._staged.pop(prefix)
        self._rows.pop(prefix)
        # Inference mode: Humming's tensors may be inference tensors (built while the engine loaded), which only
        # take in-place writes there.
        with torch.inference_mode():
            if module.humming is not None:
                _refresh_humming(prefix, module, staged)
                return
            # The module's loaders take every global expert and keep this rank's; the staged ones are this rank's.
            ep_rank = module.ep_rank
            module.ep_rank = 0
            try:
                for key in _LEAVES:
                    param = getattr(module, key)
                    param.weight_loader(param, staged[key])
            finally:
                module.ep_rank = ep_rank

    def finish(self) -> None:
        """Raise when a layer's experts arrived only in part (its served experts were left unchanged)."""
        if not self._rows:
            return
        prefix, rows = next(iter(self._rows.items()))
        module = self._experts[prefix]
        missing = [key for key in _LEAVES if rows[key] < module.num_experts]
        self._staged.clear()
        self._rows.clear()
        raise ValueError(
            f"Inkling 2 weight sync: {prefix}: incomplete experts ({', '.join(missing)} short of "
            f"{module.num_experts} local experts); a layer's experts are applied only with all of "
            f"{', '.join(_LEAVES)}"
        )


def _interleave_halves(w13: torch.Tensor) -> torch.Tensor:
    """``[gate | up]`` halves ``[E, 2I, ...]`` as the checkpoint's interleaved rows (gate 0::2, up 1::2); FP8 values
    move as raw bytes."""
    raw = w13.view(torch.uint8) if w13.element_size() == 1 else w13
    gate, up = raw.chunk(2, dim=1)
    return torch.stack((gate, up), dim=2).flatten(1, 2).view(w13.dtype)


def _refresh_humming(prefix: str, module: nn.Module, staged: dict[str, torch.Tensor]) -> None:
    """Repack *staged* (checkpoint layout, this rank's experts) as ``process_weights_after_loading`` does, and copy
    the result into the module's Humming tensors in place."""
    from vllm.models.inkling2.nvidia.ops import moe_sm90

    weights = {name: (staged[f"{name}_weight"], staged[f"{name}_weight_scale"], None) for name in ("w13", "w2")}
    fresh = moe_sm90.HummingExperts(weights, module.shapes, module.nvfp4)
    current = module.humming
    for name, tensors in fresh.tensors.items():
        for key, value in tensors.items():
            served = current.tensors[name].get(key)
            if served is None or served.shape != value.shape or served.dtype != value.dtype:
                raise ValueError(
                    f"Inkling 2 weight sync: {prefix}.humming {name}.{key}: repacked "
                    f"{tuple(value.shape)} {value.dtype} does not match the served "
                    f"{None if served is None else (tuple(served.shape), served.dtype)}"
                )
            served.copy_(value)
