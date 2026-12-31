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
"""The flow-matching (rectified-flow) training step of a diffusion model.

For an item with clean latent ``x0`` ``[C, T, H, W]``, noise ``eps`` of the same shape and noise level ``sigma``, whose
first ``num_cond_frames`` latent frames are clean conditioning (0 for text-to-image and text-to-video, 1 for
image-to-video, 2 for video-to-video):

- each frame's noise level is ``sigma`` on a noisy frame and 0 on a conditioning frame;
- ``x_t = eps * sigma_t + x0 * (1 - sigma_t)``, computed in float32 and cast to the model's dtype (so conditioning
  frames of ``x_t`` are the clean latents);
- the target velocity is ``eps - x0`` (float32, every frame);
- on Cosmos3, each item's text span is its caption followed by the end-of-text token ``<|im_end|>`` and the start-of-generation
  token ``<|vision_start|>`` (the ids the model's config names: the text config's ``eos_token_id`` and the root
  ``vision_start_token_id``; 151645 and 151652 on Cosmos3-Nano), as NVIDIA's sequence packer builds the text span of
  an item that has media; every item of the step has media, so every caption gets the two tokens, and the vision
  positions start after them;
- the model predicts the velocity from ``x_t`` and the caption through its family's adapter
  (:mod:`arctic_platform.generation.adapters`; on Cosmos3 ``generation_forward``); conditioning frames predict zero
  and do not count;
- an item's loss is the squared error summed over its noisy frames, divided by all ``C * T * H * W`` elements
  (or by the noisy elements only, with ``normalize_by_active``), with a uniform time weight;
- each item's loss is scaled by ``image_loss_scale`` when it is an image (and that scale is set), else by
  ``loss_scale``; the batch loss is the mean of the scaled item losses. An item is an image when its ``is_image``
  says so, or, when it has no ``is_image``, when it has one latent frame.

The defaults are the Cosmos3-Nano SFT recipe's: ``loss_scale`` 1, ``image_loss_scale`` 1, ``normalize_by_active``
off. The registered loss ``flow_matching`` applies the same reduction to a forward's velocity, target and mask: a
driver that runs ``flow_matching_step`` calls it on the step's outputs, and Arctic's loss pipeline refuses a request
for it, since its model forward returns no velocity (``PIPELINE_REFUSAL``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from dataclasses import fields
from dataclasses import replace
from typing import Any
from typing import Mapping
from typing import Sequence

import torch
from torch import nn

from arctic_platform.common.registry import register_loss_fn
from arctic_platform.generation.adapters import adapter_for
from arctic_platform.generation.forward import GenerationForwardConfig
from arctic_platform.generation.forward import unwrap_generator

LOSS_NAME = "flow_matching"


@dataclass(frozen=True)
class FlowMatchingConfig:
    """How the loss is scaled and reduced (Cosmos3-Nano SFT defaults), and the forward's numbers (by default the
    checkpoint's, ``GenerationForwardConfig``)."""

    loss_scale: float = 1.0
    image_loss_scale: float | None = 1.0
    normalize_by_active: bool = False
    forward: GenerationForwardConfig = GenerationForwardConfig()

    @classmethod
    def from_value(cls, value: FlowMatchingConfig | Mapping[str, Any] | None) -> FlowMatchingConfig:
        """A config from ``None`` (defaults), a ``FlowMatchingConfig`` or a mapping of its field names.

        A mapping may also name ``GenerationForwardConfig`` fields; any other key raises ``ValueError``.
        """
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise ValueError(f"config must be a FlowMatchingConfig or a mapping, got {type(value).__name__}")
        own = {f.name for f in fields(cls)} - {"forward"}
        forward_names = {f.name for f in fields(GenerationForwardConfig)}
        unknown = set(value) - own - forward_names
        if unknown:
            raise ValueError(f"unknown flow-matching config keys {sorted(unknown)}")
        config = cls(**{k: value[k] for k in value if k in own})
        forward = {k: value[k] for k in value if k in forward_names}
        return replace(config, forward=replace(config.forward, **forward)) if forward else config


def condition_mask(num_frames: int, num_cond_frames: int) -> torch.Tensor:
    """``[T]`` float32: 1 on the first ``num_cond_frames`` (clean conditioning) frames, 0 on the noisy ones."""
    return (torch.arange(num_frames) < num_cond_frames).to(torch.float32)


def noise_item(
    x0: torch.Tensor, noise: torch.Tensor, sigma: torch.Tensor, num_cond_frames: int, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(x_t, target)`` of one ``[C, T, H, W]`` item: ``x_t`` in ``dtype``, the target in float32."""
    clean = x0.to(torch.float32)
    eps = noise.to(device=clean.device, dtype=torch.float32)
    mask = condition_mask(clean.shape[1], num_cond_frames).to(clean.device)
    frame_sigma = sigma.to(device=clean.device, dtype=torch.float32).reshape(1) * (1.0 - mask)
    frame_sigma = frame_sigma.view(-1, 1, 1)  # [T, 1, 1], broadcast over (T, H, W)
    x_t = (eps * frame_sigma + clean * (1 - frame_sigma)).to(dtype)
    return x_t, eps - clean


def per_item_flow_loss(
    velocity: torch.Tensor, target: torch.Tensor, velocity_mask: torch.Tensor, *, normalize_by_active: bool = False
) -> torch.Tensor:
    """One item's loss: squared error over its noisy frames over ``C*T*H*W`` (or over the noisy elements)."""
    if velocity.shape != target.shape:
        raise ValueError(f"velocity {tuple(velocity.shape)} and target {tuple(target.shape)} differ in shape")
    if velocity_mask.shape != (velocity.shape[1],):
        raise ValueError(f"velocity_mask has shape {tuple(velocity_mask.shape)}, expected ({velocity.shape[1]},)")
    error = (velocity - target.to(velocity.device)) ** 2
    error = error.to(torch.promote_types(error.dtype, torch.float32))
    keep = velocity_mask.to(device=error.device, dtype=error.dtype).view(1, -1, 1, 1)
    total = (error * keep).sum()
    if normalize_by_active:
        active = keep.sum() * velocity.shape[0] * velocity.shape[2] * velocity.shape[3]
        return total / active.clamp(min=1)
    return total / velocity.numel()


def reduce_flow_loss(
    velocity: Sequence[torch.Tensor],
    target: Sequence[torch.Tensor],
    velocity_mask: Sequence[torch.Tensor],
    *,
    config: FlowMatchingConfig | Mapping[str, Any] | None = None,
    is_image: Sequence[bool | None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(loss, per_item_loss[B])`` of a batch: the mean of the item losses, each scaled by its modality's scale.

    ``is_image[i]`` (``None`` or absent: one latent frame means an image) picks ``image_loss_scale`` for an image
    when that scale is set, otherwise ``loss_scale``.
    """
    config = FlowMatchingConfig.from_value(config)
    if not (len(velocity) == len(target) == len(velocity_mask)) or not velocity:
        raise ValueError("velocity, target and velocity_mask must be non-empty lists of the same length")
    per_item = torch.stack(
        [
            per_item_flow_loss(v, t, m, normalize_by_active=config.normalize_by_active)
            for v, t, m in zip(velocity, target, velocity_mask)
        ]
    )
    if is_image is None:
        is_image = [None] * len(velocity)
    if len(is_image) != len(velocity):
        raise ValueError(f"is_image has {len(is_image)} entries for {len(velocity)} items")
    images = [v.shape[1] == 1 if flag is None else bool(flag) for v, flag in zip(velocity, is_image)]
    scales = torch.tensor(
        [
            config.image_loss_scale if image and config.image_loss_scale is not None else config.loss_scale
            for image in images
        ],
        dtype=per_item.dtype,
        device=per_item.device,
    )
    return (per_item * scales).mean(), per_item


def _check_items(items: Sequence[Mapping[str, Any]], sigmas: torch.Tensor, noise: Sequence[torch.Tensor]) -> None:
    if not items:
        raise ValueError("flow_matching_step needs at least one item")
    if sigmas.ndim != 1 or sigmas.shape[0] != len(items):
        raise ValueError(f"sigmas must have shape [{len(items)}], got {tuple(sigmas.shape)}")
    if len(noise) != len(items):
        raise ValueError(f"noise has {len(noise)} entries for {len(items)} items")
    channels = None
    for index, (item, eps) in enumerate(zip(items, noise)):
        for key in ("input_ids", "latents", "num_cond_frames"):
            if key not in item:
                raise ValueError(f"item {index} has no {key!r}")
        latents = item["latents"]
        if latents.ndim != 4:
            raise ValueError(f"item {index}: latents must be [C, T, H, W], got {tuple(latents.shape)}")
        if channels is not None and latents.shape[0] != channels:
            raise ValueError(f"item {index}: latents have {latents.shape[0]} channels, item 0 has {channels}")
        channels = latents.shape[0]
        if tuple(eps.shape) != tuple(latents.shape):
            raise ValueError(
                f"item {index}: noise {tuple(eps.shape)} is not shaped like latents {tuple(latents.shape)}"
            )
        ids = item["input_ids"]
        if ids.ndim != 1 or ids.numel() == 0 or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"item {index}: input_ids must be a non-empty integer [N] tensor")
        cond = item["num_cond_frames"]
        if isinstance(cond, bool) or not isinstance(cond, int) or not 0 <= cond < latents.shape[1]:
            raise ValueError(
                f"item {index}: num_cond_frames must be an int in [0, {latents.shape[1]}) "
                f"(at least one noisy frame), got {cond!r}"
            )
        if item.get("is_image") is not None and not isinstance(item["is_image"], bool):
            raise ValueError(f"item {index}: is_image must be a bool when given, got {item['is_image']!r}")
        fps = item.get("fps")
        if fps is not None and (
            isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0
        ):
            raise ValueError(f"item {index}: fps must be a positive number when given, got {fps!r}")
        if not torch.isfinite(sigmas[index]) or not 0.0 <= float(sigmas[index]) <= 1.0:
            raise ValueError(f"item {index}: sigma must be in [0, 1], got {float(sigmas[index])}")


def _single_token_id(value: Any, name: str) -> int:
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError(f"the model config's {name} must name one token id, got {value!r}")
        value = value[0]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"the model config has no usable {name} (got {value!r})")
    return value


def generation_text_suffix(model: nn.Module) -> tuple[int, int]:
    """``(eos_token_id, start_of_generation_id)``: the two tokens that close the caption of an item with media.

    They are ``<|im_end|>`` (the text config's ``eos_token_id``) and ``<|vision_start|>`` (the root config's
    ``vision_start_token_id``), 151645 and 151652 on Cosmos3-Nano. A config without either is refused.
    """
    config = unwrap_generator(model).config
    text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
    eos = _single_token_id(getattr(text_config, "eos_token_id", None), "eos_token_id")
    start = _single_token_id(getattr(config, "vision_start_token_id", None), "vision_start_token_id")
    return eos, start


def pack_text_span(input_ids: torch.Tensor, suffix: Sequence[int]) -> torch.Tensor:
    """An item's text span ``[N + len(suffix)]``: its caption ids then ``suffix`` (the caption's dtype, device)."""
    tail = torch.tensor(list(suffix), dtype=input_ids.dtype, device=input_ids.device)
    return torch.cat([input_ids.reshape(-1), tail])


def flow_matching_step(
    model: nn.Module,
    items: Sequence[Mapping[str, Any]],
    *,
    sigmas: torch.Tensor,
    noise: Sequence[torch.Tensor],
    config: FlowMatchingConfig | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Noise the items, run the model over them, and score the predicted velocity.

    ``model`` is a ``cosmos3_generator`` or ``diffusers_generator`` model (PEFT- or data-parallel-wrapped or not), run
    through its family's adapter (:mod:`arctic_platform.generation.adapters`); ``items`` hold ``input_ids`` ``[N]``
    (the caption ids only), ``latents`` ``[C, T, H, W]`` and ``num_cond_frames`` (and optionally ``fps``, a positive
    frame rate); ``sigmas`` ``[B]`` and ``noise`` (shaped like each item's latents) are the caller's draws. On Cosmos3
    each caption is packed as ``input_ids + [<|im_end|>, <|vision_start|>]`` (``generation_text_suffix``).

    Returns ``loss`` (scalar, differentiable), ``per_item_loss`` ``[B]``, and per item ``x_t`` (model dtype),
    ``target`` (float32), ``velocity`` (model dtype) and ``velocity_mask`` (bool ``[T]``, the frames that count).
    """
    config = FlowMatchingConfig.from_value(config)
    sigmas = torch.as_tensor(sigmas)
    _check_items(items, sigmas, noise)
    adapter = adapter_for(model)
    adapter.check_items(items)
    reference = adapter.reference_parameter(model)
    dtype, device = reference.dtype, reference.device
    x_t, target, velocity_mask = [], [], []
    for item, eps, sigma in zip(items, noise, sigmas):
        latents = item["latents"].to(device)
        noisy, velocity_target = noise_item(latents, eps.to(device), sigma, item["num_cond_frames"], dtype)
        x_t.append(noisy)
        target.append(velocity_target)
        velocity_mask.append(torch.arange(latents.shape[1], device=device) >= item["num_cond_frames"])
    velocity = adapter.velocity(model, items, x_t, sigmas.to(torch.float32), config=config.forward)
    loss, per_item = reduce_flow_loss(
        velocity, target, velocity_mask, config=config, is_image=[item.get("is_image") for item in items]
    )
    return {
        "loss": loss,
        "per_item_loss": per_item,
        "x_t": x_t,
        "target": target,
        "velocity": velocity,
        "velocity_mask": velocity_mask,
    }


def _field(name: str, model_outputs: Mapping[str, Any], batch: Mapping[str, Any]) -> Any:
    if name in model_outputs:
        return model_outputs[name]
    if name in batch:
        return batch[name]
    raise ValueError(f"{LOSS_NAME} requires {name!r} in the model outputs or the batch (per item, as lists)")


def _as_list(value: Any) -> list[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        return list(value.unbind(0))
    return list(value)


# Why Arctic's loss pipeline refuses this loss (registry.DRIVER_LOSS_FNS).
PIPELINE_REFUSAL = (
    f"the {LOSS_NAME!r} loss needs a driver that runs flow_matching_step (arctic_platform.generation) and passes its"
    " velocity to the loss; Arctic's loss pipeline (run_pipeline) cannot run it, since its model forward returns no"
    " velocity"
)


def _refuse_pipeline_request(request: dict) -> None:
    """The coordinator's admission (``prepare_request_loss``): a pipeline request for this loss is refused."""
    raise ValueError(PIPELINE_REFUSAL)


def _refuse_pipeline_window(context: dict, config: dict) -> None:
    """``run_pipeline``'s check before the model forward: a pipeline call for this loss is refused."""
    raise ValueError(PIPELINE_REFUSAL)


@register_loss_fn(LOSS_NAME, batching_callback=_refuse_pipeline_request, validation_callback=_refuse_pipeline_window)
def flow_matching_loss(
    model_outputs: dict,
    batch: dict,
    meta: dict,
    config: dict,
    device: str,
) -> tuple[torch.Tensor, dict]:
    """The flow-matching loss of a generation forward's predicted velocity (``flow_matching_step``'s reduction).

    Reads per item ``velocity`` (from the model outputs), ``target`` and ``velocity_mask`` (from the model outputs or
    the batch), and optionally per item ``is_image`` (from either). ``config`` may set ``loss_scale``,
    ``image_loss_scale`` and ``normalize_by_active``.

    Only a driver that calls ``flow_matching_step`` supplies ``velocity``: it calls this loss itself with the step's
    ``velocity``, ``target`` and ``velocity_mask``. Arctic's loss pipeline cannot, so ``run_pipeline`` and the
    coordinator refuse a request for this loss before the model forward (``PIPELINE_REFUSAL``).
    """
    del meta, device
    allowed = {"loss_scale", "image_loss_scale", "normalize_by_active"}
    unknown = set(config or {}) - allowed
    if unknown:
        raise ValueError(f"{LOSS_NAME} does not take config keys {sorted(unknown)}; it takes {sorted(allowed)}")
    if "velocity" not in model_outputs:
        raise ValueError(f"{LOSS_NAME} requires model_outputs['velocity']: {PIPELINE_REFUSAL}")
    velocity = _as_list(model_outputs["velocity"])
    target = _as_list(_field("target", model_outputs, batch))
    velocity_mask = _as_list(_field("velocity_mask", model_outputs, batch))
    is_image = model_outputs.get("is_image", batch.get("is_image"))
    loss, per_item = reduce_flow_loss(
        velocity,
        target,
        velocity_mask,
        config=dict(config or {}),
        is_image=None if is_image is None else list(is_image),
    )
    metrics = {"flow_matching_loss": float(loss.detach().item())}
    return loss, metrics
