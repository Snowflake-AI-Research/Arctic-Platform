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
"""pi0.5 flow-matching objective for the processing path (the ``pi05`` loader's model).

Inputs. The prompt (task text, discretized state and image placeholder tokens, as LeRobot's and transformers' pi0.5
processors build it) is ``input_ids`` and ``attention_mask`` on ``kwargs``, right-padded ``[B, S]``. The rest is on
``context``, one row per sample:

- ``pi05_observation_images`` ``[B, cameras, 3, H, W]``: the processor's ``pixel_values``. Sent under its own name
  because ``pixel_values`` is a media leaf that the data plane only splits by a media spec, which pi0.5 has none of.
- ``pi05_observation_image_mask`` ``[B, cameras]`` bool: the processor's ``pixel_attention_mask``.
- ``pi05_actions`` ``[B, chunk_size, max_action_dim]``: normalized actions, zero-padded past the real action
  dimension.
- ``pi05_action_is_pad`` ``[B, chunk_size]`` bool, optional: chunk steps past the end of the episode.
- ``pi05_noise`` ``[B, chunk_size, max_action_dim]`` and ``pi05_timestep`` ``[B]``, optional: an explicit draw
  (parity tests).

A ``state`` tensor is refused: pi0.5 reads the state from its prompt. The loss declares these keys per-sample
(``per_sample_keys``), so packing (``pack_microbatch``, ``pad_packed_microbatch``) leaves them as rows even when
``chunk_size`` equals the prompt width, and they are in ``BATCH_DIM_CONTEXT_KEYS``, so Arctic's request split
(``unpack_batch``) moves them with their rows across data-parallel ranks and microbatches. Both sets are global
(packing runs before the loss is known), so the keys carry a ``pi05_`` prefix: no other loss's ``actions`` or
per-token ``noise`` is held as rows. ``CONTEXT_TO_MODEL_KWARGS`` maps them to the model's forward kwargs.

``config``: ``action_dim`` (required), the real action dimension; ``seed`` (optional), a per-step seed for the
noise and timestep the model draws when they are not sent. Each microbatch and data-parallel rank draws from its
own seed derived from it. Without ``seed`` the draw uses the global RNG, as LeRobot's does.

Loss. The model returns its predicted velocity (``logits``) and the target ``noise - actions``
(``velocity_target``). The loss is their squared error over the first ``action_dim`` dimensions and the steps
``pi05_action_is_pad`` does not mark, averaged over those elements. LeRobot 0.4.4's pi0.5 loss
(``PI05Policy.forward``) slices to the real action dimension and averages; it does not read its batch's ``action_is_pad``, so
without ``pi05_action_is_pad`` this is its loss. Transformers' own ``loss`` (an unmasked mean over all
``chunk_size x max_action_dim``) is ignored. Microbatches of a rank combine weighted by their element counts, and
data-parallel ranks average by the gradient reduction, as LeRobot's ranks do.

Calls. A padded call is sent as built: the loss declares ``REQUIRES_PADDED_ROWS``, so the pipeline neither packs
nor unpads it. A packed call (``input_ids`` ``[1, T]`` with ``context["cu_seqlens"]``, as the dss worker sends) is
rebuilt into right-padded ``[g, L]`` rows before the forward (``rebuild_packed_rows``), ``g`` being the samples'
row count (``pi05_observation_images.shape[0]``); the per-sample keys arrive as ``[g, ...]`` rows either way. Row
``i``'s tokens are the leading run of its ``cu_seqlens`` segment whose ``position_ids`` count ``0, 1, 2, ...``: pack padding
has position 0 per token (``common/packing/pack.py`` ``pad_packed_microbatch``), so the padding
``window_cu_seqlens`` folds into the last row's segment, and tokens past ``cu_seqlens[-1]``, are dropped. A packed call without its
row plan, with a row plan that does not fit ``g`` rows, or under sequence parallelism is refused
(``PI05PackedCallError``).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from .base_loss import REQUIRES_PADDED_ROWS
from .base_loss import BaseLoss
from .functional import _get_sequence_parallel_group
from .packed_reduction import PackedLossReduction
from .packed_reduction import local_mean_packed_loss_reduction

# Mirrors arctic_platform.model.loaders.pi05 (not imported: the processing path must not import the model stack).
NOISE_SEED_KWARG = "noise_seed"
VELOCITY_TARGET_KEY = "velocity_target"

IMAGES_KEY = "pi05_observation_images"
IMAGE_MASK_KEY = "pi05_observation_image_mask"
ACTIONS_KEY = "pi05_actions"
ACTION_IS_PAD_KEY = "pi05_action_is_pad"
NOISE_KEY = "pi05_noise"
TIMESTEP_KEY = "pi05_timestep"

# Context key -> model forward kwarg.
CONTEXT_TO_MODEL_KWARGS = {
    IMAGES_KEY: "pixel_values",
    IMAGE_MASK_KEY: "pixel_attention_mask",
    ACTIONS_KEY: "actions",
    NOISE_KEY: "noise",
    TIMESTEP_KEY: "timestep",
}
_REQUIRED_CONTEXT_KEYS = (IMAGES_KEY, IMAGE_MASK_KEY, ACTIONS_KEY)
# The per-sample keys: the loss's per_sample_keys, and in common/utils/batch.py BATCH_DIM_CONTEXT_KEYS.
PI05_BATCH_DIM_KEYS = frozenset((*CONTEXT_TO_MODEL_KWARGS, ACTION_IS_PAD_KEY))

CU_SEQLENS_KEY = "cu_seqlens"

_SEED_MODULUS = 2**63 - 1


class PI05PackedCallError(ValueError):
    """A pi05_flow call whose token layout cannot be turned into one padded prompt row per sample."""


def _sequence_parallel_size(context: dict) -> int:
    sp_size = context.get("sp_size")
    size = int(sp_size) if isinstance(sp_size, int) and not isinstance(sp_size, bool) else 1
    if _get_sequence_parallel_group() is not None:
        size = max(size, 2)
    return size


def _leading_positions_run(positions: torch.Tensor) -> int:
    """How many leading entries of ``positions`` read ``0, 1, 2, ...``: the real tokens of one packed row."""
    counting = positions == torch.arange(positions.numel(), device=positions.device, dtype=positions.dtype)
    return int(counting.long().cumprod(0).sum())


def rebuild_packed_rows(
    input_ids: torch.Tensor, position_ids: Any, cu_seqlens: Any, rows: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The right-padded ``[rows, L]`` ``input_ids`` and ``attention_mask`` of a packed ``[1, T]`` call.

    See the module docstring for the layout read. Refuses (``PI05PackedCallError``) anything else: positions missing
    or of another width, a segment count other than ``rows``, and a row with no token or with a tail before the last
    row.
    """
    if (
        not torch.is_tensor(input_ids)
        or input_ids.ndim not in (1, 2)
        or (input_ids.ndim == 2 and input_ids.shape[0] != 1)
    ):
        raise PI05PackedCallError(
            f"pi05_flow packed input_ids must be [1, T] or [T], got {tuple(getattr(input_ids, 'shape', ()))}"
        )
    tokens = input_ids.reshape(-1)
    total = tokens.numel()
    if not torch.is_tensor(position_ids) or position_ids.numel() != total or position_ids.ndim > 2:
        raise PI05PackedCallError(
            "pi05_flow packed calls need text position_ids [1, T] matching input_ids to find each row's real tokens,"
            f" got {tuple(getattr(position_ids, 'shape', ()))} for T={total}"
        )
    positions = position_ids.reshape(-1).to(device=tokens.device)
    bounds = torch.as_tensor(cu_seqlens).reshape(-1)
    if bounds.is_floating_point() or bounds.numel() < 2:
        raise PI05PackedCallError(f"pi05_flow {CU_SEQLENS_KEY} must be integer row boundaries, got {cu_seqlens!r}")
    edges = [int(edge) for edge in bounds.tolist()]
    if edges[0] != 0 or any(later < earlier for earlier, later in zip(edges, edges[1:])) or edges[-1] > total:
        raise PI05PackedCallError(
            f"pi05_flow {CU_SEQLENS_KEY} must start at 0, not decrease and end within T={total}, got {edges}"
        )
    segments = list(zip(edges, edges[1:]))
    if len(segments) != rows:
        # window_cu_seqlens (common/packing/windows.py) gives one segment per packed row, padding folded into the last.
        raise PI05PackedCallError(
            f"pi05_flow packed call has {len(segments)} {CU_SEQLENS_KEY} rows for {rows} samples"
        )
    lengths = []
    for index, (start, end) in enumerate(segments):
        length = _leading_positions_run(positions[start:end])
        if length == 0 or (index < rows - 1 and length != end - start):
            raise PI05PackedCallError(
                f"pi05_flow packed row {index} ({CU_SEQLENS_KEY} {start}:{end}) has {length} tokens counting"
                " position_ids 0, 1, ...: its row plan does not match the samples (only the last row may carry"
                " padding)"
            )
        lengths.append(length)
    width = max(lengths)
    rebuilt = tokens.new_zeros(rows, width)
    attention_mask = torch.zeros(rows, width, dtype=torch.long, device=tokens.device)
    for index, ((start, _), length) in enumerate(zip(segments, lengths)):
        rebuilt[index, :length] = tokens[start : start + length]
        attention_mask[index, :length] = 1
    return rebuilt, attention_mask


def _prompt_rows(context: dict, rows: int) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """``(input_ids, attention_mask, packed)``: the call's ``[rows, L]`` prompt, rebuilt from a packed call.

    A padded call needs its ``attention_mask``, shaped like ``input_ids``.
    """
    if _sequence_parallel_size(context) > 1:
        raise PI05PackedCallError("pi05_flow runs without sequence parallelism: a prompt row may not be split")
    input_ids = _tensor(context, "input_ids")
    cu_seqlens = context.get(CU_SEQLENS_KEY)
    if cu_seqlens is not None:
        assert input_ids is not None
        prompt, attention_mask = rebuild_packed_rows(input_ids, context.get("position_ids"), cu_seqlens, rows)
        return prompt, attention_mask, True
    if input_ids is None or input_ids.ndim != 2:
        raise ValueError("pi05_flow requires padded [B, S] input_ids (the pi0.5 prompt)")
    if input_ids.shape[0] != rows:
        raise PI05PackedCallError(
            f"pi05_flow input_ids has {input_ids.shape[0]} rows for {rows} samples and no {CU_SEQLENS_KEY}: a packed"
            " call needs its row plan"
        )
    attention_mask = _tensor(context, "attention_mask")
    # Padded rows reach the model as sent (REQUIRES_PADDED_ROWS): without their mask it would attend to the padding.
    if attention_mask is None or attention_mask.shape != input_ids.shape:
        raise ValueError(
            f"pi05_flow padded input_ids {tuple(input_ids.shape)} need an attention_mask of the same shape, got"
            f" {None if attention_mask is None else tuple(attention_mask.shape)}"
        )
    return input_ids, attention_mask, False


def _action_dim(config: dict, max_action_dim: int | None = None) -> int:
    action_dim = config.get("action_dim")
    if isinstance(action_dim, bool) or not isinstance(action_dim, int) or action_dim < 1:
        raise ValueError(f"pi05_flow config action_dim must be a positive integer, got {action_dim!r}")
    if max_action_dim is not None and action_dim > max_action_dim:
        raise ValueError(
            f"pi05_flow config action_dim={action_dim} exceeds the actions' last dimension {max_action_dim}"
        )
    return action_dim


def _seed(config: dict) -> int | None:
    seed = config.get("seed")
    if seed is None:
        return None
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"pi05_flow config seed must be an integer, got {seed!r}")
    return seed


def _data_parallel_rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return 0


def microbatch_seed(seed: int, rank: int, index: int) -> int:
    """The seed of microbatch ``index`` on ``rank`` for the step seed ``seed``: distinct per rank and microbatch."""
    return ((seed * 1_000_003 + rank) * 1_000_003 + index) % _SEED_MODULUS


def _tensor(context: dict, key: str) -> torch.Tensor | None:
    value = context.get(key)
    if value is None:
        return None
    if not torch.is_tensor(value):
        raise ValueError(f"pi05_flow context[{key!r}] must be a tensor, got {type(value).__name__}")
    return value


def _valid_mask(context: dict, actions: torch.Tensor) -> torch.Tensor | None:
    """``~pi05_action_is_pad`` as ``[B, chunk_size]`` bool, or None when every step counts."""
    action_is_pad = _tensor(context, ACTION_IS_PAD_KEY)
    if action_is_pad is None:
        return None
    return ~action_is_pad.to(device=actions.device, dtype=torch.bool)


def _element_count(context: dict, config: dict) -> int:
    actions = _tensor(context, ACTIONS_KEY)
    if actions is None:
        raise ValueError(f"pi05_flow requires context[{ACTIONS_KEY!r}]")
    action_dim = _action_dim(config, actions.shape[-1])
    valid = _valid_mask(context, actions)
    steps = actions.shape[0] * actions.shape[1] if valid is None else int(valid.sum())
    return steps * action_dim


class PI05FlowLoss(BaseLoss):
    name = "pi05_flow"
    capabilities = frozenset({REQUIRES_PADDED_ROWS})
    per_sample_keys = PI05_BATCH_DIM_KEYS

    def __init__(self) -> None:
        self._forward_calls = 0

    def validation_callback(self, context: dict, config: dict) -> None:
        if context.get("state") is not None:
            raise ValueError("pi05_flow takes no state tensor: pi0.5 reads the state from its prompt tokens")
        missing = [key for key in _REQUIRED_CONTEXT_KEYS if context.get(key) is None]
        if missing:
            raise ValueError(f"pi05_flow requires context keys {missing}")
        _seed(config)
        images, image_mask = _tensor(context, IMAGES_KEY), _tensor(context, IMAGE_MASK_KEY)
        actions = _tensor(context, ACTIONS_KEY)
        assert images is not None and image_mask is not None and actions is not None
        if images.ndim != 5:
            raise ValueError(f"pi05_flow {IMAGES_KEY} must be [B, cameras, 3, H, W], got {tuple(images.shape)}")
        batch_size = images.shape[0]
        _prompt_rows(context, batch_size)
        if image_mask.shape != images.shape[:2] or image_mask.dtype != torch.bool:
            raise ValueError(
                f"pi05_flow {IMAGE_MASK_KEY} must be a bool [B, cameras] = {tuple(images.shape[:2])}, got"
                f" {image_mask.dtype} {tuple(image_mask.shape)}"
            )
        if actions.ndim != 3 or not actions.is_floating_point():
            raise ValueError(
                f"pi05_flow {ACTIONS_KEY} must be a float [B, chunk_size, max_action_dim], got {tuple(actions.shape)}"
            )
        _action_dim(config, actions.shape[-1])
        action_is_pad = _tensor(context, ACTION_IS_PAD_KEY)
        if action_is_pad is not None and (
            action_is_pad.shape != actions.shape[:2] or action_is_pad.dtype != torch.bool
        ):
            raise ValueError(
                f"pi05_flow {ACTION_IS_PAD_KEY} must be a bool [B, chunk_size] = {tuple(actions.shape[:2])}, got"
                f" {action_is_pad.dtype} {tuple(action_is_pad.shape)}"
            )
        noise, timestep = _tensor(context, NOISE_KEY), _tensor(context, TIMESTEP_KEY)
        if noise is not None and noise.shape != actions.shape:
            raise ValueError(f"pi05_flow {NOISE_KEY} must have the actions' shape {tuple(actions.shape)}")
        if timestep is not None and timestep.shape != (batch_size,):
            raise ValueError(f"pi05_flow {TIMESTEP_KEY} must be [B] = ({batch_size},), got {tuple(timestep.shape)}")
        rows = {key: value.shape[0] for key, value in ((IMAGE_MASK_KEY, image_mask), (ACTIONS_KEY, actions))}
        if any(count != batch_size for count in rows.values()):
            raise ValueError(f"pi05_flow rows disagree: {IMAGES_KEY} has {batch_size}, {rows}")

    def model_forward_callback(
        self,
        model_kwargs: dict,
        context: dict,
        config: dict,
        output_keys: list[str],
    ) -> None:
        missing = [key for key in _REQUIRED_CONTEXT_KEYS if context.get(key) is None]
        if missing:
            raise ValueError(f"pi05_flow requires context keys {missing}")
        input_ids, attention_mask, packed = _prompt_rows(context, context[IMAGES_KEY].shape[0])
        if packed:
            # The rebuilt rows replace the packed call; its [1, T] positions no longer describe them.
            model_kwargs.pop("position_ids", None)
            model_kwargs["input_ids"], model_kwargs["attention_mask"] = input_ids, attention_mask
        for context_key, model_key in CONTEXT_TO_MODEL_KWARGS.items():
            value = context.get(context_key)
            if value is not None:
                model_kwargs[model_key] = value
        seed = _seed(config)
        if seed is not None:
            model_kwargs[NOISE_SEED_KWARG] = microbatch_seed(seed, _data_parallel_rank(), self._forward_calls)
        self._forward_calls += 1
        output_keys.append(VELOCITY_TARGET_KEY)

    def packed_reduction_callback(
        self,
        microbatches: Sequence[dict],
        config: dict,
        loss_fn_name: str,
    ) -> PackedLossReduction:
        del loss_fn_name
        return local_mean_packed_loss_reduction([_element_count(microbatch, config) for microbatch in microbatches])

    def output_callback(self, model_outputs: dict) -> None:
        model_outputs.pop("logits", None)
        model_outputs.pop("loss", None)  # transformers' unmasked mean, not this objective
        model_outputs.pop(VELOCITY_TARGET_KEY, None)

    def loss(
        self,
        model_outputs: dict,
        batch: dict,
        meta: dict,
        config: dict,
        device: str,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        del device
        predicted = model_outputs.get("logits")
        target = model_outputs.get(VELOCITY_TARGET_KEY)
        if predicted is None or target is None:
            raise ValueError(
                f"pi05_flow needs the pi05 loader's model: its forward returns 'logits' and {VELOCITY_TARGET_KEY!r}"
            )
        if predicted.shape != target.shape:
            raise ValueError(f"pi05_flow logits {tuple(predicted.shape)} and target {tuple(target.shape)} differ")
        context = {**meta, **batch}
        action_dim = _action_dim(config, predicted.shape[-1])
        squared_error = (predicted.float() - target.float()).square()[:, :, :action_dim]
        valid = _valid_mask(context, predicted)
        if valid is None:
            loss = squared_error.mean()
            steps = squared_error.shape[0] * squared_error.shape[1]
        else:
            if valid.shape != squared_error.shape[:2]:
                raise ValueError(
                    f"pi05_flow {ACTION_IS_PAD_KEY} {tuple(valid.shape)} does not match the action chunk"
                    f" {tuple(squared_error.shape[:2])}"
                )
            steps = int(valid.sum())
            # Every step padded: a zero that keeps the graph connected, so the backward still runs on every rank.
            weights = valid.unsqueeze(-1).to(squared_error.dtype)
            loss = (squared_error * weights).sum() / max(steps * action_dim, 1)
        metrics: dict[str, Any] = {"action_steps_count": steps}
        return loss, metrics
