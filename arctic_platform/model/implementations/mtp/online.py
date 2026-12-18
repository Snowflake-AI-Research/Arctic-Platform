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
"""Online MTP training: a frozen target plus a trainable multi-token-prediction head.

The target runs inside the training step. For each row of a packed ``[1, T]`` window (rows start where
``position_ids`` is 0) it yields the final post-norm hidden states ``h``; the head reads ``(h[t], x[t+1])`` and is
trained with cross entropy to predict ``x[t+2]``. The loss weight of head position ``t`` is the platform's
prediction-aligned ``loss_mask[t+1]``: the token ``x[t+2]`` is supervised exactly when the logits at ``t+1`` that
predict it are. Rows shorter than three tokens, or with no supervised target, carry no loss.

``save_pretrained`` writes the head the way a checkpoint carries it: ``model.safetensors`` with ``mtp.*`` tensors and
the target's ``config.json``. A serving stack that loads the MTP module from a draft path reads that directory.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any
from typing import Optional

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from torch.utils.checkpoint import checkpoint

from ..dflash2.online import row_spans
from ..dflash2.online import text_backbone
from .qwen35 import NATIVE_PREFIX
from .qwen35 import Qwen35MTPHead

logger = logging.getLogger(__name__)

HEAD_WEIGHTS = "model.safetensors"
_INDEX = "model.safetensors.index.json"


def row_supervision(prediction_mask: torch.Tensor) -> Optional[torch.Tensor]:
    """Loss weights of the head positions of one row, or ``None`` when the row cannot train the head.

    ``prediction_mask`` is the platform ``loss_mask`` of the row, ``[..., L]``: entry ``i`` weights the logits at ``i``
    that predict token ``i + 1``. Head position ``t`` (``0 <= t <= L - 3``) predicts token ``t + 2``, whose logits sit at
    ``t + 1``, so its weight is ``prediction_mask[t + 1]``.
    """
    length = prediction_mask.shape[-1]
    if length < 3:
        return None
    weights = prediction_mask[..., 1 : length - 1]
    return weights if bool((weights > 0.5).any()) else None


def read_native_mtp_tensors(model_path: str) -> dict[str, torch.Tensor]:
    """The ``mtp.*`` tensors of a checkpoint directory or Hugging Face repo id (empty when it has none).

    Only the shards that hold them are read. A checkpoint exported from a fine-tuning job usually has none, because
    the Hugging Face model classes drop ``mtp.*`` on load; the base model it came from still does.
    """
    directory = model_path
    if not os.path.isdir(model_path):
        from huggingface_hub import hf_hub_download

        try:
            index_path = hf_hub_download(model_path, _INDEX)
        except Exception:
            index_path = None
        if index_path is None:
            shard_files = {HEAD_WEIGHTS: [hf_hub_download(model_path, HEAD_WEIGHTS)]}
        else:
            weight_map = json.loads(Path(index_path).read_text())["weight_map"]
            shards = sorted({shard for name, shard in weight_map.items() if name.startswith(NATIVE_PREFIX)})
            shard_files = {shard: [hf_hub_download(model_path, shard)] for shard in shards}
        paths = [path for files in shard_files.values() for path in files]
    else:
        index = Path(directory, _INDEX)
        if index.is_file():
            weight_map = json.loads(index.read_text())["weight_map"]
            paths = [
                str(Path(directory, shard))
                for shard in sorted({s for n, s in weight_map.items() if n.startswith(NATIVE_PREFIX)})
            ]
        elif Path(directory, HEAD_WEIGHTS).is_file():
            paths = [str(Path(directory, HEAD_WEIGHTS))]
        else:
            paths = []
    tensors: dict[str, torch.Tensor] = {}
    for path in paths:
        with safe_open(path, framework="pt") as handle:
            for name in handle.keys():
                if name.startswith(NATIVE_PREFIX):
                    tensors[name] = handle.get_tensor(name)
    return tensors


def _chunk_ce(
    hidden: torch.Tensor, labels: torch.Tensor, head_weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Summed FP32 cross entropy and top-1 hit count of one chunk of head outputs against the target's LM head."""
    logits = torch.nn.functional.linear(hidden, head_weight).float()
    return (
        torch.nn.functional.cross_entropy(logits, labels, reduction="sum"),
        (logits.argmax(dim=-1) == labels).sum().float(),
    )


class MTPOnlineModel(nn.Module):
    def __init__(
        self,
        target: nn.Module,
        head: nn.Module,
        *,
        objective_chunk_tokens: int = 4096,
        source_config_json: str | None = None,
    ) -> None:
        super().__init__()
        self.target = target
        self.head = head
        # The DSS worker reads ``model.config`` for a few generic purposes; expose the target's.
        self.config = target.config
        for param in self.target.parameters():
            param.requires_grad_(False)
        self.target.eval()
        self.objective_chunk_tokens = objective_chunk_tokens
        self._source_config_json = source_config_json

    def train(self, mode: bool = True) -> "MTPOnlineModel":
        super().train(mode)
        self.target.eval()  # the target is frozen and must never leave eval mode
        return self

    @torch.no_grad()
    def target_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Final post-norm hidden states of one row, ``[1, L, H]``: what the target's LM head reads."""
        self.target.eval()
        return text_backbone(self.target)(input_ids=input_ids, use_cache=False).last_hidden_state

    def _row_loss(self, ids: torch.Tensor, hidden: torch.Tensor, weights: torch.Tensor):
        length = ids.shape[1]
        embeds = self.target.get_input_embeddings()(ids[:, 1 : length - 1])
        positions = torch.arange(1, length - 1, device=ids.device).unsqueeze(0)
        out = self.head(embeds, hidden[:, : length - 2], positions)
        select = weights[0] > 0.5
        picked = out[0][select]
        labels = ids[0, 2:length][select]
        head_weight = self.target.get_output_embeddings().weight
        total = picked.new_zeros((), dtype=torch.float32)
        correct = picked.new_zeros((), dtype=torch.float32)
        chunk = self.objective_chunk_tokens
        for start in range(0, picked.shape[0], chunk):
            ce, hits = checkpoint(
                _chunk_ce,
                picked[start : start + chunk],
                labels[start : start + chunk],
                head_weight,
                use_reentrant=False,
            )
            total = total + ce
            correct = correct + hits
        return total, correct, int(select.sum())

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
        **_: Any,
    ) -> dict[str, Any]:
        """``loss_mask`` is the platform's prediction-aligned mask over the packed window (see ``row_supervision``)."""
        if loss_mask is None:
            raise ValueError("MTP training needs a loss_mask marking the supervised tokens")
        if position_ids is None:
            position_ids = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)

        loss_sum = None
        hit_sum = None
        count = 0
        for start, end in row_spans(position_ids):
            weights = row_supervision(loss_mask[:, start:end])
            if weights is None:
                continue  # too short, or nothing supervised: this row cannot train the head
            ids = input_ids[:, start:end]
            ce, hits, n = self._row_loss(ids, self.target_hidden(ids), weights)
            loss_sum = ce if loss_sum is None else loss_sum + ce
            hit_sum = hits if hit_sum is None else hit_sum + hits
            count += n

        if loss_sum is None:
            # No usable row in this window (e.g. a padding window): a zero that stays connected to the head so every
            # rank still takes part in the backward pass.
            zero = sum(p.float().sum() for p in self.head.parameters() if p.requires_grad) * 0.0
            return {"loss": zero, "mtp_terms": {}}

        loss = loss_sum / count
        terms = {
            "ce": (loss_sum.detach(), torch.tensor(float(count), device=loss_sum.device)),
            "accuracy": (hit_sum.detach(), torch.tensor(float(count), device=loss_sum.device)),
        }
        return {"loss": loss, "mtp_terms": terms}

    # --- serving-ready export: the head under its checkpoint names ----------------------------------------------
    def save_pretrained(
        self, save_directory: str | Path, *, state_dict: Optional[dict[str, torch.Tensor]] = None, **_: Any
    ) -> None:
        """Write ``model.safetensors`` (``mtp.*``) and ``config.json`` (the target's) to ``save_directory``.

        The DSS worker passes a full-precision ``state_dict`` of this wrapper (the ZeRO checkpoint consolidated on
        rank 0), because under ZeRO-3 the live parameters are empty shards. Its head entries are exported, cast to the
        head's dtype; without one, the live head is written.
        """
        dtype = next(self.head.parameters()).dtype
        if state_dict is not None:
            marker = "head."
            head_state = {key[len(marker) :]: value for key, value in state_dict.items() if key.startswith(marker)}
            missing = [name for name in self.head.state_dict() if "rotary_emb" not in name and name not in head_state]
            if missing:
                raise ValueError(f"state_dict lacks head entries (missing {len(missing)}, e.g. {missing[:3]})")
        else:
            head_state = None
        native = self.head.native_state_dict(head_state)
        tensors = {
            name: (value.detach().to(dtype) if value.is_floating_point() else value.detach()).cpu().contiguous()
            for name, value in native.items()
        }
        directory = Path(save_directory)
        directory.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(directory / HEAD_WEIGHTS), metadata={"format": "pt"})
        config_json = self._source_config_json or self.config.to_json_string()
        (directory / "config.json").write_text(config_json)

    def load_head(self, directory: str | Path) -> None:
        """Weights-only warm start from a directory holding ``mtp.*`` tensors (a base model or this module's export)."""
        tensors = read_native_mtp_tensors(str(directory))
        if not tensors:
            raise ValueError(f"{directory} holds no {NATIVE_PREFIX}* tensors")
        self.head.load_native(tensors)


def _source_config_json(model_path: str) -> str | None:
    """The target's original ``config.json`` text (a local directory or repo id), so the export carries it verbatim."""
    path = Path(model_path, "config.json")
    if path.is_file():
        return path.read_text()
    if os.path.isdir(model_path):
        return None
    try:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(model_path, "config.json")).read_text()
    except Exception:
        logger.warning("could not read config.json of %s; the export will carry the loaded text config", model_path)
        return None


def build_online_model(
    target: nn.Module,
    model_path: str,
    *,
    dtype: torch.dtype,
    attn_implementation: str = "sdpa",
    init: str = "native",
    init_from: str | None = None,
    objective_chunk_tokens: int = 4096,
    seed: int = 0,
) -> MTPOnlineModel:
    """A trainable MTP head for ``target``, initialised from native ``mtp.*`` tensors or at random."""
    text_config = text_backbone(target).config
    head_weight = target.get_output_embeddings().weight
    if head_weight.shape[1] != text_config.hidden_size:
        raise ValueError("the target's LM head does not read its hidden size; cannot attach an MTP head")
    torch.manual_seed(seed)
    head = Qwen35MTPHead(text_config, attn_implementation=attn_implementation).to(dtype=dtype)
    if init == "native":
        source = init_from or model_path
        tensors = read_native_mtp_tensors(source)
        if not tensors:
            raise ValueError(
                f"{source} has no {NATIVE_PREFIX}* tensors to start the MTP head from. A checkpoint exported by a "
                "fine-tuning job drops them: set loader_options.init_from to the base model (or a previous MTP "
                "export), or set loader_options.init to 'random'"
            )
        head.load_native(tensors)
    elif init != "random":
        raise ValueError(f"loader_options.init must be 'native' or 'random', got {init!r}")
    return MTPOnlineModel(
        target,
        head,
        objective_chunk_tokens=objective_chunk_tokens,
        source_config_json=_source_config_json(model_path),
    )
