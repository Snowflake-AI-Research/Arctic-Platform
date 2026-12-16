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
"""Supervised fine-tuning of Qwen3-TTS-12Hz on prepared audio codes.

A row is a transcript's token ids, its target audio as codec codes (``[frames, num_code_groups]``, from
Qwen3-TTS-Tokenizer-12Hz) and the reference audio's 128-bin mel features. ``build_sft_batch`` lays rows out as the
model's two-track prompt (text track and codec track, summed per position) in the layout of Qwen3-TTS's
``finetuning/dataset.py``; ``Qwen3TTSSFTModel`` computes the training loss.

The loss follows the conditioning of ``Qwen3TTSForConditionalGeneration.generate``, which is not what the upstream
``finetuning/sft_12hz.py`` computes:

- text embeddings go through ``talker.text_projection``, as in generation (the upstream script adds them unprojected,
  which fails outright on 0.6B, whose text and talker widths differ);
- the talker's labels are shifted once (the upstream script passes shifted labels to a loss that shifts again, so
  it trains each position on the code two frames ahead);
- the code predictor of frame ``j`` is conditioned on the talker hidden state that predicts frame ``j``'s first code,
  as in generation (the upstream script takes the state one position later and shifts its labels twice as well).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

# Weight of the code predictor's loss next to the talker's, as in upstream fine-tuning.
SUB_TALKER_LOSS_WEIGHT = 0.3
# Position of the speaker embedding in the codec track of every row.
SPEAKER_SLOT = 6
# Leading positions before the text: three chat-template tokens, then four codec control positions and tts_bos.
_PREFIX = 8
# Trailing chat-template tokens the upstream dataset cuts from the tokenized assistant text.
_TEMPLATE_TAIL = 5


def assistant_text(text: str) -> str:
    """The chat-template text a transcript is tokenized from (its token ids minus the last 5 make ``text_ids``)."""
    return f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"


def build_sft_batch(rows: Sequence[dict[str, Any]], config: Any) -> dict[str, torch.Tensor]:
    """The two-track training batch of ``rows`` (``text_ids``, ``audio_codes``, ``ref_mel`` each).

    ``text_ids`` are the token ids of ``assistant_text(transcript)`` without the last 5 tokens, ``audio_codes`` a
    ``[frames, num_code_groups]`` integer array and ``ref_mel`` a ``[frames, 128]`` float array. ``config`` is the
    checkpoint's ``Qwen3TTSConfig``.
    """
    talker = config.talker_config
    groups = int(talker.num_code_groups)
    texts = [torch.as_tensor(row["text_ids"], dtype=torch.long).reshape(-1) for row in rows]
    codes = [torch.as_tensor(row["audio_codes"], dtype=torch.long) for row in rows]
    for index, (text, code) in enumerate(zip(texts, codes)):
        if text.numel() < 4:
            raise ValueError(f"row {index}: text_ids must hold the 3 template tokens and at least one text token")
        if code.ndim != 2 or code.shape[1] != groups or code.shape[0] < 1:
            raise ValueError(f"row {index}: audio_codes must be [frames, {groups}], got {tuple(code.shape)}")
    lengths = [text.numel() + code.shape[0] for text, code in zip(texts, codes)]
    width = max(lengths) + _PREFIX
    batch_size = len(rows)

    input_ids = torch.zeros((batch_size, width, 2), dtype=torch.long)
    codec_ids = torch.zeros((batch_size, width, groups), dtype=torch.long)
    text_embedding_mask = torch.zeros((batch_size, width), dtype=torch.bool)
    codec_embedding_mask = torch.zeros((batch_size, width), dtype=torch.bool)
    codec_mask = torch.zeros((batch_size, width), dtype=torch.bool)
    attention_mask = torch.zeros((batch_size, width), dtype=torch.long)
    codec_0_labels = torch.full((batch_size, width), -100, dtype=torch.long)

    for row, (text, code) in enumerate(zip(texts, codes)):
        text_len, frames = text.numel(), code.shape[0]
        text_end = _PREFIX + text_len - 3  # tts_eos position
        audio_start = _PREFIX + text_len - 1
        audio_end = audio_start + frames
        input_ids[row, :3, 0] = text[:3]
        input_ids[row, 3:7, 0] = config.tts_pad_token_id
        input_ids[row, 7, 0] = config.tts_bos_token_id
        input_ids[row, _PREFIX:text_end, 0] = text[3:]
        input_ids[row, text_end, 0] = config.tts_eos_token_id
        input_ids[row, text_end + 1 : _PREFIX + text_len + frames, 0] = config.tts_pad_token_id
        text_embedding_mask[row, : _PREFIX + text_len + frames] = True

        input_ids[row, 3:8, 1] = torch.tensor(
            [talker.codec_nothink_id, talker.codec_think_bos_id, talker.codec_think_eos_id, 0, talker.codec_pad_id]
        )
        input_ids[row, _PREFIX : text_end + 1, 1] = talker.codec_pad_id
        input_ids[row, audio_start - 1, 1] = talker.codec_bos_id
        input_ids[row, audio_start:audio_end, 1] = code[:, 0]
        input_ids[row, audio_end, 1] = talker.codec_eos_token_id

        codec_0_labels[row, audio_start:audio_end] = code[:, 0]
        codec_0_labels[row, audio_end] = talker.codec_eos_token_id
        codec_ids[row, audio_start:audio_end] = code
        codec_embedding_mask[row, 3 : _PREFIX + text_len + frames] = True
        codec_embedding_mask[row, SPEAKER_SLOT] = False
        codec_mask[row, audio_start:audio_end] = True
        attention_mask[row, : _PREFIX + text_len + frames] = 1

    ref_mels = [torch.as_tensor(row["ref_mel"], dtype=torch.float32) for row in rows]
    if any(mel.ndim != 2 or mel.shape != ref_mels[0].shape for mel in ref_mels):
        raise ValueError("every row's ref_mel must be [frames, 128] with the same frame count (one reference clip)")
    return {
        "input_ids": input_ids,
        "codec_ids": codec_ids,
        "ref_mels": torch.stack(ref_mels),
        "attention_mask": attention_mask,
        "text_embedding_mask": text_embedding_mask,
        "codec_embedding_mask": codec_embedding_mask,
        "codec_0_labels": codec_0_labels,
        "codec_mask": codec_mask,
    }


class Qwen3TTSSFTModel(nn.Module):
    """A Qwen3-TTS checkpoint whose forward returns its supervised fine-tuning loss on a ``build_sft_batch`` batch.

    The speaker encoder is frozen and its embedding detached; the talker and the code predictor train. The forward
    returns ``loss`` (``talker_loss + SUB_TALKER_LOSS_WEIGHT * sub_talker_loss``, each a mean over its labels) and
    the sums and counts behind both means, so callers can combine shards weighted by their labels. A caller that
    splits one batch over data-parallel ranks passes ``loss_denominators``, the whole batch's talker and code
    predictor label counts: each rank's ``loss`` is then its share of the whole batch's loss.
    """

    def __init__(self, model: nn.Module, sub_talker_loss_weight: float = SUB_TALKER_LOSS_WEIGHT) -> None:
        super().__init__()
        self.model = model
        self.sub_talker_loss_weight = float(sub_talker_loss_weight)
        model.speaker_encoder.requires_grad_(False)
        # The speaker embedding of the last batch, installed at the custom-voice slot when the checkpoint is exported.
        self.register_buffer("speaker_embedding", None, persistent=False)

    @property
    def config(self):
        return self.model.config

    def forward(
        self,
        input_ids: torch.Tensor,
        codec_ids: torch.Tensor,
        ref_mels: torch.Tensor,
        attention_mask: torch.Tensor,
        text_embedding_mask: torch.Tensor,
        codec_embedding_mask: torch.Tensor,
        codec_0_labels: torch.Tensor,
        codec_mask: torch.Tensor,
        loss_denominators: Optional[Sequence[float]] = None,
        **_: Any,
    ) -> dict[str, torch.Tensor]:
        model = self.model
        talker = model.talker
        dtype = next(talker.parameters()).dtype
        with torch.no_grad():
            speaker = model.speaker_encoder(ref_mels.to(dtype))
        self.speaker_embedding = speaker[0].detach()

        text = talker.text_projection(talker.model.text_embedding(input_ids[:, :, 0]))
        embeds = text * text_embedding_mask.unsqueeze(-1).to(dtype)
        codec = talker.model.codec_embedding(input_ids[:, :, 1]) * codec_embedding_mask.unsqueeze(-1).to(dtype)
        codec = codec.clone()
        codec[:, SPEAKER_SLOT, :] = speaker.to(dtype)
        embeds = embeds + codec
        residual_embeddings = talker.code_predictor.get_input_embeddings()
        frame_mask = codec_mask.unsqueeze(-1).to(dtype)
        for group in range(1, codec_ids.shape[-1]):
            embeds = embeds + residual_embeddings[group - 1](codec_ids[:, :, group]) * frame_mask

        outputs = talker(inputs_embeds=embeds, attention_mask=attention_mask, output_hidden_states=True)
        logits = outputs.logits[:, :-1].float()
        labels = codec_0_labels[:, 1:]
        talker_count = (labels != -100).sum()
        talker_sum = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction="sum")

        # The state at position p predicts the first code of the frame at p + 1.
        predicting = torch.zeros_like(codec_mask)
        predicting[:, :-1] = codec_mask[:, 1:]
        hidden = outputs.hidden_states[0][-1][predicting]
        codes = codec_ids[codec_mask]
        sub_inputs = [hidden.unsqueeze(1), talker.get_input_embeddings()(codes[:, :1])]
        sub_inputs += [
            residual_embeddings[group - 1](codes[:, group : group + 1]) for group in range(1, codes.shape[1] - 1)
        ]
        sub_logits = talker.code_predictor.forward_finetune(inputs_embeds=torch.cat(sub_inputs, dim=1)).logits.float()
        sub_labels = codes[:, 1:]
        sub_count = torch.tensor(sub_labels.numel(), device=sub_labels.device)
        sub_sum = F.cross_entropy(
            sub_logits.reshape(-1, sub_logits.shape[-1]), sub_labels.reshape(-1), reduction="sum"
        )

        if loss_denominators is None:
            talker_loss = talker_sum / talker_count.clamp(min=1)
            sub_talker_loss = sub_sum / sub_count.clamp(min=1)
        else:
            talker_denominator, sub_denominator = (float(value) for value in loss_denominators)
            if talker_denominator <= 0 or sub_denominator <= 0:
                raise ValueError(f"loss_denominators must be positive label counts, got {tuple(loss_denominators)}")
            talker_loss = talker_sum / talker_denominator
            sub_talker_loss = sub_sum / sub_denominator
        return {
            "loss": talker_loss + self.sub_talker_loss_weight * sub_talker_loss,
            "talker_loss_sum": talker_sum.detach(),
            "talker_loss_count": talker_count,
            "sub_talker_loss_sum": sub_sum.detach(),
            "sub_talker_loss_count": sub_count,
        }
