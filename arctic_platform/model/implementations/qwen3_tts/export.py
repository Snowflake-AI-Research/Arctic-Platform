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
"""Export a fine-tuned Qwen3-TTS-12Hz base model as a custom-voice checkpoint, as upstream fine-tuning does.

The export is the source checkpoint's directory (its config, text tokenizer and the ``speech_tokenizer/`` codec the
model was trained against), with:

- ``config.json``: ``tts_model_type`` ``custom_voice`` and the speaker named in ``talker_config.spk_id`` (codec id
  ``CUSTOM_VOICE_SPEAKER_ID``) and ``spk_is_dialect``;
- ``model.safetensors``: the trained weights without the speaker encoder (a custom-voice model has none), and the
  speaker embedding as row ``CUSTOM_VOICE_SPEAKER_ID`` of the codec embedding, where generation reads a custom voice.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch
from torch import nn

# The codec id a custom-voice checkpoint gives its fine-tuned speaker.
CUSTOM_VOICE_SPEAKER_ID = 3000
_SPEAKER_ENCODER_PREFIX = "speaker_encoder."
_CODEC_EMBEDDING_KEY = "talker.model.codec_embedding.weight"
_WEIGHT_FILES = ("model.safetensors", "model.safetensors.index.json")


def export_custom_voice(
    model: nn.Module,
    source_dir: str | Path,
    output_dir: str | Path,
    speaker_name: str,
    speaker_embedding: torch.Tensor,
) -> Path:
    """Write ``model`` (a ``Qwen3TTSForConditionalGeneration``) to ``output_dir`` as a custom-voice checkpoint.

    ``source_dir`` is the local base checkpoint the model was trained from; its files other than the weights are
    copied, so the export carries the codec the audio codes came from. ``speaker_embedding`` is the speaker encoder's
    output for the reference clip. Speakers are looked up lowercased, so ``speaker_name`` is stored that way.

    Returns:
        The output directory.

    Raises:
        ValueError: If ``source_dir`` is not a base checkpoint, the name is empty, or the embedding does not fit the
            codec embedding.
    """
    source, output = Path(source_dir), Path(output_dir)
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "qwen3_tts" or config.get("tts_model_type") != "base":
        raise ValueError(f"{source} is not a Qwen3-TTS base checkpoint (model_type qwen3_tts, tts_model_type base)")
    name = speaker_name.strip().lower()
    if not name:
        raise ValueError("speaker_name must be non-empty")

    state = {
        key: value.detach().to("cpu").contiguous()
        for key, value in model.state_dict().items()
        if not key.startswith(_SPEAKER_ENCODER_PREFIX)
    }
    codec_embedding = state[_CODEC_EMBEDDING_KEY].clone()
    embedding = speaker_embedding.detach().reshape(-1)
    if codec_embedding.shape[0] <= CUSTOM_VOICE_SPEAKER_ID or embedding.numel() != codec_embedding.shape[1]:
        raise ValueError(
            f"a speaker embedding of {embedding.numel()} values does not fit row {CUSTOM_VOICE_SPEAKER_ID} of a "
            f"{tuple(codec_embedding.shape)} codec embedding"
        )
    codec_embedding[CUSTOM_VOICE_SPEAKER_ID] = embedding.to(device="cpu", dtype=codec_embedding.dtype)
    state[_CODEC_EMBEDDING_KEY] = codec_embedding

    def root_weights(directory: str, names: list[str]) -> list[str]:
        # Only the model's own weights are replaced; speech_tokenizer/ keeps its model.safetensors.
        return [name for name in names if name in _WEIGHT_FILES] if Path(directory) == source else []

    shutil.copytree(source, output, dirs_exist_ok=True, ignore=root_weights)
    config["tts_model_type"] = "custom_voice"
    talker = config.setdefault("talker_config", {})
    talker["spk_id"] = {name: CUSTOM_VOICE_SPEAKER_ID}
    talker["spk_is_dialect"] = {name: False}
    (output / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    from safetensors.torch import save_file

    save_file(state, str(output / "model.safetensors"), metadata={"format": "pt"})
    return output
