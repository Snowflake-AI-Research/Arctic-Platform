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

from __future__ import annotations

import json

import pytest
import torch

from arctic_platform.model import ModelSpec
from arctic_platform.model import build_model
from arctic_platform.model.implementations.qwen3_tts.configuration_qwen3_tts import Qwen3TTSConfig
from arctic_platform.model.implementations.qwen3_tts.modeling_qwen3_tts import Qwen3TTSForConditionalGeneration
from arctic_platform.model.implementations.qwen3_tts.training import SPEAKER_SLOT
from arctic_platform.model.implementations.qwen3_tts.training import SUB_TALKER_LOSS_WEIGHT
from arctic_platform.model.implementations.qwen3_tts.training import Qwen3TTSSFTModel
from arctic_platform.model.implementations.qwen3_tts.training import build_sft_batch
from arctic_platform.model.loader import LoaderContext
from arctic_platform.model.loader import resolve_loader_name
from arctic_platform.rl.processors.base_loss import resolve_loss
from arctic_platform.rl.processors.qwen3_tts import Qwen3TTSSFTLoss

GROUPS = 16
MEL_FRAMES = 20


def _config() -> Qwen3TTSConfig:
    # The real 0.6B checkpoint's special ids, vocabularies and code groups; small widths and depths.
    code_predictor = dict(
        vocab_size=2048,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_code_groups=GROUPS,
        rope_theta=1000000,
    )
    talker = dict(
        code_predictor_config=code_predictor,
        vocab_size=3072,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_code_groups=GROUPS,
        text_hidden_size=32,
        text_vocab_size=151936,
        rope_theta=1000000,
        rope_scaling={"interleaved": True, "mrope_section": [4, 2, 2], "rope_type": "default", "type": "default"},
        codec_eos_token_id=2150,
        codec_think_id=2154,
        codec_nothink_id=2155,
        codec_think_bos_id=2156,
        codec_think_eos_id=2157,
        codec_pad_id=2148,
        codec_bos_id=2149,
        spk_id={},
        spk_is_dialect={},
        codec_language_id={"english": 2050},
    )
    speaker = dict(
        mel_dim=128,
        enc_dim=64,
        enc_channels=[32, 32, 32, 32, 96],
        enc_attention_channels=16,
        enc_res2net_scale=4,
        enc_se_channels=16,
    )
    return Qwen3TTSConfig(
        talker_config=talker, speaker_encoder_config=speaker, tts_model_type="base", tts_model_size="tiny"
    )


def _rows(texts=(6, 9), frames=(4, 7)):
    generator = torch.Generator().manual_seed(0)
    mel = torch.randn(MEL_FRAMES, 128, generator=generator)
    return [
        {
            "text_ids": [151644, 77091, 198] + torch.randint(100, 1000, (n - 3,), generator=generator).tolist(),
            "audio_codes": torch.randint(0, 2048, (f, GROUPS), generator=generator),
            "ref_mel": mel,
        }
        for n, f in zip(texts, frames)
    ]


@pytest.fixture(scope="module")
def sft():
    torch.manual_seed(0)
    return Qwen3TTSSFTModel(Qwen3TTSForConditionalGeneration(_config()).float())


def test_a_row_is_laid_out_as_the_two_track_prompt():
    config = _config()
    row = _rows(texts=(6,), frames=(4,))[0]
    batch = build_sft_batch([row], config)
    text, codes, talker = row["text_ids"], row["audio_codes"], config.talker_config
    audio_start = 8 + len(text) - 1
    track = batch["input_ids"][0]

    assert track[:3, 0].tolist() == text[:3]
    assert track[3:7, 0].tolist() == [config.tts_pad_token_id] * 4 and track[7, 0] == config.tts_bos_token_id
    assert (
        track[8 : 8 + len(text) - 3, 0].tolist() == text[3:] and track[8 + len(text) - 3, 0] == config.tts_eos_token_id
    )
    assert track[3:8, 1].tolist() == [
        talker.codec_nothink_id,
        talker.codec_think_bos_id,
        talker.codec_think_eos_id,
        0,
        talker.codec_pad_id,
    ]
    assert track[audio_start - 1, 1] == talker.codec_bos_id
    assert track[audio_start : audio_start + 4, 1].tolist() == codes[:, 0].tolist()
    assert track[audio_start + 4, 1] == talker.codec_eos_token_id
    labels = batch["codec_0_labels"][0]
    assert labels[audio_start : audio_start + 5].tolist() == codes[:, 0].tolist() + [talker.codec_eos_token_id]
    assert int((labels != -100).sum()) == 5
    assert torch.equal(batch["codec_ids"][0, audio_start : audio_start + 4], codes)
    assert not batch["codec_embedding_mask"][0, SPEAKER_SLOT] and batch["codec_mask"][0].sum() == 4


def test_rows_must_carry_their_codes_and_one_reference():
    config = _config()
    rows = _rows()
    with pytest.raises(ValueError, match=r"audio_codes must be \[frames, 16\]"):
        build_sft_batch([{**rows[0], "audio_codes": rows[0]["audio_codes"][:, :8]}], config)
    with pytest.raises(ValueError, match="same frame count"):
        build_sft_batch([rows[0], {**rows[1], "ref_mel": torch.zeros(MEL_FRAMES + 1, 128)}], config)


def test_the_talker_is_trained_on_the_next_frame(sft, monkeypatch):
    batch = build_sft_batch(_rows(), sft.config)
    labels = batch["codec_0_labels"]
    talker = sft.model.talker
    original = talker.forward

    def perfect_next_frame(*args, **kwargs):
        outputs = original(*args, **kwargs)
        logits = torch.full_like(outputs.logits, -30.0)
        nxt = labels[:, 1:]
        rows, cols = (nxt != -100).nonzero(as_tuple=True)
        logits[rows, cols, nxt[rows, cols]] = 30.0
        outputs.logits = logits
        return outputs

    monkeypatch.setattr(talker, "forward", perfect_next_frame)
    with torch.no_grad():
        out = sft(**batch)

    assert (out["talker_loss_sum"] / out["talker_loss_count"]).item() < 1e-6


def test_the_code_predictor_reads_the_state_that_predicts_the_frame(sft, monkeypatch):
    batch = build_sft_batch(_rows(), sft.config)
    talker = sft.model.talker
    seen = {}
    original_talker, original_predictor = talker.forward, talker.code_predictor.forward_finetune

    def keep_states(*args, **kwargs):
        outputs = original_talker(*args, **kwargs)
        seen["hidden"] = outputs.hidden_states[0][-1]
        return outputs

    def keep_inputs(*args, **kwargs):
        seen["first"] = kwargs["inputs_embeds"][:, 0]
        return original_predictor(*args, **kwargs)

    monkeypatch.setattr(talker, "forward", keep_states)
    monkeypatch.setattr(talker.code_predictor, "forward_finetune", keep_inputs)
    with torch.no_grad():
        sft(**batch)

    rows, positions = batch["codec_mask"].nonzero(as_tuple=True)
    assert torch.equal(seen["first"], seen["hidden"][rows, positions - 1])


def test_the_loss_trains_the_talker_and_code_predictor_but_not_the_speaker_encoder(sft):
    sft.zero_grad(set_to_none=True)
    out = sft(**build_sft_batch(_rows(), sft.config))
    talker_loss = out["talker_loss_sum"] / out["talker_loss_count"]
    sub_loss = out["sub_talker_loss_sum"] / out["sub_talker_loss_count"]
    out["loss"].backward()

    assert torch.allclose(out["loss"], talker_loss + SUB_TALKER_LOSS_WEIGHT * sub_loss)
    assert int(out["sub_talker_loss_count"]) == (4 + 7) * (GROUPS - 1)
    model = sft.model
    assert all(p.grad is None for p in model.speaker_encoder.parameters())
    for module in (model.talker.text_projection, model.talker.codec_head, model.talker.code_predictor.lm_head[0]):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    assert sft.speaker_embedding.shape == (64,)


def test_shards_given_the_whole_batch_counts_add_up_to_its_loss(sft):
    rows = _rows(texts=(6, 9, 5), frames=(4, 7, 3))
    talker_labels, code_labels = sum(f + 1 for f in (4, 7, 3)), sum(f * (GROUPS - 1) for f in (4, 7, 3))
    with torch.no_grad():
        whole = sft(**build_sft_batch(rows, sft.config))["loss"]
        shards = [
            sft(**build_sft_batch(part, sft.config), loss_denominators=(talker_labels, code_labels))["loss"]
            for part in (rows[:1], rows[1:])
        ]

    assert torch.allclose(sum(shards), whole, atol=1e-5)
    with pytest.raises(ValueError, match="positive label counts"):
        sft(**build_sft_batch(rows[:1], sft.config), loss_denominators=(0, code_labels))


def test_a_qwen3_tts_checkpoint_loads_through_its_loader(tmp_path):
    torch.manual_seed(0)
    original = Qwen3TTSSFTModel(Qwen3TTSForConditionalGeneration(_config()).float())
    original.model.save_pretrained(tmp_path)
    spec = ModelSpec(model_path_or_name=str(tmp_path), dtype="float32", attn_implementation="sdpa")

    assert resolve_loader_name(spec) == "qwen3_tts"
    assert LoaderContext(spec=spec).hf_model_type == "qwen3_tts"
    model = build_model(
        ModelSpec(model_path_or_name=str(tmp_path), loader="qwen3_tts", dtype="float32", attn_implementation="sdpa")
    ).model
    assert isinstance(model, Qwen3TTSSFTModel)
    assert model.config.talker_config.rope_scaling["mrope_section"] == [4, 2, 2]
    batch = build_sft_batch(_rows(), original.config)
    with torch.no_grad():
        assert torch.allclose(model(**batch)["loss"], original(**batch)["loss"], atol=1e-5)
    with pytest.raises(ValueError, match="data parallelism only"):
        build_model(
            ModelSpec(
                model_path_or_name=str(tmp_path),
                loader="qwen3_tts",
                dtype="float32",
                parallelism={"sequence_parallel": 2},
            )
        )


def test_a_trained_model_exports_as_a_custom_voice_checkpoint_with_its_codec(sft, tmp_path):
    from safetensors.torch import load_file

    from arctic_platform.model.implementations.qwen3_tts.export import CUSTOM_VOICE_SPEAKER_ID
    from arctic_platform.model.implementations.qwen3_tts.export import export_custom_voice

    source, output = tmp_path / "base", tmp_path / "export"
    sft.model.save_pretrained(source)
    (source / "speech_tokenizer").mkdir()
    (source / "speech_tokenizer" / "config.json").write_text('{"codec": "12hz"}')
    (source / "speech_tokenizer" / "model.safetensors").write_bytes(b"codec weights")
    with torch.no_grad():
        sft(**build_sft_batch(_rows(), sft.config))

    export_custom_voice(sft.model, source, output, "LJ Speech", sft.speaker_embedding)

    config = json.loads((output / "config.json").read_text())
    assert config["tts_model_type"] == "custom_voice"
    assert config["talker_config"]["spk_id"] == {"lj speech": CUSTOM_VOICE_SPEAKER_ID}
    assert config["talker_config"]["spk_is_dialect"] == {"lj speech": False}
    assert (output / "speech_tokenizer" / "config.json").read_text() == '{"codec": "12hz"}'
    assert (output / "speech_tokenizer" / "model.safetensors").read_bytes() == b"codec weights"
    weights = load_file(output / "model.safetensors")
    assert not any(key.startswith("speaker_encoder.") for key in weights)
    trained = sft.model.state_dict()["talker.model.codec_embedding.weight"]
    exported = weights["talker.model.codec_embedding.weight"]
    assert torch.equal(exported[CUSTOM_VOICE_SPEAKER_ID], sft.speaker_embedding)
    assert torch.equal(exported[:CUSTOM_VOICE_SPEAKER_ID], trained[:CUSTOM_VOICE_SPEAKER_ID])

    reloaded = Qwen3TTSForConditionalGeneration.from_pretrained(output, dtype=torch.float32)
    assert reloaded.speaker_encoder is None and list(reloaded.supported_speakers) == ["lj speech"]
    assert torch.equal(reloaded.talker.model.codec_embedding.weight[CUSTOM_VOICE_SPEAKER_ID], sft.speaker_embedding)


def test_only_a_base_checkpoint_exports_and_the_embedding_must_fit(sft, tmp_path):
    from arctic_platform.model.implementations.qwen3_tts.export import export_custom_voice

    source = tmp_path / "base"
    sft.model.save_pretrained(source)
    with pytest.raises(ValueError, match="does not fit row 3000"):
        export_custom_voice(sft.model, source, tmp_path / "a", "voice", torch.zeros(7))
    with pytest.raises(ValueError, match="non-empty"):
        export_custom_voice(sft.model, source, tmp_path / "b", "  ", torch.zeros(64))
    config = json.loads((source / "config.json").read_text())
    (source / "config.json").write_text(json.dumps({**config, "tts_model_type": "custom_voice"}))
    with pytest.raises(ValueError, match="not a Qwen3-TTS base checkpoint"):
        export_custom_voice(sft.model, source, tmp_path / "c", "voice", torch.zeros(64))


def test_the_loss_object_reports_both_terms():
    loss = resolve_loss("qwen3_tts_sft")
    outputs = {
        "loss": torch.tensor(2.0),
        "talker_loss_sum": torch.tensor(6.0),
        "talker_loss_count": torch.tensor(3),
        "sub_talker_loss_sum": torch.tensor(30.0),
        "sub_talker_loss_count": torch.tensor(15),
    }

    value, metrics = loss.loss(dict(outputs), {}, {}, {}, "cpu")

    assert isinstance(loss, Qwen3TTSSFTLoss) and value.item() == 2.0
    assert metrics == {
        "loss_term_talker_loss__num": 6.0,
        "loss_term_talker_loss__den": 3.0,
        "loss_term_sub_talker_loss__num": 30.0,
        "loss_term_sub_talker_loss__den": 15.0,
    }
    with pytest.raises(ValueError, match="qwen3_tts loader"):
        loss.loss({"loss": torch.tensor(1.0)}, {}, {}, {}, "cpu")
