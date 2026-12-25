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

"""Rung c in stage 2: what the stage-2 trainer tower gives vLLM's ViT op, call by call, and stage 2's
encoder-level fields. CPU, with a recording fake op (no vLLM needed)."""

import json

import torch

from arctic_platform.correctness.diagnostics import vision_ladder as vl
from arctic_platform.correctness.diagnostics import vision_parity as vp
from arctic_platform.correctness.diagnostics import vision_swap as vs

GRIDS = torch.tensor([[1, 8, 8], [1, 4, 8]])  # two images of different sizes: 64 and 32 patches


def _recording_kernels(calls, *, cross_images=False):
    """vLLM's varlen contract in torch: attention within each ``cu_seqlens`` span. ``cross_images`` ignores the spans
    (one sequence over every image): the mixing a pin must not do, used to show the test sees it."""

    def factory(backend, head_dim):
        def run(q, k, v, cu, scale):
            calls.append(
                {"shape": tuple(q.shape), "dtype": q.dtype, "cu": cu.tolist(), "cu_dtype": cu.dtype, "scale": scale}
            )
            spans = [(0, q.shape[1])] if cross_images else list(zip(cu[:-1].tolist(), cu[1:].tolist()))
            out = []
            for a, b in spans:
                qi, ki, vi = (x[:, a:b].transpose(1, 2) for x in (q, k, v))
                out.append(torch.nn.functional.scaled_dot_product_attention(qi, ki, vi, scale=scale).transpose(1, 2))
            return torch.cat(out, dim=1)

        return run

    return factory


def _pinned_lm(monkeypatch, calls, **kwargs):
    monkeypatch.setattr(vl, "KERNEL_FACTORY", _recording_kernels(calls, **kwargs))
    monkeypatch.setattr(vl, "sampler_vit_backend", lambda head_dim, dtype, device: "FLASH_ATTN")
    lm = vs.build_trainer_lm(vs.tiny_lm_config(vp.tiny_config()), "cpu")
    applied = vs.apply_trainer_rungs(lm, GRIDS, "cpu", ["a", "c"])
    return lm, applied


def _pixels():
    torch.manual_seed(1)
    return torch.randn(int(GRIDS.prod(1).sum()), 3 * 2 * 16 * 16).to(torch.bfloat16)


def _per_image(lm, pixels):
    sizes = GRIDS.prod(1).tolist()
    parts = torch.split(pixels, sizes)
    return [vs.trainer_embeddings(lm, p, GRIDS[i : i + 1]) for i, p in enumerate(parts)]


def test_stage2_pin_gives_vllms_op_one_span_per_image_and_no_attention_across_images(monkeypatch):
    calls = []
    lm, applied = _pinned_lm(monkeypatch, calls)
    vision = vp.tiny_config().vision_config
    head_dim, depth = vision.hidden_size // vision.num_heads, vision.depth
    batched = vs.trainer_embeddings(lm, _pixels(), GRIDS)
    # One forward over both images: one call per attention module, each with both images as two spans.
    assert len(calls) == depth == applied["attn_pin"]["modules"] == applied["attn_pin"]["calls"]
    for call in calls:
        assert call["cu"] == [0, 64, 96] and call["cu_dtype"] == torch.int32
        assert call["shape"] == (1, 96, vision.num_heads, head_dim) and call["dtype"] == torch.bfloat16
        assert call["scale"] == head_dim**-0.5
    last = applied["attn_pin"]["last_call"]
    assert last["cu_seqlens"] == [0, 64, 96] and last["max_seqlen"] == 64 and last["qkv_dtype"] == "bfloat16"
    # No attention crosses images: each image's merger and deepstack output equals that image's alone.
    alone = _per_image(lm, _pixels())
    for i, single in enumerate(alone):
        assert torch.equal(batched.merger[i], single.merger[0])
    assert torch.equal(batched.deepstack[0], torch.cat([s.deepstack[0] for s in alone]))


def test_the_check_sees_attention_across_images(monkeypatch):
    """The same check on an op that ignores cu_seqlens fails: the test above would catch a pin that mixes images."""
    calls = []
    lm, _ = _pinned_lm(monkeypatch, calls, cross_images=True)
    batched = vs.trainer_embeddings(lm, _pixels(), GRIDS)
    alone = _per_image(lm, _pixels())
    assert not torch.equal(batched.merger[0], alone[0].merger[0])


def test_encoder_distance_compares_merger_per_image_and_deepstack():
    a = vs.Embeddings([torch.ones(4, 3), torch.ones(2, 3)], [torch.ones(6, 3)], "trainer")
    b = vs.Embeddings([torch.ones(4, 3), 2 * torch.ones(2, 3)], [torch.ones(6, 3)], "sampler")
    out = vs.encoder_distance(a, b, {})
    assert out["available"] and out["merger_per_image"][0]["bits_diff_frac"] == 0.0
    assert out["merger_per_image"][1]["rel_l2"] == 0.5 and out["deepstack_0"]["rel_l2"] == 0.0
    missing = vs.encoder_distance(a, None, {"sampler": "no engine"})
    assert not missing["available"] and "no engine" in missing["reason"]


def test_stage2_json_keeps_its_fields_and_adds_the_encoder_level_ones(tmp_path):
    images = _images(tmp_path)
    out = tmp_path / "s2.json"
    code = vp.main(["--stage", "2", "--model", "tiny", "--images", images, "--rungs", "a", "--json", str(out)])
    result = json.loads(out.read_text())
    assert code == 0 and "encoder_share" in result and "production" in result["drift"]
    assert result["encoder_distance"]["available"] is False  # tiny: no sampler encoder, said by name
    assert set(result["encoder_only"]) == {"lm_trainer", "lm_sampler", "how"}
    assert result["encoder_only"]["lm_trainer"]["available"] is False


def _images(tmp_path):
    from PIL import Image

    folder = tmp_path / "images"
    folder.mkdir()
    for i, (w, h) in enumerate([(64, 64), (96, 64)]):
        Image.new("RGB", (w, h), (40 * i, 90, 160)).save(folder / f"{i}.png")
    return str(folder)


def test_stage2_trainer_tower_has_stage1s_fp32_inv_freq():
    """Stage 2's whole-model build rounds every weight to bf16 once, as stage 1's tower; its tower's rotary inv_freq
    is rebuilt in fp32 afterwards, as stage 1's and as training leaves it: both stages' towers hold the same buffer."""
    from arctic_platform.correctness.diagnostics import vision_rotary as vr

    config = vs.tiny_lm_config(vp.tiny_config())
    lm = vs.build_trainer_lm(config, "cpu")
    tower = vp.build_trainer_tower(config, torch.bfloat16, "cpu")
    stage2, stage1 = lm.model.visual.rotary_pos_emb.inv_freq, tower.rotary_pos_emb.inv_freq
    assert stage2.dtype == stage1.dtype == torch.float32
    assert torch.equal(stage2, stage1)
    assert vr.inv_freq_record(lm.model.visual)["bf16_rounded"] is False
