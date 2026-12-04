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
"""``run_pipeline`` gives Qwen3.8 (``qwen4_exp``) its images and video, packed and unpacked.

The reference is a direct model forward on each row alone, with Hugging Face computing that row's M-RoPE
positions from ``mm_token_type_ids``. The pipeline must reproduce its per-token logprobs:

* unpacked (``pack=False``): the row is unpadded and its media and token types reach the model;
* packed: each microbatch takes only the images and videos its rows own (``image_row_ids`` /
  ``video_row_ids``), and positions are the packed ``[4, 1, T]`` M-RoPE ids.

CPU only, on the tiny random-weight config of ``tests/model/test_qwen4_exp.py`` with the MoE swapped for a dense
projection, as ``tests/model/test_qwen4_exp_multimodal.py`` builds it. This tests what the pipeline hands the model,
not GPU kernels. Hugging Face's CPU reference GatedDeltaNet functions (``causal_conv1d_fn``,
``torch_chunk_gated_delta_rule``) refuse row boundaries, where the fla / causal-conv1d varlen kernels take them; the
``varlen_linear_attention`` fixture, used by every test here, runs them one packed row at a time, with the rows the
kernels are given (``seq_idx``, ``cu_seq_lens_q``).
"""

from __future__ import annotations

import dataclasses

import pytest
import torch
import transformers
import transformers.models.qwen4_exp.modeling_qwen4_exp as hf_qwen4_exp

from arctic_platform.common.packing import IMAGE_MEDIA
from arctic_platform.common.packing import QWEN_VL_MEDIA_SPEC
from arctic_platform.common.packing import MediaBatchError
from arctic_platform.common.packing import media_spec as media_spec_module
from arctic_platform.common.packing import mrope_position_ids
from arctic_platform.common.packing import text_position_ids
from arctic_platform.rl.processors.pipeline import run_pipeline
from arctic_platform.testing_utils import set_seed
from arctic_platform.testing_utils import torch_assert_close
from arctic_platform.testing_utils import torch_assert_equal
from tests.model.test_qwen4_exp_multimodal import IMAGE_TOKEN_ID
from tests.model.test_qwen4_exp_multimodal import _image_tokens
from tests.model.test_qwen4_exp_multimodal import _model

VIDEO_TOKEN_ID = 30
PAD_TOKEN_ID = 0
IMAGE_GRIDS = torch.tensor([[1, 2, 2], [1, 2, 4]])
# Two frames of 2x2 patches: 8 placeholder tokens at spatial merge 1.
VIDEO_GRIDS = torch.tensor([[2, 2, 2]])
PROCESSING = {"post": ["compute_logprobs"], "loss_fn": None}


@pytest.fixture(scope="module")
def model():
    return _model().eval()


@pytest.fixture(autouse=True)
def varlen_linear_attention(monkeypatch):
    """Run the CPU GatedDeltaNet reference functions per packed row, as the varlen GPU kernels do.

    The rows are the ones the kernels are given: ``seq_idx`` for the convolution and ``cu_seqlens`` (the call's
    ``cu_seq_lens_q``) for the chunked rule. A call given neither is one row, so rows packed without their
    boundaries carry state into each other, as on GPU.
    """
    conv, chunk_rule = hf_qwen4_exp.causal_conv1d_fn, hf_qwen4_exp.torch_chunk_gated_delta_rule

    def varlen_conv(hidden_states, weight, bias=None, activation=None, seq_idx=None, **kwargs):
        if seq_idx is None:
            return conv(hidden_states, weight, bias, activation=activation, **kwargs)
        lengths = torch.unique_consecutive(seq_idx.reshape(-1), return_counts=True)[1].tolist()
        pieces = torch.split(hidden_states, lengths, dim=-1)
        return torch.cat([conv(piece, weight, bias, activation=activation) for piece in pieces], -1)

    def varlen_chunk_rule(query, key, value, g, beta, cu_seqlens=None, seq_idx=None, **kwargs):
        if cu_seqlens is None:
            return chunk_rule(query, key, value, g=g, beta=beta, **kwargs)
        assert not kwargs.get("output_final_state"), "a packed forward keeps no cache"
        cu = cu_seqlens.tolist()
        pieces = [
            chunk_rule(query[:, s:e], key[:, s:e], value[:, s:e], g=g[:, s:e], beta=beta[:, s:e], **kwargs)[0]
            for s, e in zip(cu[:-1], cu[1:])
        ]
        return torch.cat(pieces, dim=1), None

    monkeypatch.setattr(hf_qwen4_exp, "causal_conv1d_fn", varlen_conv)
    monkeypatch.setattr(hf_qwen4_exp, "torch_chunk_gated_delta_rule", varlen_chunk_rule)


def _patches(model, grids: torch.Tensor) -> torch.Tensor:
    vision = model.config.vision_config
    patch_dim = vision.in_channels * vision.temporal_patch_size * vision.patch_size**2
    return torch.randn(int(grids.prod(-1).sum()), patch_dim)


def _video_tokens(grid_thw: torch.Tensor) -> list[int]:
    """The processor's video layout: every frame wrapped in vision start/end after its timestamp text."""
    frame_tokens = int(grid_thw[1:].prod())
    tokens = []
    for frame in range(int(grid_thw[0])):
        tokens += [20 + frame, 27] + [VIDEO_TOKEN_ID] * frame_tokens + [28]
    return tokens


def _token_types(input_ids: torch.Tensor) -> torch.Tensor:
    return (input_ids == IMAGE_TOKEN_ID).long() + 2 * (input_ids == VIDEO_TOKEN_ID).long()


def _rows():
    """Image row, video row, text row, image row: one item each, so every row owns different media."""
    set_seed(1)
    return [
        dict(tokens=[2, 3] + _image_tokens(IMAGE_GRIDS[0]) + [4, 5, 6], image_grid=IMAGE_GRIDS[:1]),
        dict(tokens=[7] + _video_tokens(VIDEO_GRIDS[0]) + [8, 9], video_grid=VIDEO_GRIDS),
        # Long enough that no two rows fit the one-row-per-call budget below.
        dict(tokens=list(range(10, 20)) + [22, 23, 24]),
        dict(tokens=[15] + _image_tokens(IMAGE_GRIDS[1]) + [16, 17, 18, 19], image_grid=IMAGE_GRIDS[1:]),
    ]


def _with_pixels(model, rows):
    for row in rows:
        if "image_grid" in row:
            row["pixel_values"] = _patches(model, row["image_grid"])
        if "video_grid" in row:
            row["pixel_values_videos"] = _patches(model, row["video_grid"])
    return rows


def _padded_batch(rows) -> dict:
    """Right-padded ``[B, S]`` batch with each media kind concatenated in row order and its row ids."""
    seqlen = max(len(row["tokens"]) for row in rows)
    input_ids = torch.full((len(rows), seqlen), PAD_TOKEN_ID)
    attention_mask = torch.zeros(len(rows), seqlen, dtype=torch.long)
    for index, row in enumerate(rows):
        input_ids[index, : len(row["tokens"])] = torch.tensor(row["tokens"])
        attention_mask[index, : len(row["tokens"])] = 1
    batch = dict(input_ids=input_ids, attention_mask=attention_mask, mm_token_type_ids=_token_types(input_ids))
    for values_key, grid_key, row_ids_key, row_key in (
        ("pixel_values", "image_grid_thw", "image_row_ids", "image_grid"),
        ("pixel_values_videos", "video_grid_thw", "video_row_ids", "video_grid"),
    ):
        owners = [index for index, row in enumerate(rows) if row_key in row]
        if owners:
            batch[values_key] = torch.cat([rows[index][values_key] for index in owners])
            batch[grid_key] = torch.cat([rows[index][row_key] for index in owners])
            batch[row_ids_key] = torch.cat([torch.full((rows[index][row_key].shape[0],), index) for index in owners])
    return batch


def _direct_logprobs(model, row) -> torch.Tensor:
    """Next-token logprobs of one row forwarded alone; Hugging Face builds its positions."""
    input_ids = torch.tensor([row["tokens"]])
    kwargs = dict(input_ids=input_ids, mm_token_type_ids=_token_types(input_ids))
    if "image_grid" in row:
        kwargs.update(pixel_values=row["pixel_values"], image_grid_thw=row["image_grid"])
    if "video_grid" in row:
        kwargs.update(pixel_values_videos=row["pixel_values_videos"], video_grid_thw=row["video_grid"])
    with torch.no_grad():
        logits = model(**kwargs).logits.float()
    return logits[0, :-1].log_softmax(-1).gather(-1, input_ids[0, 1:, None]).squeeze(-1)


def _record_model_calls(model):
    calls = []

    def hook(_module, _args, kwargs):
        calls.append(dict(kwargs))

    return calls, model.register_forward_pre_hook(hook, with_kwargs=True)


def _run(model, batch, *, pack: bool, max_tokens_per_mb: int = 10240) -> torch.Tensor:
    result = run_pipeline(
        model,
        (),
        batch,
        {"pad_token_id": PAD_TOKEN_ID},
        PROCESSING,
        "cpu",
        backward=False,
        pack=pack,
        max_tokens_per_mb=max_tokens_per_mb,
        return_tensors=True,
    )
    # The packed path returns lists (``detensorize``) whatever ``return_tensors`` says.
    return torch.as_tensor(result["batch"]["logprobs"])


def _row_logprobs(logprobs: torch.Tensor, index: int, length: int) -> torch.Tensor:
    """Row ``index``'s first ``length - 1`` logprobs from a padded ``[B, S]`` or unpadded ``[1, N]`` output."""
    return logprobs.reshape(logprobs.shape[0], -1)[index, : length - 1].float()


@pytest.mark.parametrize("row_index", [0, 1, 3], ids=["image", "video", "second-image"])
def test_unpacked_media_row_logprobs_match_a_direct_forward(model, row_index):
    rows = _with_pixels(model, _rows())
    row = rows[row_index]
    batch = _padded_batch([row])
    # One padded column, so the row really is unpadded on the way in.
    for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
        batch[key] = torch.nn.functional.pad(batch[key], (0, 1))
    calls, handle = _record_model_calls(model)
    try:
        logprobs = _run(model, batch, pack=False)
    finally:
        handle.remove()

    torch_assert_close(_row_logprobs(logprobs, 0, len(row["tokens"])), _direct_logprobs(model, row), rtol=0, atol=1e-5)
    (call,) = calls
    for key in ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw"):
        if key in batch:
            torch_assert_equal(call[key], batch[key])
        else:
            assert key not in call
    assert "image_row_ids" not in call and "video_row_ids" not in call
    # Token types build the positions; the model is not given them.
    assert "mm_token_type_ids" not in call
    assert call["position_ids"].shape == (4, 1, len(row["tokens"]))


def test_packed_rows_one_per_call_match_a_direct_forward(model):
    rows = _with_pixels(model, _rows())
    batch = _padded_batch(rows)
    calls, handle = _record_model_calls(model)
    try:
        # Budget for one row per microbatch: every row is its own packed call.
        logprobs = _run(model, batch, pack=True, max_tokens_per_mb=max(len(row["tokens"]) for row in rows))
    finally:
        handle.remove()

    assert len(calls) == len(rows)
    for index, row in enumerate(rows):
        torch_assert_close(
            _row_logprobs(logprobs, index, len(row["tokens"])), _direct_logprobs(model, row), rtol=0, atol=1e-5
        )
    # The text-only row's call runs no vision forward.
    text_calls = [call for call in calls if call["input_ids"].shape[-1] == len(rows[2]["tokens"])]
    assert len(text_calls) == 1
    assert not {"pixel_values", "pixel_values_videos"} & set(text_calls[0])


def test_packed_call_gets_its_rows_media_and_packed_mrope_positions(model):
    rows = _with_pixels(model, _rows())
    batch = _padded_batch(rows)
    calls, handle = _record_model_calls(model)
    try:
        _run(model, batch, pack=True, max_tokens_per_mb=10240)
    finally:
        handle.remove()

    (call,) = calls
    # The splitter reorders rows; read the packed order back off the call (every row's tokens differ).
    packed_ids = call["input_ids"][0].tolist()
    order = []
    while sum(len(rows[index]["tokens"]) for index in order) < len(packed_ids):
        offset = sum(len(rows[index]["tokens"]) for index in order)
        (index,) = [i for i, row in enumerate(rows) if packed_ids[offset:][: len(row["tokens"])] == row["tokens"]]
        order.append(index)
    assert sorted(order) == list(range(len(rows)))
    tokens = [token for index in order for token in rows[index]["tokens"]]
    torch_assert_equal(call["input_ids"], torch.tensor([tokens]))
    image_owners = [index for index in order if "image_grid" in rows[index]]
    torch_assert_equal(call["pixel_values"], torch.cat([rows[index]["pixel_values"] for index in image_owners]))
    torch_assert_equal(call["image_grid_thw"], torch.cat([rows[index]["image_grid"] for index in image_owners]))
    torch_assert_equal(call["pixel_values_videos"], rows[1]["pixel_values_videos"])
    torch_assert_equal(call["video_grid_thw"], VIDEO_GRIDS)
    assert "mm_token_type_ids" not in call

    lengths = torch.tensor([len(rows[index]["tokens"]) for index in order])
    cu_seqlens = torch.nn.functional.pad(lengths.cumsum(0), (1, 0))
    expected = mrope_position_ids(
        _token_types(torch.tensor([tokens])),
        cu_seqlens,
        spatial_merge_size=model.config.vision_config.spatial_merge_size,
        image_grid_thw=call["image_grid_thw"],
        video_grid_thw=VIDEO_GRIDS,
    )
    torch_assert_equal(call["position_ids"], expected)
    # Each row's rotary positions are the ones Hugging Face gives that row alone.
    for start, end, index in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist(), order):
        torch_assert_equal(call["position_ids"][0, 0, start:end], torch.arange(end - start))
        row_alone = mrope_position_ids(
            _token_types(torch.tensor([rows[index]["tokens"]])),
            torch.tensor([0, end - start]),
            spatial_merge_size=1,
            image_grid_thw=rows[index].get("image_grid"),
            video_grid_thw=rows[index].get("video_grid"),
        )
        torch_assert_equal(call["position_ids"][..., start:end], row_alone)


@pytest.mark.parametrize("pack", [True, False], ids=["packed", "unpacked"])
def test_rows_sharing_a_call_get_their_boundaries_and_the_vision_tower_does_not(model, pack):
    """GatedDeltaNet keeps packed rows apart only by the call's varlen boundaries; positions do not reach it."""
    rows = _with_pixels(model, _rows())
    calls, handle = _record_model_calls(model)
    vision_calls, vision_handle = [], model.model.visual.register_forward_pre_hook(
        lambda _module, _args, kwargs: vision_calls.append(dict(kwargs)), with_kwargs=True
    )
    try:
        _run(model, _padded_batch(rows), pack=pack, max_tokens_per_mb=10240)
    finally:
        handle.remove()
        vision_handle.remove()

    (call,) = calls
    lengths = torch.tensor([len(row["tokens"]) for row in rows])
    if pack:
        # The splitter reorders rows; every row's length differs, so the call's boundaries give its order.
        lengths = torch.diff(call["cu_seq_lens_q"]).to(lengths.dtype)
        assert sorted(lengths.tolist()) == sorted(len(row["tokens"]) for row in rows)
    cu_seqlens = torch.nn.functional.pad(lengths.cumsum(0), (1, 0)).to(torch.int32)
    torch_assert_equal(call["cu_seq_lens_q"], cu_seqlens)
    torch_assert_equal(call["cu_seq_lens_k"], cu_seqlens)
    assert call["max_length_q"] == call["max_length_k"] == int(lengths.max())
    expected_seq_idx = torch.repeat_interleave(torch.arange(len(rows), dtype=torch.int32), lengths)[None]
    torch_assert_equal(call["seq_idx"], expected_seq_idx)
    assert vision_calls
    for vision_call in vision_calls:
        assert not {"cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k", "seq_idx"} & set(vision_call)


def test_text_only_batch_forwards_as_before(model):
    set_seed(2)
    rows = [dict(tokens=[2, 3, 4, 5, 6, 7]), dict(tokens=[8, 9, 10, 11])]
    batch = _padded_batch(rows)
    del batch["mm_token_type_ids"]
    calls, handle = _record_model_calls(model)
    try:
        logprobs = _run(model, batch, pack=True, max_tokens_per_mb=6)
    finally:
        handle.remove()

    for index, row in enumerate(rows):
        torch_assert_close(
            _row_logprobs(logprobs, index, len(row["tokens"])), _direct_logprobs(model, row), rtol=0, atol=1e-5
        )
    for call in calls:
        assert set(call) == {"input_ids", "position_ids", "use_cache"}
        torch_assert_equal(call["position_ids"], torch.arange(call["input_ids"].shape[-1])[None])


@pytest.mark.parametrize("pack", [True, False], ids=["packed", "unpacked"])
def test_media_of_a_many_row_batch_needs_row_ids(model, pack):
    rows = _with_pixels(model, _rows())
    batch = _padded_batch(rows)
    del batch["image_row_ids"]

    with pytest.raises(ValueError, match="4-row batch needs image_row_ids.*only a one-row batch"):
        _run(model, batch, pack=pack)


def _qwen3_5_moe_model():
    """A tiny Hugging Face Qwen3.5-MoE vision-language model: it has a vision_config, but no media spec."""
    config = transformers.Qwen3_5MoeConfig(
        text_config=dict(
            vocab_size=64,
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            num_experts=2,
            num_experts_per_tok=1,
            moe_intermediate_size=8,
            shared_expert_intermediate_size=8,
            layer_types=["full_attention"],
        ),
        vision_config=dict(
            depth=1, hidden_size=16, intermediate_size=16, num_heads=2, out_hidden_size=16, spatial_merge_size=1
        ),
    )
    return transformers.Qwen3_5MoeForConditionalGeneration(config).eval()


class _Stop(Exception):
    pass


def _first_model_call(model, batch, *, pack: bool) -> dict:
    """The kwargs of the model's first forward, stopped there (the pixels need not fit this model's vision tower)."""
    calls = []

    def hook(_module, _args, kwargs):
        calls.append(dict(kwargs))
        raise _Stop

    handle = model.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        with pytest.raises(_Stop):
            _run(model, batch, pack=pack)
    finally:
        handle.remove()
    return calls[0]


@pytest.mark.parametrize("pack", [True, False], ids=["packed", "unpacked"])
@pytest.mark.parametrize("row_indices", [[0], [0, 3]], ids=["one-row", "two-rows"])
def test_images_for_a_model_type_with_no_media_spec_pass_through_as_on_main(model, pack, row_indices):
    """As before media specs: ``pixel_values`` and ``image_grid_thw`` reach the model as sent, with the token
    inputs and positions a text batch gets; no M-RoPE positions or row ids are added, and the batch's token types
    are not forwarded: main never forwarded ``mm_token_type_ids``; run_pipeline reads it to build positions."""
    other = _qwen3_5_moe_model()
    rows = _with_pixels(model, _rows())
    batch = _padded_batch([rows[index] for index in row_indices])
    del batch["image_row_ids"]
    mask = batch["attention_mask"].bool()

    call = _first_model_call(other, batch, pack=pack)

    expected = dict(input_ids=batch["input_ids"][mask][None])
    if pack:
        lens = mask.sum(dim=1).tolist()
        expected.update(position_ids=torch.cat([torch.arange(n) for n in lens])[None], use_cache=False)
    else:
        expected.update(attention_mask=torch.ones_like(expected["input_ids"]))
    expected.update(pixel_values=batch["pixel_values"], image_grid_thw=batch["image_grid_thw"])
    assert set(call) == set(expected)
    assert "mm_token_type_ids" not in call
    for key, value in expected.items():
        if torch.is_tensor(value):
            torch_assert_equal(call[key], value)
        else:
            assert call[key] == value


@pytest.mark.parametrize("pack", [True, False], ids=["packed", "unpacked"])
@pytest.mark.parametrize(
    "keys",
    [("pixel_values_videos", "video_grid_thw"), ("image_row_ids",)],
    ids=["video", "image-row-ids"],
)
def test_media_main_did_not_forward_is_refused_for_a_model_type_with_no_media_spec(model, pack, keys):
    other = _qwen3_5_moe_model()
    rows = _with_pixels(model, _rows())
    batch = _padded_batch([rows[0], rows[1]])
    del batch["mm_token_type_ids"]
    for key in {"pixel_values_videos", "video_grid_thw", "video_row_ids", "image_row_ids"} - set(keys):
        batch.pop(key, None)
    calls, handle = _record_model_calls(other)
    try:
        with pytest.raises(ValueError, match=f"model_type 'qwen3_5_moe' has no media spec.*{keys[0]}"):
            _run(other, batch, pack=pack)
    finally:
        handle.remove()
    assert calls == []


def test_image_tokens_in_another_row_are_refused(model):
    rows = _with_pixels(model, _rows())
    batch = _padded_batch(rows)
    # Claim the first image for the text row.
    batch["image_row_ids"] = torch.tensor([2, 3])

    with pytest.raises(ValueError, match=r"image 0 belongs to row 2 \(\[\d+, \d+\)\) but its tokens are at"):
        _run(model, batch, pack=False)


def test_packed_rows_sharing_a_call_match_a_direct_forward(model):
    rows = _with_pixels(model, _rows())
    batch = _padded_batch(rows)
    calls, handle = _record_model_calls(model)
    try:
        logprobs = _run(model, batch, pack=True, max_tokens_per_mb=10240)
    finally:
        handle.remove()

    assert len(calls) == 1
    for index, row in enumerate(rows):
        torch_assert_close(
            _row_logprobs(logprobs, index, len(row["tokens"])), _direct_logprobs(model, row), rtol=0, atol=1e-5
        )


def test_unpacked_media_batch_rows_match_a_direct_forward(model):
    rows = _with_pixels(model, _rows())
    batch = _padded_batch(rows)
    logprobs = _run(model, batch, pack=False)

    # Every row runs in one unpadded call; the output comes back padded to [B, S].
    assert logprobs.shape == batch["input_ids"].shape
    for index, row in enumerate(rows):
        torch_assert_close(
            _row_logprobs(logprobs, index, len(row["tokens"])), _direct_logprobs(model, row), rtol=0, atol=1e-5
        )


def test_text_only_batch_needs_no_media_spec():
    other = _qwen3_5_moe_model()
    set_seed(2)
    batch = _padded_batch([dict(tokens=[2, 3, 4, 5, 6, 7]), dict(tokens=[8, 9, 10, 11])])
    del batch["mm_token_type_ids"]
    for pack in (True, False):
        assert _run(other, batch, pack=pack).shape[0] == 2


def _with_spec(monkeypatch, model_type, spec):
    specs = dict(media_spec_module._MEDIA_SPECS)
    specs[model_type] = spec
    monkeypatch.setattr(media_spec_module, "_MEDIA_SPECS", specs)


@pytest.mark.parametrize("pack", [True, False], ids=["packed", "unpacked"])
@pytest.mark.parametrize("row_indices", [[0, 1, 2, 3], [1]], ids=["images-and-video", "video-only"])
def test_media_of_a_kind_the_spec_does_not_take_is_refused(model, monkeypatch, pack, row_indices):
    _with_spec(monkeypatch, "qwen4_exp", dataclasses.replace(QWEN_VL_MEDIA_SPEC, kinds=(IMAGE_MEDIA,)))
    # Another model type's spec still reads the video leaves as media.
    _with_spec(monkeypatch, "video_model", QWEN_VL_MEDIA_SPEC)
    rows = _with_pixels(model, _rows())
    calls, handle = _record_model_calls(model)
    try:
        with pytest.raises(ValueError, match=r"model_type 'qwen4_exp' takes \['pixel_values'\] media, not"):
            _run(model, _padded_batch([rows[index] for index in row_indices]), pack=pack)
    finally:
        handle.remove()
    assert calls == []


@pytest.mark.parametrize("pack", [True, False], ids=["packed", "unpacked"])
def test_media_positions_are_the_ones_the_spec_builds(model, monkeypatch, pack):
    built = []

    def position_ids(media, mm_token_type_ids, cu_seqlens, spatial_merge_size):
        positions = QWEN_VL_MEDIA_SPEC.position_ids(media, mm_token_type_ids, cu_seqlens, spatial_merge_size) + 1
        # The packed path's inner call also reads the layout off a build for one text token, with no media.
        if media:
            built.append((sorted(media), cu_seqlens.tolist(), spatial_merge_size, positions))
        return positions

    _with_spec(monkeypatch, "qwen4_exp", dataclasses.replace(QWEN_VL_MEDIA_SPEC, position_ids=position_ids))
    rows = _with_pixels(model, _rows())
    calls, handle = _record_model_calls(model)
    try:
        _run(model, _padded_batch([rows[0], rows[2]]), pack=pack)
    finally:
        handle.remove()

    (call,) = calls
    ((media_keys, cu_seqlens, merge, positions),) = built
    assert media_keys == ["image_grid_thw", "pixel_values"]
    # The packed path may reorder the rows.
    lengths = sorted(end - start for start, end in zip(cu_seqlens, cu_seqlens[1:]))
    assert lengths == sorted([len(rows[0]["tokens"]), len(rows[2]["tokens"])])
    assert merge == model.config.vision_config.spatial_merge_size
    assert call["position_ids"] is positions


@pytest.mark.parametrize("pack", [True, False], ids=["packed", "unpacked"])
def test_media_for_a_text_position_spec_gets_positions_that_restart_every_row(model, monkeypatch, pack):
    spec = dataclasses.replace(QWEN_VL_MEDIA_SPEC, kinds=(IMAGE_MEDIA,), position_ids=text_position_ids)
    _with_spec(monkeypatch, "qwen4_exp", spec)
    rows = _with_pixels(model, _rows())
    rows = [rows[0], rows[2], rows[3]]
    batch = _padded_batch(rows)

    call = _first_model_call(model, batch, pack=pack)

    # Read the call's row order back off its tokens (the packed splitter reorders rows; every row's tokens differ).
    packed_ids = call["input_ids"][0].tolist()
    order = []
    while sum(len(rows[index]["tokens"]) for index in order) < len(packed_ids):
        offset = sum(len(rows[index]["tokens"]) for index in order)
        (index,) = [i for i, row in enumerate(rows) if packed_ids[offset:][: len(row["tokens"])] == row["tokens"]]
        order.append(index)
    assert sorted(order) == [0, 1, 2]
    expected = torch.cat([torch.arange(len(rows[index]["tokens"])) for index in order])[None]
    torch_assert_equal(call["position_ids"], expected)
    image_owners = [index for index in order if "image_grid" in rows[index]]
    torch_assert_equal(call["pixel_values"], torch.cat([rows[index]["pixel_values"] for index in image_owners]))
    torch_assert_equal(call["image_grid_thw"], torch.cat([rows[index]["image_grid"] for index in image_owners]))
    assert "attention_mask" not in call
    assert "mm_token_type_ids" not in call and "image_row_ids" not in call


@pytest.mark.parametrize("pack", [True, False], ids=["packed", "unpacked"])
def test_one_row_batch_may_omit_row_ids(model, pack):
    rows = _with_pixels(model, _rows())
    batch = _padded_batch([rows[3]])
    del batch["image_row_ids"]
    logprobs = _run(model, batch, pack=pack)

    expected = _direct_logprobs(model, rows[3])
    torch_assert_close(_row_logprobs(logprobs, 0, len(rows[3]["tokens"])), expected, rtol=0, atol=1e-5)


@pytest.mark.parametrize("pack", [True, False], ids=["packed", "unpacked"])
def test_image_tokens_split_by_text_are_refused(model, pack):
    rows = _with_pixels(model, _rows())
    batch = _padded_batch([rows[0]])
    # The row's image-token count still matches its grid, but one of them moves past the image's end.
    first = batch["mm_token_type_ids"][0].tolist().index(1)
    batch["mm_token_type_ids"][0, first] = 0
    batch["mm_token_type_ids"][0, first + 5] = 1

    with pytest.raises(ValueError, match="image 0's 4 tokens are not contiguous"):
        _run(model, batch, pack=pack)


@pytest.mark.parametrize("pack", [True, False], ids=["packed", "unpacked"])
@pytest.mark.parametrize("row_index, name", [(3, "image"), (1, "video")], ids=["image", "video"])
def test_one_row_batch_without_a_grid_names_the_grid(model, pack, row_index, name):
    rows = _with_pixels(model, _rows())
    batch = _padded_batch([rows[row_index]])
    del batch[f"{name}_row_ids"], batch[f"{name}_grid_thw"]

    with pytest.raises(ValueError, match=rf"{name} media needs .* missing \['{name}_grid_thw'"):
        _run(model, batch, pack=pack)


def test_media_only_on_meta_does_not_reach_the_model(model):
    """Meta is replicated across ranks, so a model input found only there must not be forwarded."""
    set_seed(2)
    rows = _with_pixels(model, _rows())
    batch = _padded_batch([dict(tokens=[2, 3, 4, 5, 6, 7])])
    meta_media = {key: value for key, value in _padded_batch([rows[0]]).items() if key.startswith(("pixel", "image"))}
    calls, handle = _record_model_calls(model)
    try:
        run_pipeline(
            model,
            (),
            batch,
            {"pad_token_id": PAD_TOKEN_ID, **meta_media},
            PROCESSING,
            "cpu",
            backward=False,
            pack=True,
            return_tensors=True,
        )
    finally:
        handle.remove()

    (call,) = calls
    assert not {"pixel_values", "image_grid_thw", "image_row_ids"} & set(call)


def _prepacked(model, rows, positions):
    """``rows`` packed by the caller into one ``[1, T]`` call, as dss sends it: ``cu_seqlens`` on meta."""
    tokens = [token for row in rows for token in row["tokens"]]
    lengths = torch.tensor([len(row["tokens"]) for row in rows])
    cu_seqlens = torch.nn.functional.pad(lengths.cumsum(0), (1, 0)).to(torch.int32)
    input_ids = torch.tensor([tokens])
    images = [row for row in rows if "image_grid" in row]
    batch = dict(
        input_ids=input_ids,
        pixel_values=torch.cat([row["pixel_values"] for row in images]),
        image_grid_thw=torch.cat([row["image_grid"] for row in images]),
    )
    if positions == "mrope":
        batch["position_ids"] = mrope_position_ids(
            _token_types(input_ids),
            cu_seqlens,
            spatial_merge_size=model.config.vision_config.spatial_merge_size,
            image_grid_thw=batch["image_grid_thw"],
        )
    elif positions == "text":
        batch["position_ids"] = torch.cat([torch.arange(n) for n in lengths.tolist()])[None]
    return batch, {"pad_token_id": PAD_TOKEN_ID, "cu_seqlens": cu_seqlens}


def _run_prepacked(model, batch, meta):
    return run_pipeline(
        model,
        (),
        batch,
        meta,
        PROCESSING,
        "cpu",
        backward=False,
        pack=False,
        max_tokens_per_mb=10240,
        return_tensors=True,
    )


@pytest.mark.parametrize("positions", ["text", "none"])
def test_prepacked_media_without_mrope_positions_is_refused(model, positions):
    rows = _with_pixels(model, _rows())
    batch, meta = _prepacked(model, [rows[0], rows[2]], positions)
    calls, handle = _record_model_calls(model)
    try:
        with pytest.raises(ValueError, match=r"already-packed call .* needs \[4, 1, \d+\] position_ids"):
            _run_prepacked(model, batch, meta)
    finally:
        handle.remove()
    assert calls == []


def test_prepacked_media_with_mrope_positions_reaches_the_model_as_sent(model):
    rows = _with_pixels(model, _rows())
    batch, meta = _prepacked(model, [rows[0], rows[2]], "mrope")
    calls, handle = _record_model_calls(model)
    try:
        _run_prepacked(model, batch, meta)
    finally:
        handle.remove()
    (call,) = calls
    for key in ("input_ids", "pixel_values", "image_grid_thw", "position_ids"):
        torch_assert_equal(call[key], batch[key])


def _text_positions(media, mm_token_type_ids, cu_seqlens, spatial_merge_size):
    positions = torch.zeros(1, mm_token_type_ids.numel(), dtype=torch.long)
    boundaries = cu_seqlens.tolist()
    for start, end in zip(boundaries, boundaries[1:]):
        positions[0, start:end] = torch.arange(end - start)
    return positions


@pytest.mark.parametrize("positions", ["text", "mrope"])
def test_prepacked_media_takes_the_position_layout_its_spec_builds(model, monkeypatch, positions):
    _with_spec(monkeypatch, "qwen4_exp", dataclasses.replace(QWEN_VL_MEDIA_SPEC, position_ids=_text_positions))
    rows = _with_pixels(model, _rows())
    batch, meta = _prepacked(model, [rows[0], rows[2]], positions)
    if positions == "mrope":
        with pytest.raises(ValueError, match=r"already-packed call .* needs \[1, \d+\] position_ids"):
            _run_prepacked(model, batch, meta)
        return
    calls = []

    def hook(_module, _args, kwargs):
        calls.append(dict(kwargs))
        raise _Stop

    handle = model.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        with pytest.raises(_Stop):
            _run_prepacked(model, batch, meta)
    finally:
        handle.remove()
    (call,) = calls
    for key in ("input_ids", "pixel_values", "image_grid_thw", "position_ids"):
        torch_assert_equal(call[key], batch[key])


def test_prepacked_video_is_refused_for_a_model_type_with_no_media_spec(model):
    other = _qwen3_5_moe_model()
    rows = _with_pixels(model, _rows())
    batch, meta = _prepacked(model, [rows[0]], "text")
    batch.update(pixel_values_videos=torch.zeros(4, batch["pixel_values"].shape[-1]), video_grid_thw=VIDEO_GRIDS)
    with pytest.raises(ValueError, match="model_type 'qwen3_5_moe' has no media spec.*pixel_values_videos"):
        _run_prepacked(other, batch, meta)


@pytest.mark.parametrize(
    "leaves",
    [
        dict(pixel_values=None),
        dict(image_grid_thw=None),
        dict(image_grid_thw=IMAGE_GRIDS[:0]),
        dict(pixel_values=lambda values: values[:-1]),
    ],
    ids=["grid-without-pixels", "pixels-without-a-grid", "pixels-with-an-empty-grid", "pixels-short-of-the-grid"],
)
def test_prepacked_media_whose_leaves_do_not_go_together_is_refused(model, leaves):
    """A kind's pixels and grid arrive together, the pixels holding what the grid describes, on this path too."""
    rows = _with_pixels(model, _rows())
    batch, meta = _prepacked(model, [rows[0], rows[2]], "mrope")
    for key, change in leaves.items():
        if change is None:
            del batch[key]
        else:
            batch[key] = change(batch[key]) if callable(change) else change
    calls, handle = _record_model_calls(model)
    try:
        with pytest.raises(MediaBatchError):
            _run_prepacked(model, batch, meta)
    finally:
        handle.remove()
    assert calls == []


def test_prepacked_media_row_ids_are_checked_against_the_calls_rows(model):
    rows = _with_pixels(model, _rows())
    batch, meta = _prepacked(model, [rows[0], rows[2]], "mrope")
    batch["image_row_ids"] = torch.tensor([2])
    with pytest.raises(MediaBatchError, match=r"image_row_ids must be in \[0, 2\)"):
        _run_prepacked(model, batch, meta)


def test_prepacked_window_with_no_image_drops_the_empty_image_leaves(model):
    """``token_shard`` keeps an empty kind in a window that holds none of its items; it must not reach the model."""
    rows = _with_pixels(model, _rows())
    tokens = rows[2]["tokens"]  # a text-only row
    batch = dict(
        input_ids=torch.tensor([tokens]),
        position_ids=torch.arange(len(tokens))[None],
        pixel_values=rows[0]["pixel_values"][:0],
        image_grid_thw=rows[0]["image_grid"][:0],
    )
    meta = {"pad_token_id": PAD_TOKEN_ID, "cu_seqlens": torch.tensor([0, len(tokens)], dtype=torch.int32)}
    calls, handle = _record_model_calls(model)
    try:
        _run_prepacked(model, batch, meta)
    finally:
        handle.remove()
    (call,) = calls
    assert "pixel_values" not in call and "image_grid_thw" not in call


def _run_text_row(model, meta, *, pack: bool):
    batch = _padded_batch([dict(tokens=list(range(10, 20)))])
    return run_pipeline(
        model,
        (),
        batch,
        {"pad_token_id": PAD_TOKEN_ID, **meta},
        {"post": [], "loss_fn": None},
        "cpu",
        backward=False,
        pack=pack,
        max_tokens_per_mb=10240,
        return_tensors=True,
    )


@pytest.mark.parametrize("pack", [True, False], ids=["packed", "unpacked"])
@pytest.mark.parametrize("media_job", [True, False])
def test_run_pipeline_leaves_the_jobs_media_flag_as_set(pack, media_job):
    """The flag is the job's, set when the engine is built; a call does not change it."""
    trainable = _model().train()
    trainable.model.media_job = media_job
    _run_text_row(trainable, {}, pack=pack)
    assert trainable.model.media_job is media_job


@pytest.mark.parametrize("pack", [True, False], ids=["packed", "unpacked"])
def test_media_job_on_meta_is_refused(model, pack):
    calls, handle = _record_model_calls(model)
    try:
        with pytest.raises(ValueError, match=r"media_job is the job's.*initialize_training_engine\(media_job=True\)"):
            _run_text_row(model, {"media_job": True}, pack=pack)
    finally:
        handle.remove()
    assert calls == []


@pytest.mark.parametrize("pack", [True, False], ids=["packed", "unpacked"])
@pytest.mark.parametrize("keep", ["image_grid_thw", "image_row_ids"])
def test_media_leaves_without_their_pixels_are_refused(model, pack, keep):
    rows = _with_pixels(model, _rows())
    batch = _padded_batch([rows[0], rows[2]])
    for key in ("pixel_values", "image_grid_thw", "image_row_ids"):
        if key != keep:
            batch.pop(key)
    with pytest.raises(MediaBatchError):
        _run(model, batch, pack=pack)
