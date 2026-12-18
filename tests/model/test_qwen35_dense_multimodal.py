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

"""End-to-end multimodal (image, video, interleaved M-RoPE, packing, ZeRO dummy vision, PEFT, SP) tests
for dense Qwen3.5 / Qwen3.8 (``model_type == "qwen3_5"``) loaded via the ``huggingface`` loader."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn.functional as F
import transformers.models.qwen3_5.modeling_qwen3_5 as hf_qwen3_5
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

from arctic_platform.common.packing import mrope_position_ids
from arctic_platform.model import ModelSpec
from arctic_platform.model import ParallelismConfig
from arctic_platform.model import Patches
from arctic_platform.model import build_model
from arctic_platform.model.implementations.moe.vlm import TEXT_VARLEN_KWARGS
from arctic_platform.model.implementations.moe.vlm import DummyVisionForwardMixin
from arctic_platform.model.implementations.moe.vlm import set_media_job
from arctic_platform.model.implementations.qwen35.model_builder import _patch_qwen3_5_linear_attn_varlen
from arctic_platform.model.implementations.qwen35.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    torch_chunk_gated_delta_rule,
)
from arctic_platform.model.loader import LoaderContext
from arctic_platform.model.loaders.huggingface import load_huggingface
from arctic_platform.model.patches.utils import transformer_layers
from arctic_platform.rl.processors.pipeline import run_pipeline
from arctic_platform.testing_utils import set_seed
from arctic_platform.testing_utils import torch_assert_close
from arctic_platform.testing_utils import torch_assert_equal

IMAGE_TOKEN_ID = 29
VIDEO_TOKEN_ID = 30
VISION_START_ID = 27
VISION_END_ID = 28
PAD_TOKEN_ID = 0

IMAGE_GRIDS = torch.tensor([[1, 2, 2], [1, 2, 4]])
VIDEO_GRIDS = torch.tensor([[2, 2, 2]])
PROCESSING = {"post": ["compute_logprobs"], "loss_fn": None}


def _vlm_config(*, spatial_merge_size: int = 1) -> Qwen3_5Config:
    return Qwen3_5Config(
        text_config={
            "vocab_size": 64,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4,
            "layer_types": ["linear_attention", "full_attention"],
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5,
                "mrope_interleaved": True,
                "mrope_section": [1, 1, 0],
            },
        },
        vision_config={
            "depth": 1,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "in_channels": 3,
            "patch_size": 2,
            "temporal_patch_size": 2,
            "spatial_merge_size": spatial_merge_size,
            "out_hidden_size": 16,
            "num_position_embeddings": 16,
        },
        image_token_id=IMAGE_TOKEN_ID,
        video_token_id=VIDEO_TOKEN_ID,
        vision_start_token_id=VISION_START_ID,
        vision_end_token_id=VISION_END_ID,
    )


@pytest.mark.parametrize("kernel", ["convolution", "recurrence", "hf-recurrence"])
@pytest.mark.parametrize("value_heads", [2, 4], ids=["equal-heads", "grouped-heads"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_cpu_varlen_gated_delta_net_bypasses_cuda_kernels(monkeypatch, kernel, value_heads, dtype):
    def cuda_only_kernel(*args, **kwargs):
        raise AssertionError("CUDA-only kernel must not receive CPU tensors")

    cuda_only_kernel.__module__ = "fla.ops.gated_delta_rule"

    for cls in (
        hf_qwen3_5.Qwen3_5GatedDeltaNet,
        hf_qwen3_5.Qwen3_5DecoderLayer,
        hf_qwen3_5.Qwen3_5TextModel,
    ):
        monkeypatch.setattr(cls, "forward", cls.forward)
    _patch_qwen3_5_linear_attn_varlen()
    set_seed(0)
    config = _vlm_config().text_config
    config.linear_num_value_heads = value_heads
    actual = hf_qwen3_5.Qwen3_5GatedDeltaNet(config, layer_idx=0).to(dtype)
    reference = copy.deepcopy(actual)
    actual.causal_conv1d_fn = cuda_only_kernel if kernel == "convolution" else None
    actual.chunk_gated_delta_rule = cuda_only_kernel if kernel == "recurrence" else torch_chunk_gated_delta_rule
    if kernel == "hf-recurrence":
        actual.chunk_gated_delta_rule = hf_qwen3_5.torch_chunk_gated_delta_rule

    def reference_packed(hidden):
        batch, length, _ = hidden.shape
        mixed = reference.in_proj_qkv(hidden).transpose(1, 2)
        # Match projection order so BF16 hidden-gradient accumulation rounds identically.
        z = reference.in_proj_z(hidden).reshape(batch, length, -1, reference.head_v_dim)
        b = reference.in_proj_b(hidden)
        a = reference.in_proj_a(hidden)
        mixed = F.silu(
            torch.cat(
                [reference.conv1d(mixed[:, :, start:stop])[:, :, : stop - start] for start, stop in ((0, 4), (4, 9))],
                dim=-1,
            )
        ).transpose(1, 2)
        query, key, value = torch.split(mixed, [reference.key_dim, reference.key_dim, reference.value_dim], dim=-1)
        replication = reference.num_v_heads // reference.num_k_heads
        query = query.reshape(batch, length, reference.num_k_heads, reference.head_k_dim)
        key = key.reshape(batch, length, reference.num_k_heads, reference.head_k_dim)
        value = value.reshape(batch, length, reference.num_v_heads, reference.head_v_dim)
        if replication > 1:
            query = query.repeat_interleave(replication, dim=2)
            key = key.repeat_interleave(replication, dim=2)
        beta = b.sigmoid()
        g = -reference.A_log.float().exp() * F.softplus(a.float() + reference.dt_bias)
        pieces = [
            torch_chunk_gated_delta_rule(
                query[:, start:stop],
                key[:, start:stop],
                value[:, start:stop],
                g=g[:, start:stop],
                beta=beta[:, start:stop],
                use_qk_l2norm_in_kernel=True,
            )[0]
            for start, stop in ((0, 4), (4, 9))
        ]
        core = torch.cat(pieces, dim=1)
        z = z.reshape(-1, reference.head_v_dim)
        core = reference.norm(core.reshape(-1, reference.head_v_dim), z)
        return reference.out_proj(core.reshape(batch, length, -1))

    hidden = torch.randn(1, 9, config.hidden_size, dtype=dtype, requires_grad=True)
    reference_hidden = hidden.detach().clone().requires_grad_(True)
    cu_seqlens = torch.tensor([0, 4, 9], dtype=torch.int32)

    output = actual(hidden, cu_seqlens=cu_seqlens)
    expected = reference_packed(reference_hidden)
    torch_assert_equal(output, expected)
    output.square().sum().backward()
    expected.square().sum().backward()
    torch_assert_equal(hidden.grad, reference_hidden.grad)
    for name, parameter in actual.named_parameters():
        torch_assert_equal(parameter.grad, reference.get_parameter(name).grad)


def _save_tiny_vlm(
    path,
    *,
    dtype: torch.dtype = torch.float32,
    spatial_merge_size: int = 1,
    seed: int = 0,
):
    set_seed(seed)
    model = Qwen3_5ForConditionalGeneration(_vlm_config(spatial_merge_size=spatial_merge_size)).to(dtype)
    model.save_pretrained(path)
    return model


def _load_vlm(
    path,
    *,
    dtype: str = "float32",
    fp32_parity: bool = True,
    patches: Patches | None = None,
    sequence_parallel: int = 1,
    parallel_groups: dict | None = None,
):
    spec = ModelSpec(
        model_path_or_name=str(path),
        loader="huggingface",
        dtype=dtype,
        attn_implementation="eager",
        loader_options={"fp32_parity": fp32_parity},
        parallelism=ParallelismConfig(sequence_parallel=sequence_parallel),
        patches=patches or Patches(),
    )
    return build_model(spec, parallel_groups=parallel_groups).model


@pytest.fixture
def varlen_linear_attention(monkeypatch):
    """Run CPU GatedDeltaNet reference functions per packed row using ``seq_idx`` and ``cu_seqlens``."""
    conv, chunk_rule = (
        hf_qwen3_5.causal_conv1d_fn,
        hf_qwen3_5.torch_chunk_gated_delta_rule,
    )

    def varlen_conv(hidden_states, weight, bias=None, activation=None, seq_idx=None, **kwargs):
        if seq_idx is None:
            return conv(hidden_states, weight, bias, activation=activation)
        lengths = torch.unique_consecutive(seq_idx.reshape(-1), return_counts=True)[1].tolist()
        pieces = torch.split(hidden_states, lengths, dim=-1)
        return torch.cat(
            [conv(piece, weight, bias, activation=activation) for piece in pieces],
            dim=-1,
        )

    def varlen_chunk_rule(query, key, value, g, beta, cu_seqlens=None, **kwargs):
        if cu_seqlens is None:
            return chunk_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                **{
                    k: v
                    for k, v in kwargs.items()
                    if k
                    in (
                        "initial_state",
                        "output_final_state",
                        "use_qk_l2norm_in_kernel",
                    )
                },
            )
        assert not kwargs.get("output_final_state"), "a packed forward keeps no cache"
        clean_kwargs = {
            k: v for k, v in kwargs.items() if k in ("initial_state", "output_final_state", "use_qk_l2norm_in_kernel")
        }
        cu = cu_seqlens.tolist()
        pieces = [
            chunk_rule(
                query[:, s:e],
                key[:, s:e],
                value[:, s:e],
                g=g[:, s:e],
                beta=beta[:, s:e],
                **clean_kwargs,
            )[0]
            for s, e in zip(cu[:-1], cu[1:])
        ]
        return torch.cat(pieces, dim=1), None

    monkeypatch.setattr(hf_qwen3_5, "causal_conv1d_fn", varlen_conv)
    monkeypatch.setattr(hf_qwen3_5, "torch_chunk_gated_delta_rule", varlen_chunk_rule)


def _patches(model, grids: torch.Tensor) -> torch.Tensor:
    vision = model.config.vision_config
    patch_dim = vision.in_channels * vision.temporal_patch_size * vision.patch_size**2
    return torch.randn(int(grids.prod(-1).sum()), patch_dim, dtype=model.dtype)


def _image_tokens(grid_thw: torch.Tensor) -> list[int]:
    return [VISION_START_ID] + [IMAGE_TOKEN_ID] * int(grid_thw.prod()) + [VISION_END_ID]


def _video_tokens(grid_thw: torch.Tensor) -> list[int]:
    frame_tokens = int(grid_thw[1:].prod())
    tokens: list[int] = []
    for frame in range(int(grid_thw[0])):
        tokens += [20 + frame, VISION_START_ID] + [VIDEO_TOKEN_ID] * frame_tokens + [VISION_END_ID]
    return tokens


def _token_types(input_ids: torch.Tensor) -> torch.Tensor:
    return (input_ids == IMAGE_TOKEN_ID).long() + 2 * (input_ids == VIDEO_TOKEN_ID).long()


def _rows(model):
    set_seed(1)
    rows = [
        dict(
            tokens=[2, 3] + _image_tokens(IMAGE_GRIDS[0]) + [4, 5, 6],
            image_grid=IMAGE_GRIDS[:1],
        ),
        dict(tokens=[7] + _video_tokens(VIDEO_GRIDS[0]) + [8, 9], video_grid=VIDEO_GRIDS),
        dict(tokens=list(range(10, 20)) + [22, 23, 24]),
        dict(
            tokens=[15] + _image_tokens(IMAGE_GRIDS[1]) + [16, 17, 18, 19],
            image_grid=IMAGE_GRIDS[1:],
        ),
    ]
    for row in rows:
        if "image_grid" in row:
            row["pixel_values"] = _patches(model, row["image_grid"])
        if "video_grid" in row:
            row["pixel_values_videos"] = _patches(model, row["video_grid"])
    return rows


def _padded_batch(rows) -> dict:
    seqlen = max(len(row["tokens"]) for row in rows)
    input_ids = torch.full((len(rows), seqlen), PAD_TOKEN_ID)
    attention_mask = torch.zeros(len(rows), seqlen, dtype=torch.long)
    for index, row in enumerate(rows):
        input_ids[index, : len(row["tokens"])] = torch.tensor(row["tokens"])
        attention_mask[index, : len(row["tokens"])] = 1
    batch = dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        mm_token_type_ids=_token_types(input_ids),
    )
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
    input_ids = torch.tensor([row["tokens"]])
    kwargs = dict(input_ids=input_ids, mm_token_type_ids=_token_types(input_ids))
    if "image_grid" in row:
        kwargs.update(pixel_values=row["pixel_values"], image_grid_thw=row["image_grid"])
    if "video_grid" in row:
        kwargs.update(
            pixel_values_videos=row["pixel_values_videos"],
            video_grid_thw=row["video_grid"],
        )
    with torch.no_grad():
        logits = model(**kwargs).logits.float()
    return logits[0, :-1].log_softmax(-1).gather(-1, input_ids[0, 1:, None]).squeeze(-1)


def _row_logprobs(logprobs: torch.Tensor, index: int, length: int) -> torch.Tensor:
    return logprobs.reshape(logprobs.shape[0], -1)[index, : length - 1].float()


def test_load_huggingface_loads_qwen3_5_vlm_with_media_support(tmp_path):
    _save_tiny_vlm(tmp_path)
    model = _load_vlm(tmp_path)

    assert isinstance(model, Qwen3_5ForConditionalGeneration)
    assert isinstance(model.model, DummyVisionForwardMixin)
    assert getattr(model, "_takes_packed_row_boundaries", False) is True
    assert getattr(model.model.language_model, "_arctic_fp32_parity", False) is True


def test_vision_attention_stays_local_when_ulysses_replaces_the_core_kernel(tmp_path):
    # DeepSpeed's Ulysses registration overrides the core implementation's ALL_ATTENTION_FUNCTIONS entry, and its
    # wrapper asks every call for text position_ids, which the vision tower never passes.
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.modeling_utils import AttentionInterface

    _save_tiny_vlm(tmp_path)
    spec = ModelSpec(
        model_path_or_name=str(tmp_path),
        loader="huggingface",
        dtype="float32",
        attn_implementation="sdpa",
        loader_options={"fp32_parity": False},
    )
    model = build_model(spec).model.eval()
    stock = AttentionInterface._global_mapping["sdpa"]
    calls = []

    def ulysses_stand_in(module, *args, **kwargs):
        assert "position_ids" in kwargs, "Ulysses SP requires position_ids in every forward() call"
        calls.append(type(module).__name__)
        return stock(module, *args, **kwargs)

    ALL_ATTENTION_FUNCTIONS["sdpa"] = ulysses_stand_in
    try:
        for row in _rows(model)[:2]:
            _direct_logprobs(model, row)
    finally:
        del ALL_ATTENTION_FUNCTIONS["sdpa"]

    assert calls
    assert all("Vision" not in name for name in calls)


def test_load_huggingface_keeps_text_only_qwen3_5_text_on_causal_lm(tmp_path):
    cfg = Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "full_attention"],
    )
    Qwen3_5ForCausalLM(cfg).save_pretrained(tmp_path)
    model = load_huggingface(
        LoaderContext(
            spec=ModelSpec(
                model_path_or_name=str(tmp_path),
                loader="huggingface",
                attn_implementation="eager",
            )
        )
    ).model

    assert isinstance(model, Qwen3_5ForCausalLM)


def test_load_huggingface_trains_a_qwen3_5_vlm_as_its_text_model_under_vllm_aligned(tmp_path, monkeypatch):
    from arctic_platform.model.implementations.vllm_aligned import qwen3_5 as aligned_qwen3_5
    from arctic_platform.model.loaders import huggingface

    _save_tiny_vlm(tmp_path)
    applied = []
    monkeypatch.setattr(huggingface, "_check_vllm_aligned_spec", lambda ctx: ("qwen3_5", 1024, False))
    monkeypatch.setattr(aligned_qwen3_5, "apply_vllm_aligned_qwen3_5", lambda model, **kwargs: applied.append(model))
    model = load_huggingface(
        LoaderContext(
            spec=ModelSpec(
                model_path_or_name=str(tmp_path),
                loader="huggingface",
                attn_implementation="eager",
                loader_options={"vllm_aligned": True},
            )
        )
    ).model

    assert isinstance(model, Qwen3_5ForCausalLM) and applied == [model]


@pytest.mark.parametrize("fp32_parity", [True, False], ids=["fp32-parity", "stock"])
@pytest.mark.parametrize("pack", [True, False], ids=["packed", "unpacked"])
def test_image_and_video_run_pipeline_matches_direct_forward(tmp_path, varlen_linear_attention, fp32_parity, pack):
    _save_tiny_vlm(tmp_path)
    model = _load_vlm(tmp_path, fp32_parity=fp32_parity).eval()
    rows = _rows(model)
    batch = _padded_batch(rows)

    vision_calls = []
    vision_handle = model.model.visual.register_forward_pre_hook(
        lambda _module, _args, kwargs: vision_calls.append(dict(kwargs)),
        with_kwargs=True,
    )
    try:
        result = run_pipeline(
            model,
            (),
            batch,
            {"pad_token_id": PAD_TOKEN_ID},
            PROCESSING,
            "cpu",
            backward=False,
            pack=pack,
            max_tokens_per_mb=10240,
            return_tensors=True,
        )
    finally:
        vision_handle.remove()

    logprobs = torch.as_tensor(result["batch"]["logprobs"])
    for index, row in enumerate(rows):
        torch_assert_close(
            _row_logprobs(logprobs, index, len(row["tokens"])),
            _direct_logprobs(model, row),
            rtol=0,
            atol=1e-5,
        )
    assert vision_calls
    for vision_call in vision_calls:
        assert TEXT_VARLEN_KWARGS.isdisjoint(vision_call)


def test_dummy_vision_forward_runs_only_on_text_only_microbatches_of_media_job(
    tmp_path,
):
    _save_tiny_vlm(tmp_path, spatial_merge_size=2)
    model = _load_vlm(tmp_path).train()
    input_ids = torch.tensor([[1, 2, 3, 4, 5]])

    vision_calls = []
    handle = model.model.visual.register_forward_pre_hook(lambda *_args: vision_calls.append(1))
    try:
        # Text-only job: vision tower is never touched.
        set_media_job(model, False)
        model.zero_grad(set_to_none=True)
        out_text_job = model(input_ids=input_ids).logits
        out_text_job.sum().backward()
        assert vision_calls == []
        assert all(p.grad is None for p in model.model.visual.parameters())

        # Media job + text-only microbatch: dummy vision forward runs once, produces zero finite grads,
        # and does not change the logits.
        set_media_job(model, True)
        model.zero_grad(set_to_none=True)
        out_media_job = model(input_ids=input_ids).logits
        torch_assert_equal(out_media_job, out_text_job)
        out_media_job.sum().backward()
        assert len(vision_calls) == 1
        assert all(p.grad is not None and torch.all(p.grad == 0) for p in model.model.visual.parameters())

        # Media job + real image microbatch: vision tower runs once (real input only), gets non-zero grads.
        vision_calls.clear()
        model.zero_grad(set_to_none=True)
        img_grid = torch.tensor([[1, 2, 2]])
        img_ids = torch.tensor([[1, VISION_START_ID, IMAGE_TOKEN_ID, VISION_END_ID, 2]])
        mm_types = _token_types(img_ids)
        pos = mrope_position_ids(
            mm_types,
            torch.tensor([0, img_ids.shape[1]]),
            spatial_merge_size=2,
            image_grid_thw=img_grid,
        )
        out_img = model(
            input_ids=img_ids,
            position_ids=pos,
            pixel_values=_patches(model, img_grid),
            image_grid_thw=img_grid,
        ).logits
        out_img.sum().backward()
        assert len(vision_calls) == 1
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.model.visual.parameters())
    finally:
        handle.remove()


def test_chunked_lm_head_logprobs_with_image_and_video(tmp_path):
    _save_tiny_vlm(tmp_path)
    ref = _load_vlm(tmp_path).eval()
    chunked = _load_vlm(
        tmp_path,
        patches=Patches(lm_head={"fp32": False, "token_chunk_size": 4, "vocab_chunk_size": 32}),
    ).eval()
    rows = _rows(ref)

    for row in (rows[0], rows[1]):
        input_ids = torch.tensor([row["tokens"]])
        labels = torch.cat([input_ids[:, 1:], torch.full((1, 1), -100)], dim=1)
        pos = mrope_position_ids(
            _token_types(input_ids),
            torch.tensor([0, input_ids.shape[1]]),
            spatial_merge_size=1,
            image_grid_thw=row.get("image_grid"),
            video_grid_thw=row.get("video_grid"),
        )
        kwargs = dict(
            input_ids=input_ids,
            position_ids=pos,
            labels=labels,
            dss_compute_logprobs=True,
        )
        if "image_grid" in row:
            kwargs.update(pixel_values=row["pixel_values"], image_grid_thw=row["image_grid"])
        if "video_grid" in row:
            kwargs.update(
                pixel_values_videos=row["pixel_values_videos"],
                video_grid_thw=row["video_grid"],
            )
        with torch.no_grad():
            got = chunked(**kwargs)["logprobs"][0, :-1]
        torch_assert_close(got, _direct_logprobs(ref, row), rtol=0, atol=1e-5)


def test_peft_excludes_vision_encoder_on_qwen3_5(tmp_path):
    pytest.importorskip("peft")
    _save_tiny_vlm(tmp_path)
    model = _load_vlm(
        tmp_path,
        patches=Patches(peft={"peft_type": "LORA", "r": 2, "target_modules": "all-linear"}),
    )

    lora_names = [name for name, _ in model.named_parameters() if "lora_" in name]
    assert lora_names
    assert all(".visual." not in name for name in lora_names)
    assert any(".language_model." in name for name in lora_names)


def test_transformer_layers_and_periodic_gc_resolve_vlm_layers(tmp_path):
    _save_tiny_vlm(tmp_path)
    model = _load_vlm(tmp_path, patches=Patches(gradient_checkpointing=2))

    layers = transformer_layers(model, patch_name="compile")
    assert layers is model.model.language_model.layers
    assert hasattr(layers[0], "_checkpoint_wrapped_module")
    assert not hasattr(layers[1], "_checkpoint_wrapped_module")


def test_gdn_sp_global_boundary_wrapper_gathers_mrope_positions(tmp_path, monkeypatch):
    import torch.distributed as dist

    _save_tiny_vlm(tmp_path)
    # Two SP ranks holding contiguous halves of a packed 2-row M-RoPE call:
    # row 0 has length 3 (positions 0,1,2), row 1 has length 5 (positions 0,1,2,3,4).
    full_text_pos = torch.tensor([[0, 1, 2, 0, 1, 2, 3, 4]])
    full_mrope = torch.stack([full_text_pos, full_text_pos, full_text_pos + 10, full_text_pos + 20], dim=0)
    rank0_pos = full_mrope[:, :, :4]
    rank1_pos = full_mrope[:, :, 4:]

    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)

    def fake_all_gather(output_list, tensor, group=None):
        output_list[0].copy_(rank0_pos[0])
        output_list[1].copy_(rank1_pos[0])

    monkeypatch.setattr(dist, "all_gather", fake_all_gather)

    group = object()
    model = _load_vlm(tmp_path, sequence_parallel=2, parallel_groups={"sp_group": group})

    from arctic_platform.model.implementations.gpu.sp.gated_delta_net import _GLOBAL_CU_SEQLENS_ATTRIBUTE

    # Intercept language_model.forward so we don't need GPU collectives for the GDN kernel itself.
    seen_cu = []

    def stop_before_gdn(*_args, **_kwargs):
        gdn = model.model.language_model.layers[0].linear_attn
        seen_cu.append(getattr(gdn, _GLOBAL_CU_SEQLENS_ATTRIBUTE))
        raise StopIteration

    monkeypatch.setattr(model.model.language_model, "forward", stop_before_gdn)
    with pytest.raises(StopIteration):
        model.model(input_ids=torch.tensor([[1, 2, 3, 4]]), position_ids=rank0_pos)

    assert len(seen_cu) == 1
    torch_assert_equal(seen_cu[0], torch.tensor([0, 3, 8], dtype=torch.int32))
