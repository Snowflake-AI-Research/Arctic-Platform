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

"""Prefix continuation on the real flash-attn kernels (flash-attn 2, FA3, FA4), bf16 on CUDA.

Two rows share a 5-token prefix. Each attention module runs once on the packed layout (a root plus two continuations)
and once row by row; continuation outputs, parameter gradients and the shared root's hidden gradient (the sum of
both rows' prefix gradients) must agree within bf16 noise. A kernel whose package is not installed skips its
cases; one that is installed but broken fails them.

Hugging Face Qwen3 and Qwen3-MoE run through transformers' own ``flash_attention_forward`` on the same kernels, with
the prefix K/V gather of ``_hf_prefix_attention_fn``: share-on, share-off and row-by-row runs must agree, and the
same model with the gather disabled must not.
"""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as installed_version

import pytest
import torch
from transformers import Qwen3Config
from transformers import Qwen3ForCausalLM
from transformers import Qwen3MoeConfig
from transformers import Qwen3MoeForCausalLM

from arctic_platform.common.packing import PackedLayout
from arctic_platform.common.packing import layout as layout_module
from arctic_platform.common.packing import pack_with_layout
from arctic_platform.common.packing import using_layout
from arctic_platform.common.packing.layout import unshared_groups
from arctic_platform.model.implementations.afmoe.modeling_afmoe import AfmoeAttentionConfig
from arctic_platform.model.implementations.afmoe.modeling_afmoe import AfmoeFlashAttention
from arctic_platform.model.implementations.layers.attn import AttentionConfig
from arctic_platform.model.implementations.layers.attn import FlashAttention
from arctic_platform.testing_utils import require_torch_gpu
from arctic_platform.testing_utils import set_seed
from arctic_platform.testing_utils import torch_assert_close

WIDTH, PROMPT_LEN, HEAD_DIM = 8, 5, 64
# On an H200 the outputs and the continuation hidden gradients match bit for bit and the weight and root gradients are
# within 6e-3 relative. The root's K/V gradient is summed inside the flash backward instead of once per row in the
# projection GEMM, which only reorders bf16 reductions (bf16 epsilon is 3.9e-3). The outputs are about 0.1 to 0.2 in
# size, so OUTPUT_ATOL resolves a 1% error; a dropped prefix gather, or a causal mask aligned top-left, moves the
# continuation outputs and every gradient by far more.
OUTPUT_ATOL = 1e-3
CONTINUATION_GRAD_REL = 1e-3
SUMMED_GRAD_REL = 2e-2
# The distribution that provides each flash kernel generation.
DISTRIBUTIONS = {2: "flash_attn", 3: "flash_attn_3", 4: "flash_attn_4"}


def _module(kind, version, sliding_window):
    # GQA (4 query heads per 2 KV heads) and head_dim 64, which FA3 compiles natively.
    if kind == "afmoe":
        # AFMoE's gated attention; only its sliding-window (local) layers apply RoPE.
        config = AfmoeAttentionConfig(
            hidden_size=HEAD_DIM,
            head_dim=HEAD_DIM,
            num_attention_heads=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-6,
            is_local_attention=sliding_window is not None,
            sliding_window=sliding_window,
        )
        return AfmoeFlashAttention(config, flash_attn_version=version)
    config = AttentionConfig(
        hidden_size=HEAD_DIM,
        head_dim=HEAD_DIM,
        num_attention_heads=4,
        num_key_value_heads=2,
        is_causal=True,
        attention_bias=False,
        use_qk_norm=False,
        rms_norm_eps=1e-6,
    )
    module = FlashAttention(config, flash_attn_version=version)
    if sliding_window is not None:
        module.sliding_window = sliding_window
    return module


def _rope(positions, device):
    inv_freq = 1.0 / (10000 ** (torch.arange(0, HEAD_DIM, 2, device=device, dtype=torch.float32) / HEAD_DIM))
    freqs = positions.to(device).float().reshape(-1, 1) * inv_freq
    emb = torch.cat([freqs, freqs], dim=-1)[None]
    return emb.cos().to(torch.bfloat16), emb.sin().to(torch.bfloat16)


def _installed(distribution):
    try:
        installed_version(distribution)
    except PackageNotFoundError:
        return False
    return True


def _relative_error(got, want):
    return float((got - want).norm() / (want.norm() + 1e-12))


@require_torch_gpu
@pytest.mark.parametrize("kind", ["ap", "afmoe"])
@pytest.mark.parametrize("sliding_window", [None, 3])
@pytest.mark.parametrize("version", [2, 3, 4])
def test_real_flash_prefix_continuation_matches_per_row(kind, version, sliding_window):
    device = "cuda"
    distribution = DISTRIBUTIONS[version]
    if not _installed(distribution):
        pytest.skip(f"{distribution} is not installed")
    set_seed(0)
    module = _module(kind, version, sliding_window).to(device=device, dtype=torch.bfloat16)
    # Installed but failing to import (an ABI mismatch, say) is the environment this test exists to catch.
    assert module.func is not None, f"{distribution} is installed but its kernel does not import"
    if version == 4:
        assert (
            layout_module._fa4_varlen_backward_available()
        ), "flash-attn-4 is installed but flash_attn.cute is not it"
    set_seed(1)
    mask = torch.ones(2, WIDTH, dtype=torch.long)
    positions = torch.arange(WIDTH).expand(2, -1)
    layout = PackedLayout.build(
        mask, [[0, 1]], [PROMPT_LEN], positions, input_ids=torch.arange(WIDTH).expand(2, -1).contiguous()
    ).to(device)
    base = torch.randn(2, WIDTH, HEAD_DIM, device=device, dtype=torch.bfloat16)
    base[1, :PROMPT_LEN] = base[0, :PROMPT_LEN]
    weights = torch.randn(2, WIDTH, HEAD_DIM, device=device, dtype=torch.float32)
    weights[:, :PROMPT_LEN] = 0  # the shared prefix carries no loss weight

    def grads():
        return {name: p.grad.detach().float() for name, p in module.named_parameters() if p.grad is not None}

    module.zero_grad(set_to_none=True)
    hidden = base.clone().requires_grad_(True)
    with using_layout(module, layout):
        rope = _rope(layout.position_ids, device) if kind == "afmoe" else None
        out, _ = module(
            layout.pack(hidden).unsqueeze(0),
            rope,
            cu_seqlens=layout.cu_seqlens.to(device),
            max_seqlen=layout.max_len_q,
        )
        unpacked = layout.unpack(out[0])
        (unpacked.float() * weights).sum().backward()
    packed_grads, packed_hidden_grad = grads(), hidden.grad.detach().float()

    module.zero_grad(set_to_none=True)
    hidden_ref = base.clone().requires_grad_(True)
    rows = []
    for row in range(2):
        rope = _rope(torch.arange(WIDTH), device) if kind == "afmoe" else None
        cu = torch.tensor([0, WIDTH], device=device, dtype=torch.int32)
        rows.append(module(hidden_ref[row : row + 1], rope, cu_seqlens=cu, max_seqlen=WIDTH)[0][0])
    reference = torch.stack(rows)
    (reference.float() * weights).sum().backward()
    ref_grads, ref_hidden_grad = grads(), hidden_ref.grad.detach().float()

    # Continuations and the shared root's own output (read back on both rows), which feeds the next layer's root K/V.
    torch_assert_close(unpacked.float(), reference.float(), rtol=0, atol=OUTPUT_ATOL)
    assert packed_grads.keys() == ref_grads.keys()
    for name, want in ref_grads.items():
        assert torch.isfinite(packed_grads[name]).all()
        assert _relative_error(packed_grads[name], want) < SUMMED_GRAD_REL, name
    root_want = ref_hidden_grad[0, :PROMPT_LEN] + ref_hidden_grad[1, :PROMPT_LEN]
    assert _relative_error(packed_hidden_grad[0, :PROMPT_LEN], root_want) < SUMMED_GRAD_REL
    assert packed_hidden_grad[1, :PROMPT_LEN].abs().max() == 0  # the root's gradient lands on the group's first row
    assert _relative_error(packed_hidden_grad[:, PROMPT_LEN:], ref_hidden_grad[:, PROMPT_LEN:]) < CONTINUATION_GRAD_REL


HF_VOCAB = 64
HF_LENGTHS = [9, 8, 10, 7]  # rows 0-2 share a PROMPT_LEN-token prompt; row 3 is its own group
HF_GROUPS = [[0, 1, 2], [3]]
HF_IMPLEMENTATIONS = {2: "flash_attention_2", 3: "flash_attention_3", 4: "flash_attention_4"}
# bf16 model, float32 log-probs and loss. Measured on H200 for FA2/3/4, Qwen3 and Qwen3-MoE: share-off and share-on
# log-probs are bit-identical to the per-row run, and parameter gradients are within 6.6e-3 relative, because the
# runs sum bf16 gradients in another order. Disabling the prefix gather moved log-probs by 4.5 to 5.4 and gradients
# by more than 150% relative.
HF_LOGPROB_ATOL = 1e-3
HF_GRAD_REL = 2e-2
HF_BROKEN_LOGPROB_MIN = 1.0
# At transformers' default 0.02 the logits are near uniform and disabling the gather moved log-probs by only 0.36 to
# 0.64; 0.2 gives O(1) logits.
HF_INIT_RANGE = 0.2


def _hf_batch(device):
    width = max(HF_LENGTHS)
    ids = torch.randint(1, HF_VOCAB, (len(HF_LENGTHS), width))
    mask = torch.zeros(len(HF_LENGTHS), width, dtype=torch.long)
    for row, length in enumerate(HF_LENGTHS):
        mask[row, :length] = 1
    ids[1:3, :PROMPT_LEN] = ids[0, :PROMPT_LEN]
    ids = ids * mask
    positions = torch.arange(width).expand_as(mask) * mask
    scored = mask.clone()
    scored[:, :PROMPT_LEN] = 0
    batch = {"input_ids": ids, "attention_mask": mask, "position_ids": positions}
    layout_kwargs = {"router_replay": False}
    shared = PackedLayout.build(
        mask,
        HF_GROUPS,
        [PROMPT_LEN - 1 if len(rows) > 1 else 0 for rows in HF_GROUPS],
        positions,
        input_ids=ids,
        **layout_kwargs,
    )
    unshared = PackedLayout.build(mask, *unshared_groups(len(HF_LENGTHS)), positions, **layout_kwargs)
    assert shared.has_sharing and not unshared.has_sharing
    to_device = {key: value.to(device) for key, value in batch.items()}
    return to_device, scored.to(device), shared.to(device), unshared.to(device)


def _hf_model(kind, implementation, device, initializer_range=HF_INIT_RANGE):
    common = dict(
        initializer_range=initializer_range,
        vocab_size=HF_VOCAB,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=HEAD_DIM,
        max_position_embeddings=64,
        use_cache=False,
    )
    if kind == "qwen3_moe":
        config = Qwen3MoeConfig(
            **common, moe_intermediate_size=64, num_experts=4, num_experts_per_tok=2, experts_implementation="eager"
        )
        cls = Qwen3MoeForCausalLM
    else:
        config, cls = Qwen3Config(**common), Qwen3ForCausalLM
    set_seed(0)
    model = cls(config).to(device=device, dtype=torch.bfloat16)
    # Built on transformers' default attention, then dispatched to the flash entry under test, as a recipe that loads
    # with attn_implementation=flash_attention_N does.
    model.config._attn_implementation = implementation
    model.train()
    return model


def _hf_response_logprobs(logits_rows, batch, scored):
    logprobs = torch.log_softmax(logits_rows[:, :-1].float(), dim=-1)
    logprobs = logprobs.gather(-1, batch["input_ids"][:, 1:, None]).squeeze(-1)
    return logprobs[scored[:, 1:].bool()]


def _hf_run(model, batch, scored, layout=None):
    """Token-mean NLL over response tokens; forward, loss and backward all inside ``using_layout``."""
    model.zero_grad(set_to_none=True)
    if layout is None:
        width = batch["input_ids"].shape[1]
        rows = []
        for row, length in enumerate(HF_LENGTHS):
            ids = batch["input_ids"][row : row + 1, :length]
            out = model(input_ids=ids, position_ids=batch["position_ids"][row : row + 1, :length]).logits[0]
            rows.append(torch.cat([out, out.new_zeros(width - length, HF_VOCAB)]))
        logprobs = _hf_response_logprobs(torch.stack(rows), batch, scored)
        (-logprobs.mean()).backward()
    else:
        packed = pack_with_layout({**batch, "loss_mask": scored}, layout)
        with using_layout(model, layout):
            logits = model(input_ids=packed["input_ids"], position_ids=packed["position_ids"]).logits[0]
            logprobs = _hf_response_logprobs(layout.unpack(logits), batch, scored)
            (-logprobs.mean()).backward()
    grads = {name: p.grad.detach().float() for name, p in model.named_parameters() if p.grad is not None}
    return logprobs.detach(), grads


def _hf_assert_runs_match(got, want, label):
    torch_assert_close(got[0], want[0], rtol=0, atol=HF_LOGPROB_ATOL, msg=f"{label} logprobs")
    assert got[1].keys() == want[1].keys(), label
    for name, grad in want[1].items():
        assert torch.isfinite(got[1][name]).all(), f"{label} {name}"
        assert _relative_error(got[1][name], grad) < HF_GRAD_REL, f"{label} {name}"


def _no_prefix_gather(orig, impl="flash_attention_2"):
    """The registry wrapper with the K/V gather dropped: each continuation sees only its own keys."""

    def prefix_attention(module, query, key, value, attention_mask, *args, **kwargs):
        layout = layout_module.get_stashed_layout(module)
        if layout is None or not layout.has_sharing:
            return orig(module, query, key, value, attention_mask, *args, **kwargs)
        cu = layout.cu_seqlens.to(device=query.device, dtype=torch.int32)
        kwargs.update(cu_seq_lens_q=cu, cu_seq_lens_k=cu, max_length_q=layout.max_len_q, max_length_k=layout.max_len_q)
        return orig(module, query, key, value, None, **kwargs)

    setattr(prefix_attention, layout_module._HF_PREFIX_MARK, True)
    return prefix_attention


@require_torch_gpu
@pytest.mark.parametrize("kind", ["qwen3", "qwen3_moe"])
@pytest.mark.parametrize("version", [2, 3, 4])
def test_real_flash_hf_prefix_attention_matches_share_off_and_rows(monkeypatch, kind, version):
    device = "cuda"
    distribution = DISTRIBUTIONS[version]
    if not _installed(distribution):
        pytest.skip(f"{distribution} is not installed")
    if version == 4:
        assert (
            layout_module._fa4_varlen_backward_available()
        ), "flash-attn-4 is installed but flash_attn.cute is not it"
    set_seed(1)
    batch, scored, shared, unshared = _hf_batch(device)
    model = _hf_model(kind, HF_IMPLEMENTATIONS[version], device)

    rows = _hf_run(model, batch, scored)
    _hf_assert_runs_match(_hf_run(model, batch, scored, unshared), rows, "share-off")
    _hf_assert_runs_match(_hf_run(model, batch, scored, shared), rows, "share-on")

    # Negative control: the same comparison misses by far more than bf16 noise once the gather is gone.
    monkeypatch.setattr(layout_module, "_hf_prefix_attention_fn", _no_prefix_gather)
    broken = _hf_run(model, batch, scored, shared)
    assert (broken[0] - rows[0]).abs().max() > HF_BROKEN_LOGPROB_MIN
