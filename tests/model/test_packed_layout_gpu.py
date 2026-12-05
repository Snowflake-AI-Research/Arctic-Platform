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
"""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as installed_version

import pytest
import torch

from arctic_platform.common.packing import PackedLayout
from arctic_platform.common.packing import layout as layout_module
from arctic_platform.common.packing import using_layout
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
