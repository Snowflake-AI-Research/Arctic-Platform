# Copyright 2026 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch

from arctic_platform.testing_utils import require_torch_gpu, set_seed, torch_assert_close


@require_torch_gpu
@pytest.mark.parametrize("reset_on_plan", [False, True])
@pytest.mark.parametrize("cudagraph", [False, True])
def test_sparse_mla_replans_with_stale_indices(reset_on_plan, cudagraph):
    if torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("FlashInfer FA3 sparse MLA requires an SM90 GPU")

    from vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm90 import _SM90State
    from arctic_platform.inference.vllm.required_patches import apply_required_vllm_patches

    apply_required_vllm_patches()
    set_seed(123)
    device = torch.device("cuda:0")
    state = _SM90State(
        device=device, num_heads=16, kv_dtype=torch.bfloat16, max_tokens=1, topk_width=4,
        kv_lora_rank=512, qk_rope_head_dim=0, sm_scale=1 / math.sqrt(512), index_topk=4,
        index_kpool=1, reset_kv_indices_on_plan=reset_on_plan,
    )
    slots = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=device)
    state.pack_indices(slots)
    state.kv_indices.fill_(100)
    state._plan(1, torch.tensor([4], dtype=torch.int32))
    q = torch.randn((1, 16, 512), dtype=torch.bfloat16, device=device)
    kv = torch.randn((16, 1, 512), dtype=torch.bfloat16, device=device)

    def forward():
        state.pack_indices(slots)
        return state.wrapper.run(query=(q, q[..., :0]), kv_cache=(kv, kv[..., :0]))

    if cudagraph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = forward()
        graph.replay()
    else:
        actual = forward()

    for start in (0, 4):
        if start:
            slots.copy_(torch.arange(start, start + 4, dtype=torch.int32, device=device).unsqueeze(0))
            if cudagraph:
                graph.replay()
            else:
                actual = forward()
        selected = kv[start:start + 4, 0, :].float()
        expected = (q[0].float() @ selected.T / math.sqrt(512)).softmax(-1) @ selected
        torch_assert_close(actual[0].float(), expected, rtol=0, atol=0.03)
