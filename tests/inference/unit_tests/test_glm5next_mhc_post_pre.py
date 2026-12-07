"""GLM-5-Next's post + pre site runs post then pre: the next gates read the stored BF16 residual at any row count."""

import pytest
import torch
from vllm.model_executor.kernels.mhc.torch import mhc_post_torch, mhc_pre_torch
from vllm.models.glm5next.common.model import Glm5NextDecoderLayer

from arctic_platform.inference.vllm.required_patches import apply_required_vllm_patches
from arctic_platform.testing_utils import set_seed, torch_assert_equal

HIDDEN, STREAMS, MIX = 256, 4, 24
RMS_EPS, HC_EPS, POST_MULT, SINKHORN = 1e-5, 1e-6, 2.0, 20


def _layer(calls):
    layer = object.__new__(Glm5NextDecoderLayer)
    layer.rms_norm_eps, layer.hc_eps = RMS_EPS, HC_EPS
    layer.mhc_post_mult_value, layer.mhc_sinkhorn_iterations = POST_MULT, SINKHORN

    def post(x, residual, post_mix, comb_mix):
        calls.append("post")
        return mhc_post_torch(x, residual, post_mix, comb_mix)

    def pre(*, norm_weight, norm_eps, **kwargs):
        calls.append(("pre", norm_weight.data_ptr(), norm_eps))
        return mhc_pre_torch(**kwargs)

    def fused(**kwargs):
        # On CUDA this is the TileLang op whose 32-rows-or-fewer kernel feeds its FP32 residual to the next gates.
        calls.append("fused")

    layer.mhc_post_op, layer.mhc_pre_op, layer.mhc_fused_post_pre_op = post, pre, fused
    return layer


@pytest.mark.parametrize("rows", [1, 32, 33])
def test_post_pre_site_reads_the_stored_residual(rows):
    apply_required_vllm_patches()
    set_seed(rows)
    x = torch.randn(rows, HIDDEN).bfloat16()
    residual = torch.randn(rows, STREAMS, HIDDEN).bfloat16()
    post = 2 * torch.rand(rows, STREAMS, 1)
    comb = torch.softmax(torch.randn(rows, STREAMS, STREAMS), dim=-1)
    fn, scale, base = 0.03 * torch.randn(MIX, STREAMS * HIDDEN), torch.tensor([0.1, 0.1, 0.2]), torch.randn(MIX)
    weight = torch.ones(HIDDEN, dtype=torch.bfloat16)
    calls = []

    layer = _layer(calls)
    got = layer.hc_fused_post_pre(x, residual, post, comb, fn, scale, base, norm_weight=weight, norm_eps=RMS_EPS)

    assert calls == ["post", ("pre", weight.data_ptr(), RMS_EPS)]
    stored = mhc_post_torch(x, residual, post, comb)
    want = (stored, *mhc_pre_torch(stored, fn, scale, base, RMS_EPS, HC_EPS, HC_EPS, POST_MULT, SINKHORN))
    for actual, expected in zip(got, want, strict=True):
        torch_assert_equal(actual, expected)
