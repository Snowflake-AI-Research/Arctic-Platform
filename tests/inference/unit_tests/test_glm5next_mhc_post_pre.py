"""GLM-5-Next's post + pre site feeds the stored post residual to the next pre."""

from types import SimpleNamespace
from unittest.mock import Mock, sentinel

from vllm.models.glm5next.common.model import Glm5NextDecoderLayer

from arctic_platform.inference.vllm.required_patches import apply_required_vllm_patches


def test_post_pre_site_reads_the_stored_residual():
    apply_required_vllm_patches()
    layer = SimpleNamespace(
        hc_post=Mock(return_value=sentinel.stored),
        hc_pre=Mock(return_value=(sentinel.post, sentinel.comb, sentinel.x)),
    )

    got = Glm5NextDecoderLayer.hc_fused_post_pre(
        layer,
        sentinel.x_in,
        sentinel.residual,
        sentinel.post_in,
        sentinel.comb_in,
        sentinel.fn,
        sentinel.scale,
        sentinel.base,
        norm_weight=sentinel.weight,
        norm_eps=1e-5,
    )

    layer.hc_post.assert_called_once_with(sentinel.x_in, sentinel.residual, sentinel.post_in, sentinel.comb_in)
    layer.hc_pre.assert_called_once_with(
        sentinel.stored, sentinel.fn, sentinel.scale, sentinel.base, norm_weight=sentinel.weight, norm_eps=1e-5
    )
    assert got == (sentinel.stored, sentinel.post, sentinel.comb, sentinel.x)
