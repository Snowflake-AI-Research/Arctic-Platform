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
"""Run GLM-5-Next's residual-stream post and pre as two ops, so the next gates read the stored BF16 residual."""

from functools import cache


@cache
def ensure_glm5next_mhc_post_pre() -> None:
    import os

    from vllm.platforms import current_platform

    if current_platform.is_xpu():  # The GLM5Next package itself rejects XPU at import.
        return

    if os.environ.get("GLM53_PERF_OPT"):
        # arctic_inference_opt's glm53_h200 plugin replaces hc_fused_post_pre (and hc_post
        # for sequence-parallel boundaries). Applying this patch would overwrite
        # glmopt_mhc_sp2.hc_fused_post_pre (when loaded after the plugin) and route middle
        # layers through its last-layer-only hc_post view, breaking FULL CUDA-graph capture.
        return

    import inspect

    from vllm.models.glm5next.common.model import Glm5NextDecoderLayer

    if getattr(Glm5NextDecoderLayer.hc_fused_post_pre, "__module__", "").startswith("arctic_inference_opt."):
        return

    from arctic_platform.inference.patching import ArcticPatch

    _hc_pre_kw_cache: dict[object, tuple[bool, frozenset[str]]] = {}

    def _filter_hc_pre_kwargs(fn: object, kwargs: dict) -> dict:
        if not kwargs:
            return kwargs
        entry = _hc_pre_kw_cache.get(fn)
        if entry is None:
            params = inspect.signature(fn).parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            entry = (has_var_kw, frozenset(params))
            _hc_pre_kw_cache[fn] = entry
        has_var_kw, names = entry
        return kwargs if has_var_kw else {k: v for k, v in kwargs.items() if k in names}

    class _Glm5NextDecoderLayerPatch(ArcticPatch[Glm5NextDecoderLayer]):
        # At 32 rows or fewer the fused op feeds its FP32 residual, not the stored BF16 one, to the next gates and
        # RMS. This is its own path above 32 rows. Remove when vLLM's mhc_fused_tilelang reads the stored residual.
        def hc_fused_post_pre(
            self, x, residual, post, comb, hc_fn, hc_scale, hc_base, norm_weight=None, norm_eps=0.0, **kwargs
        ):
            residual = self.hc_post(x, residual, post, comb)
            pre_kwargs = _filter_hc_pre_kwargs(type(self).hc_pre, kwargs)
            post, comb, x = self.hc_pre(
                residual, hc_fn, hc_scale, hc_base, norm_weight=norm_weight, norm_eps=norm_eps, **pre_kwargs
            )
            return residual, post, comb, x

    _Glm5NextDecoderLayerPatch.apply_patch()
