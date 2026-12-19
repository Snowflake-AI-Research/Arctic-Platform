# Copyright 2026 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Plan SM90 sparse MLA without page indices left by an earlier forward."""

from arctic_platform.inference.patching import ArcticPatch
from arctic_platform.inference.utils import require_supported_vllm_version

_APPLIED = False


def ensure_flashinfer_sparse_mla_plan() -> None:
    global _APPLIED
    if _APPLIED:
        return
    require_supported_vllm_version("FlashInfer sparse MLA planning")

    from vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm90 import _SM90State

    class SparseMlaPlanPatch(ArcticPatch[_SM90State]):
        _orig_sparse_mla_init = _SM90State.__init__

        def __init__(self, *args, **kwargs):
            self._orig_sparse_mla_init(*args, **kwargs)
            # FlashInfer checks the plan's indices before the forward replaces them.
            self.reset_kv_indices_on_plan = True

    SparseMlaPlanPatch.apply_patch()
    _APPLIED = True
