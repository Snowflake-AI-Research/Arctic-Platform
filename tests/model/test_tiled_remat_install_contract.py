# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
"""Installing tiled remat fails at install, not at the first forward, when DeepSpeed lacks what it needs."""

import pytest

from arctic_platform.model.patches import packed_seq_tiled_remat as patch


def test_require_compute_params_accepts_the_fork_signature():
    def compute(fn, hidden, cu_seqlens, *, pass_cu_seqlens_cpu=False, tile_kwargs_fn=None):
        return hidden

    patch._require_compute_params(compute)


def test_require_compute_params_names_every_missing_parameter():
    def compute(fn, hidden, cu_seqlens):
        return hidden

    with pytest.raises(RuntimeError, match="pass_cu_seqlens_cpu, tile_kwargs_fn"):
        patch._require_compute_params(compute)


def test_host_metadata_kwargs_always_passes_host_boundaries():
    class Mixer:
        pass

    kw = patch._host_metadata_kwargs(Mixer())
    assert kw["pass_cu_seqlens_cpu"] is True
