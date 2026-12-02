# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
"""Transformers kernel-wrapper contract, and the tile_forward budget rule in the dense spec."""

import pytest

from arctic_platform.model.dense_spec import dense_model_spec
from arctic_platform.model.patches import packed_seq_tiled_remat as patch


def _wrapper(applicable, is_new=True):
    applicable_params = applicable
    is_new_implementation = is_new

    def wrapper(*args, **kwargs):
        return applicable_params, is_new_implementation

    return wrapper


def test_wrapper_takes_a_param_it_keeps():
    assert patch._transformers_wrapper_takes(_wrapper(("cu_seqlens_cpu",)), "cu_seqlens_cpu")


def test_wrapper_rejects_a_param_it_drops():
    assert not patch._transformers_wrapper_takes(_wrapper(("cu_seqlens_cpu",)), "chunk_indices")


def test_old_implementation_takes_nothing():
    assert not patch._transformers_wrapper_takes(_wrapper(("cu_seqlens_cpu",), is_new=False), "cu_seqlens_cpu")


def test_plain_function_has_no_wrapper_contract():
    def plain(x):
        return x

    assert not patch._transformers_wrapper_takes(plain, "x")


def _spec(**options):
    return dense_model_spec(
        model_path="Qwen/Qwen3-8B",
        dtype="bfloat16",
        attn_implementation="flash_attention_3",
        sequence_parallel=1,
        liger=True,
        training_options=options,
    )


def test_tile_forward_without_a_budget_is_rejected():
    with pytest.raises(ValueError, match="needs tiled_remat_token_budget"):
        _spec(tiled_remat_tile_forward=True)


def test_tile_forward_with_a_budget_is_kept():
    assert _spec(tiled_remat_token_budget=8192, tiled_remat_tile_forward=True).patches.tiled_remat.tile_forward is True


def test_budget_alone_sets_the_budget():
    assert _spec(tiled_remat_token_budget=4096).patches.tiled_remat.token_budget == 4096


def test_neither_option_leaves_tiled_remat_off():
    assert _spec().patches.tiled_remat is None
