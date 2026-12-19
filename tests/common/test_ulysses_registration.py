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

"""Public DeepSpeed Ulysses registration contract."""

from types import SimpleNamespace

import pytest

from arctic_platform.testing_utils import require_deepspeed


@require_deepspeed
@pytest.mark.parametrize("heterogeneous", [False, True])
def test_register_hf_ulysses_selects_attention_and_restores_deepspeed_class(monkeypatch, heterogeneous):
    import deepspeed.runtime.sequence_parallel.ulysses_sp as ds_ulysses

    from arctic_platform.model.implementations.gpu.sp.heterogeneous_ulysses import HeterogeneousUlyssesSPAttentionHF
    from arctic_platform.model.parallel import groups

    original = ds_ulysses.UlyssesSPAttentionHF
    holder = SimpleNamespace(
        config=SimpleNamespace(per_layer_config=[SimpleNamespace(num_key_value_heads=4)]),
        per_layer_attention=heterogeneous,
    )
    monkeypatch.setattr(groups, "_attention_config_holder", lambda path: holder)
    mpu = SimpleNamespace(
        get_sequence_parallel_group=lambda: "group",
        get_sequence_parallel_world_size=lambda: 2,
        get_sequence_parallel_rank=lambda: 1,
    )
    seen = []

    def register(cls, **kwargs):
        seen.append((ds_ulysses.UlyssesSPAttentionHF, kwargs))
        return mpu

    monkeypatch.setattr(original, "register_with_transformers", classmethod(register))
    result = groups.register_hf_ulysses("/model", core_attn_implementation="sdpa", sp_size=2, micro_batch_size=1)
    assert result == (mpu, "group", 2, 1)
    assert seen[0][0] is (HeterogeneousUlyssesSPAttentionHF if heterogeneous else original)
    assert seen[0][1] == {
        "model_name_or_path": holder,
        "core_attn_implementation": "sdpa",
        "sequence_parallel_size": 2,
        "micro_batch_size": 1,
        "seq_length_is_variable": True,
    }
    assert ds_ulysses.UlyssesSPAttentionHF is original


@require_deepspeed
def test_register_hf_ulysses_restores_class_when_registration_raises(monkeypatch):
    import deepspeed.runtime.sequence_parallel.ulysses_sp as ds_ulysses

    from arctic_platform.model.parallel import groups

    original = ds_ulysses.UlyssesSPAttentionHF
    holder = SimpleNamespace(
        config=SimpleNamespace(per_layer_config=[SimpleNamespace(num_key_value_heads=4)]),
        per_layer_attention=True,
    )
    monkeypatch.setattr(groups, "_attention_config_holder", lambda path: holder)

    def fail(cls, **kwargs):
        raise RuntimeError("registration failed")

    monkeypatch.setattr(original, "register_with_transformers", classmethod(fail))
    with pytest.raises(RuntimeError, match="registration failed"):
        groups.register_hf_ulysses("/model", core_attn_implementation="sdpa", sp_size=2, micro_batch_size=1)
    assert ds_ulysses.UlyssesSPAttentionHF is original


@require_deepspeed
def test_register_hf_ulysses_accepts_a_config_holder(monkeypatch):
    from deepspeed.runtime.sequence_parallel.ulysses_sp import UlyssesSPAttentionHF

    from arctic_platform.model.parallel import groups

    config = SimpleNamespace(num_attention_heads=8, num_key_value_heads=4, head_dim=32)
    holder = SimpleNamespace(config=config)
    mpu = SimpleNamespace(
        get_sequence_parallel_group=lambda: "group",
        get_sequence_parallel_world_size=lambda: 2,
        get_sequence_parallel_rank=lambda: 0,
    )
    calls = []

    def register(cls, **kwargs):
        calls.append(kwargs)
        return mpu

    monkeypatch.setattr(UlyssesSPAttentionHF, "register_with_transformers", classmethod(register))
    result = groups.register_hf_ulysses(
        holder, core_attn_implementation="flash_attention_2", sp_size=2, micro_batch_size=1
    )
    assert result == (mpu, "group", 2, 0)
    assert calls[0]["model_name_or_path"] is holder
