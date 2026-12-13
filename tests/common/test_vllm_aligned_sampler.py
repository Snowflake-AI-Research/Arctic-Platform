import pytest

from arctic_platform.common.vllm_aligned_sampler import COMPILATION_CONFIG
from arctic_platform.common.vllm_aligned_sampler import SAMPLER_ENV
from arctic_platform.common.vllm_aligned_sampler import apply_vllm_aligned_sampler


def test_an_empty_config_gets_the_aligned_engine():
    config = apply_vllm_aligned_sampler({"tensor_parallel_size": 1})

    assert config["tensor_parallel_size"] == 1
    assert config["extra_env"] == SAMPLER_ENV
    assert config["enforce_eager"] is False
    assert config["enable_prefix_caching"] is False
    assert config["gdn_prefill_backend"] == "triton"
    assert config["extra_engine_kwargs"]["compilation_config"] == COMPILATION_CONFIG


def test_compatible_caller_settings_are_kept_and_the_input_is_not_mutated():
    given = {
        "enforce_eager": True,
        "extra_env": {"VLLM_BATCH_INVARIANT": "1", "OTHER": "x"},
        "extra_engine_kwargs": {"max_num_seqs": 64, "compilation_config": {"cudagraph_mode": "NONE"}},
    }
    config = apply_vllm_aligned_sampler(given)

    assert config["enforce_eager"] is True
    assert config["extra_env"]["OTHER"] == "x"
    assert config["extra_engine_kwargs"]["max_num_seqs"] == 64
    assert config["extra_engine_kwargs"]["compilation_config"] == {"cudagraph_mode": "NONE", "mode": "NONE"}
    assert given["extra_env"] == {"VLLM_BATCH_INVARIANT": "1", "OTHER": "x"}
    assert "compilation_config" in given["extra_engine_kwargs"] and "mode" not in given["extra_engine_kwargs"]["compilation_config"]


@pytest.mark.parametrize(
    "given, field",
    [
        ({"extra_env": {"VLLM_BATCH_INVARIANT": "0"}}, "extra_env.VLLM_BATCH_INVARIANT"),
        ({"extra_env": {"ARCTIC_INFERENCE_ENABLED": "1"}}, "extra_env.ARCTIC_INFERENCE_ENABLED"),
        ({"enable_prefix_caching": True}, "enable_prefix_caching"),
        ({"extra_env": {"ARCTIC_MAMBA_BATCH_INVARIANT": "0"}}, "extra_env.ARCTIC_MAMBA_BATCH_INVARIANT"),
        ({"speculative_config": {"method": "mtp", "num_speculative_tokens": 1}}, "speculative_config"),
        ({"gdn_prefill_backend": "flashinfer"}, "gdn_prefill_backend"),
        ({"extra_engine_kwargs": {"compilation_config": {"mode": "VLLM_COMPILE"}}}, "compilation_config.mode"),
        ({"extra_engine_kwargs": {"compilation_config": {"cudagraph_mode": "PIECEWISE"}}}, "compilation_config.cudagraph_mode"),
    ],
)
def test_a_setting_that_breaks_the_match_is_refused(given, field):
    with pytest.raises(ValueError, match=field):
        apply_vllm_aligned_sampler(given)
