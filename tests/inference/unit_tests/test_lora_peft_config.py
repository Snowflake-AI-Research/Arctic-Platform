import pytest

from arctic_platform.common.peft import normalize_lora_peft_config


def test_normalize_lora_peft_config_fills_defaults():
    config = normalize_lora_peft_config(
        {"peft_type": "Lora", "target_modules": ["q_proj"]},
        location="lora_config",
    )
    assert config == {
        "peft_type": "Lora",
        "task_type": "CAUSAL_LM",
        "r": 8,
        "lora_alpha": 8,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": ["q_proj"],
        "target_parameters": [],
    }


def test_normalize_lora_peft_config_rejects_unsupported_bias():
    with pytest.raises(ValueError, match="bias='all'"):
        normalize_lora_peft_config(
            {"peft_type": "Lora", "target_modules": ["q_proj"], "bias": "all"}
        )


def test_normalize_lora_peft_config_accepts_separate_gdn_qkv_targets():
    config = normalize_lora_peft_config(
        {"peft_type": "Lora", "target_modules": ["in_proj_q", "in_proj_k", "in_proj_v", "in_proj_z"]},
        location="lora_config",
    )
    assert config["target_modules"] == ["in_proj_q", "in_proj_k", "in_proj_v", "in_proj_z"]


def test_normalize_lora_peft_config_rejects_conflicting_gdn_qkv_targets():
    with pytest.raises(ValueError, match="cannot target both fused"):
        normalize_lora_peft_config(
            {"peft_type": "Lora", "target_modules": ["in_proj_qkv", "in_proj_q"]},
            location="lora_config",
        )
    with pytest.raises(ValueError, match="cannot target both fused"):
        normalize_lora_peft_config(
            {"peft_type": "Lora", "target_modules": ["linear_attn.in_proj_qkv", "linear_attn.in_proj_v"]},
            location="lora_config",
        )
