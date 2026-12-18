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


def test_normalize_lora_peft_config_share_expert_lora_factors():
    cfg_false = normalize_lora_peft_config(
        {
            "peft_type": "Lora",
            "target_parameters": ["experts.w1", "experts.w2", "experts.w3"],
            "share_expert_lora_factors": False,
        }
    )
    assert "share_expert_lora_factors" not in cfg_false

    cfg_true = normalize_lora_peft_config(
        {
            "peft_type": "Lora",
            "target_parameters": ["experts.w1", "experts.w2", "experts.w3"],
            "share_expert_lora_factors": True,
        }
    )
    assert cfg_true["share_expert_lora_factors"] is True

    with pytest.raises(ValueError, match="share_expert_lora_factors must be a bool"):
        normalize_lora_peft_config(
            {
                "peft_type": "Lora",
                "target_parameters": ["experts.w1"],
                "share_expert_lora_factors": "true",
            }
        )

    with pytest.raises(ValueError, match="requires non-empty target_parameters"):
        normalize_lora_peft_config(
            {
                "peft_type": "Lora",
                "target_modules": ["q_proj"],
                "share_expert_lora_factors": True,
            }
        )
