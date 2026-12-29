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


# CPU, no vLLM: the serving refusals the checkpoint loader and LoRA weight sync raise.
from arctic_platform.common.peft import expert_lora_refusal  # noqa: E402
from arctic_platform.common.peft import predates_served_expert_layout  # noqa: E402
from arctic_platform.common.peft import unbound_lora_refusal  # noqa: E402

_ATTN = "base_model.model.model.layers.0.attn.wq_du.lora_A.weight"
_EXPERT = "base_model.model.model.layers.0.mlp.experts.w13_weight.lora_A.weight"


def test_expert_lora_refusal_names_model_precision_and_modules():
    served = {
        "model": "Inkling-2-Small-MXFP8",
        "architecture": "Inkling2ForConditionalGeneration",
        "experts_without_lora": [("model.layers.0.mlp", "MXFP8")],
    }

    message = expert_lora_refusal("/ckpt/default", [_ATTN, _EXPERT], served)

    for part in ("/ckpt/default", "Inkling-2-Small-MXFP8", "MXFP8", "model.layers.0.mlp", _EXPERT, "BF16 experts"):
        assert part in message
    assert expert_lora_refusal("/ckpt/default", [_ATTN], served) is None
    assert expert_lora_refusal("/ckpt/default", [_ATTN, _EXPERT], {**served, "experts_without_lora": []}) is None


def test_predates_served_expert_layout_finds_peft_nested_expert_names():
    outer = "base_model.model.model.layers.0.mlp.experts.lora_A.weight"
    nested = "base_model.model.model.layers.0.mlp.experts.base_layer.base_layer.lora_B.weight"

    assert predates_served_expert_layout([_ATTN, nested, outer]) == nested
    assert predates_served_expert_layout([_ATTN, _EXPERT]) is None


def test_unbound_lora_refusal_names_the_unbound_modules():
    assert "1 module(s)" in unbound_lora_refusal("a", ["model.layers.0.mlp_w13"])
    assert "model.layers.0.mlp_w13" in unbound_lora_refusal("a", ["model.layers.0.mlp_w13"])
    assert unbound_lora_refusal("a", []) is None
