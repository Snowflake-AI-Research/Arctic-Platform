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
"""Generation-tower LoRA export: merge a PEFT adapter into a tiny Cosmos3-layout checkpoint, write Diffusers."""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from safetensors.torch import save_file

from arctic_platform.generation import export_diffusers
from arctic_platform.generation.export import TRANSFORMER_INDEX
from arctic_platform.generation.export import main
from arctic_platform.generation.export import merge_lora_weight
from arctic_platform.testing_utils import require_peft
from arctic_platform.testing_utils import set_seed
from arctic_platform.testing_utils import torch_assert_close
from arctic_platform.testing_utils import torch_assert_equal

HIDDEN = 16
HEADS = 4
KV_HEADS = 2
HEAD_DIM = 4
INTERMEDIATE = 24
LAYERS = 2
VOCAB = 32
LATENT = 12
GEN_ATTENTION = ("add_q_proj", "add_k_proj", "add_v_proj", "to_add_out")


def _transformer_shapes() -> dict[str, tuple[int, ...]]:
    """The published Cosmos3 transformer tensor names (layer 0 of the Nano index, repeated), at tiny sizes."""
    q, kv = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
    shapes: dict[str, tuple[int, ...]] = {
        "action_modality_embed": (HIDDEN,),
        "action_proj_in.bias.weight": (HIDDEN,),
        "action_proj_in.fc.weight": (HIDDEN, 8),
        "action_proj_out.bias.weight": (8,),
        "action_proj_out.fc.weight": (8, HIDDEN),
        "audio_modality_embed": (HIDDEN,),
        "audio_proj_in.bias": (HIDDEN,),
        "audio_proj_in.weight": (HIDDEN, 8),
        "audio_proj_out.bias": (8,),
        "audio_proj_out.weight": (8, HIDDEN),
        "embed_tokens.weight": (VOCAB, HIDDEN),
        "lm_head.weight": (VOCAB, HIDDEN),
        "norm.weight": (HIDDEN,),
        "norm_moe_gen.weight": (HIDDEN,),
        "proj_in.bias": (HIDDEN,),
        "proj_in.weight": (HIDDEN, LATENT),
        "proj_out.bias": (LATENT,),
        "proj_out.weight": (LATENT, HIDDEN),
        "time_embedder.linear_1.bias": (HIDDEN,),
        "time_embedder.linear_1.weight": (HIDDEN, 8),
        "time_embedder.linear_2.bias": (HIDDEN,),
        "time_embedder.linear_2.weight": (HIDDEN, HIDDEN),
    }
    for i in range(LAYERS):
        p = f"layers.{i}."
        shapes.update(
            {
                p + "input_layernorm.weight": (HIDDEN,),
                p + "input_layernorm_moe_gen.weight": (HIDDEN,),
                p + "post_attention_layernorm.weight": (HIDDEN,),
                p + "post_attention_layernorm_moe_gen.weight": (HIDDEN,),
                p + "mlp.gate_proj.weight": (INTERMEDIATE, HIDDEN),
                p + "mlp.up_proj.weight": (INTERMEDIATE, HIDDEN),
                p + "mlp.down_proj.weight": (HIDDEN, INTERMEDIATE),
                p + "mlp_moe_gen.gate_proj.weight": (INTERMEDIATE, HIDDEN),
                p + "mlp_moe_gen.up_proj.weight": (INTERMEDIATE, HIDDEN),
                p + "mlp_moe_gen.down_proj.weight": (HIDDEN, INTERMEDIATE),
                p + "self_attn.to_q.weight": (q, HIDDEN),
                p + "self_attn.to_k.weight": (kv, HIDDEN),
                p + "self_attn.to_v.weight": (kv, HIDDEN),
                p + "self_attn.to_out.weight": (HIDDEN, q),
                p + "self_attn.add_q_proj.weight": (q, HIDDEN),
                p + "self_attn.add_k_proj.weight": (kv, HIDDEN),
                p + "self_attn.add_v_proj.weight": (kv, HIDDEN),
                p + "self_attn.to_add_out.weight": (HIDDEN, q),
                p + "self_attn.norm_q.weight": (HEAD_DIM,),
                p + "self_attn.norm_k.weight": (HEAD_DIM,),
                p + "self_attn.norm_added_q.weight": (HEAD_DIM,),
                p + "self_attn.norm_added_k.weight": (HEAD_DIM,),
            }
        )
    return shapes


def build_tiny_checkpoint(root: Path, *, sharded: bool = True, dtype: torch.dtype = torch.bfloat16) -> Path:
    """A random checkpoint in the published Cosmos3 layout (root config and index, transformer/, vision_encoder/)."""
    root.mkdir(parents=True)
    tensors = {name: torch.randn(shape).to(dtype) for name, shape in _transformer_shapes().items()}
    transformer = root / "transformer"
    transformer.mkdir()
    config = dict(
        _class_name="Cosmos3OmniTransformer",
        hidden_size=HIDDEN,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        intermediate_size=INTERMEDIATE,
        num_hidden_layers=LAYERS,
        vocab_size=VOCAB,
        dtype="bfloat16",
    )
    (transformer / "config.json").write_text(json.dumps(config, indent=2))
    names = sorted(tensors)
    root_map = {}
    if sharded:
        halves = (names[: len(names) // 2], names[len(names) // 2 :])
        weight_map = {}
        for i, part in enumerate(halves):
            filename = f"diffusion_pytorch_model-{i + 1:05d}-of-00002.safetensors"
            save_file({n: tensors[n] for n in part}, str(transformer / filename), metadata={"format": "pt"})
            weight_map.update({n: filename for n in part})
        total = sum(t.numel() * t.element_size() for t in tensors.values())
        index = dict(metadata=dict(total_size=total), weight_map=weight_map)
        (transformer / TRANSFORMER_INDEX).write_text(json.dumps(index, indent=2))
        root_map.update({n: f"transformer/{f}" for n, f in weight_map.items()})
    else:
        save_file(tensors, str(transformer / "diffusion_pytorch_model.safetensors"), metadata={"format": "pt"})
        root_map.update({n: "transformer/diffusion_pytorch_model.safetensors" for n in names})
    vision = root / "vision_encoder"
    vision.mkdir()
    save_file({"patch_embed.proj.weight": torch.randn(HIDDEN, 6).to(dtype)}, str(vision / "model.safetensors"))
    (vision / "config.json").write_text("{}")
    root_map["patch_embed.proj.weight"] = "vision_encoder/model.safetensors"
    (root / "config.json").write_text(json.dumps(dict(model_type="cosmos3")))
    (root / "model.safetensors.index.json").write_text(json.dumps(dict(metadata={}, weight_map=root_map)))
    (root / "tokenizer_config.json").write_text("{}")
    return root


def build_adapter(
    root: Path,
    src: Path,
    *,
    rank: int = 4,
    alpha: float = 8,
    targets: tuple[str, ...] = GEN_ATTENTION,
    config_overrides: dict | None = None,
    tensor_overrides: dict | None = None,
) -> Path:
    """A seeded PEFT LoRA adapter (non-zero lora_B) on ``targets`` of every layer of the checkpoint at ``src``."""
    root.mkdir(parents=True)
    shapes = _transformer_shapes()
    tensors = {}
    for i in range(LAYERS):
        for target in targets:
            module = f"layers.{i}.self_attn.{target}"
            out_features, in_features = shapes[module + ".weight"]
            key = f"base_model.model.{module}"
            tensors[key + ".lora_A.weight"] = torch.randn(rank, in_features).to(torch.bfloat16)
            tensors[key + ".lora_B.weight"] = torch.randn(out_features, rank).to(torch.bfloat16)
    tensors.update(tensor_overrides or {})
    tensors = {k: v for k, v in tensors.items() if v is not None}
    save_file(tensors, str(root / "adapter_model.safetensors"))
    config = dict(
        peft_type="LORA",
        task_type=None,
        base_model_name_or_path=str(src),
        r=rank,
        lora_alpha=alpha,
        lora_dropout=0.0,
        bias="none",
        use_rslora=False,
        use_dora=False,
        fan_in_fan_out=False,
        target_modules=list(targets),
        modules_to_save=None,
        rank_pattern={},
        alpha_pattern={},
        layers_to_transform=None,
    )
    config.update(config_overrides or {})
    (root / "adapter_config.json").write_text(json.dumps(config, indent=2))
    return root


def reference_merge(base: torch.Tensor, lora_a: torch.Tensor, lora_b: torch.Tensor, scale: float) -> torch.Tensor:
    """The reference dense-export merge, written out: fp32 product and sum, one cast to the weight's dtype."""
    delta = lora_b.to(torch.float32) @ lora_a.to(torch.float32)
    return (base.to(torch.float32) + scale * delta).to(base.dtype)


def read_transformer(directory: Path) -> dict[str, torch.Tensor]:
    tensors: dict[str, torch.Tensor] = {}
    for path in sorted(directory.glob("*.safetensors")):
        tensors.update(load_file(str(path)))
    return tensors


def tree_digest(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


@pytest.fixture
def workdir(tmp_path):
    set_seed(7)
    return tmp_path


@pytest.mark.parametrize("sharded", [True, False])
def test_export_matches_reference_merge(workdir, sharded):
    src = build_tiny_checkpoint(workdir / "src", sharded=sharded)
    adapter = build_adapter(workdir / "adapter", src)
    before = tree_digest(src)
    out = workdir / "out"

    export_diffusers(src, adapter, out)

    assert tree_digest(src) == before, "the source checkpoint must not change"
    base = read_transformer(src / "transformer")
    merged = read_transformer(out)
    assert set(merged) == set(base)
    factors = load_file(str(adapter / "adapter_model.safetensors"))
    scale = 8 / 4
    targeted = {f"layers.{i}.self_attn.{t}.weight" for i in range(LAYERS) for t in GEN_ATTENTION}
    for name, tensor in merged.items():
        assert tensor.dtype == base[name].dtype, name
        if name in targeted:
            module = "base_model.model." + name.removesuffix(".weight")
            expected = reference_merge(
                base[name], factors[module + ".lora_A.weight"], factors[module + ".lora_B.weight"], scale
            )
            torch_assert_equal(tensor, expected, msg=name)
            assert not torch.equal(tensor, base[name]), f"{name} was not merged"
        else:
            torch_assert_equal(tensor, base[name], msg=name)

    assert (out / "config.json").read_bytes() == (src / "transformer" / "config.json").read_bytes()
    if sharded:
        index = json.loads((out / TRANSFORMER_INDEX).read_text())
        source_index = json.loads((src / "transformer" / TRANSFORMER_INDEX).read_text())
        assert index["weight_map"] == source_index["weight_map"]
        assert index["metadata"]["total_size"] == source_index["metadata"]["total_size"]
        assert sorted(p.name for p in out.glob("*.safetensors")) == sorted(set(source_index["weight_map"].values()))
    else:
        assert not (out / TRANSFORMER_INDEX).exists()
        assert [p.name for p in out.glob("*.safetensors")] == ["diffusion_pytorch_model.safetensors"]


class _Attention(torch.nn.Module):
    def __init__(self, base, layer):
        super().__init__()
        for target in GEN_ATTENTION:
            weight = base[f"layers.{layer}.self_attn.{target}.weight"]
            linear = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False, dtype=weight.dtype)
            linear.weight.data.copy_(weight)
            setattr(self, target, linear)


class _Layer(torch.nn.Module):
    def __init__(self, base, layer):
        super().__init__()
        self.self_attn = _Attention(base, layer)


class _GenerationAttentionTower(torch.nn.Module):
    """The generation-attention linears of a transformer state dict, under the transformer's own module names."""

    def __init__(self, base):
        super().__init__()
        self.layers = torch.nn.ModuleList(_Layer(base, i) for i in range(LAYERS))


@require_peft
def test_merge_matches_peft_merge_and_unload(workdir):
    """The orientation and the scale agree with PEFT's own merge of the same adapter (fp32 base, so no rounding)."""
    import peft

    src = build_tiny_checkpoint(workdir / "src", dtype=torch.float32)
    adapter = build_adapter(workdir / "adapter", src, rank=2, alpha=3)
    export_diffusers(src, adapter, workdir / "out")
    base = read_transformer(src / "transformer")
    merged = read_transformer(workdir / "out")

    model = peft.get_peft_model(
        _GenerationAttentionTower(base),
        peft.LoraConfig(r=2, lora_alpha=3, target_modules=list(GEN_ATTENTION), init_lora_weights=False),
    )
    factors = load_file(str(adapter / "adapter_model.safetensors"))
    state = {
        k.replace(".lora_A.weight", ".lora_A.default.weight").replace(
            ".lora_B.weight", ".lora_B.default.weight"
        ): v.float()
        for k, v in factors.items()
    }
    missing = model.load_state_dict(state, strict=False)
    assert len(missing.unexpected_keys) == 0
    dense = model.merge_and_unload().state_dict()
    for name, tensor in dense.items():
        # fp32 throughout; the two merges differ only in the order of the fp32 product and sum.
        torch_assert_close(merged[name], tensor, atol=1e-5, rtol=1e-5, msg=name)


@require_peft
def test_exports_adapter_saved_by_peft(workdir):
    """An adapter written by PEFT's own ``save_pretrained`` (its full adapter_config.json) exports as is."""
    import peft

    src = build_tiny_checkpoint(workdir / "src")
    base = read_transformer(src / "transformer")
    config = peft.LoraConfig(
        r=4,
        lora_alpha=16,
        target_modules=list(GEN_ATTENTION),
        init_lora_weights=False,  # non-zero lora_B, so every merged weight moves
    )
    model = peft.get_peft_model(_GenerationAttentionTower(base), config)
    model.save_pretrained(str(workdir / "adapter"))
    saved = json.loads((workdir / "adapter" / "adapter_config.json").read_text())
    assert saved["peft_type"] == "LORA"

    export_diffusers(src, workdir / "adapter", workdir / "out")
    merged = read_transformer(workdir / "out")
    factors = load_file(str(workdir / "adapter" / "adapter_model.safetensors"))
    assert len(factors) == 2 * LAYERS * len(GEN_ATTENTION)
    for name, tensor in merged.items():
        module = "base_model.model." + name.removesuffix(".weight")
        if module + ".lora_A.weight" in factors:
            expected = reference_merge(
                base[name], factors[module + ".lora_A.weight"], factors[module + ".lora_B.weight"], 16 / 4
            )
            torch_assert_equal(tensor, expected, msg=name)
            assert not torch.equal(tensor, base[name]), name
        else:
            torch_assert_equal(tensor, base[name], msg=name)


@require_peft
def test_exports_an_adapter_trained_through_the_loader(workdir):
    """An adapter saved by ``PeftModel.save_pretrained`` from the model the ``cosmos3_generator`` loader builds names
    its modules as that model does; each merges into the weight of its Diffusers name, and every other tensor is
    copied unchanged."""
    from arctic_platform.generation import names
    from tests.model import cosmos3_checkpoint

    src = cosmos3_checkpoint.write_cosmos3_checkpoint(workdir / "src")
    adapter = cosmos3_checkpoint.write_loader_lora_adapter(
        workdir / "adapter", src, target_modules=["q_proj_moe_gen", "o_proj_moe_gen", "mlp_moe_gen.up_proj"]
    )
    export_diffusers(src, adapter, workdir / "out")

    base = read_transformer(src / "transformer")
    merged = read_transformer(workdir / "out")
    assert merged.keys() == base.keys()
    factors = load_file(str(adapter / "adapter_model.safetensors"))
    expected_merged = set()
    for key in factors:
        if not key.endswith(".lora_A.weight"):
            continue
        module = key.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
        name = names.training_to_checkpoint_name(names.parameter_to_training_name(module + ".weight"))
        expected = reference_merge(base[name], factors[key], factors[key.replace(".lora_A.", ".lora_B.")], 6 / 2)
        torch_assert_equal(merged[name], expected, msg=name)
        assert not torch.equal(merged[name], base[name]), name
        expected_merged.add(name)
    assert {n for n in base if "add_q_proj" in n or "to_add_out" in n or "mlp_moe_gen.up_proj" in n} == expected_merged
    for name in base.keys() - expected_merged:
        torch_assert_equal(merged[name], base[name], msg=name)


T0 = "base_model.model.model.language_model.layers.0.self_attn"


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (
            dict(
                targets=("add_q_proj", "add_v_proj", "to_add_out"),
                tensor_overrides={
                    f"{T0}.k_proj_moe_gen.lora_A.weight": torch.randn(4, HIDDEN).to(torch.bfloat16),
                    f"{T0}.k_proj_moe_gen.lora_B.weight": torch.randn(KV_HEADS * HEAD_DIM, 4).to(torch.bfloat16),
                },
                config_overrides=dict(target_modules=["add_q_proj", "add_v_proj", "to_add_out", "k_proj_moe_gen"]),
            ),
            "names some modules as the source transformer does and others as the training model does",
        ),
        (
            dict(
                tensor_overrides={
                    f"{T0}.q_proj.lora_A.weight": torch.randn(4, HIDDEN).to(torch.bfloat16),
                    f"{T0}.q_proj.lora_B.weight": torch.randn(HEADS * HEAD_DIM, 4).to(torch.bfloat16),
                },
                config_overrides=dict(target_modules=[*GEN_ATTENTION, "self_attn.q_proj"]),
            ),
            "not a generation-tower module",
        ),
    ],
)
def test_refuses_training_model_names_it_cannot_place(workdir, kwargs, match):
    """A module named as the training model names it must be a generation-tower module, and an adapter uses one
    spelling for all its modules."""
    src = build_tiny_checkpoint(workdir / "src")
    adapter = build_adapter(workdir / "adapter", src, **kwargs)
    with pytest.raises(ValueError, match=match):
        export_diffusers(src, adapter, workdir / "out")
    assert not (workdir / "out").exists()


def test_accepts_target_modules_entries_that_match_nothing(workdir):
    """PEFT accepts a shared target list whose extra entries name no module of this model."""
    src = build_tiny_checkpoint(workdir / "src")
    adapter = build_adapter(
        workdir / "adapter", src, config_overrides=dict(target_modules=[*GEN_ATTENTION, "to_out.0", "q_proj"])
    )
    export_diffusers(src, adapter, workdir / "out")
    name = "layers.0.self_attn.add_k_proj.weight"
    assert not torch.equal(read_transformer(workdir / "out")[name], read_transformer(src / "transformer")[name])


@pytest.mark.parametrize("init_lora_weights", [True, False, "gaussian"])
def test_accepts_base_preserving_initializers(workdir, init_lora_weights):
    src = build_tiny_checkpoint(workdir / "src")
    adapter = build_adapter(workdir / "adapter", src, config_overrides=dict(init_lora_weights=init_lora_weights))
    export_diffusers(src, adapter, workdir / "out")
    assert (workdir / "out" / "config.json").is_file()


def test_output_modes_follow_the_umask(workdir):
    src = build_tiny_checkpoint(workdir / "src")
    adapter = build_adapter(workdir / "adapter", src)
    previous = os.umask(0o022)
    try:
        export_diffusers(src, adapter, workdir / "out")
    finally:
        os.umask(previous)
    assert stat.S_IMODE((workdir / "out").stat().st_mode) == 0o755
    for path in (workdir / "out").iterdir():
        assert stat.S_IMODE(path.stat().st_mode) == 0o644, path.name


def test_rslora_scale(workdir):
    src = build_tiny_checkpoint(workdir / "src")
    adapter = build_adapter(workdir / "adapter", src, rank=4, alpha=6, config_overrides=dict(use_rslora=True))
    export_diffusers(src, adapter, workdir / "out")
    name = "layers.1.self_attn.add_v_proj.weight"
    factors = load_file(str(adapter / "adapter_model.safetensors"))
    module = "base_model.model.layers.1.self_attn.add_v_proj"
    expected = reference_merge(
        read_transformer(src / "transformer")[name],
        factors[module + ".lora_A.weight"],
        factors[module + ".lora_B.weight"],
        6 / math.sqrt(4),
    )
    torch_assert_equal(read_transformer(workdir / "out")[name], expected)


def test_merge_lora_weight_casts_once():
    """One cast of the fp32 sum, not a bf16 delta added to a bf16 weight."""
    set_seed(3)
    base = torch.randn(64, 32).to(torch.bfloat16)
    lora_a = (torch.randn(8, 32) * 1e-2).to(torch.bfloat16)
    lora_b = (torch.randn(64, 8) * 1e-2).to(torch.bfloat16)
    merged = merge_lora_weight(base, lora_a, lora_b, 0.5)
    torch_assert_equal(merged, reference_merge(base, lora_a, lora_b, 0.5))
    two_casts = base + (0.5 * (lora_b.float() @ lora_a.float())).to(torch.bfloat16)
    assert not torch.equal(merged, two_casts)


def test_command_line(workdir):
    src = build_tiny_checkpoint(workdir / "src")
    adapter = build_adapter(workdir / "adapter", src)
    main([str(src), str(adapter), str(workdir / "out")])
    assert set(read_transformer(workdir / "out")) == set(_transformer_shapes())


A0 = "base_model.model.layers.0.self_attn.add_q_proj.lora_A.weight"
B0 = "base_model.model.layers.0.self_attn.add_q_proj.lora_B.weight"


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(tensor_overrides={B0: None}), "has only lora_A"),
        (dict(tensor_overrides={A0: torch.randn(4, HIDDEN + 1).to(torch.bfloat16)}), "merges to"),
        (dict(tensor_overrides={A0: torch.randn(3, HIDDEN).to(torch.bfloat16)}), r"not \[r, in\]"),
        (
            dict(
                tensor_overrides={
                    "base_model.model.layers.0.self_attn.add_o_proj.lora_A.weight": torch.randn(4, HIDDEN),
                    "base_model.model.layers.0.self_attn.add_o_proj.lora_B.weight": torch.randn(HIDDEN, 4),
                },
                config_overrides=dict(target_modules=[*GEN_ATTENTION, "add_o_proj"]),
            ),
            "no 'layers.0.self_attn.add_o_proj.weight'",
        ),
        (dict(config_overrides=dict(target_modules=["add_q_proj"])), "not selected by target_modules"),
        (dict(config_overrides=dict(target_modules=[*GEN_ATTENTION, "to_q"])), "has no\\s+factors|no factors"),
        (dict(tensor_overrides={A0: None, B0: None}), "no factors"),
        (dict(config_overrides=dict(use_dora=True)), "use_dora"),
        (dict(config_overrides=dict(peft_type="IA3")), "peft_type"),
        (dict(config_overrides=dict(rank_pattern={"add_q_proj": 8})), "rank_pattern"),
        (dict(config_overrides=dict(modules_to_save=["proj_in"])), "modules_to_save"),
        (dict(config_overrides=dict(target_modules="all-linear")), "all-linear"),
        (dict(config_overrides=dict(r=0)), "positive integer"),
        (dict(config_overrides=dict(init_lora_weights="pissa")), "init_lora_weights='pissa'"),
        (dict(config_overrides=dict(init_lora_weights="olora")), "init_lora_weights='olora'"),
        (dict(config_overrides=dict(init_lora_weights="corda")), "changes the base weights"),
        (dict(config_overrides=dict(init_lora_weights="loftq")), "changes the base weights"),
        (dict(config_overrides=dict(init_lora_weights="pissa_niter_4")), "changes the base weights"),
        (dict(config_overrides=dict(layer_replication=[[0, 2], [1, 2]])), "layer_replication"),
        (dict(tensor_overrides={"base_model.model.proj_in.weight": torch.randn(HIDDEN, LATENT)}), "neither"),
    ],
)
def test_refuses_mismatched_adapter(workdir, kwargs, match):
    src = build_tiny_checkpoint(workdir / "src")
    before = tree_digest(src)
    adapter = build_adapter(workdir / "adapter", src, **kwargs)
    with pytest.raises(ValueError, match=match):
        export_diffusers(src, adapter, workdir / "out")
    assert not (workdir / "out").exists()
    assert tree_digest(src) == before
    assert [p.name for p in workdir.iterdir() if p.name.startswith(".")] == []


def test_layers_to_transform_allows_a_subset(workdir):
    src = build_tiny_checkpoint(workdir / "src")
    drop = {f"base_model.model.layers.1.self_attn.{t}.lora_{h}.weight": None for t in GEN_ATTENTION for h in "AB"}
    adapter = build_adapter(
        workdir / "adapter", src, tensor_overrides=drop, config_overrides=dict(layers_to_transform=[0])
    )
    export_diffusers(src, adapter, workdir / "out")
    base = read_transformer(src / "transformer")
    merged = read_transformer(workdir / "out")
    assert not torch.equal(
        merged["layers.0.self_attn.add_q_proj.weight"], base["layers.0.self_attn.add_q_proj.weight"]
    )
    torch_assert_equal(merged["layers.1.self_attn.add_q_proj.weight"], base["layers.1.self_attn.add_q_proj.weight"])


def test_refuses_bad_output_directory(workdir):
    src = build_tiny_checkpoint(workdir / "src")
    adapter = build_adapter(workdir / "adapter", src)
    (workdir / "full").mkdir()
    (workdir / "full" / "keep.txt").write_text("x")
    with pytest.raises(ValueError, match="not empty"):
        export_diffusers(src, adapter, workdir / "full")
    with pytest.raises(ValueError, match="overlaps the source"):
        export_diffusers(src, adapter, src / "transformer")
    with pytest.raises(ValueError, match="overlaps the source"):
        export_diffusers(src, adapter, src / "merged")
    (workdir / "empty").mkdir()
    export_diffusers(src, adapter, workdir / "empty")
    assert (workdir / "empty" / "config.json").is_file()


def test_refuses_inconsistent_source_index(workdir):
    src = build_tiny_checkpoint(workdir / "src")
    adapter = build_adapter(workdir / "adapter", src)
    index_path = src / "transformer" / TRANSFORMER_INDEX
    index = json.loads(index_path.read_text())
    index["weight_map"].pop("proj_in.weight")
    index_path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="does not hold exactly"):
        export_diffusers(src, adapter, workdir / "out")


def test_output_shards_keep_source_layout(workdir):
    src = build_tiny_checkpoint(workdir / "src")
    adapter = build_adapter(workdir / "adapter", src)
    export_diffusers(src, adapter, workdir / "out")
    for path in (src / "transformer").glob("*.safetensors"):
        with (
            safe_open(str(path), framework="pt") as a,
            safe_open(str(workdir / "out" / path.name), framework="pt") as b,
        ):
            assert sorted(a.keys()) == sorted(b.keys())
            assert a.metadata() == b.metadata()
