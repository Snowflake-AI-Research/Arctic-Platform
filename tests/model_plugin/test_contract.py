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

"""The model plugin contract's own rules: manifest validation, layer binding, admission and discovery (CPU)."""

import dataclasses
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from toy_hybrid_moe import PLUGIN
from toy_hybrid_moe.config import ToyHybridMoEConfig
from toy_hybrid_moe.modeling import ToyHybridMoEForCausalLM

from arctic_platform.model_plugin import AdmissionError
from arctic_platform.model_plugin import CausalLM
from arctic_platform.model_plugin import ComputesLogits
from arctic_platform.model_plugin import InitializesBuffers
from arctic_platform.model_plugin import JobRequest
from arctic_platform.model_plugin import PluginManifest
from arctic_platform.model_plugin import SequenceMixingModule
from arctic_platform.model_plugin import StackedMoEModule
from arctic_platform.model_plugin import check_job_request
from arctic_platform.model_plugin import conformance
from arctic_platform.model_plugin import discover_plugins
from arctic_platform.model_plugin import plugin as plugin_module
from arctic_platform.model_plugin import plugin_for_model_type
from arctic_platform.model_plugin.host import bind_layers
from arctic_platform.testing_utils import set_seed

from .conftest import TOY_PLUGIN_ROOT


def _manifest(**overrides) -> dict:
    data = PLUGIN.manifest.model_dump()
    data.update(overrides)
    return data


def test_toy_manifest_is_valid_and_on_contract():
    PLUGIN.manifest.check_contract()
    assert PLUGIN.manifest.layer_types == {
        "full_attention": "platform:attention",
        "linear_attention": "plugin",
        "conv": "plugin",
        "moe": "none",
    }
    assert PLUGIN.manifest.sublayer_types == {"value_conv": "plugin"}


@pytest.mark.parametrize(
    "overrides, message",
    [
        (dict(name="toy-hybrid-moe"), "String should match pattern"),
        (dict(layer_types={"full_attention": "vendor:attention"}), "must be one of"),
        (dict(sampler=None), "requires a [sampler] table"),
        (
            dict(capabilities=dict(expert_parallel=False, max_expert_parallel=2)),
            "requires expert_parallel",
        ),
        (
            dict(capabilities=dict(training=False, sampling=False)),
            "training, sampling or both",
        ),
        (dict(unknown_key=1), "Extra inputs are not permitted"),
        (
            dict(sublayer_types={"conv": "plugin"}),
            "in both layer_types and sublayer_types",
        ),
        (dict(sublayer_types={"k_conv": "none"}), "must be one of"),
        (
            dict(
                checkpoint=dict(layer_pattern=r"^model\.layers\."),
                sampler=PLUGIN.manifest.sampler.model_dump(),
            ),
            "exactly one group",
        ),
        (
            dict(profiles={"p": {"inference": {"tokenizer_mode": "slow"}}}),
            "sets sampler requirements",
        ),
        (
            dict(sampler=dict(vllm_architecture="A", env={"X": "1"})),
            "Extra inputs are not permitted",
        ),
    ],
)
def test_manifest_rejects(overrides, message):
    with pytest.raises(ValidationError, match=message.replace("[", r"\[")):
        PluginManifest.model_validate(_manifest(**overrides))


def test_conformance_spec_needs_a_row_across_every_shard_boundary():
    from arctic_platform.model_plugin.conformance import ConformanceSpec

    with pytest.raises(ValidationError, match="must cross a shard boundary"):
        ConformanceSpec(fixture={}, sequence_lengths=[5, 3, 8], sp_sizes=[2])
    ConformanceSpec(fixture={}, sequence_lengths=[5, 6, 5], sp_sizes=[2])


def test_contract_major_version_mismatch_is_refused():
    manifest = PluginManifest.model_validate(_manifest(contract="2.0"))
    with pytest.raises(ValueError, match="targets contract 2.0"):
        manifest.check_contract()


def test_plugin_layer_type_needs_a_mixer_and_no_extras():
    with pytest.raises(ValueError, match="has no mixer for it"):
        dataclasses.replace(PLUGIN, mixers={}).layer_mixers()
    extra = dict(PLUGIN.mixers, sliding_attention=PLUGIN.mixers["linear_attention"])
    with pytest.raises(ValueError, match="missing from its manifest"):
        dataclasses.replace(PLUGIN, mixers=extra).layer_mixers()


def test_binding_follows_the_config_whatever_the_layer_count():
    set_seed(0)
    for layer_types, mlp_types in [
        (["full_attention"], ["moe"]),
        (["linear_attention"] * 3 + ["full_attention"] * 3, ["dense", "moe"] * 3),
        (["conv", "conv", "full_attention", "linear_attention", "conv"], ["moe"] * 5),
    ]:
        config = ToyHybridMoEConfig(layer_types=layer_types, mlp_types=mlp_types)
        model = ToyHybridMoEForCausalLM(config)
        binding = bind_layers(model, PLUGIN, PLUGIN.parallelism(config))
        assert sorted(layer_type for layer_type, _ in binding.mixers.values()) == sorted(layer_types)
        assert len(binding.experts) == mlp_types.count("moe")


def test_binding_rejects_modules_the_config_does_not_account_for():
    config = ToyHybridMoEConfig()
    model = ToyHybridMoEForCausalLM(config)
    del model.model.layers[0]
    with pytest.raises(ValueError, match="but its config declares"):
        bind_layers(model, PLUGIN, PLUGIN.parallelism(config))

    model = ToyHybridMoEForCausalLM(config)
    model.model.layers[1].self_attn.ap_layer_type = "sliding_attention"
    with pytest.raises(ValueError, match="which the manifest does not declare"):
        bind_layers(model, PLUGIN, PLUGIN.parallelism(config))


def test_toy_modules_implement_the_interfaces_they_declare():
    config = ToyHybridMoEConfig()
    model = ToyHybridMoEForCausalLM(config)
    assert isinstance(model, CausalLM) and isinstance(model, ComputesLogits)
    roles = {
        SequenceMixingModule: sum(isinstance(module, SequenceMixingModule) for module in model.modules()),
        StackedMoEModule: sum(isinstance(module, StackedMoEModule) for module in model.modules()),
        InitializesBuffers: sum(isinstance(module, InitializesBuffers) for module in model.modules()),
    }
    info = PLUGIN.parallelism(config)
    mixed = [layer_type for layer_type in info.layer_types if layer_type in PLUGIN.layer_mixers()]
    assert roles[SequenceMixingModule] == len(mixed) + sum(info.sublayers.values())
    assert roles[StackedMoEModule] == len(info.moe_layers)
    assert roles[InitializesBuffers] > 0


def test_binding_rejects_a_layer_type_on_a_module_without_mix():
    config = ToyHybridMoEConfig()
    model = ToyHybridMoEForCausalLM(config)
    model.model.layers[0].input_norm.ap_layer_type = config.layer_types[0]
    with pytest.raises(ValueError, match=r"input_norm declares layer type .* but has no mix\(\)"):
        bind_layers(model, PLUGIN, PLUGIN.parallelism(config))


def test_admission_accepts_what_the_manifest_and_config_support():
    config = ToyHybridMoEConfig()
    check_job_request(PLUGIN, config, JobRequest(sp_size=2, ep_size=4, router_replay=True))
    check_job_request(
        PLUGIN,
        config,
        JobRequest(job_type="sampling", inference=dict(tensor_parallel_size=2)),
    )
    check_job_request(PLUGIN, config, JobRequest(sp_size=2, options=dict(short_conv_kernel="loop")))
    # A job may restate a requirement, and tunes everything else.
    tunables = dict(
        enforce_eager=True,
        max_num_seqs=8,
        gpu_memory_utilization=0.5,
        max_model_len=4096,
    )
    check_job_request(PLUGIN, config, JobRequest(job_type="sampling", inference=tunables))


@pytest.mark.parametrize(
    "request_, reason",
    [
        (JobRequest(sp_size=3), "has 4 heads, not divisible by sp_size 3"),
        (JobRequest(sp_size=8), "has 4 heads, not divisible by sp_size 8"),
        (JobRequest(ep_size=3), "4 experts are not divisible by ep_size 3"),
        (JobRequest(ep_size=8), "exceeds max_expert_parallel 4"),
        (JobRequest(peft=True), "does not declare peft"),
        (
            JobRequest(
                job_type="sampling",
                router_replay=True,
                inference=dict(enable_prefix_caching=0),
            ),
            "needs prefix caching on",
        ),
        (
            JobRequest(job_type="sampling", inference=dict(enforce_eager=False)),
            "the plugin requires True",
        ),
        (
            JobRequest(job_type="sampling", inference=dict(model_runner="v2")),
            "set only by the plugin's manifest",
        ),
        (JobRequest(profile="h100"), "has no profile 'h100'"),
        (JobRequest(options=dict(kernel="fast")), "has no options \\['kernel'\\]"),
        (
            JobRequest(options=dict(short_conv_kernel="tiled")),
            "Input should be 'loop' or 'fused'",
        ),
        (
            JobRequest(sp_size=2, options=dict(short_conv_kernel="fused")),
            "cannot run with sequence parallelism",
        ),
    ],
)
def test_admission_rejects(request_, reason):
    with pytest.raises(AdmissionError, match=reason):
        check_job_request(PLUGIN, ToyHybridMoEConfig(), request_)


def test_admission_checks_the_config_not_just_the_manifest():
    dense = ToyHybridMoEConfig(mlp_types=["dense"] * 4)
    with pytest.raises(AdmissionError) as error:
        check_job_request(PLUGIN, dense, JobRequest(ep_size=2, router_replay=True))
    assert error.value.reasons == [
        "ep_size > 1 needs a model config with expert layers",
        "router replay needs capabilities.router_replay and a model config with expert layers",
    ]


def test_discovery_by_entry_point(monkeypatch):
    entry = SimpleNamespace(value="toy_hybrid_moe:PLUGIN")
    monkeypatch.setattr(
        plugin_module,
        "entry_points",
        lambda group: [entry] if group == "arctic_platform.model_plugins" else [],
    )
    plugins = discover_plugins()
    assert list(plugins) == ["custom/example/toy-hybrid-moe"]
    assert plugin_for_model_type("toy_hybrid_moe", plugins) is PLUGIN
    with pytest.raises(ValueError, match="must match exactly one plugin"):
        plugin_for_model_type("qwen3", plugins)

    monkeypatch.setattr(plugin_module, "entry_points", lambda group: [entry, entry])
    with pytest.raises(ValueError, match="two installed plugins"):
        discover_plugins()


def test_sublayers_are_bound_and_counted_like_layers():
    config = ToyHybridMoEConfig(attention_value_conv=True)
    model = ToyHybridMoEForCausalLM(config)
    binding = bind_layers(model, PLUGIN, PLUGIN.parallelism(config))
    assert sorted(layer_type for layer_type, _ in binding.mixers.values()).count("value_conv") == 2
    model.model.layers[1].self_attn.v_conv = None
    with pytest.raises(ValueError, match="but its config declares"):
        bind_layers(model, PLUGIN, PLUGIN.parallelism(config))


def test_admission_reads_config_dependent_constraints_from_the_plugin():
    with pytest.raises(AdmissionError, match="does not implement attention_value_conv"):
        check_job_request(
            PLUGIN,
            ToyHybridMoEConfig(attention_value_conv=True),
            JobRequest(job_type="sampling"),
        )


def test_sampler_launch_applies_requirements_and_the_prefix_caching_rule():
    from arctic_platform.model_plugin import sampler_launch

    manifest = PLUGIN.manifest.model_copy(
        update=dict(
            sampler=PLUGIN.manifest.sampler.model_copy(
                update=dict(model_runner="v2", reasoning_parser="toy", prefix_caching=False)
            ),
            profiles={"small": {"inference": {"max_num_seqs": 4, "tensor_parallel_size": 2}}},
        )
    )
    plugin = dataclasses.replace(PLUGIN, manifest=manifest)
    request = JobRequest(job_type="sampling", inference=dict(max_num_seqs=16), profile="small")
    check_job_request(plugin, ToyHybridMoEConfig(), request)
    launch = sampler_launch(plugin, request)
    assert launch.engine_args == dict(
        max_num_seqs=16,
        tensor_parallel_size=2,
        enforce_eager=True,
        enable_prefix_caching=False,
    )
    assert launch.reasoning_parser == "toy"
    assert launch.env == {"VLLM_USE_V2_MODEL_RUNNER": "1"}
    # vLLM turns prefix caching on by default; a sampler that does not declare it is launched with it off.
    replay = sampler_launch(PLUGIN, JobRequest(job_type="sampling", router_replay=True))
    assert replay.engine_args["enable_prefix_caching"] is True and replay.engine_args["enable_return_routed_experts"]
    assert replay.env == {"VLLM_USE_V2_MODEL_RUNNER": "1"}


def test_router_replay_capture_needs_a_sampler_that_declares_prefix_caching():
    sampler = PLUGIN.manifest.sampler.model_copy(update=dict(prefix_caching=False))
    plugin = dataclasses.replace(PLUGIN, manifest=PLUGIN.manifest.model_copy(update=dict(sampler=sampler)))
    config = ToyHybridMoEConfig()
    with pytest.raises(AdmissionError, match="router replay capture needs prefix caching"):
        check_job_request(plugin, config, JobRequest(job_type="sampling", router_replay=True))
    with pytest.raises(AdmissionError, match="does not declare prefix_caching"):
        check_job_request(
            plugin,
            config,
            JobRequest(job_type="sampling", inference=dict(enable_prefix_caching=True)),
        )


def test_marks_resolve_outer_to_inner_and_feed_the_platform_attributes():
    import torch
    from torch import nn

    from arctic_platform.model.implementations.fp8 import KEEP_FP32_ATTR
    from arctic_platform.model_plugin import cast_model
    from arctic_platform.model_plugin import lora_target_modules
    from arctic_platform.model_plugin import mark
    from arctic_platform.model_plugin import marks
    from arctic_platform.model_plugin import optimizer_groups
    from arctic_platform.model_plugin import skip_weight_sync

    assert marks.KEEP_FP32_ATTR == KEEP_FP32_ATTR
    model = nn.Sequential(
        nn.Linear(4, 4),
        mark(nn.Sequential(nn.Linear(4, 4), nn.LayerNorm(4)), dtype="fp32"),
    )
    mark(model[1][1], weight_decay=True)
    mark(model[0], lora_target=True)
    skip_weight_sync(model[1][1].weight)
    mark(model[0].bias, frozen=True)
    cast_model(model, torch.bfloat16)
    marks.apply_marks(model)  # what build, materialize and prepare_model do
    assert model[0].weight.dtype == torch.bfloat16 and model[1][0].weight.dtype == torch.float32
    assert getattr(model[1][0].weight, KEEP_FP32_ATTR) and not model[0].bias.requires_grad
    resolved = marks.tensor_marks(model)
    assert not resolved["1.1.weight"].weight_sync and resolved["1.1.weight"].dtype == "fp32"
    groups = {group["name"]: group for group in optimizer_groups(model)}
    # fp32-marked parameters get groups of their own: DeepSpeed flattens a group into one dtype.
    assert {name: len(group["params"]) for name, group in groups.items()} == {
        "decay": 1,
        "decay_fp32": 3,
        "no_decay_fp32": 1,
    }
    assert groups["no_decay_fp32"]["weight_decay"] == 0.0
    assert "weight_decay" not in groups["decay"]  # the optimizer's own setting applies
    assert lora_target_modules(model) == ["0"]
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        mark(model, dtype_="fp32")
    with pytest.raises(ValueError, match="marks a module, not a tensor"):
        mark(model[0].weight, lora_target=True)


def test_marks_follow_tied_weights_and_survive_the_meta_build():
    import torch
    from torch import nn

    from arctic_platform.model_plugin import cast_model
    from arctic_platform.model_plugin import mark
    from arctic_platform.model_plugin import materialize
    from arctic_platform.model_plugin.marks import tensor_marks

    tied = nn.ModuleDict(dict(embed=nn.Embedding(8, 4), head=nn.Linear(4, 8, bias=False)))
    tied.head.weight = tied.embed.weight
    cast_model(tied, torch.bfloat16)  # one tensor under two names: no KeyError
    mark(tied.head, dtype="fp32")
    with pytest.raises(ValueError, match="one tensor with different marks"):
        tensor_marks(tied)

    with torch.device("meta"):
        model = nn.ModuleDict(
            dict(
                embed=nn.Embedding(8, 4),
                head=nn.Linear(4, 8, bias=False),
                out=nn.Linear(4, 4),
            )
        )
    model.head.weight = model.embed.weight
    mark(model.out.weight, dtype="fp32")
    materialize(model, "cpu", torch.bfloat16)
    assert model.head.weight is model.embed.weight  # still tied after to_empty
    assert model.out.weight.dtype == torch.float32 and model.embed.weight.dtype == torch.bfloat16


def test_admission_checks_a_profiles_defaults_too():
    manifest = PLUGIN.manifest.model_copy(
        update=dict(
            sampler=PLUGIN.manifest.sampler.model_copy(update=dict(tensor_parallel=False)),
            profiles={"wide": {"inference": {"tensor_parallel_size": 4}}},
        )
    )
    with pytest.raises(AdmissionError, match="does not declare tensor_parallel"):
        check_job_request(
            dataclasses.replace(PLUGIN, manifest=manifest),
            ToyHybridMoEConfig(),
            JobRequest(job_type="sampling", profile="wide"),
        )


def test_static_tier_refuses_platform_imports_outside_the_public_api(tmp_path, monkeypatch):
    package = tmp_path / "private_import_plugin"
    package.mkdir()
    (package / "__init__.py").write_text("from .modeling import build\n")
    (package / "modeling.py").write_text(
        "from arctic_platform.model_plugin import ModelPlugin\n"
        "from arctic_platform.model_plugin.attention import segment_ids\n"
        "from toy_hybrid_moe.modeling import ToyHybridMoEForCausalLM\n"
        "def build(config, options):\n"
        "    return ToyHybridMoEForCausalLM(config, options)\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    from private_import_plugin import build

    plugin = dataclasses.replace(PLUGIN, build_model=build)
    with pytest.raises(
        AssertionError,
        match=r"modeling\.py:2: arctic_platform\.model_plugin\.attention",
    ):
        conformance.check_static(
            plugin,
            conformance.load_conformance_spec(TOY_PLUGIN_ROOT / "conformance.toml"),
        )


def _toy_spec():
    return conformance.load_conformance_spec(TOY_PLUGIN_ROOT / "conformance.toml")


def test_conformance_reports_a_plugin_that_does_not_build_as_a_failing_load_tier():
    spec = _toy_spec()
    spec = spec.model_copy(update=dict(fixture=dict(spec.fixture, num_hiden_layers=2)))
    [result] = conformance.run_conformance("toy_hybrid_moe:PLUGIN", spec)
    assert (result.tier, result.status) == ("load", "FAIL")
    assert "['num_hiden_layers'], which ToyHybridMoEConfig does not define" in result.detail


def test_static_tier_names_a_head_parallel_layer_type_without_head_counts():
    def no_heads(config):
        return dataclasses.replace(PLUGIN.parallelism(config), heads={})

    with pytest.raises(ValueError, match="ParallelismInfo.heads has no entry for it"):
        conformance.check_static(dataclasses.replace(PLUGIN, parallelism=no_heads), _toy_spec())


def _plugin_code_that_fails():
    raise RuntimeError("shapes cannot be multiplied")


def test_a_failure_reports_where_plugin_code_raised_and_what_the_tier_checks():
    try:
        _plugin_code_that_fails()
    except RuntimeError as error:
        result = conformance._failure("packing", error)
    assert result.location.endswith(
        f"test_contract.py:{_plugin_code_that_fails.__code__.co_firstlineno + 1} in _plugin_code_that_fails"
    )
    report = conformance.format_results([conformance.TierResult("static", "PASS"), result])
    assert "RuntimeError: shapes cannot be multiplied" in report and "checks: packed rows" in report
    assert report.endswith("1 passed, 1 failed, 0 skipped")


def test_builtin_manifest_and_registry():
    from arctic_platform.model_plugin import builtin_plugins
    from arctic_platform.model_plugin import resolve_plugin

    builtin = PluginManifest.model_validate(_manifest(name="builtin/acme_v1"))
    assert builtin.is_builtin is True
    assert PLUGIN.manifest.is_builtin is False

    builtins = builtin_plugins()
    assert "builtin/muse_glimmer" in builtins
    assert resolve_plugin("muse_glimmer") is builtins["builtin/muse_glimmer"]
    assert resolve_plugin("muse_glimmer_text") is builtins["builtin/muse_glimmer"]
    assert resolve_plugin("nonexistent_model_type_xyz") is None


def test_attention_kv_head_replication_admission():
    # ToyHybridMoE has 4 Q heads, 2 KV heads, and 4 recurrence heads: sp_size=4 is admitted via KV replication.
    config = ToyHybridMoEConfig()
    check_job_request(PLUGIN, config, JobRequest(sp_size=4))

    # Incompatible KV replication: 12 Q heads, 4 KV heads with sp_size=6 (6 % 4 != 0).
    from arctic_platform.model_plugin import AttentionMixer
    from arctic_platform.model_plugin import ParallelismInfo

    mixer = AttentionMixer("full_attention")
    info = ParallelismInfo(layer_types=("full_attention",), heads={"full_attention": (12, 4)})
    mixer.validate_sp(info, 2)
    mixer.validate_sp(info, 4)
    with pytest.raises(ValueError, match="incompatible with sp_size 6"):
        mixer.validate_sp(info, 6)
    # 32 Q heads, 2 KV heads (Muse Glimmer): sp_size=2, 4, 8 all valid.
    glimmer_info = ParallelismInfo(layer_types=("full_attention",), heads={"full_attention": (32, 2)})
    for sp in (2, 4, 8):
        mixer.validate_sp(glimmer_info, sp)


def test_builtin_manifest_discovery_and_optional_runtime_release():
    """``builtin/*`` manifests omit ``runtime_release``, declare ``[media]`` & ``vllm_architectures``,
    and load via ``builtin_manifests()`` without importing torch."""
    import subprocess
    import sys

    from arctic_platform.model_plugin.manifest import PluginManifest
    from arctic_platform.model_plugin.manifest import builtin_manifests

    manifests = builtin_manifests()
    assert "builtin/muse_glimmer" in manifests
    mg = manifests["builtin/muse_glimmer"]
    assert mg.is_builtin is True
    assert mg.runtime_release is None
    assert mg.sampler is not None
    assert "MuseGlimmerForConditionalGeneration" in mg.sampler.all_vllm_architectures
    assert mg.media is not None
    assert mg.media.image_token_id_field == "image_token_id"
    assert mg.media.video_token_id_field == "video_token_id"

    # custom/* manifests MUST still require runtime_release.
    custom_no_rel = _manifest(name="custom/acme/v1")
    custom_no_rel.pop("runtime_release", None)
    with pytest.raises(ValidationError, match="runtime_release"):
        PluginManifest.model_validate(custom_no_rel)

    # Importing builtin_manifests() in a clean interpreter must NOT import torch.
    code = (
        "import sys; "
        "from arctic_platform.model_plugin.manifest import builtin_manifests; "
        "ms = builtin_manifests(); "
        "assert 'builtin/muse_glimmer' in ms; "
        "assert 'torch' not in sys.modules, 'torch was imported!'"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    assert proc.returncode == 0


def test_auto_inferred_parallelism_matches_declared():
    """``infer_parallelism()`` derives layer_types, heads, sliding windows, and moe_layers on meta device."""
    from arctic_platform.model.implementations.muse_glimmer import PLUGIN as MG_PLUGIN
    from arctic_platform.model_plugin import infer_parallelism

    # Muse Glimmer declares no manual parallelism() function — resolve_parallelism infers it automatically.
    assert MG_PLUGIN.parallelism is None
    mg_cfg = MG_PLUGIN.config_class()
    mg_info = MG_PLUGIN.resolve_parallelism(mg_cfg)
    assert len(mg_info.layer_types) == mg_cfg.text_config.num_hidden_layers
    assert mg_info.heads["full_attention"] == (
        mg_cfg.text_config.num_attention_heads,
        mg_cfg.text_config.num_key_value_heads,
    )
    assert mg_info.moe_layers == ()

    # For ToyHybridMoE, auto-inferred parallelism matches its manually declared parallelism() info.
    toy_cfg = ToyHybridMoEConfig()
    inferred = infer_parallelism(PLUGIN, toy_cfg)
    declared = PLUGIN.parallelism(toy_cfg)
    assert inferred.layer_types == declared.layer_types
    assert inferred.moe_layers == declared.moe_layers
    assert inferred.heads["full_attention"] == declared.heads["full_attention"]


def test_generalized_head_parallel_replicate_smaller_heads():
    """``head_parallel(..., replicate_smaller_heads=True)`` replicates smaller head counts cleanly (SP=1 no-op)."""
    import torch

    from arctic_platform.model_plugin.parallel import head_parallel

    class _DummyMixer(torch.nn.Module):
        ap_layer_type = "full_attention"

        def mix(self, q, k, v, *, cu_seqlens, shard=None):
            return q + k.mean(dim=2, keepdim=True) + v.mean(dim=2, keepdim=True)

    mod = _DummyMixer()
    q = torch.randn(1, 8, 4, 4)
    k = torch.randn(1, 8, 2, 4)
    v = torch.randn(1, 8, 2, 4)
    cu = torch.tensor([0, 8], dtype=torch.int32)
    ref = mod.mix(q, k, v, cu_seqlens=cu)
    head_parallel(mod, None, replicate_smaller_heads=True)
    out = mod.mix(q, k, v, cu_seqlens=cu)
    torch.testing.assert_close(out, ref)


def test_linear_logit_transform_parity_cpu_and_cuda():
    """``LinearLogitTransform`` matches eager ``compute_logits`` on both CPU and CUDA vocab-tiled paths."""
    import os

    import torch

    from arctic_platform.model_plugin.host import token_logprobs

    class _ScaledModel(torch.nn.Module):
        def __init__(self, hidden=32, vocab=64, scale=0.5, softcap=15.0):
            super().__init__()
            self.lm_head = torch.nn.Linear(hidden, vocab, bias=False)
            self.ap_logit_scale = scale
            self.ap_logit_softcap = softcap

        def compute_logits(self, hidden):
            logits = self.lm_head(hidden).float() * self.ap_logit_scale
            return self.ap_logit_softcap * torch.tanh(logits / self.ap_logit_softcap)

    torch.manual_seed(0)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        dtype = torch.bfloat16 if dev == "cuda" else torch.float32
        model = _ScaledModel().to(device=dev, dtype=dtype)
        h = torch.randn(1, 16, 32, device=dev, dtype=dtype, requires_grad=True)
        labels = torch.randint(0, 64, (1, 16), device=dev)
        labels[0, -1] = -100

        lp_fast = token_logprobs(model, h, labels, chunk_size=8)
        (-lp_fast.sum()).backward()
        gh_fast = h.grad.clone()
        gw_fast = model.lm_head.weight.grad.clone()

        h.grad = None
        model.lm_head.weight.grad = None
        prev = os.environ.get("AP_PLUGIN_EAGER_LOGPROBS")
        os.environ["AP_PLUGIN_EAGER_LOGPROBS"] = "1"
        try:
            lp_eager = token_logprobs(model, h, labels, chunk_size=8)
            (-lp_eager.sum()).backward()
        finally:
            if prev is None:
                os.environ.pop("AP_PLUGIN_EAGER_LOGPROBS", None)
            else:
                os.environ["AP_PLUGIN_EAGER_LOGPROBS"] = prev

        atol = 5e-2 if dev == "cuda" else 1e-5
        torch.testing.assert_close(lp_fast.detach(), lp_eager.detach(), atol=atol, rtol=atol)
        torch.testing.assert_close(gh_fast, h.grad, atol=atol, rtol=atol)
        torch.testing.assert_close(gw_fast, model.lm_head.weight.grad, atol=atol, rtol=atol)


def test_grouped_swiglu_experts_parity_cpu_and_cuda():
    """``grouped_swiglu_experts`` matches per-expert loop in forward and backward on CPU and CUDA BF16."""
    import torch
    import torch.nn.functional as F

    from arctic_platform.model_plugin.experts import ExpertShard
    from arctic_platform.model_plugin.experts import grouped_swiglu_experts

    def _loop(tokens, selected, weights, w1, w2, w3, shard):
        out = torch.zeros_like(tokens)
        for local in range(shard.per_rank):
            tok_idx, k_idx = (selected == shard.start + local).nonzero(as_tuple=True)
            if tok_idx.numel() == 0:
                continue
            x = tokens[tok_idx]
            y = F.linear(F.silu(F.linear(x, w1[local])) * F.linear(x, w3[local]), w2[local])
            out.index_add_(
                0,
                tok_idx,
                (y.float() * weights[tok_idx, k_idx].float().unsqueeze(-1)).to(out.dtype),
            )
        return out

    torch.manual_seed(7)
    for dev, dtype, atol in [("cpu", torch.float32, 1e-5)] + (
        [("cuda", torch.bfloat16, 2e-2)] if torch.cuda.is_available() else []
    ):
        e, t, d, inter, k = 8, 32, 16, 24, 2
        shard = ExpertShard(rank=1, size=2, num_experts=e)
        x = torch.randn(t, d, device=dev, dtype=dtype, requires_grad=True)
        w1 = (torch.randn(shard.per_rank, inter, d, device=dev, dtype=dtype) * 0.1).detach().requires_grad_(True)
        w2 = (torch.randn(shard.per_rank, d, inter, device=dev, dtype=dtype) * 0.1).detach().requires_grad_(True)
        w3 = (torch.randn(shard.per_rank, inter, d, device=dev, dtype=dtype) * 0.1).detach().requires_grad_(True)
        sel = torch.randint(0, e, (t, k), device=dev)
        wts = torch.softmax(torch.randn(t, k, device=dev), dim=-1).to(dtype).detach().requires_grad_(True)
        go = torch.randn(t, d, device=dev, dtype=dtype)

        y_fast = grouped_swiglu_experts(x, sel, wts, w1, w2, w3, shard=shard)
        y_fast.backward(go)
        grads_fast = [p.grad.clone() for p in (x, wts, w1, w2, w3)]

        for p in (x, wts, w1, w2, w3):
            p.grad = None
        y_ref = _loop(x, sel, wts, w1, w2, w3, shard)
        y_ref.backward(go)

        torch.testing.assert_close(y_fast.detach(), y_ref.detach(), atol=atol, rtol=atol)
        for gf, gr in zip(grads_fast, (x.grad, wts.grad, w1.grad, w2.grad, w3.grad)):
            torch.testing.assert_close(gf, gr, atol=atol, rtol=atol)


def test_streaming_sharded_save_hf_checkpoint_with_passthrough_and_inplace_overwrite(
    tmp_path,
):
    """Streaming ``save_hf_checkpoint`` flushes shards incrementally, preserves pass-through tensors,
    and safely overwrites the source directory in place."""
    import json

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    from arctic_platform.model_plugin.plugin import ModelPlugin
    from arctic_platform.model_plugin.weights import load_hf_checkpoint
    from arctic_platform.model_plugin.weights import save_hf_checkpoint

    torch.manual_seed(0)
    cfg = ToyHybridMoEConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=4)
    model = PLUGIN.build_model(cfg)
    src = tmp_path / "ckpt"
    save_hf_checkpoint(model, PLUGIN, cfg, src, max_shard_bytes=4096)
    shards = sorted(src.glob("model-*.safetensors"))
    assert len(shards) >= 2, f"expected multiple shards, got {shards}"
    assert (src / "model.safetensors.index.json").is_file()

    # Add a pass-through non-language tensor file and update the index, then load & save in-place.
    pt_tensor = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    save_file({"vision_tower.proj.weight": pt_tensor}, src / "vision.safetensors")
    index = json.loads((src / "model.safetensors.index.json").read_text())
    index["weight_map"]["vision_tower.proj.weight"] = "vision.safetensors"
    (src / "model.safetensors.index.json").write_text(json.dumps(index))

    pt_plugin = ModelPlugin(
        manifest=PLUGIN.manifest,
        config_class=PLUGIN.config_class,
        build_model=PLUGIN.build_model,
        mixers=PLUGIN.mixers,
        expert_layer=PLUGIN.expert_layer,
        parallelism=PLUGIN.parallelism,
        convert_layer_to_prime=PLUGIN.convert_layer_to_prime,
        convert_layer_to_hf=PLUGIN.convert_layer_to_hf,
        passthrough=lambda _cfg: ("vision_tower.*",),
    )
    _, loaded = load_hf_checkpoint(pt_plugin, src)
    # Overwrite ``src`` IN PLACE — streaming pass-through must not clobber source files before reading!
    save_hf_checkpoint(loaded, pt_plugin, cfg, src, max_shard_bytes=4096)

    reloaded = {}
    for shard in sorted(src.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as f:
            for k in f.keys():
                reloaded[k] = f.get_tensor(k)
    assert "vision_tower.proj.weight" in reloaded
    torch.testing.assert_close(reloaded["vision_tower.proj.weight"], pt_tensor)
    assert len(sorted(src.glob("model-*.safetensors"))) >= 2


def test_nonlinear_computes_logits_never_bypassed_by_adapter_or_peft():
    """A model with an arbitrary non-linear ``ComputesLogits`` (NOT ``LinearLogitTransform``) keeps calling
    ``compute_logits`` even when wrapped in ``ContractModelAdapter``."""
    import torch

    from arctic_platform.model.loaders.contract import ContractModelAdapter
    from arctic_platform.model.loaders.contract import ModelContractOptions
    from arctic_platform.model_plugin import ComputesLogits
    from arctic_platform.model_plugin.host import LayerBinding
    from arctic_platform.model_plugin.host import _can_use_vocab_tiled_lm_head
    from arctic_platform.model_plugin.host import compute_logits
    from arctic_platform.model_plugin.host import token_logprobs
    from arctic_platform.model_plugin.plugin import ParallelismInfo

    class _NonLinearHead(torch.nn.Module, ComputesLogits):
        def __init__(self):
            super().__init__()
            self.config = ToyHybridMoEConfig(vocab_size=32, hidden_size=16)
            self.lm_head = torch.nn.Linear(16, 32, bias=False)
            self.logit_bias = torch.nn.Parameter(torch.linspace(-1.0, 1.0, 32))

        def compute_logits(self, hidden: torch.Tensor) -> torch.Tensor:
            return self.lm_head(hidden) + self.logit_bias

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    inner = _NonLinearHead().to(dev)
    adapter = ContractModelAdapter(
        inner,
        plugin=PLUGIN,
        binding=LayerBinding(info=ParallelismInfo(layer_types=())),
        options=ModelContractOptions(),
    )
    h = torch.randn(1, 8, 16, device=dev)
    labels = torch.randint(0, 32, (1, 8), device=dev)

    # MUST NOT dispatch to vocab-tiled linear kernel because inner is NOT a LinearLogitTransform.
    assert _can_use_vocab_tiled_lm_head(adapter, h)[0] is False
    torch.testing.assert_close(compute_logits(adapter, h), inner.compute_logits(h))
    expected_lp = (
        torch.log_softmax(inner.compute_logits(h).float(), dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    )
    torch.testing.assert_close(token_logprobs(adapter, h, labels), expected_lp, atol=1e-5, rtol=1e-5)
