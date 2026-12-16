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

import builtins
import json
from pathlib import Path

import pytest


def test_conversion_cache_ready_requires_index_and_referenced_shards(tmp_path):
    from arctic_platform.model import conversion_cache_ready

    cache_dir = tmp_path / "prime"
    cache_dir.mkdir()

    assert conversion_cache_ready(cache_dir) is False

    (cache_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}})
    )
    (cache_dir / "model-00001-of-00002.safetensors").write_bytes(b"not-used")

    assert conversion_cache_ready(cache_dir) is False

    (cache_dir / "model-00002-of-00002.safetensors").write_bytes(b"not-used")

    assert conversion_cache_ready(cache_dir) is True


def test_a_state_dict_too_small_to_shard_still_gets_an_index(tmp_path):
    """A converted checkpoint the cache can read, whatever its size.

    ``save_state_dict`` writes the index last, and ``conversion_cache_ready`` treats its presence as the mark of
    a complete cache. Sharding only kicks in above a size threshold, so without an index for the single-file
    case every checkpoint under it converts successfully and is then rejected as incomplete on the next look,
    which fails the load rather than falling back.
    """
    import torch

    from arctic_platform.model import conversion_cache_ready
    from arctic_platform.model import save_exported_state_dict

    save_dir = tmp_path / "prime"
    save_exported_state_dict({"a": torch.zeros(4), "b": torch.ones(2, 2)}, save_dir)

    index_path = save_dir / "model.safetensors.index.json"
    assert index_path.is_file(), f"no index written; directory holds {sorted(p.name for p in save_dir.iterdir())}"
    weight_map = json.loads(index_path.read_text())["weight_map"]
    assert set(weight_map) == {"a", "b"}
    assert all((save_dir / shard).is_file() for shard in set(weight_map.values()))
    assert conversion_cache_ready(save_dir) is True


def test_conversion_cache_scope_detects_data_fast_and_env_override(monkeypatch):
    from arctic_platform.model import conversion_cache_is_node_local

    assert conversion_cache_is_node_local(Path("/data-fast/prime-rl-weight-cache/model/prime")) is True
    assert conversion_cache_is_node_local(Path("/tmp/prime-rl-weight-cache/model/prime")) is True
    assert conversion_cache_is_node_local(Path("/checkpoint/prime-rl-weight-cache/model/prime")) is False

    monkeypatch.setenv("DSS_WEIGHT_CONVERSION_CACHE_SCOPE", "node-local")
    assert conversion_cache_is_node_local(Path("/checkpoint/prime-rl-weight-cache/model/prime")) is True

    monkeypatch.setenv("DSS_WEIGHT_CONVERSION_CACHE_SCOPE", "shared")
    assert conversion_cache_is_node_local(Path("/data-fast/prime-rl-weight-cache/model/prime")) is False
    assert conversion_cache_is_node_local(Path("/tmp/prime-rl-weight-cache/model/prime")) is False


def test_node_local_conversion_cache_uses_lock_and_skips_ready_cache(tmp_path):
    from arctic_platform.model.implementations.qwen35 import conversion_cache

    source_path = tmp_path / "source"
    source_path.mkdir()
    cache_path = tmp_path / "cache" / "prime"
    calls = {"load": 0, "convert": 0, "save": 0}

    def fake_load_state_dict(path):
        assert path == source_path
        calls["load"] += 1
        return {"a": object()}

    def fake_convert(state_dict):
        calls["convert"] += 1
        state_dict["b"] = state_dict.pop("a")

    def fake_save_state_dict(state_dict, save_dir):
        calls["save"] += 1
        save_dir.mkdir(parents=True)
        (save_dir / "model-00001-of-00001.safetensors").write_bytes(b"not-used")
        (save_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"b": "model-00001-of-00001.safetensors"}})
        )

    conversion_cache.ensure_node_local_conversion_cache(
        source_path,
        cache_path,
        fake_convert,
        "HF",
        "PrimeRL",
        fake_load_state_dict,
        fake_save_state_dict,
        rank=0,
        local_rank=0,
    )
    conversion_cache.ensure_node_local_conversion_cache(
        source_path,
        cache_path,
        fake_convert,
        "HF",
        "PrimeRL",
        fake_load_state_dict,
        fake_save_state_dict,
        rank=0,
        local_rank=0,
    )

    assert calls == {"load": 1, "convert": 1, "save": 1}
    assert conversion_cache.conversion_cache_ready(cache_path) is True


def test_failed_node_local_conversion_removes_tmp_cache(tmp_path):
    from arctic_platform.model.implementations.qwen35 import conversion_cache

    source_path = tmp_path / "source"
    source_path.mkdir()
    cache_path = tmp_path / "cache" / "prime"

    def fake_save_state_dict(state_dict, save_dir):
        save_dir.mkdir(parents=True)
        (save_dir / "model-00001-of-00001.safetensors").write_bytes(b"partial")
        raise RuntimeError("disk full")

    try:
        conversion_cache.ensure_node_local_conversion_cache(
            source_path,
            cache_path,
            lambda state_dict: None,
            "HF",
            "PrimeRL",
            lambda path: {"a": object()},
            fake_save_state_dict,
            rank=0,
            local_rank=0,
        )
        raise AssertionError("expected conversion to fail")
    except RuntimeError as exc:
        assert "disk full" in str(exc)

    leftovers = [p.name for p in cache_path.parent.iterdir() if p.name == "prime" or p.name.startswith("prime.")]
    assert leftovers == []


def test_forced_node_local_ready_sibling_does_not_write_or_lock(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from arctic_platform.model.implementations.qwen35 import conversion_cache

    source_path = tmp_path / "source"
    source_path.mkdir()
    sibling = conversion_cache.sibling_conversion_cache_path(source_path, "prime")
    _write_ready_cache(sibling)
    monkeypatch.setenv("DSS_WEIGHT_CONVERSION_CACHE_SCOPE", "node")

    snapshot_path = conversion_cache.resolve_conversion_cache_path(
        SimpleNamespace(weight_conversion_cache_dir=str(tmp_path / "scratch")),
        source_path,
        "prime",
    )
    assert snapshot_path == sibling
    assert conversion_cache.conversion_cache_is_node_local(snapshot_path) is True

    real_open = builtins.open

    def guarded_open(path, mode="r", *args, **kwargs):
        if any(flag in mode for flag in ("w", "a", "x", "+")):
            raise AssertionError(f"unexpected write attempt: {path}")
        return real_open(path, mode, *args, **kwargs)

    def unexpected_call(*args, **kwargs):
        raise AssertionError("ready immutable sibling must not require writes or locks")

    monkeypatch.setattr(conversion_cache, "open", guarded_open, raising=False)
    monkeypatch.setattr(Path, "mkdir", unexpected_call)
    monkeypatch.setattr(conversion_cache.fcntl, "flock", unexpected_call)

    conversion_cache.ensure_node_local_conversion_cache(
        source_path,
        snapshot_path,
        unexpected_call,
        "HF",
        "PrimeRL",
        unexpected_call,
        unexpected_call,
        rank=0,
        local_rank=0,
    )
    assert not (source_path / ".prime.lock").exists()


def _write_ready_cache(path: Path) -> None:
    path.mkdir(parents=True)
    (path / "model-00001-of-00001.safetensors").write_bytes(b"not-used")
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "model-00001-of-00001.safetensors"}})
    )


def test_resolve_conversion_cache_prefers_ready_sibling_over_hashed_scratch(tmp_path):
    from types import SimpleNamespace

    from arctic_platform.model.implementations.moe.conversion_cache import hashed_conversion_cache_path
    from arctic_platform.model.implementations.moe.conversion_cache import resolve_conversion_cache_path
    from arctic_platform.model.implementations.moe.conversion_cache import sibling_conversion_cache_path

    source = tmp_path / "GLM-5.2"
    source.mkdir()
    sibling = sibling_conversion_cache_path(source, "prime")
    _write_ready_cache(sibling)

    config = SimpleNamespace(weight_conversion_cache_dir=str(tmp_path / "scratch"))
    resolved = resolve_conversion_cache_path(config, source, "prime")
    assert resolved == sibling
    assert resolved != hashed_conversion_cache_path(config.weight_conversion_cache_dir, source, "prime")


def test_resolve_conversion_cache_uses_hashed_scratch_when_sibling_missing(tmp_path):
    from types import SimpleNamespace

    from arctic_platform.model.implementations.moe.conversion_cache import hashed_conversion_cache_path
    from arctic_platform.model.implementations.moe.conversion_cache import resolve_conversion_cache_path
    from arctic_platform.model.implementations.moe.conversion_cache import sibling_conversion_cache_path

    source = tmp_path / "GLM-5.2"
    source.mkdir()
    config = SimpleNamespace(weight_conversion_cache_dir=str(tmp_path / "scratch"))
    resolved = resolve_conversion_cache_path(config, source, "prime")
    assert resolved == hashed_conversion_cache_path(config.weight_conversion_cache_dir, source, "prime")
    assert resolved != sibling_conversion_cache_path(source, "prime")


def test_resolve_conversion_cache_falls_back_to_sibling_without_scratch_root(tmp_path):
    from types import SimpleNamespace

    from arctic_platform.model.implementations.moe.conversion_cache import resolve_conversion_cache_path
    from arctic_platform.model.implementations.moe.conversion_cache import sibling_conversion_cache_path

    source = tmp_path / "GLM-5.2"
    source.mkdir()
    config = SimpleNamespace(weight_conversion_cache_dir="")
    assert resolve_conversion_cache_path(config, source, "prime") == sibling_conversion_cache_path(source, "prime")


def test_conversion_cache_root_precedence_matches_runtime(monkeypatch, tmp_path):
    from arctic_platform.model.implementations.glm52.config import ModelConfig as GlmModelConfig
    from arctic_platform.model.implementations.moe.conversion_cache import DEFAULT_WEIGHT_CONVERSION_CACHE_DIR
    from arctic_platform.model.implementations.moe.conversion_cache import hashed_conversion_cache_path
    from arctic_platform.model.implementations.moe.conversion_cache import resolve_conversion_cache_path
    from arctic_platform.model.implementations.moe.conversion_cache import resolve_conversion_cache_root
    from arctic_platform.model.implementations.moe.conversion_cache import sibling_conversion_cache_path
    from arctic_platform.model.implementations.qwen35.config import ModelConfig as QwenModelConfig

    source = tmp_path / "GLM-5.2"
    source.mkdir()
    env_root = tmp_path / "env-cache"
    explicit_root = tmp_path / "config-cache"

    monkeypatch.delenv("DSS_WEIGHT_CONVERSION_CACHE_DIR", raising=False)
    assert resolve_conversion_cache_root() == DEFAULT_WEIGHT_CONVERSION_CACHE_DIR
    for config_type in (QwenModelConfig, GlmModelConfig):
        default_config = config_type()
        assert default_config.weight_conversion_cache_dir is None
        assert resolve_conversion_cache_path(default_config, source, "prime") == hashed_conversion_cache_path(
            DEFAULT_WEIGHT_CONVERSION_CACHE_DIR, source, "prime"
        )

    monkeypatch.setenv("DSS_WEIGHT_CONVERSION_CACHE_DIR", "")
    assert resolve_conversion_cache_root() == DEFAULT_WEIGHT_CONVERSION_CACHE_DIR

    monkeypatch.setenv("DSS_WEIGHT_CONVERSION_CACHE_DIR", str(env_root))
    assert resolve_conversion_cache_root() == str(env_root)
    assert resolve_conversion_cache_root(explicit_root) == explicit_root

    for config_type in (QwenModelConfig, GlmModelConfig):
        default_config = config_type()
        assert resolve_conversion_cache_path(default_config, source, "prime") == hashed_conversion_cache_path(
            env_root, source, "prime"
        )

        explicit_config = config_type(weight_conversion_cache_dir=str(explicit_root))
        assert resolve_conversion_cache_path(explicit_config, source, "prime") == hashed_conversion_cache_path(
            explicit_root, source, "prime"
        )

        sibling_config = config_type(weight_conversion_cache_dir="")
        assert resolve_conversion_cache_path(sibling_config, source, "prime") == sibling_conversion_cache_path(
            source, "prime"
        )


_MTP_BASE_NAMES = (
    "fc.weight",
    "norm.weight",
    "pre_fc_norm_embedding.weight",
    "pre_fc_norm_hidden.weight",
)
_MTP_LAYER_NAMES = (
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate.weight",
    "mlp.experts.gate_up_proj",
    "mlp.experts.down_proj",
    "mlp.shared_expert.gate_proj.weight",
    "mlp.shared_expert.up_proj.weight",
    "mlp.shared_expert.down_proj.weight",
    "mlp.shared_expert_gate.weight",
)


def _mtp_names(layer_count=1):
    return tuple(f"mtp.{name}" for name in _MTP_BASE_NAMES) + tuple(
        f"mtp.layers.{layer}.{name}" for layer in range(layer_count) for name in _MTP_LAYER_NAMES
    )


def _mtp_model(layer_count=1):
    from types import SimpleNamespace

    import torch

    model = torch.nn.Linear(3, 2, bias=False)
    model.config = SimpleNamespace(
        text_config=SimpleNamespace(
            model_type="qwen3_5_moe_text",
            mtp_num_hidden_layers=layer_count,
        )
    )
    return model


def _mtp_payload(layer_count=1):
    import torch

    dtypes = (torch.float32, torch.bfloat16, torch.float16)
    payload = {}
    for index, name in enumerate(_mtp_names(layer_count)):
        shape = (index % 3 + 1, index % 4 + 1)
        values = torch.arange(1, shape[0] * shape[1] + 1, dtype=torch.float32).reshape(shape)
        payload[name] = (values + index).to(dtypes[index % len(dtypes)])
    return payload


def _write_mtp_checkpoint(path, payload):
    from safetensors.torch import save_file

    path.mkdir()
    shard_name = "model-00001-of-00001.safetensors"
    save_file(payload, path / shard_name, metadata={"format": "pt"})
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {name: shard_name for name in payload}})
    )


def test_capture_mtp_weights_preserves_exact_cpu_payload_without_registering_state(monkeypatch, tmp_path):
    import torch

    from arctic_platform.model.implementations.qwen35 import mtp_weights

    payload = _mtp_payload()
    source = tmp_path / "original"
    _write_mtp_checkpoint(source, payload)
    model = _mtp_model()
    parameter_ids = {name: id(parameter) for name, parameter in model.named_parameters()}
    buffer_ids = {name: id(buffer) for name, buffer in model.named_buffers()}
    state_before = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    monkeypatch.setattr(mtp_weights.dist, "is_initialized", lambda: False)

    mtp_weights.capture_mtp_weights(model, source)
    records = getattr(model, mtp_weights._STATE_ATTRIBUTE)
    assert all(not isinstance(record, torch.Tensor) and not hasattr(record, "tensor") for record in records)
    preserved = dict(mtp_weights.iter_preserved_mtp_weights(model))

    assert tuple(preserved) == tuple(sorted(payload))
    for name, expected in payload.items():
        actual = preserved[name]
        assert actual.device.type == "cpu"
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        assert actual.is_contiguous()
        assert actual.requires_grad is False
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))
    assert {name: id(parameter) for name, parameter in model.named_parameters()} == parameter_ids
    assert {name: id(buffer) for name, buffer in model.named_buffers()} == buffer_ids
    assert set(model.state_dict()) == set(state_before)
    for name, expected in state_before.items():
        torch.testing.assert_close(model.state_dict()[name], expected, rtol=0, atol=0)


def test_capture_mtp_weights_nonmaster_synchronizes_without_reading_payload(monkeypatch, tmp_path):
    from arctic_platform.model.implementations.moe import preserved_weights
    from arctic_platform.model.implementations.qwen35 import mtp_weights

    model = _mtp_model()
    broadcasts = []
    monkeypatch.setattr(mtp_weights.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(mtp_weights.dist, "get_rank", lambda: 1)

    def broadcast_object_list(value, src):
        broadcasts.append((tuple(value), src))
        value[0] = None

    monkeypatch.setattr(mtp_weights.dist, "broadcast_object_list", broadcast_object_list)
    monkeypatch.setattr(
        preserved_weights, "safe_open", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError())
    )

    mtp_weights.capture_mtp_weights(model, tmp_path / "unavailable-on-peer")

    assert broadcasts == [((None,), 0)]
    assert "_ap_preserved_mtp_weights" not in model.__dict__


def test_capture_mtp_weights_propagates_master_failure_to_nonmaster(monkeypatch, tmp_path):
    from arctic_platform.model.implementations.moe import preserved_weights
    from arctic_platform.model.implementations.qwen35 import mtp_weights

    model = _mtp_model()
    monkeypatch.setattr(mtp_weights.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(mtp_weights.dist, "get_rank", lambda: 1)

    def broadcast_object_list(value, src):
        assert src == 0
        value[0] = "ValueError: original prediction inventory mismatch"

    monkeypatch.setattr(mtp_weights.dist, "broadcast_object_list", broadcast_object_list)
    monkeypatch.setattr(
        preserved_weights, "safe_open", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError())
    )

    mtp_weights.capture_mtp_weights(model, tmp_path / "unavailable-on-peer")
    with pytest.raises(RuntimeError, match="inventory mismatch"):
        mtp_weights.validate_preserved_mtp_weights(model)


def test_capture_mtp_weights_is_noop_for_model_without_mtp(monkeypatch, tmp_path):
    from arctic_platform.model.implementations.moe import preserved_weights
    from arctic_platform.model.implementations.qwen35 import mtp_weights

    model = _mtp_model(layer_count=0)
    model.__dict__["_ap_preserved_mtp_weights"] = ("stale",)
    monkeypatch.setattr(mtp_weights.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(mtp_weights.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(
        mtp_weights.dist,
        "broadcast_object_list",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("no collective expected")),
    )
    monkeypatch.setattr(
        preserved_weights, "safe_open", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError())
    )

    mtp_weights.capture_mtp_weights(model, tmp_path / "not-needed")

    assert "_ap_preserved_mtp_weights" not in model.__dict__
    assert list(mtp_weights.iter_preserved_mtp_weights(model)) == []


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda payload: payload.pop("mtp.fc.weight"), "missing="),
        (
            lambda payload: payload.__setitem__("mtp.unexpected.weight", payload["mtp.fc.weight"].clone()),
            "unexpected=",
        ),
        (
            lambda payload: payload.__setitem__(
                "mtp.layers.1.input_layernorm.weight",
                payload["mtp.layers.0.input_layernorm.weight"].clone(),
            ),
            "unexpected=",
        ),
    ],
)
def test_capture_mtp_weights_rejects_incomplete_or_mismatched_inventory(monkeypatch, tmp_path, mutate, match):
    from arctic_platform.model.implementations.qwen35 import mtp_weights

    payload = _mtp_payload()
    mutate(payload)
    source = tmp_path / "original"
    _write_mtp_checkpoint(source, payload)
    model = _mtp_model()
    monkeypatch.setattr(mtp_weights.dist, "is_initialized", lambda: False)

    mtp_weights.capture_mtp_weights(model, source)
    with pytest.raises(RuntimeError, match=match):
        mtp_weights.validate_preserved_mtp_weights(model)
    assert "_ap_preserved_mtp_weights" not in model.__dict__


def test_missing_mtp_allows_ordinary_export_but_rejects_full_export(monkeypatch, tmp_path):
    from arctic_platform.model.implementations.qwen35 import deepspeed_integration as integration
    from arctic_platform.model.implementations.qwen35 import mtp_weights

    model = _mtp_model()
    monkeypatch.setattr(mtp_weights.dist, "is_initialized", lambda: False)
    mtp_weights.capture_mtp_weights(model, tmp_path)
    calls = []

    def ordinary(**kwargs):
        calls.append(True)
        yield "weight", model.weight

    ordinary.weight_names = lambda **kwargs: frozenset({"weight"})
    monkeypatch.setattr(integration, "_build_iter_full_hf_weights", lambda model: ordinary)
    exporter = integration._build_iter_full_hf_weights_with_mtp(model)
    assert list(exporter())[0][0] == "weight"
    with pytest.raises(RuntimeError, match="Cannot export preserved.*missing="):
        list(exporter(include_skipped=True))
    assert calls == [True]


def test_mtp_accepts_complete_per_expert_layout(monkeypatch, tmp_path):
    import torch

    from arctic_platform.model.implementations.qwen35 import mtp_weights

    model = _mtp_model()
    model.config.text_config.num_experts = 2
    payload = _mtp_payload()
    prefix = "mtp.layers.0.mlp.experts."
    payload.pop(prefix + "gate_up_proj")
    payload.pop(prefix + "down_proj")
    payload.update(
        {
            f"{prefix}{expert}.{projection}.weight": torch.ones(2, 2)
            for expert in range(2)
            for projection in ("gate_proj", "up_proj", "down_proj")
        }
    )
    source = tmp_path / "original"
    _write_mtp_checkpoint(source, payload)
    monkeypatch.setattr(mtp_weights.dist, "is_initialized", lambda: False)
    mtp_weights.capture_mtp_weights(model, source)
    assert set(dict(mtp_weights.iter_preserved_mtp_weights(model))) == set(payload)


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("cache_scope", ["ready", "node-local", "shared"])
@pytest.mark.parametrize("stream_conversion", [False, True])
@pytest.mark.parametrize("dequantize", [False, True])
def test_qwen_dcp_capture_uses_original_source_before_converted_cache(
    monkeypatch, tmp_path, remote, cache_scope, stream_conversion, dequantize
):
    from types import SimpleNamespace

    from arctic_platform.model.implementations.qwen35 import model_builder

    original = tmp_path / "original"
    converted = tmp_path / "converted" / "prime"
    original.mkdir()
    converted.mkdir(parents=True)
    events = []

    class FakePrimeModel:
        def __init__(self):
            self.config = SimpleNamespace(tie_word_embeddings=False)

        def to_empty(self, *, device):
            events.append(("to_empty", device))

        def state_dict(self):
            return {}

        def is_hf_state_dict(self, state_dict):
            return True

        def is_prime_state_dict(self, state_dict):
            return True

        def convert_to_prime(self, state_dict):
            return state_dict

        def init_buffers_post_meta(self):
            events.append(("init_buffers",))

        def named_buffers(self):
            return ()

    model = FakePrimeModel()
    if stream_conversion:
        model.stream_convert_to_prime = lambda source, destination: None
    config = SimpleNamespace(
        name="Qwen/test-offline-checkpoint" if remote else str(original),
        fsdp_cpu_offload=False,
        dequantize_checkpoint=dequantize,
        debug=SimpleNamespace(random_init=False),
        weight_conversion_cache_dir=str(tmp_path / "cache"),
    )
    monkeypatch.setattr(model_builder, "PreTrainedModelPrimeRL", FakePrimeModel)
    monkeypatch.setattr(model_builder.torch.distributed, "barrier", lambda: events.append(("barrier",)))

    def download(*, repo_id, repo_type):
        assert remote, "Local checkpoint must not call the Hub"
        assert repo_id == config.name and repo_type == "model"
        events.append(("download",))
        return str(original)

    monkeypatch.setattr(model_builder, "snapshot_download", download)

    def capture(captured_model, source):
        events.append(("capture", captured_model, source))

    monkeypatch.setattr(
        model_builder,
        "capture_prediction_weights",
        capture,
    )
    monkeypatch.setattr(
        model_builder,
        "load_state_dict_keys",
        lambda path: ["model.layers.0.mlp.experts.gate_up_proj", "model.layers.0.mlp.experts.gate_up_proj.scale"],
    )

    def resolve_cache(actual_config, source, fmt):
        assert actual_config is config and source == original
        assert fmt == ("prime-dequantized" if dequantize else "prime")
        return converted

    monkeypatch.setattr(model_builder, "resolve_conversion_cache_path", resolve_cache)
    monkeypatch.setattr(model_builder, "conversion_cache_is_node_local", lambda path: cache_scope == "node-local")
    cache_written = cache_scope == "ready"

    def cache_ready(path):
        assert path == converted
        return cache_written

    def convert_cache(source, destination, convert_fn, source_format, target_format, load_fn, save_fn, **kwargs):
        nonlocal cache_written
        assert source == original and destination == converted
        assert convert_fn == model.convert_to_prime
        assert source_format == "HF" and target_format == "PrimeRL"
        assert load_fn is model_builder.load_state_dict and save_fn is model_builder.save_state_dict
        assert kwargs == {
            "rank": 0,
            "local_rank": 0,
            "stream_convert_fn": getattr(model, "stream_convert_to_prime", None),
        }
        events.append(("convert_cache", source, destination))
        cache_written = True

    monkeypatch.setattr(model_builder, "conversion_cache_ready", cache_ready)
    monkeypatch.setattr(model_builder, "ensure_node_local_conversion_cache", convert_cache)
    monkeypatch.setattr(model_builder, "_write_conversion_cache", convert_cache)
    monkeypatch.setattr(model_builder, "get_world", lambda: SimpleNamespace(is_master=True, rank=0, local_rank=0))
    monkeypatch.setattr(model_builder, "HuggingFaceStorageReader", lambda path: ("reader", Path(path)))
    monkeypatch.setattr(model_builder, "dcp_planning_group", lambda: None)
    monkeypatch.setattr(
        model_builder,
        "dcp_load",
        lambda state_dict, *, storage_reader, process_group: events.append(("dcp_load", storage_reader)),
    )

    model_builder.load_dcp_from_hf(model, config, parallel_dims=object())

    assert ("capture", model, original) in events
    assert ("dcp_load", ("reader", converted)) in events
    assert events.index(("capture", model, original)) < events.index(("dcp_load", ("reader", converted)))
    assert (("download",) in events) is remote
    assert (("convert_cache", original, converted) in events) is (cache_scope != "ready")
    if cache_scope != "ready":
        conversion_index = events.index(("convert_cache", original, converted))
        assert events.index(("capture", model, original)) < conversion_index
        load_index = events.index(("dcp_load", ("reader", converted)))
        assert ("barrier",) in events[conversion_index + 1 : load_index]


@pytest.mark.parametrize("family", ["qwen", "glm"])
@pytest.mark.parametrize("fault", ["missing", "changed"])
def test_preserved_export_failure_reaches_every_rank_before_ordinary_collectives(monkeypatch, tmp_path, family, fault):
    import torch

    from arctic_platform.model.implementations.glm53 import auxiliary_weights
    from arctic_platform.model.implementations.glm53 import deepspeed_integration as glm
    from arctic_platform.model.implementations.qwen35 import deepspeed_integration as qwen
    from arctic_platform.model.implementations.qwen35 import mtp_weights

    model = _mtp_model()
    if family == "qwen":
        builder = qwen._build_iter_full_hf_weights_with_mtp
    else:
        from tests.model.test_glm5_next import _auxiliary_model

        model = _auxiliary_model()
        builder = glm._build_iter_full_hf_weights_with_auxiliary
    if fault == "changed":
        from safetensors.torch import save_file

        monkeypatch.setattr(mtp_weights.dist, "is_initialized", lambda: False)
        if family == "qwen":
            source = tmp_path / "mtp"
            _write_mtp_checkpoint(source, _mtp_payload())
            mtp_weights.capture_mtp_weights(model, source)
            shard = getattr(model, mtp_weights._STATE_ATTRIBUTE)[0].path
        else:
            from tests.model.test_glm5_next import _auxiliary_payload

            tensors = _auxiliary_payload()
            save_file(tensors, tmp_path / "original.safetensors")
            auxiliary_weights.capture_auxiliary_weights(model, tmp_path)
            shard = getattr(model, auxiliary_weights.STATE_ATTRIBUTE)[2][0].path
        save_file(dict(replaced=torch.ones(1)), shard)
    ordinary_calls = []

    def ordinary(**kwargs):
        ordinary_calls.append(kwargs)
        return iter(())

    monkeypatch.setattr(qwen, "_build_iter_full_hf_weights", lambda model: ordinary)
    monkeypatch.setattr(mtp_weights.dist, "is_initialized", lambda: True)
    failure = [None]
    rank = [0]
    monkeypatch.setattr(mtp_weights.dist, "get_rank", lambda: rank[0])

    def broadcast(payload, src):
        assert src == 0
        if rank[0] == 0:
            failure[0] = payload[0]
        else:
            payload[0] = failure[0]

    monkeypatch.setattr(mtp_weights.dist, "broadcast_object_list", broadcast)
    errors = []
    for current_rank in (0, 1):
        rank[0] = current_rank
        with pytest.raises(RuntimeError, match="Cannot export preserved") as error:
            list(builder(model)(include_skipped=True))
        errors.append(str(error.value))
    assert errors[0] == errors[1]
    if fault == "changed":
        assert "shard changed" in errors[0]
    assert ordinary_calls == []


def test_qwen_mtp_capture_uses_metadata_only(monkeypatch, tmp_path):
    from arctic_platform.model.implementations.moe import preserved_weights
    from arctic_platform.model.implementations.qwen35 import mtp_weights

    source = tmp_path / "mtp"
    _write_mtp_checkpoint(source, _mtp_payload())
    model = _mtp_model()
    native_open = preserved_weights.safe_open

    class MetadataReader:
        def __init__(self, *args, **kwargs):
            self.reader = native_open(*args, **kwargs)

        def __enter__(self):
            self.reader.__enter__()
            return self

        def __exit__(self, *args):
            return self.reader.__exit__(*args)

        def keys(self):
            return self.reader.keys()

        def get_slice(self, name):
            return self.reader.get_slice(name)

        def get_tensor(self, name):
            pytest.fail("capture materialized an inactive MTP tensor")

    monkeypatch.setattr(mtp_weights.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(preserved_weights, "safe_open", MetadataReader)
    mtp_weights.capture_mtp_weights(model, source)
    assert len(getattr(model, mtp_weights._STATE_ATTRIBUTE)) == len(_mtp_names())


@pytest.mark.parametrize("collision_index", [0, 1])
def test_preserved_collision_is_collective_before_any_sidecar_is_yielded(monkeypatch, tmp_path, collision_index):
    import torch

    from arctic_platform.model.implementations.qwen35 import deepspeed_integration as qwen
    from arctic_platform.model.implementations.qwen35 import mtp_weights

    source = tmp_path / "mtp"
    payload = _mtp_payload()
    _write_mtp_checkpoint(source, payload)
    model = _mtp_model()
    monkeypatch.setattr(mtp_weights.dist, "is_initialized", lambda: False)
    mtp_weights.capture_mtp_weights(model, source)
    collision = sorted(payload)[-1]
    rank = [0]
    ordinary_calls = []
    live = [("trained.weight", torch.ones(1))]
    live.insert(collision_index, (collision, torch.ones(1)))

    def ordinary(**kwargs):
        ordinary_calls.append(True)
        yield from live if rank[0] == 0 else []

    ordinary.weight_names = lambda **kwargs: frozenset(name for name, _ in live)
    monkeypatch.setattr(qwen, "_build_iter_full_hf_weights", lambda model: ordinary)
    messages = []
    monkeypatch.setattr(mtp_weights.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(mtp_weights.dist, "get_rank", lambda: rank[0])

    def broadcast(message, src):
        if rank[0] == 0:
            messages.append(message[0])
        else:
            message[0] = messages.pop(0)

    monkeypatch.setattr(mtp_weights.dist, "broadcast_object_list", broadcast)
    for current_rank in (0, 1):
        rank[0] = current_rank
        yielded = []
        with pytest.raises(RuntimeError, match="collides with live HF export"):
            for name, tensor in qwen._build_iter_full_hf_weights_with_mtp(model)(include_skipped=True):
                yielded.append(name)
        assert yielded == []
    assert ordinary_calls == []


def test_preserved_sidecar_close_broadcasts_failure_to_peers(monkeypatch):
    import torch

    from arctic_platform.model.implementations.qwen35 import mtp_weights

    monkeypatch.setattr(mtp_weights.dist, "is_initialized", lambda: True)
    rank, messages = [0], []
    monkeypatch.setattr(mtp_weights.dist, "get_rank", lambda: rank[0])

    def broadcast(message, src):
        if rank[0] == 0:
            messages.append(message[0])
        else:
            message[0] = messages.pop(0)

    monkeypatch.setattr(mtp_weights.dist, "broadcast_object_list", broadcast)
    preserved = mtp_weights._PreservedExport(iter([("mtp.weight", torch.ones(1))]), frozenset({"mtp.weight"}))
    generator = mtp_weights.finish_preserved_weight_export(preserved, set(), description="Qwen MTP")
    assert next(generator)[0] == "mtp.weight"
    generator.close()
    assert len(messages) == 2
    assert "GeneratorExit" in messages[-1]
    rank[0] = 1
    with pytest.raises(RuntimeError, match="GeneratorExit"):
        list(mtp_weights.finish_preserved_weight_export(preserved, set(), description="Qwen MTP"))
    assert messages == []


@pytest.mark.parametrize("family", ["qwen", "glm"])
@pytest.mark.parametrize("ep_size", [1, 2])
def test_live_export_metadata_inventory_matches_real_layer_mapping(monkeypatch, family, ep_size):
    import deepspeed.utils.groups as groups
    import torch
    import torch.distributed as dist

    from arctic_platform.model.implementations.glm53.converting_glm5_next import convert_prime_layer_to_hf
    from arctic_platform.model.implementations.moe.deepspeed_integration import build_iter_full_hf_weights
    from arctic_platform.model.implementations.qwen35.models.qwen3_5_moe.converting_qwen3_5_moe import (
        convert_tt_layer_to_hf,
    )

    converter = convert_tt_layer_to_hf if family == "qwen" else convert_prime_layer_to_hf
    prefix = "model.layers.0" if family == "qwen" else "model.language_model.layers.0"
    seen_meta = []

    class Model(torch.nn.Module):
        def named_parameters(self, *args, **kwargs):
            for name in ("w1", "w2", "w3"):
                parameter = torch.nn.Parameter(torch.ones(2, 3, 4))
                parameter.allreduce = False
                parameter.group_name = "ep"
                yield f"{prefix}.mlp.experts.{name}", parameter
            yield f"{prefix}.mlp.router.gate.weight", torch.nn.Parameter(torch.ones(2, 4))

        def convert_layer_to_hf(self, state, index):
            seen_meta.append(all(tensor.is_meta for tensor in state.values()))
            converter(state, index)

    monkeypatch.setattr(groups, "_get_expert_parallel_world_size", lambda name: ep_size)
    group = object()
    monkeypatch.setattr(groups, "_get_expert_parallel_group", lambda name: group)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda group: list(range(ep_size)))
    monkeypatch.setattr(dist, "get_world_size", lambda **kwargs: ep_size)

    def all_gather(outputs, tensor, **kwargs):
        assert len(outputs) == ep_size
        for output in outputs:
            output.copy_(tensor)

    monkeypatch.setattr(dist, "all_gather", all_gather)
    exporter = build_iter_full_hf_weights(Model())
    names = exporter.weight_names(include_skipped=True)
    assert seen_meta == [True]
    assert names == set(dict(exporter(include_skipped=True)))
    assert seen_meta == [True, False]
    if family == "glm":
        assert f"{prefix}.mlp.experts.{2 * ep_size - 1}.gate_proj.weight" in names


def _rewrite_mtp_index(source, mutate):
    index_path = source / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    mutate(index["weight_map"])
    index_path.write_text(json.dumps(index))


@pytest.mark.parametrize("family", ["qwen4_exp_text", "glm5_next_text"])
def test_qwen_random_dcp_load_clears_preserved_prediction_weights(monkeypatch, family):
    from types import SimpleNamespace

    import torch

    from arctic_platform.model.implementations.qwen35 import model_builder

    events = []

    class FakeModel:
        def to_empty(self, *, device):
            events.append(("to_empty", device))

        def init_buffers_post_meta(self):
            events.append(("init_buffers",))

    model = FakeModel()
    model.config = SimpleNamespace(
        model_type=family, mtp_num_hidden_layers=1, num_nextn_predict_layers=1, num_hidden_layers=2
    )
    model._ap_preserved_mtp_weights = ("stale",)
    model._ap_preserved_glm_auxiliary_weights = ("stale",)
    config = SimpleNamespace(fsdp_cpu_offload=False, debug=SimpleNamespace(random_init=True))
    monkeypatch.setattr(model_builder, "PreTrainedModelPrimeRL", FakeModel)
    monkeypatch.setattr(model_builder.torch.distributed, "barrier", lambda: None)
    monkeypatch.setattr(model_builder, "_random_init_deterministic", lambda *args: events.append(("random_init",)))
    monkeypatch.setattr(model_builder, "_move_buffers_to_cuda", lambda *args: None)
    monkeypatch.setattr(model_builder, "snapshot_download", lambda **kwargs: pytest.fail("random init read a source"))

    model_builder.load_dcp_from_hf(model, config, parallel_dims=object())

    assert events == [("to_empty", "cuda"), ("init_buffers",), ("random_init",)]
    assert "_ap_preserved_mtp_weights" not in model.__dict__
    assert "_ap_preserved_glm_auxiliary_weights" not in model.__dict__
    assert model._ap_weights_random_initialized
    from arctic_platform.model.implementations.glm53.auxiliary_weights import iter_preserved_auxiliary_weights
    from arctic_platform.model.implementations.qwen35.mtp_weights import iter_preserved_mtp_weights

    assert list(iter_preserved_mtp_weights(model)) == []
    assert list(iter_preserved_auxiliary_weights(model)) == []

    from arctic_platform.model.implementations.glm53 import deepspeed_integration as glm_ds
    from arctic_platform.model.implementations.qwen35 import deepspeed_integration as qwen_ds

    dense = torch.ones(1)
    monkeypatch.setattr(
        qwen_ds, "_build_iter_full_hf_weights", lambda model: lambda **kwargs: iter([("dense", dense)])
    )
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    builder = (
        qwen_ds._build_iter_full_hf_weights_with_mtp
        if family == "qwen4_exp_text"
        else glm_ds._build_iter_full_hf_weights_with_auxiliary
    )
    assert dict(builder(model)(include_skipped=True)) == {"dense": dense}


def _capture_mtp_provenance_locally(monkeypatch, source):
    from arctic_platform.model.implementations.qwen35 import mtp_weights

    monkeypatch.setattr(mtp_weights.dist, "is_initialized", lambda: False)
    model = _mtp_model()
    mtp_weights.capture_mtp_weights(model, source)
    return dict(mtp_weights.iter_preserved_mtp_weights(model))


def test_capture_mtp_index_provenance_ignores_stale_unreferenced_shard(monkeypatch, tmp_path):
    import torch
    from safetensors.torch import save_file

    payload = _mtp_payload()
    source = tmp_path / "original"
    _write_mtp_checkpoint(source, payload)
    save_file(
        {"mtp.fc.weight": payload["mtp.fc.weight"] + 1000},
        source / "stale-unreferenced.safetensors",
        metadata={"format": "pt"},
    )

    preserved = _capture_mtp_provenance_locally(monkeypatch, source)

    assert tuple(preserved) == tuple(sorted(payload))
    assert torch.equal(preserved["mtp.fc.weight"], payload["mtp.fc.weight"])


def test_capture_mtp_index_provenance_rejects_missing_index_entry(monkeypatch, tmp_path):
    payload = _mtp_payload()
    source = tmp_path / "original"
    _write_mtp_checkpoint(source, payload)
    _rewrite_mtp_index(source, lambda weight_map: weight_map.pop("mtp.fc.weight"))

    with pytest.raises(RuntimeError, match="missing=|does not match checkpoint index"):
        _capture_mtp_provenance_locally(monkeypatch, source)


def test_capture_mtp_index_provenance_rejects_extra_index_entry(monkeypatch, tmp_path):
    payload = _mtp_payload()
    source = tmp_path / "original"
    _write_mtp_checkpoint(source, payload)
    _rewrite_mtp_index(
        source,
        lambda weight_map: weight_map.__setitem__(
            "mtp.unexpected.weight",
            "model-00001-of-00001.safetensors",
        ),
    )

    with pytest.raises(RuntimeError, match="unexpected=|does not match checkpoint index"):
        _capture_mtp_provenance_locally(monkeypatch, source)


def test_capture_mtp_index_provenance_rejects_unsafe_shard_path(monkeypatch, tmp_path):
    payload = _mtp_payload()
    source = tmp_path / "original"
    _write_mtp_checkpoint(source, payload)
    _rewrite_mtp_index(
        source,
        lambda weight_map: weight_map.__setitem__("mtp.fc.weight", "../outside.safetensors"),
    )

    with pytest.raises(RuntimeError, match="shard|path|relative"):
        _capture_mtp_provenance_locally(monkeypatch, source)


def test_capture_mtp_index_provenance_rejects_tensor_missing_from_selected_shard(monkeypatch, tmp_path):
    from safetensors.torch import save_file

    payload = _mtp_payload()
    source = tmp_path / "original"
    _write_mtp_checkpoint(source, payload)
    selected = payload.copy()
    missing = selected.pop("mtp.fc.weight")
    save_file(selected, source / "model-00001-of-00001.safetensors", metadata={"format": "pt"})
    save_file({"mtp.fc.weight": missing}, source / "stale-unreferenced.safetensors", metadata={"format": "pt"})

    with pytest.raises(RuntimeError, match="does not match checkpoint index"):
        _capture_mtp_provenance_locally(monkeypatch, source)


@pytest.mark.parametrize("mutated_path", ["index", "shard"])
def test_capture_mtp_index_provenance_rejects_generation_mutation(monkeypatch, tmp_path, mutated_path):
    from safetensors import safe_open as real_safe_open
    from safetensors.torch import save_file

    from arctic_platform.model.implementations.moe import preserved_weights

    payload = _mtp_payload()
    source = tmp_path / "original"
    _write_mtp_checkpoint(source, payload)
    shard_path = source / "model-00001-of-00001.safetensors"
    replacement = tmp_path / "replacement.safetensors"
    save_file(
        {name: tensor + 1000 for name, tensor in payload.items()},
        replacement,
        metadata={"format": "pt"},
    )
    mutated = False

    def mutate_then_open(path, *args, **kwargs):
        nonlocal mutated
        if not mutated:
            mutated = True
            if mutated_path == "index":
                index_path = source / "model.safetensors.index.json"
                index_path.write_text(index_path.read_text() + "\n")
            else:
                replacement.replace(shard_path)
        return real_safe_open(path, *args, **kwargs)

    monkeypatch.setattr(preserved_weights, "safe_open", mutate_then_open)

    with pytest.raises(RuntimeError, match="changed|replaced|identity|generation"):
        _capture_mtp_provenance_locally(monkeypatch, source)
    assert mutated

def test_node_local_conversion_uses_checkpoint_callback_and_reuses_ready_cache(tmp_path):
    from arctic_platform.model.implementations.moe import conversion_cache

    source = tmp_path / "source"
    source.mkdir()
    destination = tmp_path / "cache" / "prime"
    converted = []

    def unexpected_bulk_call(*args):
        raise AssertionError("checkpoint conversion must not load the entire state dict")

    def convert_checkpoint(source_path, temporary_path):
        assert source_path == source
        assert temporary_path.parent == destination.parent
        assert not destination.exists()
        converted.append(temporary_path)
        _write_ready_cache(temporary_path)

    for _ in range(2):
        conversion_cache.ensure_node_local_conversion_cache(
            source,
            destination,
            unexpected_bulk_call,
            "HF",
            "PrimeRL",
            unexpected_bulk_call,
            unexpected_bulk_call,
            rank=0,
            local_rank=0,
            stream_convert_fn=convert_checkpoint,
        )

    assert len(converted) == 1
    assert not converted[0].exists()
    assert conversion_cache.conversion_cache_ready(destination)


@pytest.mark.parametrize("failure", ["exception", "missing-index", "missing-shard"])
def test_checkpoint_callback_failure_never_publishes_cache(tmp_path, failure):
    from arctic_platform.model.implementations.moe import conversion_cache

    source = tmp_path / "source"
    source.mkdir()
    destination = tmp_path / "cache" / "prime"

    def unexpected_bulk_call(*args):
        raise AssertionError("checkpoint callback must bypass bulk conversion")

    def convert_checkpoint(source_path, temporary_path):
        assert source_path == source
        temporary_path.mkdir()
        if failure == "exception":
            raise RuntimeError("injected checkpoint conversion failure")
        if failure == "missing-index":
            (temporary_path / "model.safetensors").write_bytes(b"partial")
        else:
            (temporary_path / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"weight": "missing.safetensors"}})
            )

    with pytest.raises(RuntimeError, match="conversion failure|complete checkpoint"):
        conversion_cache.ensure_node_local_conversion_cache(
            source,
            destination,
            unexpected_bulk_call,
            "HF",
            "PrimeRL",
            unexpected_bulk_call,
            unexpected_bulk_call,
            rank=0,
            local_rank=0,
            stream_convert_fn=convert_checkpoint,
        )

    assert not destination.exists()
    assert not list(destination.parent.glob("prime.tmp-*"))
