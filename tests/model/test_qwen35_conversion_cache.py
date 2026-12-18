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
import hashlib
import json
from pathlib import Path

import pytest


def _production_loading_failure_process(rank, rendezvous, source, results):
    from datetime import timedelta
    from types import SimpleNamespace

    import torch.distributed as dist

    from arctic_platform.model.implementations.qwen35 import model_builder as builder

    class Model:
        config = SimpleNamespace(tie_word_embeddings=False)

        def to_empty(self, *, device):
            pass

        def state_dict(self):
            return {"prime": None}

        def is_hf_state_dict(self, state):
            return "hf" in state

        def is_prime_state_dict(self, state):
            return "prime" in state

        def convert_to_prime(self, state):
            raise AssertionError("failed setup must not convert")

    def keys(path):
        if rank == 0:
            raise ValueError("checkpoint discovery failed in real writer")
        return ["hf"]

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=15))
    try:
        builder.PreTrainedModelPrimeRL = Model
        builder.load_state_dict_keys = keys
        builder.get_world = lambda: SimpleNamespace(rank=rank, local_rank=rank, is_master=rank == 0)
        config = SimpleNamespace(
            name=str(source),
            fsdp_cpu_offload=True,
            debug=SimpleNamespace(random_init=False),
            dequantize_checkpoint=False,
            weight_conversion_cache_dir=str(source / "cache"),
        )
        try:
            builder.load_dcp_from_hf(Model(), config, SimpleNamespace())
        except (ValueError, RuntimeError) as error:
            results.put((rank, type(error).__name__, str(error)))
        else:
            raise AssertionError("writer failure was not propagated")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("scope", ["shared", "node-local"])
def test_real_process_loaders_propagate_setup_failure_without_handwritten_markers(monkeypatch, tmp_path, scope):
    import multiprocessing

    monkeypatch.delenv("DSS_WEIGHT_CONVERSION_ATTEMPT_ID", raising=False)
    monkeypatch.setenv("DSS_WEIGHT_CONVERSION_CACHE_SCOPE", scope)
    context = multiprocessing.get_context("spawn")
    results = context.Queue()
    processes = [
        context.Process(
            target=_production_loading_failure_process,
            args=(rank, (tmp_path / "gloo").as_uri(), tmp_path, results),
        )
        for rank in range(2)
    ]
    try:
        for process in processes:
            process.start()
        received = sorted(results.get(timeout=30) for _ in processes)
        assert received[0][:2] == (0, "ValueError")
        assert received[1][:2] == (1, "RuntimeError")
        assert all("checkpoint discovery failed in real writer" in result[2] for result in received)
        for process in processes:
            process.join(timeout=10)
            assert process.exitcode == 0
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
        results.close()


def test_publication_restores_ready_cache_that_wins_before_stale_rename(monkeypatch, tmp_path):
    from arctic_platform.model.implementations.moe import conversion_cache as cache

    destination = tmp_path / "prime"
    destination.mkdir()
    (destination / "broken").touch()
    rename = cache._rename
    moved = []

    def racing_rename(source, target):
        if source == destination:
            (destination / "winner.safetensors").touch()
            (destination / "model.safetensors.index.json").write_text(
                json.dumps(dict(weight_map=dict(weight="winner.safetensors")))
            )
            moved.append(target)
        rename(source, target)

    def save(state, target):
        target.mkdir()
        (target / "candidate.safetensors").touch()
        (target / "model.safetensors.index.json").write_text(
            json.dumps(dict(weight_map=dict(weight="candidate.safetensors")))
        )

    monkeypatch.setattr(cache, "_rename", racing_rename)
    cache._write_conversion_cache(
        tmp_path, destination, lambda state: None, "HF", "Prime", lambda path: {}, save, rank=0, local_rank=0
    )
    assert moved
    assert cache.conversion_cache_ready(destination)
    assert (destination / "winner.safetensors").exists()
    assert not (destination / "candidate.safetensors").exists()


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("random_init", [False, True])
def test_production_load_without_conversion_never_touches_readonly_cache(monkeypatch, tmp_path, random_init, remote):
    from types import SimpleNamespace

    import torch.distributed as dist

    from arctic_platform.model.implementations.moe import conversion_cache as cache
    from arctic_platform.model.implementations.qwen35 import model_builder as builder

    class Model:
        config = SimpleNamespace(tie_word_embeddings=False)

        def to_empty(self, *, device):
            pass

        def state_dict(self):
            return {"prime": None}

        def is_hf_state_dict(self, state):
            return "hf" in state

        def is_prime_state_dict(self, state):
            return "prime" in state

        def init_buffers_post_meta(self):
            pass

    writes, warnings = [], []

    def denied(path, value):
        writes.append(path)
        raise PermissionError("read-only cache")

    monkeypatch.setenv("DSS_WEIGHT_CONVERSION_ATTEMPT_ID", "no-conversion")
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(dist, "barrier", lambda: None)
    monkeypatch.setattr(cache, "_write_cache_marker", denied)
    monkeypatch.setattr(cache.logger, "warning", lambda *args, **kwargs: warnings.append(args))
    monkeypatch.setattr(builder, "PreTrainedModelPrimeRL", Model)
    monkeypatch.setattr(builder, "load_state_dict_keys", lambda path: ["prime"])
    monkeypatch.setattr(builder, "dcp_load", lambda *args, **kwargs: None)
    monkeypatch.setattr(builder, "HuggingFaceStorageReader", lambda **kwargs: None)
    monkeypatch.setattr(builder, "_random_init_deterministic", lambda *args: None)
    monkeypatch.setattr(builder, "_move_buffers_to_cuda", lambda *args: None)
    downloads = []

    def download(**kwargs):
        assert remote
        assert kwargs == {
            "repo_id": "Qwen/test-checkpoint",
            "repo_type": "model",
            "allow_patterns": ["*.safetensors", "*.safetensors.index.json"],
        }
        downloads.append(kwargs)
        return str(tmp_path)

    monkeypatch.setattr(builder, "snapshot_download", download)
    config = SimpleNamespace(
        name="Qwen/test-checkpoint" if remote else str(tmp_path),
        fsdp_cpu_offload=True,
        debug=SimpleNamespace(random_init=random_init),
        weight_conversion_cache_dir=str(tmp_path / "read-only"),
    )
    builder.load_dcp_from_hf(Model(), config, SimpleNamespace())
    assert writes == []
    assert len(downloads) == int(remote and not random_init)
    assert len(warnings) <= 1
    assert not (tmp_path / "read-only").exists()


@pytest.mark.parametrize("race", [False, True])
def test_conversion_publication_recovers_incomplete_destination_and_concurrent_winner(monkeypatch, tmp_path, race):
    import errno

    from arctic_platform.model.implementations.moe import conversion_cache as cache

    destination = tmp_path / "prime"
    destination.mkdir()
    (destination / "old-shard.safetensors").touch()
    native_replace = cache._replace
    raced = []

    def ready(path, name):
        path.mkdir(exist_ok=True)
        (path / name).touch()
        (path / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=dict(weight=name))))

    def replace(source, target):
        if race and target == destination and not raced:
            raced.append(True)
            ready(destination, "winner.safetensors")
            raise OSError(errno.ENOTEMPTY, "concurrent publisher")
        return native_replace(source, target)

    monkeypatch.setattr(cache, "_replace", replace)
    cache._write_conversion_cache(
        tmp_path,
        destination,
        lambda state: None,
        "HF",
        "Prime",
        lambda path: {},
        lambda state, target: ready(target, "candidate.safetensors"),
        rank=0,
        local_rank=0,
    )
    assert cache.conversion_cache_ready(destination)
    assert (destination / ("winner.safetensors" if race else "candidate.safetensors")).exists()
    assert list(tmp_path.glob("prime.stale-*")) == []
    assert list(tmp_path.glob("prime.tmp-*")) == []


@pytest.mark.parametrize("marker", ["failed", "in-progress", "preparation"])
def test_reused_attempt_waiter_ignores_baseline_generations_before_late_writer(monkeypatch, tmp_path, marker):
    from arctic_platform.model.implementations.moe import conversion_cache as cache

    destination = tmp_path / "prime"
    monkeypatch.setenv("DSS_WEIGHT_CONVERSION_ATTEMPT_ID", "reused")
    monkeypatch.setenv("DSS_WEIGHT_CONVERSION_CACHE_DIR", str(tmp_path))
    marker_path = (
        cache._preparation_marker_path("reused").with_suffix(".failed")
        if marker == "preparation"
        else tmp_path / f"prime.{marker}"
    )
    cache._write_cache_marker(marker_path, dict(attempt_id="reused", writer_id="old", heartbeat=0, error="stale"))
    clock = [0]
    monkeypatch.setattr(cache, "_monotonic", lambda: clock[0])

    def sleep(delay):
        clock[0] += delay
        if clock[0] == 35:
            cache._write_cache_marker(
                tmp_path / "prime.in-progress", dict(attempt_id="reused", writer_id="new", heartbeat=0)
            )
        if clock[0] == 36:
            destination.mkdir()
            (destination / "weights.safetensors").touch()
            (destination / "model.safetensors.index.json").write_text(
                json.dumps(dict(weight_map=dict(weight="weights.safetensors")))
            )

    monkeypatch.setattr(cache, "_sleep", sleep)
    cache.wait_for_conversion_cache(
        destination,
        timeout=60,
        poll_interval=1,
        writer_idle_timeout=2,
        writer_start_timeout=60,
        attempt_id="reused",
    )
    assert clock[0] == 36


@pytest.mark.parametrize("stale_progress", [False, True])
def test_local_nonzero_rank_can_start_retry_with_reused_failure_id(monkeypatch, tmp_path, stale_progress):
    from arctic_platform.model.implementations.moe import conversion_cache as cache

    destination = tmp_path / "prime"
    cache._write_cache_marker(tmp_path / "prime.failed", dict(attempt_id="reused", writer_id="old", error="old"))
    if stale_progress:
        cache._write_cache_marker(
            tmp_path / "prime.in-progress", dict(attempt_id="reused", writer_id="old", heartbeat=0)
        )

    def save(state, target):
        target.mkdir()
        (target / "weights.safetensors").touch()
        (target / "model.safetensors.index.json").write_text(
            json.dumps(dict(weight_map=dict(weight="weights.safetensors")))
        )

    cache.ensure_node_local_conversion_cache(
        tmp_path,
        destination,
        lambda state: None,
        "HF",
        "Prime",
        lambda path: {},
        save,
        rank=1,
        local_rank=1,
        attempt_id="reused",
        node_local=True,
    )
    assert cache.conversion_cache_ready(destination)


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
    assert sorted(leftovers) == ["prime.failed"]
    assert "disk full" in (cache_path.parent / "prime.failed").read_text()


def test_forced_node_local_ready_sibling_does_not_write_or_lock(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from arctic_platform.model.implementations.moe import conversion_cache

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
    monkeypatch.setattr(conversion_cache, "_flock", unexpected_call)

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

    def download(*, repo_id, repo_type, allow_patterns):
        assert remote, "Local checkpoint must not call the Hub"
        assert repo_id == config.name and repo_type == "model"
        assert allow_patterns == ["*.safetensors", "*.safetensors.index.json"]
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
    monkeypatch.setattr(model_builder, "conversion_cache_attempt_id", lambda *, shared: ("capture-attempt", True))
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
            "attempt_id": "capture-attempt",
            "node_local": cache_scope == "node-local",
            "fresh_attempt": True,
            "preparation_root": Path(config.weight_conversion_cache_dir),
        }
        events.append(("convert_cache", source, destination))
        cache_written = True

    monkeypatch.setattr(model_builder, "conversion_cache_ready", cache_ready)
    monkeypatch.setattr(model_builder, "ensure_node_local_conversion_cache", convert_cache)
    monkeypatch.setattr(model_builder, "_write_conversion_cache", convert_cache)
    monkeypatch.setattr(model_builder, "get_world", lambda: SimpleNamespace(is_master=True, rank=0, local_rank=0))
    monkeypatch.setattr(model_builder, "HuggingFaceStorageReader", lambda path: ("reader", Path(path)))
    monkeypatch.setattr(
        model_builder,
        "dcp_load",
        lambda state_dict, *, storage_reader: events.append(("dcp_load", storage_reader)),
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
    generator = mtp_weights.finish_preserved_weight_export(preserved, description="Qwen MTP")
    assert next(generator)[0] == "mtp.weight"
    generator.close()
    assert len(messages) == 1
    assert "GeneratorExit" in messages[-1]
    rank[0] = 1
    with pytest.raises(RuntimeError, match="GeneratorExit"):
        list(mtp_weights.finish_preserved_weight_export(preserved, description="Qwen MTP"))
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


@pytest.mark.parametrize("callback_name", ["convert_checkpoint_fn", "stream_convert_fn"])
def test_node_local_conversion_uses_checkpoint_callback_and_reuses_ready_cache(tmp_path, callback_name):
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
            **{callback_name: convert_checkpoint},
        )

    assert len(converted) == 1
    assert not converted[0].exists()
    assert conversion_cache.conversion_cache_ready(destination)


@pytest.mark.parametrize("failure", ["exception", "missing-index", "missing-shard"])
@pytest.mark.parametrize("callback_name", ["convert_checkpoint_fn", "stream_convert_fn"])
def test_checkpoint_callback_failure_never_publishes_cache(tmp_path, failure, callback_name):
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
            **{callback_name: convert_checkpoint},
        )

    assert not destination.exists()
    assert not list(destination.parent.glob("prime.tmp-*"))


def test_conversion_cache_retry_allows_late_writer_and_clock_skew(monkeypatch, tmp_path):
    from arctic_platform.model.implementations.moe import conversion_cache

    cache = tmp_path / "prime"
    conversion_cache._write_cache_marker(cache.with_name("prime.failed"), dict(attempt_id="old", error="stale"))
    conversion_cache._write_cache_marker(cache.with_name("prime.in-progress"), dict(attempt_id="old", heartbeat=0))
    clock = [0.0]
    monkeypatch.setattr(conversion_cache, "_monotonic", lambda: clock[0])
    monkeypatch.setattr(conversion_cache, "_flock", lambda *args: pytest.fail("must not probe shared flock"))
    monkeypatch.setattr(conversion_cache, "conversion_cache_ready", lambda path: clock[0] >= 36)

    def sleep(delay):
        clock[0] += delay
        if clock[0] == 35:
            conversion_cache._write_cache_marker(
                cache.with_name("prime.in-progress"), dict(attempt_id="retry", heartbeat=0)
            )

    monkeypatch.setattr(conversion_cache, "_sleep", sleep)
    conversion_cache.wait_for_conversion_cache(cache, timeout=60, poll_interval=1, attempt_id="retry")
    assert clock[0] == 36


def test_conversion_cache_detects_killed_writer_from_heartbeat(monkeypatch, tmp_path):
    from arctic_platform.model.implementations.moe import conversion_cache

    cache = tmp_path / "prime"
    conversion_cache._write_cache_marker(cache.with_name("prime.in-progress"), dict(attempt_id="killed", heartbeat=0))
    clock = [0.0]
    monkeypatch.setattr(conversion_cache, "_monotonic", lambda: clock[0])
    monkeypatch.setattr(conversion_cache, "_sleep", lambda delay: clock.__setitem__(0, clock[0] + delay))
    with pytest.raises(RuntimeError, match="writer stopped heartbeating"):
        conversion_cache.wait_for_conversion_cache(
            cache, timeout=3600, writer_idle_timeout=2, attempt_id="killed", fresh_attempt=True
        )
    assert clock[0] == 2


def test_conversion_cache_local_failure_is_not_repeated_by_waiting_rank(monkeypatch, tmp_path):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from arctic_platform.model.implementations.moe import conversion_cache

    monkeypatch.delenv("DSS_WEIGHT_CONVERSION_ATTEMPT_ID", raising=False)
    cache = tmp_path / "prime"
    entered, release, waiting = threading.Event(), threading.Event(), threading.Event()
    calls = []
    native_flock = conversion_cache._flock

    def flock(fd, operation):
        if operation == conversion_cache.fcntl.LOCK_EX and entered.is_set():
            waiting.set()
        return native_flock(fd, operation)

    def fail(*args, **kwargs):
        calls.append(1)
        entered.set()
        assert release.wait(3)
        raise ValueError("conversion failed \ud800")

    monkeypatch.setattr(conversion_cache, "_flock", flock)
    monkeypatch.setattr(conversion_cache, "_write_conversion_cache", fail)
    args = (tmp_path, cache, lambda state: None, "HF", "PrimeRL", lambda path: {}, lambda *args: None)
    with ThreadPoolExecutor(max_workers=2) as pool:
        writer = pool.submit(conversion_cache.ensure_node_local_conversion_cache, *args, rank=0, local_rank=0)
        assert entered.wait(3)
        reader = pool.submit(conversion_cache.ensure_node_local_conversion_cache, *args, rank=1, local_rank=1)
        assert waiting.wait(3)
        release.set()
        with pytest.raises(ValueError, match="conversion failed"):
            writer.result(timeout=3)
        with pytest.raises(RuntimeError, match="writer failed"):
            reader.result(timeout=3)
    assert calls == [1]


@pytest.mark.parametrize("scope", ["node-local", "shared"])
def test_conversion_cache_late_rank_sees_current_attempt_failure(monkeypatch, tmp_path, scope):
    from arctic_platform.model.implementations.moe import conversion_cache

    monkeypatch.setenv("DSS_WEIGHT_CONVERSION_ATTEMPT_ID", "launch")
    calls = []

    def fail(*args, **kwargs):
        calls.append(1)
        raise KeyboardInterrupt("injected interrupt")

    monkeypatch.setattr(conversion_cache, "_write_conversion_cache", fail)
    cache = tmp_path / "prime"
    args = (tmp_path, cache, lambda state: None, "HF", "PrimeRL", lambda path: {}, lambda *args: None)
    with pytest.raises(KeyboardInterrupt, match="injected interrupt"):
        conversion_cache.ensure_node_local_conversion_cache(*args, rank=0, local_rank=0)
    with pytest.raises(RuntimeError, match="writer failed.*injected interrupt"):
        if scope == "shared":
            conversion_cache.wait_for_conversion_cache(cache, timeout=0, fresh_attempt=True)
        else:
            conversion_cache.ensure_node_local_conversion_cache(*args, rank=1, local_rank=1, fresh_attempt=True)
    assert calls == [1]


def test_conversion_cache_real_heartbeat_recovers_while_waiter_observes_progress(monkeypatch, tmp_path):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from arctic_platform.model.implementations.moe import conversion_cache

    cache = tmp_path / "prime"
    writer_started, reader_started, recovered = threading.Event(), threading.Event(), threading.Event()
    original_write = conversion_cache._write_cache_marker
    original_read = conversion_cache._read_cache_marker
    heartbeats, observed = [], []

    def marker(path, value):
        if path.name.endswith(".in-progress"):
            heartbeats.append(value["heartbeat"])
            if value["heartbeat"] == 1:
                raise OSError("transient shared filesystem error")
        original_write(path, value)

    def read(path):
        value = original_read(path)
        if threading.current_thread().name.startswith("cache-reader") and value.get("heartbeat", 0) >= 2:
            observed.append(value["heartbeat"])
            recovered.set()
        return value

    def convert(source, destination):
        writer_started.set()
        assert reader_started.wait(3)
        assert recovered.wait(3), "waiter must observe real heartbeat progress after the failed write"
        _write_ready_cache(destination)

    def wait():
        reader_started.set()
        conversion_cache.wait_for_conversion_cache(
            cache, timeout=3, poll_interval=0.005, writer_idle_timeout=1, attempt_id="heartbeat-retry"
        )

    monkeypatch.setattr(conversion_cache, "_CACHE_HEARTBEAT_INTERVAL", 0.02)
    monkeypatch.setattr(conversion_cache, "_write_cache_marker", marker)
    monkeypatch.setattr(conversion_cache, "_read_cache_marker", read)
    with (
        ThreadPoolExecutor(max_workers=1) as writer_pool,
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="cache-reader") as reader_pool,
    ):
        writer = writer_pool.submit(
            conversion_cache.ensure_node_local_conversion_cache,
            tmp_path,
            cache,
            lambda state: None,
            "HF",
            "PrimeRL",
            lambda path: {},
            lambda *args: None,
            rank=0,
            local_rank=0,
            stream_convert_fn=convert,
            attempt_id="heartbeat-retry",
        )
        assert writer_started.wait(3)
        reader = reader_pool.submit(wait)
        writer.result(timeout=5)
        reader.result(timeout=5)
    assert heartbeats[:3] == [0, 1, 2]
    assert len(observed) > 0
    assert conversion_cache.conversion_cache_ready(cache)
    assert not cache.with_name("prime.in-progress").exists()


@pytest.mark.parametrize("phase", ["lock", "first-marker"])
def test_conversion_cache_setup_failure_reaches_waiter_without_progress(monkeypatch, tmp_path, phase):
    from arctic_platform.model.implementations.moe import conversion_cache

    cache = tmp_path / "prime"

    if phase == "lock":

        def fail(*args):
            raise OSError("writer setup failed")

        monkeypatch.setattr(conversion_cache, "_flock", fail)
    else:
        original = conversion_cache._write_cache_marker

        def marker(path, value):
            if path.name.endswith(".in-progress"):
                raise OSError("writer setup failed")
            original(path, value)

        monkeypatch.setattr(conversion_cache, "_write_cache_marker", marker)
    with pytest.raises(OSError, match="writer setup failed"):
        conversion_cache.ensure_node_local_conversion_cache(
            tmp_path,
            cache,
            lambda state: None,
            "HF",
            "PrimeRL",
            lambda path: {},
            lambda *args: None,
            rank=0,
            local_rank=0,
            attempt_id="setup-failure",
        )
    assert not cache.with_name("prime.in-progress").exists()
    with pytest.raises(RuntimeError, match="writer failed.*writer setup failed"):
        conversion_cache.wait_for_conversion_cache(cache, timeout=0, attempt_id="setup-failure", fresh_attempt=True)


def test_conversion_cache_preserves_other_writer_temporary_files_without_coherent_lock(monkeypatch, tmp_path):
    from arctic_platform.model.implementations.moe import conversion_cache

    cache = tmp_path / "prime"
    other = cache.with_name("prime.tmp-rank0-pid123")
    other.mkdir()
    (other / "live-shard").write_bytes(b"other node is still writing")
    failed = cache.with_name("prime.failed")
    conversion_cache._write_cache_marker(failed, dict(attempt_id="other-attempt", error="other failure"))
    monkeypatch.setenv("DSS_WEIGHT_CONVERSION_CACHE_SCOPE", "shared")
    monkeypatch.setattr(conversion_cache, "_flock", lambda *args: None)

    def convert(source, destination):
        assert destination != other
        assert (other / "live-shard").read_bytes() == b"other node is still writing"
        _write_ready_cache(destination)

    conversion_cache.ensure_node_local_conversion_cache(
        tmp_path,
        cache,
        lambda state: None,
        "HF",
        "PrimeRL",
        lambda path: {},
        lambda *args: None,
        rank=0,
        local_rank=0,
        stream_convert_fn=convert,
        attempt_id="this-attempt",
    )
    assert (other / "live-shard").read_bytes() == b"other node is still writing"
    assert not failed.exists()
    assert conversion_cache.conversion_cache_ready(cache)


def test_shared_conversion_sweeps_durable_failed_workspace_during_conversion(monkeypatch, tmp_path):
    import time

    from arctic_platform.model.implementations.moe import conversion_cache as cache

    destination = tmp_path / "prime"
    orphan = destination.with_name("prime.tmp-rank0-pid123-old")
    orphan.mkdir()
    owner = orphan.with_name(f"{orphan.name}.owner")
    cache._write_cache_marker(owner, dict(host="another-node", pid=123, state="failed"))
    monkeypatch.setattr(cache, "_ABANDONED_CACHE_AGE", 0.02)
    monkeypatch.setattr(cache, "_CACHE_HEARTBEAT_INTERVAL", 0.01)

    def convert(source, output):
        deadline = time.monotonic() + 2
        while orphan.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not orphan.exists(), "shared cleanup did not reclaim a recorded failure"
        assert not owner.exists()
        _write_ready_cache(output)

    cache.ensure_node_local_conversion_cache(
        tmp_path,
        destination,
        lambda state: None,
        "HF",
        "PrimeRL",
        lambda path: {},
        lambda *args: None,
        rank=0,
        local_rank=0,
        stream_convert_fn=convert,
        node_local=False,
    )
    assert cache.conversion_cache_ready(destination)


def test_conversion_marker_write_failure_removes_only_its_own_temporary_file(monkeypatch, tmp_path):
    from arctic_platform.model.implementations.moe import conversion_cache

    other = tmp_path / "prime.in-progress.other.tmp"
    other.write_bytes(b"another writer")

    def fail(*args):
        raise OSError("marker rename failed")

    monkeypatch.setattr(conversion_cache, "_replace", fail)
    with pytest.raises(OSError, match="marker rename failed"):
        conversion_cache._write_cache_marker(tmp_path / "prime.in-progress", dict(attempt_id="this-attempt"))
    assert list(tmp_path.iterdir()) == [other]


@pytest.mark.parametrize("same_attempt", [False, True])
def test_shared_conversion_retries_without_filesystem_lock_support(monkeypatch, tmp_path, same_attempt):
    import errno

    from arctic_platform.model.implementations.moe import conversion_cache

    destination = tmp_path / "prime"
    conversion_cache._write_cache_marker(
        destination.with_name("prime.failed"),
        dict(attempt_id="retry" if same_attempt else "old", error="previous failure"),
    )

    def unsupported(*args):
        raise OSError(errno.ENOLCK, "shared filesystem has no flock")

    monkeypatch.setattr(conversion_cache, "_flock", unsupported)
    conversion_cache.ensure_node_local_conversion_cache(
        tmp_path,
        destination,
        lambda state: None,
        "HF",
        "Prime",
        lambda path: {},
        lambda *args: None,
        rank=0,
        local_rank=0,
        attempt_id="retry",
        node_local=False,
        stream_convert_fn=lambda source, target: _write_ready_cache(target),
    )
    assert conversion_cache.conversion_cache_ready(destination)
    assert not destination.with_name("prime.failed").exists()


def test_shared_waiter_observes_failure_before_first_progress_marker(monkeypatch, tmp_path):
    from arctic_platform.model.implementations.moe import conversion_cache

    native = conversion_cache._write_cache_marker

    def marker(path, value):
        if path.name.endswith(".in-progress"):
            raise OSError("startup marker failed")
        native(path, value)

    monkeypatch.setattr(conversion_cache, "_write_cache_marker", marker)
    destination = tmp_path / "prime"
    with pytest.raises(OSError, match="startup marker failed"):
        conversion_cache.ensure_node_local_conversion_cache(
            tmp_path,
            destination,
            lambda state: None,
            "HF",
            "Prime",
            lambda path: {},
            lambda *args: None,
            rank=0,
            local_rank=0,
            attempt_id="setup",
            node_local=False,
        )
    with pytest.raises(RuntimeError, match="writer failed.*startup marker failed"):
        conversion_cache.wait_for_conversion_cache(destination, timeout=0, attempt_id="setup", fresh_attempt=True)


@pytest.mark.parametrize("distributed", [None, False, True])
def test_preparation_decorator_requires_explicit_collective_opt_in(monkeypatch, tmp_path, distributed):
    from types import SimpleNamespace

    import torch.distributed as dist

    from arctic_platform.model.implementations.moe import conversion_cache as cache

    monkeypatch.delenv("DSS_WEIGHT_CONVERSION_ATTEMPT_ID", raising=False)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    broadcasts = []
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "broadcast_object_list", lambda values, src: broadcasts.append((values[:], src)))

    def prepare(config, rank):
        return cache._ACTIVE_ATTEMPT.get()

    options = {} if distributed is None else {"distributed": distributed}
    decorated = cache.record_conversion_preparation_failure(heartbeat=False, **options)(prepare)
    attempt, fresh = decorated(SimpleNamespace(weight_conversion_cache_dir=tmp_path), rank=0)
    if distributed is True:
        assert broadcasts == [([attempt], 0)]
        assert attempt and fresh
    else:
        assert broadcasts == []
        assert (attempt, fresh) == (None, False)
    assert cache._ACTIVE_ATTEMPT.get() is None
    assert list(tmp_path.iterdir()) == []


def test_pre_cache_preparation_failure_reaches_shared_waiters(monkeypatch, tmp_path):
    from arctic_platform.model.implementations.moe import conversion_cache

    monkeypatch.setenv("DSS_WEIGHT_CONVERSION_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("DSS_WEIGHT_CONVERSION_ATTEMPT_ID", "source-failure")

    @conversion_cache.record_conversion_preparation_failure
    def prepare(*, rank):
        raise RuntimeError("checkpoint discovery failed")

    with pytest.raises(RuntimeError, match="checkpoint discovery failed"):
        prepare(rank=0)
    with pytest.raises(RuntimeError, match="Weight preparation writer failed.*checkpoint discovery failed"):
        conversion_cache.wait_for_conversion_cache(
            tmp_path / "prime", timeout=0, attempt_id="source-failure", fresh_attempt=True
        )


def test_shared_waiter_bounds_writer_death_before_startup(monkeypatch, tmp_path):
    from arctic_platform.model.implementations.moe import conversion_cache

    clock = [0.0]
    monkeypatch.setattr(conversion_cache, "_monotonic", lambda: clock[0])
    monkeypatch.setattr(conversion_cache, "_sleep", lambda delay: clock.__setitem__(0, clock[0] + delay))
    with pytest.raises(TimeoutError, match="startup progress within 40"):
        conversion_cache.wait_for_conversion_cache(
            tmp_path / "prime",
            timeout=3600,
            writer_start_timeout=40,
            poll_interval=1,
            attempt_id="killed-before-start",
        )
    assert clock[0] == 40


def test_cleanup_preserves_live_workspace_and_removes_only_abandoned_workspaces(monkeypatch, tmp_path):
    import os

    from arctic_platform.model.implementations.moe import conversion_cache

    destination = tmp_path / "prime"
    old, live, recent = [tmp_path / f"prime.tmp-rank0-pid123-{name}" for name in ("old", "live", "recent")]
    for directory in (old, live, recent):
        directory.mkdir()
    conversion_cache._write_cache_marker(
        old.with_name(f"{old.name}.owner"), dict(host="remote", pid=123, state="failed")
    )
    owner = live.with_name(f"{live.name}.owner")
    conversion_cache._write_cache_marker(owner, dict(host="remote", pid=124))
    conversion_cache._cleanup_abandoned_conversion_workspaces(destination)
    assert not old.exists()
    os.utime(owner, ns=(1, 1))
    (recent / "new-shard").touch()
    conversion_cache._cleanup_abandoned_conversion_workspaces(destination)
    assert not old.exists()
    assert live.exists()
    assert recent.exists()


@pytest.mark.parametrize("family", ["qwen35", "glm52"])
@pytest.mark.parametrize("scope", ["shared", "node-local"])
def test_production_loading_propagates_fresh_attempt_and_early_failure(monkeypatch, tmp_path, family, scope):
    import importlib
    from types import SimpleNamespace

    import torch.distributed as dist

    from arctic_platform.model.implementations.moe import conversion_cache as cache

    builder = importlib.import_module(f"arctic_platform.model.implementations.{family}.model_builder")

    class Model:
        config = SimpleNamespace(tie_word_embeddings=False)

        def to_empty(self, *, device):
            return self

        def state_dict(self):
            return {"prime": None}

        def is_hf_state_dict(self, state):
            return "hf" in state

        def is_prime_state_dict(self, state):
            return "prime" in state

        def convert_to_prime(self, state):
            return state

        def stream_convert_to_prime(self, source, destination):
            events.append(("conversion", rank[0]))
            raise OSError("local conversion failed")

    rank, tokens, events = [0], [], []
    monkeypatch.delenv("DSS_WEIGHT_CONVERSION_ATTEMPT_ID", raising=False)
    monkeypatch.setenv("DSS_WEIGHT_CONVERSION_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda: rank[0])

    def broadcast(message, src):
        events.append(("broadcast", rank[0]))
        if rank[0] == 0:
            tokens.append(message[0])
        else:
            message[0] = tokens[0]

    def keys(path):
        events.append(("keys", rank[0]))
        if rank[0] == 0:
            raise ValueError("checkpoint discovery failed")
        return ["hf"]

    monkeypatch.setattr(dist, "broadcast_object_list", broadcast)
    monkeypatch.setattr(dist, "barrier", lambda: None)
    monkeypatch.setattr(builder, "PreTrainedModelPrimeRL", Model)
    monkeypatch.setattr(builder, "load_state_dict_keys", keys)
    monkeypatch.setattr(
        builder,
        "get_world",
        lambda: SimpleNamespace(rank=rank[0], local_rank=rank[0], is_master=rank[0] == 0),
    )
    monkeypatch.setattr(builder, "resolve_conversion_cache_path", lambda *args: tmp_path / "prime")
    monkeypatch.setattr(builder, "conversion_cache_is_node_local", lambda path: scope == "node-local")
    config = SimpleNamespace(
        name=str(tmp_path),
        fsdp_cpu_offload=True,
        debug=SimpleNamespace(random_init=False),
        dequantize_checkpoint=False,
        weight_conversion_cache_dir=str(tmp_path),
    )
    with pytest.raises(ValueError, match="checkpoint discovery failed"):
        builder.load_dcp_from_hf(Model(), config, SimpleNamespace())
    assert events[:2] == [("broadcast", 0), ("keys", 0)]
    assert cache._ACTIVE_ATTEMPT.get() is None
    rank[0] = 1
    with pytest.raises(RuntimeError, match="Weight preparation writer failed.*checkpoint discovery failed"):
        builder.load_dcp_from_hf(Model(), config, SimpleNamespace())
    assert ("conversion", 1) not in events
    assert tokens and len([event for event in events if event[0] == "broadcast"]) == 2
    assert cache._ACTIVE_ATTEMPT.get() is None


def test_abandoned_conversion_sweep_removes_stale_owner_and_destination_artifacts(tmp_path):
    import os
    import time

    from arctic_platform.model.implementations.moe import conversion_cache as cache

    destination = tmp_path / "prime"
    old = tmp_path / "prime.tmp-rank0-pid123-old"
    old.mkdir()
    owner = old.with_name(f"{old.name}.owner")
    owner.touch()
    orphan = tmp_path / "prime.tmp-rank0-pid123-orphan.owner"
    orphan.touch()
    stale = tmp_path / "prime.stale-old"
    stale.mkdir()
    recent = tmp_path / "prime.stale-recent"
    recent.mkdir()
    timestamp = time.time() - 61
    for artifact in (owner, orphan, stale):
        os.utime(artifact, (timestamp, timestamp))
    cache._cleanup_abandoned_conversion_workspaces(destination, node_local=True)
    assert not old.exists()
    assert not owner.exists()
    assert not orphan.exists()
    assert not stale.exists()
    assert not recent.exists()


@pytest.mark.parametrize("live", [False, True])
def test_preparation_heartbeat_covers_slow_setup_and_detects_dead_setup(monkeypatch, tmp_path, live):
    from arctic_platform.model.implementations.moe import conversion_cache as cache

    marker = cache._preparation_marker_path("launch", tmp_path).with_suffix(".in-progress")
    destination = tmp_path / "prime"
    clock = [0]
    monkeypatch.setattr(cache, "_monotonic", lambda: clock[0])

    def sleep(delay):
        clock[0] += delay
        if clock[0] == 1 or live:
            cache._write_cache_marker(marker, dict(attempt_id="launch", heartbeat=clock[0]))
        if live and clock[0] == 6:
            destination.mkdir()
            (destination / "weights.safetensors").touch()
            (destination / "model.safetensors.index.json").write_text(
                json.dumps(dict(weight_map=dict(weight="weights.safetensors")))
            )

    monkeypatch.setattr(cache, "_sleep", sleep)
    arguments = dict(
        timeout=10,
        poll_interval=1,
        writer_idle_timeout=2,
        writer_start_timeout=2,
        attempt_id="launch",
        preparation_root=tmp_path,
    )
    if live:
        cache.wait_for_conversion_cache(destination, **arguments)
        assert clock[0] == 6
    else:
        with pytest.raises(RuntimeError, match="writer stopped heartbeating"):
            cache.wait_for_conversion_cache(destination, **arguments)
        assert clock[0] == 3


def test_preparation_failure_does_not_wait_for_blocked_heartbeat(monkeypatch, tmp_path):
    import threading
    from types import SimpleNamespace

    from arctic_platform.model.implementations.moe import conversion_cache as cache

    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    native = cache._write_cache_marker
    monkeypatch.setenv("DSS_WEIGHT_CONVERSION_ATTEMPT_ID", "launch")
    monkeypatch.setattr(cache, "_CACHE_HEARTBEAT_JOIN_TIMEOUT", 0.01)

    def write(path, value):
        if path.name.endswith(".in-progress"):
            entered.set()
            assert release.wait(5)
            finished.set()
        else:
            native(path, value)

    monkeypatch.setattr(cache, "_write_cache_marker", write)

    @cache.record_conversion_preparation_failure
    def prepare(config, rank):
        assert entered.wait(5)
        raise ValueError("original setup failure")

    try:
        with pytest.raises(ValueError, match="original setup failure"):
            prepare(SimpleNamespace(weight_conversion_cache_dir=tmp_path), rank=0)
        failure = cache._read_cache_marker(cache._preparation_marker_path("launch", tmp_path).with_suffix(".failed"))
        assert failure["error"] == "original setup failure"
        assert cache._ACTIVE_ATTEMPT.get() is None
    finally:
        release.set()
        assert finished.wait(5)


@pytest.mark.parametrize("family", ["qwen35", "glm52"])
def test_successful_production_load_ignores_preparation_marker_cleanup_error(monkeypatch, tmp_path, family):
    import importlib
    from types import SimpleNamespace

    import torch.distributed as dist

    from arctic_platform.model.implementations.moe import conversion_cache as cache

    builder = importlib.import_module(f"arctic_platform.model.implementations.{family}.model_builder")
    loaded, removed = [], []
    native_unlink = cache._remove_cache_marker
    monkeypatch.setenv("DSS_WEIGHT_CONVERSION_ATTEMPT_ID", "cleanup-error")
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(dist, "barrier", lambda: None)

    class Model:
        config = SimpleNamespace(tie_word_embeddings=False)

        def to_empty(self, *, device):
            return self

        def state_dict(self):
            return {}

    def unlink(path, *args, **kwargs):
        if path.name.startswith(".preparation-") and path.suffix == ".failed":
            removed.append(path)
            raise PermissionError("marker cleanup denied")
        return native_unlink(path, *args, **kwargs)

    monkeypatch.setattr(cache, "_remove_cache_marker", unlink)
    monkeypatch.setattr(builder, "fix_model_post_empty", lambda model: None)
    monkeypatch.setattr(builder, "_move_buffers_to_cuda", lambda *args: None)
    monkeypatch.setattr(builder, "dcp_load", lambda state, *, storage_reader: loaded.append(storage_reader.path))
    config = SimpleNamespace(
        name=str(tmp_path),
        fsdp_cpu_offload=True,
        debug=SimpleNamespace(random_init=False),
        weight_conversion_cache_dir=str(tmp_path),
    )
    builder.load_dcp_from_hf(Model(), config, None)
    assert len(loaded) == 1
    assert removed == []
    assert not cache._preparation_marker_path("cleanup-error", tmp_path).with_suffix(".failed").exists()
    assert cache._ACTIVE_ATTEMPT.get() is None


@pytest.mark.parametrize("fresh", [False, True])
def test_sibling_preparation_failure_is_visible_outside_writer_cwd(monkeypatch, tmp_path, fresh):
    from types import SimpleNamespace

    from arctic_platform.model.implementations.moe import conversion_cache as cache

    source, cwd = tmp_path / "source", tmp_path / "cwd"
    source.mkdir()
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.setenv("DSS_WEIGHT_CONVERSION_ATTEMPT_ID", "sibling-launch")
    config = SimpleNamespace(name=str(source), weight_conversion_cache_dir="")

    @cache.record_conversion_preparation_failure
    def prepare(config, rank):
        raise ValueError("source discovery failed")

    with pytest.raises(ValueError, match="source discovery failed"):
        prepare(config, rank=0)
    root = cache.conversion_preparation_root(config, source)
    assert root == source
    assert len(list(source.glob(".preparation-*.failed"))) == 1
    assert list(cwd.iterdir()) == []
    error = RuntimeError if fresh else TimeoutError
    with pytest.raises(error, match="source discovery failed"):
        cache.wait_for_conversion_cache(
            source / "prime", timeout=0, attempt_id="sibling-launch", fresh_attempt=fresh, preparation_root=root
        )


def test_shared_workspace_cleanup_requires_durable_failure_not_silence(monkeypatch, tmp_path):
    import os

    from arctic_platform.model.implementations.moe import conversion_cache as cache

    destination = tmp_path / "prime"
    live = tmp_path / "prime.tmp-rank0-pid123-live"
    dead = tmp_path / "prime.tmp-rank1-pid124"
    live.mkdir()
    dead.mkdir()
    owner = live.with_name(f"{live.name}.owner")
    cache._write_cache_marker(owner, dict(host="other-node", pid=123, heartbeat=0))
    os.utime(owner, ns=(1, 1))
    cache._write_cache_marker(dead.with_name(f"{dead.name}.owner"), dict(host="remote", pid=124, state="failed"))
    cache._cleanup_abandoned_conversion_workspaces(destination)
    assert live.exists() and not dead.exists()
    cache._write_cache_marker(owner, dict(host="other-node", pid=123, heartbeat=1))
    os.utime(owner, ns=(1, 1))
    cache._cleanup_abandoned_conversion_workspaces(destination)
    assert live.exists()
    assert not dead.exists()


def test_node_local_locked_retry_reclaims_old_format_workspace_immediately(tmp_path):
    from arctic_platform.model.implementations.moe import conversion_cache as cache

    destination = tmp_path / "prime"
    workspace = tmp_path / "prime.tmp-rank0-pid123"
    workspace.mkdir()
    (workspace / "partial-shard").touch()
    with cache._conversion_writer_lock(tmp_path / ".prime.lock", node_local=True):
        cache._cleanup_abandoned_conversion_workspaces(destination, node_local=True)
    assert not workspace.exists()


def _failed_cache_workspace_process(destination, action):
    from arctic_platform.model.implementations.moe import conversion_cache as cache

    destination = Path(destination)
    workspace = destination.with_name("prime.tmp-rank0-pid123-old")
    owner = workspace.with_name(f"{workspace.name}.owner")
    if action == "record":
        workspace.mkdir()
        (workspace / "partial-shard").write_bytes(b"interrupted conversion")
        cache._write_cache_marker(owner, dict(host="other-host", pid=123, state="failed"))
    else:
        cache._cleanup_abandoned_conversion_workspaces(destination)
        assert not workspace.exists()
        assert not owner.exists()


def test_shared_failed_workspace_is_reclaimed_by_a_fresh_process(tmp_path):
    import multiprocessing

    context = multiprocessing.get_context("spawn")
    for action in ("record", "reclaim"):
        process = context.Process(target=_failed_cache_workspace_process, args=(str(tmp_path / "prime"), action))
        try:
            process.start()
            process.join(timeout=30)
            assert process.exitcode == 0
        finally:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)


def test_lazy_preparation_does_not_impose_a_default_startup_deadline(monkeypatch, tmp_path):
    from arctic_platform.model.implementations.moe import conversion_cache as cache

    monkeypatch.delenv("DSS_WEIGHT_CONVERSION_WRITER_START_TIMEOUT", raising=False)
    clock = [0]
    monkeypatch.setattr(cache, "conversion_cache_ready", lambda path: clock[0] >= 301)
    cache.wait_for_conversion_cache(
        tmp_path / "prime",
        timeout=600,
        clock=lambda: clock[0],
        sleep=lambda delay: clock.__setitem__(0, clock[0] + delay),
    )
    assert clock[0] == 301


def _reduced_fixture_mtp_case(tmp_path, *, mtp_payload=None, config_update=None, model_type="qwen3_5_moe_text"):
    from types import SimpleNamespace

    import torch
    from safetensors.torch import save_file

    source = tmp_path / "reduced-fixture"
    source.mkdir()
    source_config = {
        "model_type": "qwen3_5_moe" if model_type == "qwen3_5_moe_text" else "qwen4_exp",
        "text_config": {
            "model_type": model_type,
            "num_hidden_layers": 2,
            "mtp_num_hidden_layers": 1,
        },
        "vision_config": {"depth": 2},
    }
    if config_update is not None:
        config_update(source_config)
    (source / "config.json").write_text(json.dumps(source_config))
    tensors = {"model.embed_tokens.weight": torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)}
    tensors.update(mtp_payload or {})
    shard_name = "model-00001-of-00001.safetensors"
    save_file(tensors, source / shard_name, metadata={"format": "pt"})
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {name: shard_name for name in tensors}})
    )

    files = [
        {
            "path": path.name,
            "size_bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for path in sorted(source.iterdir())
    ]
    fixture_sha256 = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    request = {
        "schema_version": 1,
        "config_id": "qwen35-reduced-fixture",
        "fixture_locator": "ap-correctness/qwen35-reduced",
        "reference_path": str((tmp_path / "reviewed-reference").resolve()),
        "reviewed_hash": "0123456789abcdef",
        "fixture_sha256": fixture_sha256,
        "files": files,
        "source_checkpoint": "Qwen/Qwen3.5-Source",
        "num_hidden_layers": 2,
        "vision_depth": 2,
        "materialization": "pretrained-prefix-reduction",
    }
    model = _mtp_model()
    model.config.text_config.model_type = model_type
    model.config.text_config.num_hidden_layers = 2
    config = SimpleNamespace(
        name=request["fixture_locator"],
        debug=SimpleNamespace(reduced_fixture_mtp=request),
    )
    return model, source, config, request


def test_reduced_fixture_mtp_disabled_preserves_native_capture(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from arctic_platform.debug import training as reduced_fixture_mtp
    from arctic_platform.model.implementations.qwen35 import mtp_weights

    model = _mtp_model()
    preserved = object()
    model._ap_preserved_mtp_weights = preserved
    source = tmp_path / "original"
    calls = []
    monkeypatch.setattr(
        mtp_weights,
        "capture_mtp_weights",
        lambda captured_model, captured_source: calls.append((captured_model, captured_source)),
    )

    reduced_fixture_mtp.maybe_capture_reduced_fixture_mtp(
        model,
        source,
        SimpleNamespace(name="original", debug=SimpleNamespace(reduced_fixture_mtp=None)),
    )

    assert calls == []
    assert model._ap_preserved_mtp_weights is preserved


@pytest.mark.parametrize("model_type", ["qwen3_5_moe_text", "qwen4_exp_text"])
def test_reduced_fixture_mtp_disabled_keeps_native_deferred_export_failure(monkeypatch, tmp_path, model_type):
    from types import SimpleNamespace

    from arctic_platform.debug import training as reduced_fixture_mtp
    from arctic_platform.model.implementations.qwen35 import mtp_weights

    model, source, _, _ = _reduced_fixture_mtp_case(tmp_path, model_type=model_type)
    monkeypatch.setattr(mtp_weights.dist, "is_initialized", lambda: False)

    mtp_weights.capture_mtp_weights(model, source)
    reduced_fixture_mtp.maybe_capture_reduced_fixture_mtp(
        model,
        source,
        SimpleNamespace(name="unrequested-original", debug=SimpleNamespace(reduced_fixture_mtp=None)),
    )
    with pytest.raises(RuntimeError, match="missing="):
        mtp_weights.validate_preserved_mtp_weights(model)


@pytest.mark.parametrize("model_type", ["qwen3_5_moe_text", "qwen4_exp_text"])
def test_reduced_fixture_mtp_accepts_exact_indexed_absence_but_full_export_remains_strict(
    monkeypatch, tmp_path, model_type
):
    import torch

    from arctic_platform.debug import training as reduced_fixture_mtp
    from arctic_platform.model.implementations.qwen35 import deepspeed_integration as qwen

    model, source, config, _ = _reduced_fixture_mtp_case(tmp_path, model_type=model_type)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    reduced_fixture_mtp.maybe_capture_reduced_fixture_mtp(model, source, config)

    assert "_ap_preserved_mtp_weights" not in model.__dict__
    ordinary = torch.tensor([1.0])

    def ordinary_builder(built_model):
        assert built_model is model

        def iterator(*, include_skipped=False):
            assert include_skipped is True
            yield "model.weight", ordinary

        iterator.weight_names = lambda **kwargs: frozenset({"model.weight"})
        return iterator

    monkeypatch.setattr(qwen, "_build_iter_full_hf_weights", ordinary_builder)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    iterator = qwen._build_iter_full_hf_weights_with_mtp(model)(include_skipped=True)
    with pytest.raises(RuntimeError, match="requires captured original MTP weights"):
        next(iterator)


@pytest.mark.parametrize("model_type", ["qwen3_5_moe_text", "qwen4_exp_text"])
def test_reduced_fixture_mtp_rejects_runtime_family_mismatch(monkeypatch, tmp_path, model_type):
    import torch

    from arctic_platform.debug import training as reduced_fixture_mtp

    model, source, config, _ = _reduced_fixture_mtp_case(tmp_path, model_type=model_type)
    model.config.text_config.model_type = "qwen4_exp_text" if model_type == "qwen3_5_moe_text" else "qwen3_5_moe_text"
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    with pytest.raises(RuntimeError, match="runtime model differs"):
        reduced_fixture_mtp.maybe_capture_reduced_fixture_mtp(model, source, config)


@pytest.mark.parametrize("inventory", ["partial", "unexpected"])
def test_reduced_fixture_mtp_rejects_partial_or_unexpected_mtp_inventory(monkeypatch, tmp_path, inventory):
    import torch

    from arctic_platform.debug import training as reduced_fixture_mtp

    payload = _mtp_payload()
    if inventory == "partial":
        payload.pop("mtp.fc.weight")
    else:
        payload["mtp.unexpected.weight"] = torch.ones(1)
    model, source, config, _ = _reduced_fixture_mtp_case(tmp_path, mtp_payload=payload)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    with pytest.raises(RuntimeError, match="partial or unexpected"):
        reduced_fixture_mtp.maybe_capture_reduced_fixture_mtp(model, source, config)


@pytest.mark.parametrize(
    "change,match",
    [
        (lambda request, config: request.__setitem__("schema_version", 2), "schema_version|Input should be 1"),
        (lambda request, config: request.__setitem__("config_id", ""), "config_id|at least 1"),
        (lambda request, config: request.__setitem__("fixture_sha256", "0" * 64), "manifest digest differs"),
        (lambda request, config: request.__setitem__("num_hidden_layers", 3), "reduced depths differ"),
        (lambda request, config: setattr(config, "name", "ap-correctness/other"), "locator differs"),
        (
            lambda request, config: request["files"][0].__setitem__("path", "../config.json"),
            "canonical relative file paths",
        ),
    ],
    ids=["schema", "config-id", "digest", "depth", "locator", "path"],
)
def test_reduced_fixture_mtp_rejects_invalid_authorization_fields(monkeypatch, tmp_path, change, match):
    import torch

    from arctic_platform.debug import training as reduced_fixture_mtp

    model, source, config, request = _reduced_fixture_mtp_case(tmp_path)
    change(request, config)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    with pytest.raises(RuntimeError, match=match):
        reduced_fixture_mtp.maybe_capture_reduced_fixture_mtp(model, source, config)


@pytest.mark.parametrize(
    "change,match",
    [("manifest", "inventory differs"), ("config", "family or reduced depths differ")],
)
def test_reduced_fixture_mtp_rejects_snapshot_manifest_or_config_mismatch(monkeypatch, tmp_path, change, match):
    import torch

    from arctic_platform.debug import training as reduced_fixture_mtp

    if change == "config":
        model, source, config, _ = _reduced_fixture_mtp_case(
            tmp_path,
            config_update=lambda value: value["text_config"].__setitem__("model_type", "other"),
        )
    else:
        model, source, config, _ = _reduced_fixture_mtp_case(tmp_path)
        (source / "unbound.json").write_text("{}")
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    with pytest.raises(RuntimeError, match=match):
        reduced_fixture_mtp.maybe_capture_reduced_fixture_mtp(model, source, config)


def test_reduced_fixture_mtp_rejects_generation_mutation(monkeypatch, tmp_path):
    import torch

    from arctic_platform.debug import training as reduced_fixture_mtp

    model, source, config, _ = _reduced_fixture_mtp_case(tmp_path)
    index_path = source / "model.safetensors.index.json"
    replacement = tmp_path / "replacement-index.json"
    replacement.write_bytes(index_path.read_bytes())
    real_file_sha = reduced_fixture_mtp._file_sha
    calls = 0

    def mutate_after_manifest_hash(fd):
        nonlocal calls
        digest = real_file_sha(fd)
        calls += 1
        if calls == 3:
            replacement.replace(index_path)
        return digest

    monkeypatch.setattr(reduced_fixture_mtp, "_file_sha", mutate_after_manifest_hash)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    with pytest.raises(RuntimeError, match="changed|generation differs"):
        reduced_fixture_mtp.maybe_capture_reduced_fixture_mtp(model, source, config)
    assert calls == 3


@pytest.mark.parametrize(
    "peer_result,match",
    [
        (["ValueError: peer fixture bytes differ", False], "peer fixture bytes differ"),
        ([None, False], "decisions differ"),
    ],
)
def test_reduced_fixture_mtp_distributed_peer_failure_or_decision_mismatch_propagates(
    monkeypatch, tmp_path, peer_result, match
):
    import torch

    from arctic_platform.debug import training as reduced_fixture_mtp

    model, source, config, _ = _reduced_fixture_mtp_case(tmp_path)
    monkeypatch.setattr(reduced_fixture_mtp, "_authenticate_fixture", lambda *args: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)

    def all_gather_object(results, local_result):
        results[:] = [list(local_result), peer_result]

    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)

    with pytest.raises(RuntimeError, match=match):
        reduced_fixture_mtp.maybe_capture_reduced_fixture_mtp(model, source, config)


def test_reduced_fixture_mtp_distributed_local_failure_is_gathered_before_raise(monkeypatch, tmp_path):
    import torch

    from arctic_platform.debug import training as reduced_fixture_mtp

    model, source, config, _ = _reduced_fixture_mtp_case(tmp_path)
    monkeypatch.setattr(
        reduced_fixture_mtp,
        "_authenticate_fixture",
        lambda *args: (_ for _ in ()).throw(ValueError("local fixture bytes differ")),
    )
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    gathered = []

    def all_gather_object(results, local_result):
        gathered.append(tuple(local_result))
        results[:] = [list(local_result), [None, False]]

    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)

    with pytest.raises(RuntimeError, match="local fixture bytes differ"):
        reduced_fixture_mtp.maybe_capture_reduced_fixture_mtp(model, source, config)
    assert gathered == [("ValueError: local fixture bytes differ", False)]
