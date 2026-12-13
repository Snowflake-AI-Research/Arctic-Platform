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
"""Policy sync: publish each step's merged LoRA policy as a Diffusers transformer and reload it into a sampler."""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import types

import pytest
import torch

from arctic_platform.generation import export_diffusers
from arctic_platform.generation import names as tower_names
from arctic_platform.generation import publish_policy
from arctic_platform.generation import reload_policy
from arctic_platform.generation import sync
from arctic_platform.testing_utils import require_peft
from arctic_platform.testing_utils import set_seed
from arctic_platform.testing_utils import torch_assert_equal
from tests.model.test_generation_export import build_adapter
from tests.model.test_generation_export import build_tiny_checkpoint
from tests.model.test_generation_export import read_transformer
from tests.model.test_generation_export import tree_digest


class _Sampler:
    """A sampler pipeline stand-in: ``load_weights`` takes ``(name, tensor)`` pairs, as vLLM-Omni pipelines do."""

    def __init__(self, *, consume: bool = True):
        self.weights: dict[str, torch.Tensor] = {}
        self.calls = 0
        self.consume = consume

    def load_weights(self, weights):
        self.calls += 1
        if not self.consume:
            next(iter(weights))
            return set()
        for name, tensor in weights:
            assert name not in self.weights, f"{name} loaded twice"
            self.weights[name] = tensor.clone()
        return set(self.weights)


@pytest.fixture
def step(tmp_path):
    """A source checkpoint and a factory of per-step adapters (a new random adapter per call)."""
    set_seed(11)
    src = build_tiny_checkpoint(tmp_path / "src")
    counter = iter(range(1000))

    def adapter(**kwargs):
        return build_adapter(tmp_path / f"adapter{next(counter)}", src, **kwargs)

    return src, adapter, tmp_path / "publish"


def _reference(tmp_path, src, adapter):
    out = tmp_path / f"reference-{adapter.name}"
    export_diffusers(src, adapter, out)
    return read_transformer(out)


def test_publish_writes_the_export_and_makes_it_current(step, tmp_path):
    src, adapter, root = step
    first = adapter()
    before = tree_digest(src)

    path = publish_policy(src, first, root, version=1)

    assert tree_digest(src) == before
    assert path == root / "policy-00000001"
    assert sync.current_policy(root) == (1, path)
    reference = _reference(tmp_path, src, first)
    published = read_transformer(path)
    assert set(published) == set(reference)
    for name, tensor in reference.items():
        torch_assert_equal(published[name], tensor, msg=name)


def test_reload_loads_every_tensor_under_the_transformer_prefix_by_default(step, tmp_path):
    """The default names are the keys a vLLM-Omni Cosmos3 pipeline's load_weights takes: transformer.<diffusers>."""
    src, adapter, root = step
    first, second = adapter(), adapter()
    publish_policy(src, first, root, version=1)
    sampler = _Sampler()
    assert reload_policy(sampler, root) == 1
    reference = _reference(tmp_path, src, first)
    assert set(sampler.weights) == {"transformer." + name for name in reference}
    for name, tensor in reference.items():
        torch_assert_equal(sampler.weights["transformer." + name], tensor, msg=name)

    publish_policy(src, second, root, version=2)
    assert reload_policy(sampler := _Sampler(), root) == 2
    reference = _reference(tmp_path, src, second)
    for name, tensor in reference.items():
        torch_assert_equal(sampler.weights["transformer." + name], tensor, msg=name)
    assert sampler.calls == 1


def test_reload_with_bare_diffusers_names(step, tmp_path):
    src, adapter, root = step
    first = adapter()
    publish_policy(src, first, root, version=4)
    sampler = _Sampler()
    assert reload_policy(sampler, root, prefix="") == 4
    reference = _reference(tmp_path, src, first)
    assert set(sampler.weights) == set(reference)
    for name, tensor in reference.items():
        torch_assert_equal(sampler.weights[name], tensor, msg=name)


def test_reload_refuses_an_unknown_prefix(step):
    src, adapter, root = step
    publish_policy(src, adapter(), root, version=1)
    with pytest.raises(ValueError, match="prefix"):
        reload_policy(_Sampler(), root, prefix="model.")


def test_reload_refuses_when_nothing_is_published(tmp_path):
    with pytest.raises(FileNotFoundError, match="no policy"):
        reload_policy(_Sampler(), tmp_path / "publish")


def test_reload_refuses_a_partial_load(step):
    src, adapter, root = step
    publish_policy(src, adapter(), root, version=1)
    with pytest.raises(ValueError, match="consumed 1 of"):
        reload_policy(_Sampler(consume=False), root)


class _DrainingSampler:
    """A pipeline that takes every tensor and loads none of them."""

    def __init__(self, returns):
        self.returns = returns

    def load_weights(self, weights):
        for _ in weights:
            pass
        return self.returns


def test_reload_refuses_a_pipeline_that_ignores_every_name(step):
    src, adapter, root = step
    publish_policy(src, adapter(), root, version=1)
    with pytest.raises(ValueError, match="did not load"):
        reload_policy(_DrainingSampler(set()), root)


def test_reload_refuses_a_pipeline_that_loads_some_names(step):
    src, adapter, root = step
    publish_policy(src, adapter(), root, version=1)
    names = {name for name, _ in sync.iter_policy_weights(root / "policy-00000001", prefix="transformer.")}
    dropped = _tower_names(root)[0]
    with pytest.raises(ValueError, match=f"did not load \\['{dropped}'\\]"):
        reload_policy(_DrainingSampler(names - {dropped}), root)


def test_reload_trusts_a_pipeline_that_returns_none(step):
    """A pipeline whose load_weights returns None must raise on a name it does not take; reload checks consumption."""
    src, adapter, root = step
    publish_policy(src, adapter(), root, version=1)
    assert reload_policy(_DrainingSampler(None), root) == 1


class _RemappingSampler:
    """vLLM-Omni's Cosmos3 pipeline's contract: each key goes through ``_remap_ckpt_key`` (``None`` drops it) and
    ``load_weights`` returns the remapped parameter names it loaded."""

    def __init__(self, unmapped, drop_loaded=None):
        self.unmapped = unmapped
        self.drop_loaded = drop_loaded

    def _remap_ckpt_key(self, name):
        if name == self.unmapped:
            return None
        return "pipeline." + name.removeprefix("transformer.")

    def load_weights(self, weights):
        loaded = set()
        for name, _ in weights:
            mapped = self._remap_ckpt_key(name)
            if mapped is not None and mapped != self.drop_loaded:
                loaded.add(mapped)
        return loaded


def _published_names(root):
    return sorted(name for name, _ in sync.iter_policy_weights(root / "policy-00000001", prefix="transformer."))


def _tower_names(root):
    """The published generation-tower names (the ones reload expects back), with the ``transformer.`` prefix."""
    return [
        name
        for name in _published_names(root)
        if tower_names.is_generation_checkpoint_name(name.removeprefix("transformer."))
    ]


def test_reload_compares_names_in_the_pipelines_own_namespace(step):
    """The returned names are the remapped ones, and a key the pipeline maps to None is not expected back."""
    src, adapter, root = step
    publish_policy(src, adapter(), root, version=1)
    assert reload_policy(_RemappingSampler(unmapped=_published_names(root)[-1]), root) == 1


def test_reload_refuses_a_remapping_pipeline_that_drops_a_name_it_maps(step):
    src, adapter, root = step
    publish_policy(src, adapter(), root, version=1)
    names = _published_names(root)
    dropped = "pipeline." + _tower_names(root)[0].removeprefix("transformer.")
    with pytest.raises(ValueError, match=f"did not load \\['{dropped}'\\]"):
        reload_policy(_RemappingSampler(unmapped=names[-1], drop_loaded=dropped), root)


class _OwnParametersSampler(torch.nn.Module):
    """vLLM-Omni 0.34's Cosmos3 pipeline as ``load_weights`` sees it: each key goes through ``_remap_ckpt_key``, a
    weight is kept only when the mapped name is one of the pipeline's own parameters, a name pipeline parallelism
    leaves on another stage is skipped, and the loaded (mapped) names are returned. The remap here only renames; the
    real rules live in vLLM-Omni, which the tests do not install."""

    def __init__(self, own, pp_missing=()):
        super().__init__()
        self.own = set(own)
        self.pp_missing = set(pp_missing)

    def _remap_ckpt_key(self, name):
        return "pipeline." + name.removeprefix("transformer.")

    def load_weights(self, weights):
        loaded = set()
        for name, _ in weights:
            mapped = self._remap_ckpt_key(name)
            if mapped is None or mapped in self.pp_missing or mapped not in self.own:
                continue
            loaded.add(mapped)
        return loaded


def _pipeline_parameters(root):
    """A pipeline built without the sound and action towers: every published name but theirs, mapped."""
    return {
        "pipeline." + name.removeprefix("transformer.")
        for name in _published_names(root)
        if not tower_names.is_sound_or_action_checkpoint_name(name.removeprefix("transformer."))
    }


def test_reload_does_not_expect_sound_or_action_tensors_a_pipeline_does_not_build(step):
    """The policy carries the sound and action tensors; a pipeline built without those towers skips them."""
    src, adapter, root = step
    publish_policy(src, adapter(), root, version=1)
    published = [name.removeprefix("transformer.") for name in _published_names(root)]
    assert any(tower_names.is_sound_or_action_checkpoint_name(name) for name in published)
    assert reload_policy(_OwnParametersSampler(_pipeline_parameters(root)), root) == 1


def test_reload_refuses_a_pipeline_without_a_generation_tower_parameter(step):
    """Expected names are not intersected with the pipeline's own: a tower name it has no parameter for fails."""
    src, adapter, root = step
    publish_policy(src, adapter(), root, version=1)
    dropped = "pipeline." + _tower_names(root)[0].removeprefix("transformer.")
    with pytest.raises(ValueError, match=f"did not load \\['{dropped}'\\]"):
        reload_policy(_OwnParametersSampler(_pipeline_parameters(root) - {dropped}), root)


def _stub_vllm(monkeypatch, is_pp_missing_parameter):
    """Make ``from vllm.model_executor.models.utils import is_pp_missing_parameter`` import the given function."""
    parts = ["vllm", "vllm.model_executor", "vllm.model_executor.models", "vllm.model_executor.models.utils"]
    for name in parts:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules[parts[-1]].is_pp_missing_parameter = is_pp_missing_parameter


def test_reload_does_not_expect_names_on_another_pipeline_stage(step, monkeypatch):
    """Names vLLM's ``is_pp_missing_parameter`` reports missing on this stage are not expected back. vLLM is not
    installed for these tests, so a stub module with the helper's signature ``(name, model)`` stands in for it: this
    tests the lazy import and the wiring, not vLLM's helper."""
    src, adapter, root = step
    publish_policy(src, adapter(), root, version=1)
    later_stage = {
        "pipeline." + name.removeprefix("transformer.")
        for name in _tower_names(root)
        if name.startswith("transformer.layers.1.")
    }
    assert later_stage
    seen = []

    def is_pp_missing_parameter(name, model):
        seen.append(model)
        return name in model.pp_missing

    _stub_vllm(monkeypatch, is_pp_missing_parameter)
    sampler = _OwnParametersSampler(_pipeline_parameters(root), pp_missing=later_stage)
    assert reload_policy(sampler, root) == 1
    assert seen and all(model is sampler for model in seen)


def test_reload_expects_every_tower_name_without_vllm(step, monkeypatch):
    """Without vLLM no stage check runs, so a pipeline that skips tower names fails."""
    src, adapter, root = step
    publish_policy(src, adapter(), root, version=1)
    later_stage = {"pipeline." + name.removeprefix("transformer.") for name in _tower_names(root)[:1]}
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models.utils", None)
    with pytest.raises(ValueError, match="did not load"):
        reload_policy(_OwnParametersSampler(_pipeline_parameters(root), pp_missing=later_stage), root)


def test_pp_missing_check_needs_vllm_and_a_torch_module(monkeypatch):
    _stub_vllm(monkeypatch, lambda name, model: True)
    assert sync._pp_missing_check(object()) is None
    assert sync._pp_missing_check(torch.nn.Module()) is not None
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models.utils", None)
    assert sync._pp_missing_check(torch.nn.Module()) is None


@require_peft
def test_publish_and_reload_carry_an_adapter_trained_through_the_loader(tmp_path):
    """A loader-trained adapter (named as the training model names its modules) publishes and reloads as
    export_diffusers merges it."""
    from tests.model import cosmos3_checkpoint

    src = cosmos3_checkpoint.write_cosmos3_checkpoint(tmp_path / "src")
    adapter = cosmos3_checkpoint.write_loader_lora_adapter(
        tmp_path / "adapter", src, target_modules=["q_proj_moe_gen", "o_proj_moe_gen", "mlp_moe_gen.up_proj"]
    )
    root = tmp_path / "publish"
    publish_policy(src, adapter, root, version=1)
    sampler = _Sampler()
    assert reload_policy(sampler, root) == 1
    reference = _reference(tmp_path, src, adapter)
    base = read_transformer(src / "transformer")
    assert set(sampler.weights) == {"transformer." + name for name in reference}
    for name, tensor in reference.items():
        torch_assert_equal(sampler.weights["transformer." + name], tensor, msg=name)
    assert any(not torch.equal(reference[name], base[name]) for name in reference)


def test_reload_refuses_a_pipeline_without_load_weights(step):
    src, adapter, root = step
    publish_policy(src, adapter(), root, version=1)
    with pytest.raises(TypeError, match="load_weights"):
        reload_policy(object(), root)


def test_failed_publish_leaves_the_previous_policy_current(step, tmp_path):
    src, adapter, root = step
    first = adapter()
    publish_policy(src, first, root, version=1)
    pointer = (root / "CURRENT").read_bytes()
    entries = sorted(p.name for p in root.iterdir())

    bad = adapter(config_overrides=dict(use_dora=True))
    with pytest.raises(ValueError, match="use_dora"):
        publish_policy(src, bad, root, version=2)

    assert (root / "CURRENT").read_bytes() == pointer
    assert sorted(p.name for p in root.iterdir()) == entries
    sampler = _Sampler()
    assert reload_policy(sampler, root) == 1
    reference = _reference(tmp_path, src, first)
    for name, tensor in reference.items():
        torch_assert_equal(sampler.weights["transformer." + name], tensor, msg=name)

    # The failed version can be published once its adapter is fixed.
    publish_policy(src, adapter(), root, version=2)
    assert reload_policy(_Sampler(), root) == 2


def test_publish_failing_mid_write_leaves_the_previous_policy_current(step, monkeypatch):
    src, adapter, root = step
    publish_policy(src, adapter(), root, version=1)
    pointer = (root / "CURRENT").read_bytes()
    entries = sorted(p.name for p in root.iterdir())
    calls = []

    def failing_save(tensors, filename, metadata=None):
        calls.append(filename)
        if len(calls) == 2:
            raise OSError("disk full")
        return original(tensors, filename, metadata=metadata)

    from arctic_platform.generation import export

    original = export.save_file
    monkeypatch.setattr(export, "save_file", failing_save)
    with pytest.raises(OSError, match="disk full"):
        publish_policy(src, adapter(), root, version=2)

    assert len(calls) == 2
    assert (root / "CURRENT").read_bytes() == pointer
    assert sorted(p.name for p in root.iterdir()) == entries
    assert reload_policy(_Sampler(), root) == 1


def test_publish_failing_at_the_pointer_swap_leaves_the_previous_policy_current(step, monkeypatch):
    src, adapter, root = step
    publish_policy(src, adapter(), root, version=1)
    pointer = (root / "CURRENT").read_bytes()
    entries = sorted(p.name for p in root.iterdir())
    real_replace = os.replace

    def failing_replace(source, target):
        if os.path.basename(target) == "CURRENT":
            raise OSError("rename failed")
        return real_replace(source, target)

    monkeypatch.setattr(sync.os, "replace", failing_replace)
    with pytest.raises(OSError, match="rename failed"):
        publish_policy(src, adapter(), root, version=2)

    monkeypatch.setattr(sync.os, "replace", real_replace)
    assert (root / "CURRENT").read_bytes() == pointer
    assert sorted(p.name for p in root.iterdir()) == entries
    assert reload_policy(_Sampler(), root) == 1


def test_pointer_is_replaced_by_one_rename(step, monkeypatch):
    """A reader never sees a partly written pointer: it is written aside and renamed over the old one."""
    src, adapter, root = step
    publish_policy(src, adapter(), root, version=1)
    seen = []
    real_replace = os.replace

    def watching_replace(source, target):
        if os.path.basename(target) == "CURRENT":
            seen.append(json.loads((root / "CURRENT").read_text()))
            seen.append(json.loads(open(source).read()))
        return real_replace(source, target)

    monkeypatch.setattr(sync.os, "replace", watching_replace)
    publish_policy(src, adapter(), root, version=2)
    assert seen == [dict(version=1, path="policy-00000001"), dict(version=2, path="policy-00000002")]


def test_an_interrupted_publish_does_not_block_the_next_one(step):
    """A policy directory left without a pointer (a crash before the swap) is replaced by the next publish."""
    src, adapter, root = step
    publish_policy(src, adapter(), root, version=1)
    leftover = root / "policy-00000002"
    leftover.mkdir()
    (leftover / "config.json").write_text("{}")
    assert reload_policy(_Sampler(), root) == 1

    path = publish_policy(src, adapter(), root, version=2)
    assert path == leftover
    assert reload_policy(_Sampler(), root) == 2


def _run_in_thread(target, *args, **kwargs):
    """Start ``target`` in a thread; the returned dict gets its ``result`` or its ``error``."""
    outcome: dict = {}

    def run():
        try:
            outcome["result"] = target(*args, **kwargs)
        except BaseException as error:  # handed back to the test
            outcome["error"] = error

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, outcome


def test_a_publisher_waits_while_another_holds_the_publish_lock(step):
    src, adapter, root = step
    publish_policy(src, adapter(), root, version=1)
    pointer = (root / "CURRENT").read_bytes()
    held, release = threading.Event(), threading.Event()

    def hold():
        with sync._publish_lock(root):
            held.set()
            assert release.wait(timeout=60)

    holder, _ = _run_in_thread(hold)
    assert held.wait(timeout=60)
    second, outcome = _run_in_thread(publish_policy, src, adapter(), root, version=2)
    second.join(timeout=1.0)
    # Blocked on the lock: it has not published, and the current policy is untouched.
    assert second.is_alive() and not outcome
    assert (root / "CURRENT").read_bytes() == pointer
    assert not (root / "policy-00000002").exists()
    release.set()
    holder.join(timeout=60)
    second.join(timeout=120)
    assert not second.is_alive() and "error" not in outcome, outcome
    assert sync.current_policy(root) == (2, root / "policy-00000002") == (2, outcome["result"])


def test_of_two_publishers_of_one_version_the_second_waits_and_is_refused(step, tmp_path, monkeypatch):
    src, adapter, root = step
    publish_policy(src, adapter(), root, version=1)
    winner_adapter, loser_adapter = adapter(), adapter()
    in_lock, release = threading.Event(), threading.Event()
    exports = []
    real_export = sync.export_diffusers

    def gated_export(src_dir, adapter_dir, out):
        # Runs inside publish_policy's lock: the first publisher holds it until released.
        exports.append(adapter_dir)
        if adapter_dir == winner_adapter:
            in_lock.set()
            assert release.wait(timeout=60)
        return real_export(src_dir, adapter_dir, out)

    monkeypatch.setattr(sync, "export_diffusers", gated_export)
    winner, won = _run_in_thread(publish_policy, src, winner_adapter, root, version=2)
    assert in_lock.wait(timeout=60)
    loser, lost = _run_in_thread(publish_policy, src, loser_adapter, root, version=2)
    loser.join(timeout=1.0)
    assert loser.is_alive() and not lost and exports == [winner_adapter]
    assert sync.current_policy(root) == (1, root / "policy-00000001")
    release.set()
    winner.join(timeout=120)
    loser.join(timeout=120)
    assert not winner.is_alive() and not loser.is_alive()
    assert "error" not in won, won
    assert isinstance(lost.get("error"), ValueError) and "not newer" in str(lost["error"])
    # The loser stopped before it exported anything; the current policy is the winner's, whole.
    assert exports == [winner_adapter]
    assert sync.current_policy(root) == (2, won["result"])
    published = read_transformer(won["result"])
    reference = _reference(tmp_path, src, winner_adapter)
    assert set(published) == set(reference)
    for name, tensor in reference.items():
        torch_assert_equal(published[name], tensor, msg=name)


@pytest.mark.parametrize("version", [1, 0])
def test_refuses_a_version_that_is_not_newer(step, version):
    src, adapter, root = step
    publish_policy(src, adapter(), root, version=1)
    pointer = (root / "CURRENT").read_bytes()
    with pytest.raises(ValueError, match="not newer"):
        publish_policy(src, adapter(), root, version=version)
    assert (root / "CURRENT").read_bytes() == pointer
    assert (root / "policy-00000001").is_dir()


@pytest.mark.parametrize("version", [-1, True, 1.0, "1"])
def test_refuses_a_bad_version(step, version):
    src, adapter, root = step
    with pytest.raises(ValueError, match="non-negative integer"):
        publish_policy(src, adapter(), root, version=version)
    assert not (root / "CURRENT").exists()


@pytest.mark.parametrize(
    "pointer, match",
    [
        ("not json", "not valid JSON"),
        (json.dumps(dict(version=1)), "exactly 'version' and 'path'"),
        (json.dumps(dict(version=1, path="../src")), "expected 'policy-00000001'"),
        (json.dumps(dict(version=2, path="policy-00000002")), "not a published Diffusers transformer"),
    ],
)
def test_reload_refuses_a_malformed_pointer(step, pointer, match):
    src, adapter, root = step
    publish_policy(src, adapter(), root, version=1)
    (root / "CURRENT").write_text(pointer)
    with pytest.raises(ValueError, match=match):
        reload_policy(_Sampler(), root)


def test_reload_refuses_a_policy_whose_manifest_disagrees(step):
    src, adapter, root = step
    path = publish_policy(src, adapter(), root, version=1)
    (path / "policy.json").write_text(json.dumps(dict(version=7)))
    with pytest.raises(ValueError, match="not version 1"):
        reload_policy(_Sampler(), root)


def test_reload_refuses_a_policy_with_a_missing_shard(step):
    src, adapter, root = step
    path = publish_policy(src, adapter(), root, version=1)
    next(path.glob("diffusion_pytorch_model-*.safetensors")).unlink()
    with pytest.raises(ValueError, match="names shard"):
        reload_policy(_Sampler(), root)


def _policies(root):
    return sorted(p.name for p in root.iterdir() if p.name.startswith("policy-"))


def test_keeps_the_current_and_the_previous_policy(step, tmp_path):
    src, adapter, root = step
    adapters = [adapter() for _ in range(4)]
    publish_policy(src, adapters[0], root, version=1)
    assert _policies(root) == ["policy-00000001"]
    publish_policy(src, adapters[1], root, version=2)
    assert _policies(root) == ["policy-00000001", "policy-00000002"]
    publish_policy(src, adapters[2], root, version=5)
    assert _policies(root) == ["policy-00000002", "policy-00000005"]
    # The previous policy is whole: a reload that read the old pointer still loads all of it.
    previous = read_transformer(root / "policy-00000002")
    reference = _reference(tmp_path, src, adapters[1])
    assert set(previous) == set(reference)
    for name, tensor in reference.items():
        torch_assert_equal(previous[name], tensor, msg=name)

    publish_policy(src, adapters[3], root, version=6)
    assert _policies(root) == ["policy-00000005", "policy-00000006"]
    assert reload_policy(_Sampler(), root) == 6


def test_a_failed_publish_removes_no_policy(step):
    src, adapter, root = step
    for version in (1, 2, 3):
        publish_policy(src, adapter(), root, version=version)
    assert _policies(root) == ["policy-00000002", "policy-00000003"]
    with pytest.raises(ValueError, match="use_dora"):
        publish_policy(src, adapter(config_overrides=dict(use_dora=True)), root, version=4)
    assert _policies(root) == ["policy-00000002", "policy-00000003"]
    assert reload_policy(_Sampler(), root) == 3


def test_a_failed_removal_is_logged_not_raised(step, monkeypatch, caplog):
    src, adapter, root = step
    publish_policy(src, adapter(), root, version=1)
    publish_policy(src, adapter(), root, version=2)
    real_rmtree = sync.shutil.rmtree
    removed = []

    def failing_rmtree(path, *args, **kwargs):
        removed.append(os.path.basename(path))
        if os.path.basename(path) == "policy-00000001":
            raise PermissionError("read-only")
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(sync.shutil, "rmtree", failing_rmtree)
    with caplog.at_level(logging.WARNING, logger=sync.__name__):
        path = publish_policy(src, adapter(), root, version=3)

    assert removed == ["policy-00000001"]
    assert path == root / "policy-00000003"
    assert "Could not remove the old policy" in caplog.text and "read-only" in caplog.text
    assert _policies(root) == ["policy-00000001", "policy-00000002", "policy-00000003"]
    assert reload_policy(_Sampler(), root) == 3
    monkeypatch.setattr(sync.shutil, "rmtree", real_rmtree)
    publish_policy(src, adapter(), root, version=4)
    assert _policies(root) == ["policy-00000003", "policy-00000004"]
