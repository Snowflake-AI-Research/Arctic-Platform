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

"""Stage 2 (the encoder x LM swap) on CPU with the tiny model; a CPU fake stands in for vLLM's side."""

import importlib.util
import json
import math
import types
from pathlib import Path

import pytest
import torch

from arctic_platform.correctness.diagnostics import vision_parity as vp
from arctic_platform.correctness.diagnostics import vision_swap as vs

CELLS = {vs.cell_name(enc, lm) for enc in vs.ENCODERS for lm in vs.LMS}


def _images(directory, sizes):
    path = Path(__file__).with_name("test_vision_parity_stage0.py")
    spec = importlib.util.spec_from_file_location("_vp_stage0_for_stage2", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._images(directory, sizes)


def _stage2(tmp_path, images, *extra, name="out.json"):
    out = tmp_path / name
    code = vp.main(["--stage", "2", "--model", "tiny", "--images", images, "--json", str(out), *extra])
    return code, json.loads(out.read_text())


# ------------------------------------------------------------------------------------------------ metric math


def test_drift_metrics_on_hand_made_pairs():
    a = torch.zeros(4, dtype=torch.float64)
    zero = vs.drift_metrics(a, a)
    assert zero["k3"] == 0.0 and zero["ratio_std"] == 0.0 and zero["clip_frac"] == 0.0 and zero["p99_abs"] == 0.0
    d = torch.tensor([math.log(2.0), 0.0, 0.0, 0.0], dtype=torch.float64)
    m = vs.drift_metrics(d, a)
    # exp(d) = [2, 1, 1, 1]: k3 = (2 - 1 - ln 2) / 4, std of [2,1,1,1] = sqrt(3) / 4, one of four outside [0.8, 1.2].
    assert m["k3"] == pytest.approx((1 - math.log(2.0)) / 4)
    assert m["ratio_std"] == pytest.approx(math.sqrt(3) / 4)
    assert m["clip_frac"] == 0.25
    # |d| = [ln2, 0, 0, 0]: the 99th percentile interpolates between the top two sorted values.
    assert m["p99_abs"] == pytest.approx(math.log(2.0) * (1 - 3 * 0.01))
    assert m["p999_abs"] == pytest.approx(math.log(2.0) * (1 - 3 * 0.001))
    # d = a - b: the sign matters for k3.
    assert vs.drift_metrics(a, d)["k3"] == pytest.approx((0.5 - 1 + math.log(2.0)) / 4)
    # Exactly 0.8 and 1.2 are inside the clip range.
    edge = torch.log(torch.tensor([0.8, 1.2, 0.79, 1.21], dtype=torch.float64))
    assert vs.drift_metrics(edge, torch.zeros(4, dtype=torch.float64))["clip_frac"] == 0.5
    with pytest.raises(ValueError):
        vs.drift_metrics(torch.zeros(3), torch.zeros(4))


def test_drift_has_the_first_window():
    a = [torch.cat([torch.zeros(300), torch.full((100,), math.log(2.0))])]
    b = [torch.zeros(400)]
    out = vs.drift(a, b)
    assert out["available"] and out["tokens"] == 400 and out["first_300"]["tokens"] == 300
    assert out["first_300"]["k3"] == 0.0 and out["k3"] > 0
    assert out["clip_frac"] == 0.25 and out["first_300"]["clip_frac"] == 0.0


def test_drift_between_needs_both_cells():
    cells = {"x": {"available": True, "logprobs": [torch.zeros(3)]}, "y": {"available": False, "reason": "no GPU"}}
    out = vs.drift_between(cells, "x", "y")
    assert out == {"available": False, "reason": "needs x and y; not run: y: no GPU"}


# ------------------------------------------------------------------------------------- the CPU stage-2 cells


def test_cpu_stage2_trainer_cells_and_self_check(tmp_path):
    code, result = _stage2(tmp_path, _images(tmp_path / "images", [(64, 64)]), "--continuation-tokens", "40")
    assert code == 0 and result["stage"] == 2
    assert set(result["cells"]) == CELLS
    trainer = result["cells"]["enc_trainer__lm_trainer"]
    assert trainer["available"] and trainer["tokens"] == 40 and len(trainer["logprobs"][0]) == 40
    for name in CELLS - {"enc_trainer__lm_trainer"}:
        cell = result["cells"][name]
        assert cell["available"] is False and "logprobs" not in cell
        assert "CUDA" in cell["reason"]
    assert "vLLM's language model" in result["cells"]["enc_sampler__lm_sampler"]["reason"]
    for name in ("production", "matched_enc_sampler", "matched_enc_trainer"):
        assert result["drift"][name]["available"] is False and result["drift"][name]["reason"]
    assert result["drift"]["text"] is None
    assert result["encoder_share"]["available"] is False and result["encoder_share"]["kl"] is None
    assert result["injection_self_check"]["bitwise_equal"] is True
    assert result["self_check"]["passed"] is True and result["perturbation"]["detected"] is True
    assert result["injection_self_check"]["max_abs"] == 0.0
    assert result["perturbation_check"]["moved"] is True
    assert result["config"]["deepstack_visual_indexes"] == [1] and result["config"]["text_layers"] == 2
    assert result["perturbation_check"]["deepstack"]["moved"] is True


def test_injection_self_check_is_bitwise_and_a_perturbation_is_seen():
    config = vs.tiny_lm_config(vp.tiny_config())
    assert config.text_config.num_hidden_layers == 2  # deepstack after layer 0 must reach a later layer
    lm = vs.build_trainer_lm(config, "cpu")
    grids = torch.tensor([[1, 4, 4], [1, 4, 6]])
    prompt = vp.build_prompt(grids, 2, 2)
    cont = vs.seeded_continuation(30, 0, vp.TINY_VOCAB, [vp.TINY_IMAGE_TOKEN])
    positions, _ = vp.trainer_positions(prompt + cont, grids, 2)
    pixels = torch.randn(int(grids.prod(-1).sum()), 1536, generator=torch.Generator().manual_seed(0)).bfloat16()
    own = vs.trainer_embeddings(lm, pixels, grids)
    normal = vs.trainer_lm_logprobs(lm, prompt, cont, positions, grids, pixels=pixels)
    injected = vs.trainer_lm_logprobs(lm, prompt, cont, positions, grids, embeddings=own)
    assert torch.equal(normal, injected)
    moved = vs.trainer_lm_logprobs(lm, prompt, cont, positions, grids, embeddings=own.perturbed(1e-2))
    assert not torch.equal(normal, moved)
    # A perturbation of only a deepstack level is seen too (large enough to survive the bf16 residual add).
    ds = vs.Embeddings(own.merger, [t + 1.0 for t in own.deepstack], "deepstack + 1")
    assert not torch.equal(normal, vs.trainer_lm_logprobs(lm, prompt, cont, positions, grids, embeddings=ds))


@pytest.mark.parametrize("turns", [1, 3])
def test_only_image_spans_are_replaced(turns):
    config = vp.tiny_config()
    lm = vs.build_trainer_lm(config, "cpu")
    grids = torch.tensor([[1, 4, 4], [1, 2, 2], [1, 4, 6]])  # three images, spread over the turns
    prompt = vp.build_prompt(grids, 2, turns)
    positions, _ = vp.trainer_positions(prompt, grids, 2)
    pixels = torch.randn(int(grids.prod(-1).sum()), 1536, generator=torch.Generator().manual_seed(1)).bfloat16()
    own = vs.trainer_embeddings(lm, pixels, grids)
    other = vs.Embeddings([torch.randn_like(t) for t in own.merger], own.deepstack, "random")
    base = vs.lm_inputs_embeds(lm, prompt, positions, grids, embeddings=own)
    swapped = vs.lm_inputs_embeds(lm, prompt, positions, grids, embeddings=other)
    image = torch.tensor([t == vp.TINY_IMAGE_TOKEN for t in prompt])
    assert int(image.sum()) == 4 + 1 + 6
    torch_equal_text = torch.equal(base[~image], swapped[~image])
    assert torch_equal_text
    assert bool((base[image] != swapped[image]).any(-1).all())
    # The injected features land in prompt order: image k's tokens are other.merger[k].
    torch.testing.assert_close(swapped[image].float(), torch.cat(other.merger).bfloat16().float())


def _no_deepstack_config():
    config = vp.tiny_config()
    config.vision_config.deepstack_visual_indexes = []
    return config


@pytest.mark.parametrize("deepstack", [True, False])
def test_deepstack_on_and_off(tmp_path, monkeypatch, deepstack):
    if not deepstack:
        monkeypatch.setattr(vp, "model_config", lambda _model: _no_deepstack_config())
    code, result = _stage2(
        tmp_path,
        _images(tmp_path / "images", [(64, 64), (32, 64)]),
        "--continuation-tokens",
        "20",
        "--prompt-turns",
        "2",
    )
    assert code == 0
    assert result["encoders"]["trainer"]["deepstack_levels"] == (1 if deepstack else 0)
    assert (result["perturbation_check"]["deepstack"] is None) is (not deepstack)
    assert result["injection_self_check"]["bitwise_equal"] is True
    assert result["perturbation_check"]["moved"] is True


class FakeSampler(vs.SamplerBackend):
    """vLLM's side on CPU: the trainer LM itself, its encoder output nudged (or refused) as a test needs."""

    name = "fake"

    def __init__(self, lm, *, encoder_delta=1e-3, refuse_embeds=None, refuse_encode=None):
        self.lm, self.encoder_delta = lm, encoder_delta
        self.refuse_embeds, self.refuse_encode = refuse_embeds, refuse_encode
        self.scored = []

    def encode(self, pixels, grids):
        if self.refuse_encode:
            raise vp.ProbeRefusal(self.refuse_encode)
        return vs.trainer_embeddings(self.lm, pixels, grids).perturbed(self.encoder_delta)

    def score(self, prompt, continuation, grids, *, pixels=None, embeddings=None):
        if embeddings is not None and self.refuse_embeds:
            raise vp.ProbeRefusal(self.refuse_embeds)
        self.scored.append("pixels" if pixels is not None else "embeds" if embeddings is not None else "text")
        if grids is None:
            positions = vs._text_positions(len(prompt) + len(continuation))
        else:
            positions, _ = vp.trainer_positions(list(prompt) + list(continuation), grids, 2)
        if pixels is not None:
            embeddings = self.encode(pixels, grids)
        out = vs.trainer_lm_logprobs(self.lm, prompt, continuation, positions, grids, embeddings=embeddings)
        return out + 1e-3  # the "sampler LM" differs by a constant


def _with_fake(monkeypatch, **kwargs):
    fake = {}
    real = vs.build_trainer_lm

    def build(config, device, **kw):
        lm = real(config, device, **kw)
        fake["backend"] = FakeSampler(lm, **kwargs)
        monkeypatch.setattr(vs, "SAMPLER_BACKEND", fake["backend"])
        return lm

    monkeypatch.setattr(vs, "build_trainer_lm", build)
    return fake


def test_all_four_cells_and_drifts_with_a_fake_sampler(tmp_path, monkeypatch):
    fake = _with_fake(monkeypatch)
    text = tmp_path / "text.jsonl"
    text.write_text('{"prompt_ids": [10, 11, 12, 20, 21, 30, 31]}\n{"prompt_ids": [10, 11, 22, 21, 30, 31]}\n')
    code, result = _stage2(
        tmp_path,
        _images(tmp_path / "images", [(64, 64), (64, 32)]),
        "--continuation-tokens",
        "25",
        "--prompt-turns",
        "3",
        "--text-prompts",
        str(text),
    )
    assert code == 0
    assert all(result["cells"][name]["available"] for name in CELLS)
    for name in ("production", "matched_enc_sampler", "matched_enc_trainer", "text"):
        assert result["drift"][name]["available"] and result["drift"][name]["tokens"] in (25, 50)
    # The fake's LM differs from the trainer's by exactly -1e-3 per token on its own embeddings.
    matched = result["drift"]["matched_enc_trainer"]
    assert matched["p99_abs"] == pytest.approx(1e-3, rel=1e-3)
    share = result["encoder_share"]
    assert share["available"] and share["kl"] == pytest.approx(
        result["drift"]["production"]["k3"] - result["drift"]["matched_enc_sampler"]["k3"]
    )
    assert sorted(set(fake["backend"].scored)) == ["embeds", "pixels", "text"]
    # The same continuation scored by every cell.
    lengths = {len(result["cells"][n]["logprobs"][0]) for n in CELLS}
    assert lengths == {25}


def test_a_refused_cell_is_never_filled(tmp_path, monkeypatch):
    _with_fake(monkeypatch, refuse_embeds="vLLM takes no deepstack features from outside (fake)")
    code, result = _stage2(tmp_path, _images(tmp_path / "images", [(64, 64)]), "--continuation-tokens", "10")
    assert code == 0
    cell = result["cells"]["enc_trainer__lm_sampler"]
    assert cell == {"available": False, "reason": "vLLM takes no deepstack features from outside (fake)"}
    assert result["drift"]["matched_enc_trainer"]["available"] is False
    assert "deepstack" in result["drift"]["matched_enc_trainer"]["reason"]
    # The other cells ran and their drifts are measured from them alone.
    # matched_enc_sampler now feeds the sampler LM the injected embeddings, which this fake refuses.
    assert result["drift"]["production"]["available"]
    assert result["drift"]["matched_enc_sampler"]["available"] is False
    assert "deepstack" in result["drift"]["matched_enc_sampler"]["reason"]


def test_a_refused_sampler_encoder_refuses_its_cells_by_name(tmp_path, monkeypatch):
    _with_fake(monkeypatch, refuse_encode="vLLM's tower hooks saw no merger (fake)")
    code, result = _stage2(tmp_path, _images(tmp_path / "images", [(64, 64)]), "--continuation-tokens", "10")
    assert code == 0
    cell = result["cells"]["enc_sampler__lm_trainer"]
    assert cell["available"] is False and "saw no merger" in cell["reason"]
    assert result["encoders"]["sampler"]["available"] is False
    assert result["drift"]["matched_enc_sampler"]["available"] is False
    assert result["encoder_share"]["available"] is False


def test_continuation_is_seeded_and_fixed(tmp_path):
    a = vs.seeded_continuation(50, 3, vp.TINY_VOCAB, [vp.TINY_IMAGE_TOKEN, vp.TINY_VISION_START])
    assert a == vs.seeded_continuation(50, 3, vp.TINY_VOCAB, [vp.TINY_IMAGE_TOKEN, vp.TINY_VISION_START])
    assert a != vs.seeded_continuation(50, 4, vp.TINY_VOCAB, [vp.TINY_IMAGE_TOKEN])
    assert vp.TINY_IMAGE_TOKEN not in a and vp.TINY_VISION_START not in a
    with pytest.raises(SystemExit):
        vp.parser().parse_args(["--stage", "3", "--model", "tiny", "--images", "x", "--json", "y"])
    args = vp.parser().parse_args(["--stage", "2", "--model", "tiny", "--images", "x", "--json", "y"])
    assert args.continuation_tokens == 300 and args.seed == 0 and args.text_prompts is None


def test_bad_text_prompts_refuse_by_name(tmp_path):
    images = _images(tmp_path / "images", [(64, 64)])
    code, result = _stage2(tmp_path, images, "--text-prompts", str(tmp_path / "missing.jsonl"))
    assert code == 2 and "is not a file" in result["refused"]
    text = tmp_path / "t.jsonl"
    text.write_text('{"text": "hello"}\n')
    code, result = _stage2(tmp_path, images, "--text-prompts", str(text), name="b.json")
    assert code == 2 and "no tokenizer" in result["refused"]


def test_nonfinite_logprobs_fail_the_run(tmp_path, monkeypatch):
    real = vs.trainer_lm_logprobs

    def nan_on_pixels(*args, pixels=None, **kwargs):
        out = real(*args, pixels=pixels, **kwargs)
        if pixels is not None:
            out = out.clone()
            out[3] = float("nan")
        return out

    monkeypatch.setattr(vs, "trainer_lm_logprobs", nan_on_pixels)
    code, result = _stage2(tmp_path, _images(tmp_path / "images", [(64, 64)]), "--continuation-tokens", "8")
    assert code == 1 and result["nonfinite"] == ["cells/enc_trainer__lm_trainer"]


@pytest.mark.parametrize("deepstack", [True, False])
def test_vllm_encoder_through_stage1_wraps_on_cpu(monkeypatch, deepstack):
    """vLLM's own tower (custom ops on forward_native, as stage 1's CPU tests run it) gives the sampler embeddings
    through stage 1's forward wraps; the trainer LM takes them through the injection path."""
    pytest.importorskip("vllm.model_executor.models.qwen3_vl")
    path = Path(__file__).with_name("test_vision_parity_sampler.py")
    spec = importlib.util.spec_from_file_location("_vp_sampler_for_stage2", path)
    sampler_tests = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sampler_tests)
    sampler_tests._sampler_on_cpu(monkeypatch)
    from arctic_platform.correctness.diagnostics import vision_swap_vllm as vsv

    config = vs.tiny_lm_config(vp.tiny_config() if deepstack else _no_deepstack_config())
    lm = vs.build_trainer_lm(config, "cpu")
    backend = object.__new__(vsv.VllmBackend)  # no engine: only the encoder runs
    backend.config, backend.trainer_visual, backend.model = config, lm.model.visual, "tiny"
    grids = torch.tensor([[1, 4, 4], [1, 4, 6]])
    pixels = torch.randn(int(grids.prod(-1).sum()), 1536, generator=torch.Generator().manual_seed(2)).bfloat16()
    backend.sampler_pixels = lambda _grids: pixels  # vLLM's processor needs a checkpoint; same pixels here
    theirs = backend.encode(torch.zeros(1), grids)
    ours = vs.trainer_embeddings(lm, pixels, grids)
    assert [t.shape for t in theirs.merger] == [t.shape for t in ours.merger] == [(4, 64), (6, 64)]
    assert len(theirs.deepstack) == len(ours.deepstack) == (1 if deepstack else 0)
    for a, b in zip(theirs.merger + theirs.deepstack, ours.merger + ours.deepstack):
        assert vp.compare(a.float(), b.float())["cos_min"] > 0.99
    prompt = vp.build_prompt(grids, 2, 2)
    cont = vs.seeded_continuation(16, 0, vp.TINY_VOCAB, [vp.TINY_IMAGE_TOKEN])
    positions, _ = vp.trainer_positions(prompt + cont, grids, 2)
    out = vs.trainer_lm_logprobs(lm, prompt, cont, positions, grids, embeddings=theirs)
    assert out.shape == (16,) and torch.isfinite(out).all()


def test_sampler_injection_self_check(tmp_path, monkeypatch):
    _with_fake(monkeypatch)
    code, result = _stage2(tmp_path, _images(tmp_path / "images", [(64, 64)]), "--continuation-tokens", "12")
    assert code == 0
    check = result["sampler_injection_self_check"]
    # The fake's own path is its embedding path on its own encoder output: bitwise.
    assert check["available"] and check["bitwise_equal"] is True and check["max_abs"] == 0.0


def test_sampler_injection_self_check_reports_a_difference(tmp_path, monkeypatch):
    fake = _with_fake(monkeypatch)
    real_score = FakeSampler.score

    def score(self, prompt, continuation, grids, *, pixels=None, embeddings=None):
        out = real_score(self, prompt, continuation, grids, pixels=pixels, embeddings=embeddings)
        return out + (1e-2 if embeddings is not None else 0.0)  # an embedding input that is not the own path

    monkeypatch.setattr(FakeSampler, "score", score)
    code, result = _stage2(tmp_path, _images(tmp_path / "images", [(64, 64)]), "--continuation-tokens", "12")
    assert code == 0 and fake["backend"].scored
    check = result["sampler_injection_self_check"]
    assert check["bitwise_equal"] is False and check["max_abs"] == pytest.approx(1e-2, rel=1e-3)


def test_sampler_injection_self_check_on_cpu_says_why(tmp_path):
    code, result = _stage2(tmp_path, _images(tmp_path / "images", [(64, 64)]), "--continuation-tokens", "8")
    assert code == 0
    check = result["sampler_injection_self_check"]
    assert check["available"] is False and "CUDA" in check["reason"]


def test_vllm_sampler_pixels_refuse_other_grids(monkeypatch):
    pytest.importorskip("vllm.model_executor.layers.fusion.mm_input_norm")
    from arctic_platform.correctness.diagnostics import vision_swap_vllm as vsv

    monkeypatch.setattr(
        vp, "checkpoint_sampler_raw_patches", lambda *a: (torch.zeros(16, 1536), torch.tensor([[1, 2, 8]]), None)
    )
    backend = object.__new__(vsv.VllmBackend)
    backend.config, backend.model, backend.images = vp.tiny_config(), "org/ckpt", []
    with pytest.raises(vp.ProbeRefusal, match="not the same images"):
        backend.sampler_pixels(torch.tensor([[1, 4, 4]]))


def test_matched_enc_sampler_feeds_both_lms_bit_identical_embeddings(tmp_path, monkeypatch):
    fake = _with_fake(monkeypatch)
    seen = []
    real_score, real_inject = FakeSampler.score, vs.trainer_lm_logprobs

    def score(self, prompt, continuation, grids, *, pixels=None, embeddings=None):
        if embeddings is not None:
            seen.append(("lm_sampler", embeddings.concatenated().clone()))
        return real_score(self, prompt, continuation, grids, pixels=pixels, embeddings=embeddings)

    def trainer(lm, prompt, continuation, positions, grids, *, pixels=None, embeddings=None):
        if embeddings is not None:
            seen.append(("lm_trainer", embeddings.concatenated().clone()))
        return real_inject(lm, prompt, continuation, positions, grids, pixels=pixels, embeddings=embeddings)

    monkeypatch.setattr(FakeSampler, "score", score)
    monkeypatch.setattr(vs, "trainer_lm_logprobs", trainer)
    code, result = _stage2(tmp_path, _images(tmp_path / "images", [(64, 64)]), "--continuation-tokens", "10")
    assert code == 0
    assert result["drift"]["matched_enc_sampler"]["available"]
    assert result["matched_enc_sampler_cells"]["lm_sampler_injected"]["available"]
    trainer_side = [t for who, t in seen if who == "lm_trainer"]
    sampler_side = [t for who, t in seen if who == "lm_sampler"]
    # Every tensor the sampler LM was fed (enc_trainer, enc_sampler in the matched cell and its self-check) is
    # bit-identical to one the trainer LM was fed, and enc_sampler (distinct from enc_trainer here) is among them.
    assert sampler_side and all(any(torch.equal(s, t) for t in trainer_side) for s in sampler_side)
    distinct = [s for s in sampler_side if not torch.equal(s, sampler_side[0])]
    assert distinct, "the fake's enc_sampler differs from enc_trainer, so both must reach the sampler LM"
    assert fake["backend"].scored.count("embeds") >= 2


def test_a_non_refusal_exception_from_vllm_refuses_the_cell_by_name(tmp_path, monkeypatch):
    _with_fake(monkeypatch)
    real = FakeSampler.score

    def score(self, prompt, continuation, grids, *, pixels=None, embeddings=None):
        if pixels is not None:
            raise RuntimeError("boom (fake generate)")
        return real(self, prompt, continuation, grids, pixels=pixels, embeddings=embeddings)

    monkeypatch.setattr(FakeSampler, "score", score)
    code, result = _stage2(tmp_path, _images(tmp_path / "images", [(64, 64)]), "--continuation-tokens", "10")
    assert code == 0
    assert result["cells"]["enc_sampler__lm_sampler"] == {
        "available": False,
        "reason": "RuntimeError: boom (fake generate)",
    }


def test_a_failing_trainer_cell_does_not_crash_the_self_checks(tmp_path, monkeypatch):
    _with_fake(monkeypatch)
    real = vs.trainer_lm_logprobs

    def trainer(lm, prompt, continuation, positions, grids, *, pixels=None, embeddings=None):
        if pixels is not None:
            raise ValueError("no trainer logprobs")
        return real(lm, prompt, continuation, positions, grids, pixels=pixels, embeddings=embeddings)

    monkeypatch.setattr(vs, "trainer_lm_logprobs", trainer)
    code, result = _stage2(tmp_path, _images(tmp_path / "images", [(64, 64)]), "--continuation-tokens", "10")
    assert code == 0
    assert result["cells"]["enc_trainer__lm_trainer"]["available"] is False
    assert result["injection_self_check"]["available"] is False


def test_the_engine_budget_fits_beside_the_trainer_lm():
    from arctic_platform.correctness.diagnostics import vision_swap_vllm as vsv

    gib = vsv.GIB
    # 141 GB GPU, 54 GB trainer already resident: vLLM asks utilization * total and needs that much FREE.
    total, free = 141 * gib, 87 * gib
    utilization = vsv.engine_budget(free, total)
    assert utilization * total <= free - vsv.TRAINER_HEADROOM_BYTES
    assert 0.5 <= utilization <= 0.6
    assert utilization < 0.92  # vLLM's default would have been refused
    with pytest.raises(vp.ProbeRefusal, match="cannot get"):
        vsv.engine_budget(10 * gib, total)


def test_the_engine_is_built_with_a_budget_it_can_meet(tmp_path, monkeypatch):
    from types import SimpleNamespace

    vllm = pytest.importorskip("vllm")

    from arctic_platform.correctness.diagnostics import vision_swap_vllm as vsv

    gib = vsv.GIB
    built = {}

    class FakeLLM:
        def __init__(self, **kwargs):
            built.update(kwargs)

    monkeypatch.setitem(vars(vllm), "LLM", FakeLLM)
    monkeypatch.setattr(vsv, "cuda_memory", lambda: (87 * gib, 141 * gib))
    _images(tmp_path / "images", [(64, 64)])
    args = SimpleNamespace(model="some/checkpoint", images=str(tmp_path / "images"), seed=0)
    lm = SimpleNamespace(model=SimpleNamespace(visual=None))
    backend = vsv.VllmBackend(args, None, lm)
    # vLLM 0.35.0 raises at startup when free memory < gpu_memory_utilization * total.
    assert built["gpu_memory_utilization"] * 141 * gib <= 87 * gib
    assert built["enforce_eager"] is True and built["max_model_len"] == vsv.MAX_MODEL_LEN
    assert backend.engine_config["gpu_memory_utilization"] == built["gpu_memory_utilization"]
    assert backend.engine_config["free_gib_at_engine_build"] == 87.0


def test_self_check_passed_is_false_unless_bitwise_equal(tmp_path, monkeypatch):
    real = vs.trainer_checks

    def off_by_a_hair(*args, **kwargs):
        self_check, perturbation = real(*args, **kwargs)
        return {**self_check, "bitwise_equal": False, "max_abs": 1e-7}, {**perturbation, "moved": False}

    monkeypatch.setattr(vs, "trainer_checks", off_by_a_hair)
    code, result = _stage2(tmp_path, _images(tmp_path / "images", [(64, 64)]), "--continuation-tokens", "10")
    assert result["self_check"]["passed"] is False and result["self_check"]["max_abs"] == 1e-7
    assert result["perturbation"]["detected"] is False


class _MetaLM(torch.nn.Module):
    """A fake trainer model whose weights live on the ``meta`` device (bf16): on a CPU host, a device as distinct
    from the caller's CPU tensors as CUDA is. Its forwards assert every input is on the weights' device and dtype."""

    def __init__(self, sizes, hidden=8, levels=1):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.visual = torch.nn.Linear(4, 4, device="meta", dtype=torch.bfloat16)
        self.model.language_model = torch.nn.Linear(4, 4, device="meta", dtype=torch.bfloat16)
        self.sizes, self.hidden, self.levels = sizes, hidden, levels
        self.seen = []
        self.model.get_image_features = self.get_image_features

    def _check(self, name, value, dtype=None):
        assert value.device.type == "meta", f"{name} on {value.device}, the model on meta"
        if dtype is not None:
            assert value.dtype == dtype, f"{name} is {value.dtype}, the model {dtype}"
        self.seen.append(name)

    def get_image_features(self, pixels, grids, return_dict=True):
        from types import SimpleNamespace

        self._check("pixel_values", pixels, torch.bfloat16)
        self._check("image_grid_thw", grids)
        merger = tuple(torch.zeros(n, self.hidden) for n in self.sizes)
        deepstack = [tuple(torch.zeros(n, self.hidden) for n in self.sizes) for _ in range(self.levels)]
        return SimpleNamespace(pooler_output=merger, deepstack_features=deepstack)


def test_trainer_embeddings_moves_pixels_and_grids_to_the_towers_device_and_dtype():
    lm = _MetaLM([4])
    pixels = torch.randn(16, 12, dtype=torch.float32)  # CPU, fp32: neither the tower's device nor its dtype
    embeddings = vs.trainer_embeddings(lm, pixels, torch.tensor([[1, 4, 4]]))
    assert lm.seen == ["pixel_values", "image_grid_thw"]
    assert embeddings.merger[0].device.type == "cpu" and len(embeddings.deepstack) == 1


@pytest.mark.parametrize("path", ["pixels", "embeddings", "text"])
def test_every_lm_input_goes_to_the_models_device_and_dtype(path):
    """The bug class (CPU tensors into a CUDA model) on the teacher-forced scoring inputs: the ids
    (prompt + continuation), the positions, the pixels and grids, and the injected embeddings."""
    lm = _MetaLM([4])
    ids = [1, 2, 3, 4, 5, 6]
    positions = torch.arange(len(ids)).unsqueeze(0).expand(3, -1).clone()
    grids = torch.tensor([[1, 4, 4]]) if path != "text" else None
    pixels = torch.randn(16, 12) if path == "pixels" else None
    embeddings = (
        vs.Embeddings([torch.randn(4, 8, dtype=torch.float32)], [torch.randn(4, 8)], "cpu fp32")
        if path == "embeddings"
        else None
    )
    kwargs = vs._lm_kwargs(lm, ids, positions, grids, pixels, embeddings)
    lm._check("input_ids", kwargs["input_ids"])
    lm._check("position_ids", kwargs["position_ids"])
    if path == "pixels":
        lm._check("pixel_values", kwargs["pixel_values"], torch.bfloat16)
    if grids is not None:
        lm._check("image_grid_thw", kwargs["image_grid_thw"])
    if path == "embeddings":
        features = kwargs["mm_encoder_outputs"]["image"]
        for t in features.pooler_output:
            lm._check("merger", t, torch.bfloat16)
        for level in features.deepstack_features:
            for t in level:
                lm._check("deepstack", t, torch.bfloat16)


class _RealNorm(torch.nn.Module):
    """A non-identity input norm (as the engine's tower has for Qwen3-VL): x / 2 + 1, in the tower's dtype."""

    input_dtype = torch.float32

    def forward(self, x, dtype):
        return (x.to(torch.float32) / 2 + 1).to(dtype)


class _FakeEngineTower(torch.nn.Module):
    def __init__(self, norm):
        super().__init__()
        self.input_norm, self.dtype = norm, torch.bfloat16
        self.weight = torch.nn.Parameter(torch.ones(1))

    def forward(self, x, grid_thw):
        return self.input_norm(x, self.dtype) * 3


def _engine_round_trip(value):
    """What V1 multiprocessing does to a utility result: the engine core wraps it in ``UtilityResult`` and encodes
    it with vLLM's ``MsgpackEncoder``; the client decodes it with ``MsgpackDecoder`` (CPU only, real vLLM code)."""
    from vllm.v1.serial_utils import MsgpackDecoder
    from vllm.v1.serial_utils import MsgpackEncoder
    from vllm.v1.serial_utils import UtilityResult

    return MsgpackDecoder(UtilityResult).decode(MsgpackEncoder().encode(UtilityResult(value))).result


class _FakeLLM:
    """``LLM.apply_model`` as under the default multiprocess engine: ``fn``'s result crosses the process boundary."""

    def __init__(self, visual):
        self.visual = visual

    def apply_model(self, fn):
        return _engine_round_trip([fn(types.SimpleNamespace(visual=self.visual))])


def _comparison(norm, raw, normalised, llm=None):
    from arctic_platform.correctness.diagnostics import vision_swap_vllm as vsv

    backend = object.__new__(vsv.VllmBackend)
    backend.llm = llm or _FakeLLM(_FakeEngineTower(norm))
    embeddings = vs.Embeddings([(normalised.float() * 3).bfloat16()], [], "fake")
    return backend.compare_with_engine_tower(normalised, torch.tensor([[1, 2, 2]]), embeddings, raw)


class _InProcessLLM(_FakeLLM):
    """``apply_model`` without the process boundary (no vLLM needed): the vLLM-free copies below use it."""

    def apply_model(self, fn):
        return [fn(types.SimpleNamespace(visual=self.visual))]


def test_engine_tower_comparison_feeds_a_real_input_norm_raw_patches_in_process():
    """vLLM-free copy of the round-trip test below (the repo's CPU unit job has no vLLM)."""
    raw = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    normalised = (raw / 2 + 1).bfloat16()
    result = _comparison(_RealNorm(), raw, normalised, llm=_InProcessLLM(_FakeEngineTower(_RealNorm())))
    assert result["bitwise_equal"] is True and "raw patches" in result["fed"]
    # The engine's own tower dtype (visual.dtype) is recorded: config.dtype_sampler_engine_tower in stage 2.
    assert result["engine_visual_dtype"] == "bfloat16"
    twice = _FakeEngineTower(_RealNorm())(normalised, None)
    assert not torch.equal(twice, (normalised.float() * 3).bfloat16())


def test_engine_tower_comparison_feeds_an_identity_norm_the_normalised_pixels_in_process():
    """vLLM-free copy of the round-trip test below."""

    class Identity(torch.nn.Module):
        input_dtype = None

        def forward(self, x, dtype):
            return x.to(dtype)

    normalised = torch.arange(8, dtype=torch.float32).reshape(4, 2).bfloat16()
    result = _comparison(Identity(), torch.zeros(4, 2), normalised, llm=_InProcessLLM(_FakeEngineTower(Identity())))
    assert result["bitwise_equal"] is True and "normalised pixels" in result["fed"]


def test_engine_tower_comparison_feeds_a_real_input_norm_raw_patches(insecure_serialization):
    raw = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    normalised = (raw / 2 + 1).bfloat16()  # what the rebuilt tower is fed
    result = _comparison(_RealNorm(), raw, normalised)
    assert result["bitwise_equal"] is True and "raw patches" in result["fed"]
    # Feeding the already-normalised pixels to the real norm would normalise twice: the false mismatch.
    twice = _FakeEngineTower(_RealNorm())(normalised, None)
    assert not torch.equal(twice, (normalised.float() * 3).bfloat16())


def test_engine_tower_comparison_feeds_an_identity_norm_the_normalised_pixels(insecure_serialization):
    class Identity(torch.nn.Module):
        input_dtype = None

        def forward(self, x, dtype):
            return x.to(dtype)

    normalised = torch.arange(8, dtype=torch.float32).reshape(4, 2).bfloat16()
    result = _comparison(Identity(), torch.zeros(4, 2), normalised)
    assert result["bitwise_equal"] is True and "normalised pixels" in result["fed"]


def test_image_embeds_failure_refuses_the_injection_check_by_name():
    refused = vs.unavailable("RuntimeError: image_embeds: boom")
    own = {"available": True, "logprobs": [torch.zeros(2)]}
    check = vs.sampler_injection_check(object(), None, own, object(), None, refused)
    assert check["available"] is False and "RuntimeError: image_embeds: boom" in check["reason"]
    ok = {"available": True, "logprobs": [torch.zeros(2)]}
    again = vs.sampler_injection_check(object(), None, ok, object(), None, ok)
    assert again["available"] is True and again["bitwise_equal"] is True


def _stage2_run(tmp_path):
    return _stage2(tmp_path, _images(tmp_path / "images", [(64, 64)]), "--continuation-tokens", "8")


def test_an_engine_failing_on_image_embeds_refuses_by_name_without_a_traceback(tmp_path, monkeypatch):
    _with_fake(monkeypatch)
    real = FakeSampler.score

    def score(self, prompt, continuation, grids, *, pixels=None, embeddings=None):
        if embeddings is not None:
            raise RuntimeError("image_embeds: boom")
        return real(self, prompt, continuation, grids, pixels=pixels, embeddings=embeddings)

    monkeypatch.setattr(FakeSampler, "score", score)
    code, result = _stage2_run(tmp_path)
    assert code == 0
    check = result["sampler_injection_self_check"]
    assert check["available"] is False and "RuntimeError: image_embeds: boom" in check["reason"]
    assert result["cells"][vs.cell_name("sampler", "sampler")]["available"] is True


def test_a_trainer_failing_inside_a_check_refuses_the_checks_by_name(tmp_path, monkeypatch):
    _with_fake(monkeypatch)
    real = vs.trainer_lm_logprobs

    def logprobs(lm, prompt, continuation, positions, grids, *, pixels=None, embeddings=None):
        if embeddings is not None and getattr(embeddings, "source", "") != "vLLM Qwen3_VisionTransformer":
            raise MemoryError("out of memory (fake)")
        return real(lm, prompt, continuation, positions, grids, pixels=pixels, embeddings=embeddings)

    monkeypatch.setattr(vs, "trainer_lm_logprobs", logprobs)
    code, result = _stage2_run(tmp_path)
    assert code == 0
    for key in ("self_check", "perturbation"):
        assert result[key]["available"] is False and "injection checks failed" in result[key]["reason"]


def test_a_trainer_tower_failing_refuses_the_cells_that_need_its_embeddings(tmp_path, monkeypatch):
    _with_fake(monkeypatch)

    def boom(lm, pixels, grids):
        raise RuntimeError("tower forward: boom")

    monkeypatch.setattr(vs, "trainer_embeddings", boom)
    code, result = _stage2_run(tmp_path)
    assert code == 0
    assert result["self_check"]["available"] is False and "tower forward: boom" in result["self_check"]["reason"]
    assert (
        result["cells"][vs.cell_name("trainer", "trainer")]["available"] is True
    )  # the pixel path needs no extra forward


@pytest.fixture
def insecure_serialization(monkeypatch):
    """vLLM's own Msgpack round trip, so the tests using it need vLLM (the CPU unit job installs none: they skip)."""
    pytest.importorskip("vllm.v1.serial_utils")
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")  # what VllmBackend.__init__ sets


def test_a_tuple_does_not_survive_the_engine_boundary_and_a_dict_does(insecure_serialization):
    tensor = torch.arange(6, dtype=torch.float32).reshape(2, 3).bfloat16()
    ((theirs, kind),) = _engine_round_trip([(tensor, "fed")])
    assert not isinstance(theirs, torch.Tensor)  # the tuple is typed as a whole: a raw [dtype, shape, data] list
    with pytest.raises(AttributeError):
        theirs.shape
    (result,) = _engine_round_trip([{"out": tensor, "fed": "fed", "missing": None}])
    assert isinstance(result["out"], torch.Tensor) and torch.equal(result["out"], tensor) and result["fed"] == "fed"


def test_engine_tower_comparison_survives_the_engine_boundary(insecure_serialization):
    raw = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    result = _comparison(_RealNorm(), raw, (raw / 2 + 1).bfloat16())
    assert result["available"] is True and result["bitwise_equal"] is True and result["max_abs"] == 0.0


def test_a_missing_raw_is_its_own_reason(insecure_serialization):
    normalised = torch.zeros(4, 2).bfloat16()
    result = _comparison(_RealNorm(), None, normalised)
    assert result["available"] is False and "raw patches are unknown" in result["reason"]
    assert "not reachable" not in result["reason"]


def test_a_failing_comparison_is_a_reason_not_an_exception():  # no round trip: runs without vLLM
    class Garbled(_FakeLLM):
        def apply_model(self, fn):
            fn(types.SimpleNamespace(visual=self.visual))
            return [{"out": ["bfloat16", [4, 2], b""], "fed": "raw", "missing": None}]  # what a tuple used to give

    raw = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    result = _comparison(_RealNorm(), raw, (raw / 2 + 1).bfloat16(), llm=Garbled(_FakeEngineTower(_RealNorm())))
    assert result["available"] is False and "comparison failed" in result["reason"]


class _EngineReturningRaw(_FakeLLM):
    """An engine whose tower output comes back undecoded (what the old tuple result gave): the comparison fails."""

    def apply_model(self, fn):
        return [{"out": ["bfloat16", [4, 64], b""], "fed": "raw patches", "missing": None}]


class _EngineRaising(_FakeLLM):
    def apply_model(self, fn):
        raise RuntimeError("engine core died")


@pytest.mark.parametrize("failure", ["undecoded_output", "engine_raises", "comparison_raises"])
def test_a_raising_tower_comparison_leaves_the_sampler_encoder_set(tmp_path, monkeypatch, failure):
    """vLLM's own tower on CPU (stage 1's ``_sampler_on_cpu``) through the real ``VllmBackend.encode`` in stage 2;
    whatever the side comparison with the engine's tower does, enc["sampler"] stays set and its cells run."""
    pytest.importorskip("vllm.model_executor.models.qwen3_vl")
    path = Path(__file__).with_name("test_vision_parity_sampler.py")
    spec = importlib.util.spec_from_file_location("_vp_sampler_for_stage2_cmp", path)
    sampler_tests = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sampler_tests)
    sampler_tests._sampler_on_cpu(monkeypatch)
    from arctic_platform.correctness.diagnostics import vision_swap_vllm as vsv

    fake = _with_fake(monkeypatch)
    patched = vs.build_trainer_lm

    def build(config, device, **kw):
        lm = patched(config, device, **kw)
        backend = object.__new__(vsv.VllmBackend)  # no engine start: only encode and its tower comparison run
        backend.config, backend.trainer_visual, backend.model = config, lm.model.visual, "tiny"
        backend.raw_patches = torch.zeros(1)
        backend.llm = _EngineRaising(None) if failure == "engine_raises" else _EngineReturningRaw(None)
        if failure == "comparison_raises":

            def boom(*args, **kwargs):
                raise RuntimeError("comparison: boom")

            backend.compare_with_engine_tower = boom

        def encode(pixels, grids):
            backend.sampler_pixels = lambda _grids: pixels.bfloat16()  # vLLM's processor needs a checkpoint
            out = vsv.VllmBackend.encode(backend, pixels, grids)
            fake["backend"].tower_comparison = backend.tower_comparison
            return out

        fake["backend"].encode = encode
        return lm

    monkeypatch.setattr(vs, "build_trainer_lm", build)
    code, result = _stage2_run(tmp_path)
    assert code == 0
    assert result["encoders"]["sampler"]["available"] is True
    assert result["cells"][vs.cell_name("sampler", "trainer")]["available"] is True
    comparison = result["sampler_tower_comparison"]
    assert comparison["available"] is False
    expected = {
        "undecoded_output": "comparison failed (TypeError",
        "engine_raises": "engine tower not reachable (RuntimeError: engine core died)",
        "comparison_raises": "comparison failed (RuntimeError: comparison: boom)",
    }[failure]
    assert expected in comparison["reason"]


class _ExpandingEngine:
    """vLLM 0.35.0's prompt handling for Qwen3-VL on CPU: the processor ALWAYS applies its prompt updates
    (``_maybe_apply_prompt_updates``), each ``image_token_id`` becoming ``grid.prod() / merge**2`` of them, for pixel
    items and ``image_embeds`` dict items alike; then a logprob per prompt position, and sampled tokens."""

    def __init__(self, grids, merge=2, extra=0):
        self.grids, self.merge, self.extra = grids, merge, extra
        self.sent = []

    def generate(self, requests, params, use_tqdm=False):
        (request,) = requests
        self.sent.append(request)
        image = vp.TINY_IMAGE_TOKEN
        data = request.get("multi_modal_data", {}).get("image")
        grids = data["image_grid_thw"] if isinstance(data, dict) else self.grids
        counts = [int(g.prod()) // self.merge**2 + self.extra for g in grids] if data is not None else []
        ids = []
        for token in request["prompt_token_ids"]:  # the first image token per item is replaced, expanded or not
            ids.extend([image] * counts.pop(0) if token == image and counts else [token])
        entry = types.SimpleNamespace(logprob=-0.5)
        logprobs = [None] + [{token: entry} for token in ids[1:]]
        sampled = [7] * int(params.max_tokens)
        return [
            types.SimpleNamespace(
                prompt_token_ids=ids, prompt_logprobs=logprobs, outputs=[types.SimpleNamespace(token_ids=sampled)]
            )
        ]


def _expanding_backend(grids, **kwargs):
    from arctic_platform.correctness.diagnostics import vision_swap_vllm as vsv

    backend = object.__new__(vsv.VllmBackend)
    backend.config = vs.tiny_lm_config(vp.tiny_config())
    backend.images = ["image 1", "image 2"]
    backend.llm = _ExpandingEngine(grids, **kwargs)
    return backend


@pytest.mark.parametrize("path", ["pixels", "embeddings"])
def test_vllm_gets_the_unexpanded_prompt_and_its_expansion_is_the_trainers(path):
    pytest.importorskip("vllm")
    grids = torch.tensor([[1, 4, 4], [1, 4, 6]])
    prompt = vp.build_prompt(grids, 2, 2)
    continuation = [40, 41, 42]
    backend = _expanding_backend(grids)
    if path == "pixels":
        out = backend.score(prompt, continuation, grids, pixels=torch.zeros(1))
    else:
        merger = [torch.zeros(4, 64), torch.zeros(6, 64)]
        out = backend.score(prompt, continuation, grids, embeddings=vs.Embeddings(merger, [], "fake"))
    assert out.tolist() == [-0.5, -0.5, -0.5]
    sent = backend.llm.sent[0]["prompt_token_ids"]
    assert sent.count(vp.TINY_IMAGE_TOKEN) == 2  # one placeholder per image
    for at in [i for i, t in enumerate(sent) if t == vp.TINY_IMAGE_TOKEN]:
        assert sent[at - 1] == vp.TINY_VISION_START and sent[at + 1] == vp.TINY_VISION_END
    assert backend.sample(prompt, grids, torch.zeros(1), 4, 0) == [7, 7, 7, 7]
    assert backend.llm.sent[-1]["prompt_token_ids"].count(vp.TINY_IMAGE_TOKEN) == 2


def test_a_vllm_expansion_unlike_the_trainers_refuses_with_the_first_differing_position():
    pytest.importorskip("vllm")
    grids = torch.tensor([[1, 4, 4]])
    prompt = vp.build_prompt(grids, 2, 1)
    backend = _expanding_backend(grids, extra=1)  # one image token more than the trainer's
    with pytest.raises(vp.ProbeRefusal, match="first|position") as refusal:
        backend.score(prompt, [40, 41], grids, pixels=torch.zeros(1))
    first = prompt.index(vp.TINY_VISION_END)  # where vLLM still has an image token
    assert f"at position {first} " in str(refusal.value)
    assert f"vLLM {vp.TINY_IMAGE_TOKEN}, trainer {vp.TINY_VISION_END}" in str(refusal.value)


def test_image_tokens_outside_their_vision_markers_refuse_by_name():
    from arctic_platform.correctness.diagnostics import vision_swap_vllm as vsv

    config = vs.tiny_lm_config(vp.tiny_config())
    with pytest.raises(vp.ProbeRefusal, match="not inside"):
        vsv.collapse_image_tokens([10, vp.TINY_IMAGE_TOKEN, vp.TINY_IMAGE_TOKEN, 11], config, 1)
    with pytest.raises(vp.ProbeRefusal, match="2 image token runs for 1 images"):
        vsv.collapse_image_tokens(vp.build_prompt(torch.tensor([[1, 2, 2], [1, 2, 2]]), 2, 1), config, 1)
