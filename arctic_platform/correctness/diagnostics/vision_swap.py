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

"""Stage 2 of the vision parity probe: the encoder x LM swap.

Four cells, ``logprobs[enc][lm]`` for encoder in {trainer, sampler} and LM in {trainer, sampler}, all scoring the
same fixed continuation tokens of the same prompts with teacher forcing (a paired design). The drift between two
cells, over continuation tokens, is computed from ``d = a - b`` (``drift``).

- Trainer encoder: the Transformers tower with Arctic's vision hooks (stage 1's), its merger output per image and
  its deepstack features. Sampler encoder: vLLM's own ``Qwen3_VisionTransformer`` (stage 1's), whose output is the
  merger output with the deepstack features concatenated on the last dim.
- Trainer LM on any embeddings: Transformers' ``Qwen3VLModel.forward(mm_encoder_outputs=...)`` replaces the tower's
  output (merger and deepstack) for exactly the image spans; nothing else of the prompt changes.
- Sampler LM on any embeddings: vLLM's own ``image_embeds`` input (``qwen3_vl.py`` ``_process_image_input``), with
  the deepstack features concatenated as vLLM's tower concatenates them (``_compute_deepstack_embeds`` splits them
  off again); the engine needs ``enable_mm_embeds``.

A cell that cannot run says why (``available: false`` and ``reason``), and every drift whose cells did not both run
says so too: no cell's numbers are ever put in place of another's.
"""

from __future__ import annotations

import contextlib
import copy
import json
import os
from pathlib import Path
from typing import Any
from typing import Callable
from typing import Dict
from typing import List
from typing import Optional
from typing import Sequence
from typing import Tuple

import torch

ENCODERS = ("trainer", "sampler")
LMS = ("trainer", "sampler")
CLIP_LOW, CLIP_HIGH = 0.8, 1.2
WINDOW = 300
DEFAULT_CONTINUATION_TOKENS = 300
# The perturbation the injection check adds to every injected merger feature.
PERTURBATION = 1e-2
DEEPSTACK_PERTURBATION = 1.0


def cell_name(enc: str, lm: str) -> str:
    return f"enc_{enc}__lm_{lm}"


# ----------------------------------------------------------------------------------------------- the drift math


def _quantile(values: torch.Tensor, q: float) -> float:
    return float(torch.quantile(values, q).item())


def drift_metrics(a: torch.Tensor, b: torch.Tensor) -> Dict[str, Any]:
    """The drift of logprobs *a* against *b* (same tokens), in float64, over all tokens given.

    ``d = a - b``; ``k3`` is ``mean(exp(d) - 1 - d)``; ``ratio_std`` the (population) standard deviation of
    ``exp(d)``; ``clip_frac`` the fraction of ``exp(d)`` outside ``[0.8, 1.2]``; ``p99_abs`` / ``p999_abs`` the
    99th and 99.9th percentiles of ``|d|`` (linear interpolation).
    """
    a = a.to(torch.float64).reshape(-1)
    b = b.to(torch.float64).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"drift of {list(a.shape)} against {list(b.shape)} tokens")
    if a.numel() == 0:
        return {"tokens": 0, "k3": None, "ratio_std": None, "clip_frac": None, "p99_abs": None, "p999_abs": None}
    d = a - b
    ratio = torch.exp(d)
    absd = d.abs()
    return {
        "tokens": int(d.numel()),
        "k3": float((ratio - 1 - d).mean()),
        "ratio_std": float(ratio.std(unbiased=False)),
        "clip_frac": float(((ratio < CLIP_LOW) | (ratio > CLIP_HIGH)).double().mean()),
        "p99_abs": _quantile(absd, 0.99),
        "p999_abs": _quantile(absd, 0.999),
    }


def drift(a: Sequence[torch.Tensor], b: Sequence[torch.Tensor], window: int = WINDOW) -> Dict[str, Any]:
    """``drift_metrics`` over every prompt's continuation tokens, and over each prompt's first *window* tokens."""
    if len(a) != len(b):
        raise ValueError(f"{len(a)} prompts against {len(b)}")
    full = drift_metrics(torch.cat([x.reshape(-1) for x in a]), torch.cat([x.reshape(-1) for x in b]))
    head = drift_metrics(
        torch.cat([x.reshape(-1)[:window] for x in a]), torch.cat([x.reshape(-1)[:window] for x in b])
    )
    return {"available": True, "reason": None, **full, f"first_{window}": head}


def unavailable(reason: str) -> Dict[str, Any]:
    return {"available": False, "reason": reason}


def drift_between(cells: Dict[str, Dict[str, Any]], first: str, second: str) -> Dict[str, Any]:
    """The drift of cell *first* against cell *second*, only from cells that ran."""
    missing = [name for name in (first, second) if not cells.get(name, {}).get("available")]
    if missing:
        why = "; ".join(f"{name}: {cells.get(name, {}).get('reason') or 'did not run'}" for name in missing)
        return unavailable(f"needs {first} and {second}; not run: {why}")
    return drift(cells[first]["logprobs"], cells[second]["logprobs"])


# --------------------------------------------------------------------------------------------------- embeddings


class Embeddings:
    """One encoder's output for the prompt's images: per-image merger features and the deepstack levels.

    ``merger`` is a list (one ``[tokens_i, hidden]`` per image); ``deepstack`` a list of ``[sum tokens, hidden]``
    (one per deepstack level, empty without deepstack).
    """

    def __init__(self, merger: Sequence[torch.Tensor], deepstack: Sequence[torch.Tensor], source: str):
        self.merger = [t for t in merger]
        self.deepstack = [t for t in deepstack]
        self.source = source

    def concatenated(self) -> torch.Tensor:
        """vLLM's tower layout: ``cat([merger] + deepstack, dim=-1)`` over all images."""
        return torch.cat([torch.cat(self.merger, dim=0)] + list(self.deepstack), dim=-1)

    @classmethod
    def from_concatenated(cls, value: torch.Tensor, sizes: Sequence[int], hidden: int, levels: int, source: str):
        if value.shape[-1] != hidden * (1 + levels):
            raise ValueError(f"{source}: width {value.shape[-1]} is not {hidden} x (1 + {levels} deepstack levels)")
        parts = list(torch.split(value, hidden, dim=-1))
        return cls(list(torch.split(parts[0], list(sizes), dim=0)), parts[1:], source)

    def perturbed(self, delta: float) -> "Embeddings":
        return Embeddings([t + delta for t in self.merger], self.deepstack, self.source + f" + {delta}")


def placement(module: torch.nn.Module) -> Tuple[torch.device, torch.dtype]:
    """``(device, dtype)`` of *module*'s first floating parameter: where (and in what dtype) its inputs must be."""
    for parameter in module.parameters():
        if parameter.is_floating_point():
            return parameter.device, parameter.dtype
    raise ValueError(f"{type(module).__name__} has no floating parameter")


def to_model(module: torch.nn.Module, pixels: Optional[torch.Tensor], grids: Optional[torch.Tensor]):
    """*pixels* onto *module*'s device and dtype, *grids* (integer) onto its device."""
    device, dtype = placement(module)
    return (
        None if pixels is None else pixels.to(device=device, dtype=dtype),
        None if grids is None else grids.to(device=device),
    )


def trainer_embeddings(lm, pixels: torch.Tensor, grids: torch.Tensor) -> Embeddings:
    """The trainer tower's output, through the model's own ``get_image_features`` (Arctic's hooks applied). The
    pixels and grids go to the tower's device and dtype first; the embeddings come back on the CPU."""
    pixels, grids = to_model(lm.model.visual, pixels, grids)
    with torch.no_grad():
        out = lm.model.get_image_features(pixels, grids, return_dict=True)
    # Transformers gives each deepstack level split per image; the probe keeps a level as one [sum tokens, hidden].
    levels = [
        torch.cat(list(level), dim=0) if isinstance(level, (tuple, list)) else level
        for level in (getattr(out, "deepstack_features", None) or [])
    ]
    return Embeddings(
        [t.detach().cpu().clone() for t in out.pooler_output], [t.detach().cpu().clone() for t in levels], "trainer"
    )


# ------------------------------------------------------------------------------------------------- trainer LM


def tiny_lm_config(config):
    """The tiny config with enough text layers for deepstack to reach the continuation's logits.

    Deepstack level k is added to the image positions after text layer k; with no layer after the last level, it
    changes only the image positions' last hidden states, never a continuation token's logprob. The tower's weights
    are the same as with one layer (the tower is initialised first from the same seed).
    """
    config = copy.deepcopy(config)
    levels = len(getattr(config.vision_config, "deepstack_visual_indexes", None) or [])
    config.text_config.num_hidden_layers = max(int(config.text_config.num_hidden_layers), levels + 1)
    return config


def build_trainer_lm(config, device: str, *, table_dtype_interpolation: bool = True):
    """The tiny model whole (tower + LM), seeded exactly as ``build_trainer_tower``, its weights rounded to bf16.

    Its tower is the stage-1 trainer tower (same seed, same rounding, the rotary inv_freq rebuilt in fp32 as training
    leaves it) with Arctic's three vision hooks.
    """
    from transformers import Qwen3VLForConditionalGeneration

    from arctic_platform.correctness.diagnostics import vision_rotary
    from arctic_platform.correctness.diagnostics.vision_parity import TINY_SEED
    from arctic_platform.model.implementations.moe.vlm import interpolate_position_embeddings_in_table_dtype
    from arctic_platform.model.implementations.moe.vlm import keep_attention_local_in
    from arctic_platform.model.implementations.moe.vlm import keep_text_varlen_kwargs_out_of

    torch.manual_seed(TINY_SEED)
    model = Qwen3VLForConditionalGeneration(config).to(torch.bfloat16).to(device).eval()
    visual = model.model.visual
    vision_rotary.init_trainer_rotary_fp32(visual)  # fp32 inv_freq, as stage 1's trainer tower (build_trainer_tower)
    keep_text_varlen_kwargs_out_of(visual)
    keep_attention_local_in(visual)
    if table_dtype_interpolation:
        interpolate_position_embeddings_in_table_dtype(visual)
    return model


def _continuation_logprobs(logits: torch.Tensor, ids: torch.Tensor, prompt_len: int) -> torch.Tensor:
    """fp32 log-softmax logprob of each continuation token (positions ``prompt_len..``), teacher forced."""
    logprobs = torch.log_softmax(logits[0, prompt_len - 1 : -1].float(), dim=-1)
    return logprobs.gather(-1, ids[0, prompt_len:, None]).squeeze(-1)


def _lm_kwargs(lm, ids: List[int], positions, grids, pixels, embeddings) -> Dict[str, Any]:
    """The trainer model's inputs: ids and Arctic's M-RoPE positions, then pixels, injected embeddings, or neither."""
    device, _ = placement(lm)
    kwargs: Dict[str, Any] = {
        "input_ids": torch.tensor([list(ids)], device=device),
        "position_ids": positions[:, None, : len(ids)].to(device),
    }
    if pixels is not None:
        pixels, grids = to_model(lm.model.visual, pixels, grids)
        kwargs.update(pixel_values=pixels, image_grid_thw=grids)
    elif embeddings is not None:
        from transformers.models.qwen3_vl.modeling_qwen3_vl import BaseModelOutputWithDeepstackFeatures

        device, dtype = placement(lm.model.language_model)
        features = BaseModelOutputWithDeepstackFeatures(
            pooler_output=tuple(t.to(device=device, dtype=dtype) for t in embeddings.merger),
            # Each level split per image, as Transformers' own get_image_features returns it.
            deepstack_features=[
                torch.split(t.to(device=device, dtype=dtype), [m.shape[0] for m in embeddings.merger])
                for t in embeddings.deepstack
            ],
        )
        kwargs.update(image_grid_thw=grids.to(device), mm_encoder_outputs={"image": features})
    return kwargs


def trainer_lm_logprobs(
    lm,
    prompt: List[int],
    continuation: List[int],
    positions: torch.Tensor,
    grids: Optional[torch.Tensor],
    *,
    pixels: Optional[torch.Tensor] = None,
    embeddings: Optional[Embeddings] = None,
) -> torch.Tensor:
    """The trainer LM's logprobs of *continuation* after *prompt*: from *pixels* (its normal path), from injected
    *embeddings* (``mm_encoder_outputs``), or with no image (text prompts). *positions* cover prompt + continuation.
    """
    kwargs = _lm_kwargs(lm, list(prompt) + list(continuation), positions, grids, pixels, embeddings)
    with torch.no_grad():
        logits = lm(**kwargs).logits
    return _continuation_logprobs(logits, kwargs["input_ids"], len(prompt)).cpu()


def lm_inputs_embeds(lm, ids: List[int], positions, grids, *, pixels=None, embeddings=None) -> torch.Tensor:
    """The ``inputs_embeds`` the trainer's language model receives (a pre-hook on it), for the span check."""
    seen: Dict[str, torch.Tensor] = {}

    def pre(_module, _args, kwargs):
        seen["inputs_embeds"] = kwargs["inputs_embeds"].detach().clone()

    handle = lm.model.language_model.register_forward_pre_hook(pre, with_kwargs=True)
    try:
        with torch.no_grad():
            lm(**_lm_kwargs(lm, ids, positions, grids, pixels, embeddings))
    finally:
        handle.remove()
    return seen["inputs_embeds"][0].cpu()


# ------------------------------------------------------------------------------------------------ sampler side


class SamplerBackend:
    """vLLM's side of the swap: its encoder, its LM scoring fixed tokens, its sampler. CPU tests give a fake.

    ``encode(pixels, grids) -> Embeddings``; ``score(prompt, continuation, grids, *, pixels=None, embeddings=None)``
    returns the continuation's logprobs (pixels: vLLM's own tower; embeddings: vLLM's ``image_embeds`` input; neither:
    a text prompt); ``sample(prompt, grids, pixels, n, seed)`` returns *n* sampled ids. Any of them may raise
    ``ProbeRefusal`` for a direction it cannot do: that cell then says so.
    """

    name = "sampler"

    def encode(self, pixels, grids) -> Embeddings:  # pragma: no cover - interface
        raise NotImplementedError

    def score(self, prompt, continuation, grids, *, pixels=None, embeddings=None) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError

    def sample(self, prompt, grids, pixels, n: int, seed: int) -> List[int]:  # pragma: no cover
        raise NotImplementedError


# Set by tests (a CPU fake); ``None`` means: vLLM's own backend where it can run (CUDA), else every sampler cell
# says why not.
SAMPLER_BACKEND: Optional[SamplerBackend] = None


def sampler_backend(args, config, trainer_lm) -> Tuple[Optional[SamplerBackend], Optional[str]]:
    """``(backend, None)`` or ``(None, reason)``."""
    if SAMPLER_BACKEND is not None:
        return SAMPLER_BACKEND, None
    from arctic_platform.correctness.diagnostics import vision_parity as vp

    if args.device != "cuda":
        return None, (
            f"vLLM's language model (and its vision tower) run on CUDA only; --device {args.device} runs the "
            "trainer-side cells and the injection checks"
        )
    status = vp.vllm_status(args.device, needs_tower=True)
    if not status["available"]:
        return None, f"vLLM's LM and tower do not run here: {status['reason']}"
    try:
        from arctic_platform.correctness.diagnostics import vision_swap_vllm

        return vision_swap_vllm.VllmBackend(args, config, trainer_lm), None
    except vp.ProbeRefusal as refusal:
        return None, str(refusal)
    except Exception as error:  # noqa: BLE001 - vLLM's side failed to build: a reason, not a crash
        return None, f"vLLM's engine could not be built ({type(error).__name__}: {error})"


# --------------------------------------------------------------------------------------------------- stage 2


def seeded_continuation(n: int, seed: int, vocab: int, exclude: Sequence[int]) -> List[int]:
    """*n* seeded random token ids below *vocab*, none of the *exclude* (image and vision marker) ids."""
    allowed = torch.tensor([t for t in range(vocab) if t not in set(exclude)])
    generator = torch.Generator().manual_seed(int(seed))
    return allowed[torch.randint(0, allowed.numel(), (n,), generator=generator)].tolist()


def read_text_prompts(path: Optional[str], config, model: str) -> List[List[int]]:
    """``--text-prompts``: a JSONL of ``{"prompt_ids": [...]}`` (or ``{"text": ...}`` for a checkpoint's tokenizer)."""
    from arctic_platform.correctness.diagnostics.vision_parity import ProbeRefusal
    from arctic_platform.correctness.diagnostics.vision_parity import is_tiny

    if path is None:
        return []
    file = Path(path)
    if not file.is_file():
        raise ProbeRefusal(f"--text-prompts {path} is not a file")
    prompts: List[List[int]] = []
    tokenizer = None
    for number, line in enumerate(file.read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if "prompt_ids" in row:
            prompts.append([int(t) for t in row["prompt_ids"]])
        elif "text" in row:
            if is_tiny(model):
                raise ProbeRefusal(f"--text-prompts line {number}: the tiny model has no tokenizer; give prompt_ids")
            if tokenizer is None:
                from transformers import AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(model)
            prompts.append(list(tokenizer(row["text"])["input_ids"]))
        else:
            raise ProbeRefusal(f"--text-prompts line {number} has neither prompt_ids nor text")
    if not prompts:
        raise ProbeRefusal(f"--text-prompts {path} holds no prompt")
    return prompts


def _cell(fn: Callable[[], List[torch.Tensor]]) -> Dict[str, Any]:
    from arctic_platform.correctness.diagnostics.vision_parity import ProbeRefusal

    try:
        logprobs = fn()
    except ProbeRefusal as refusal:
        return unavailable(str(refusal))
    except Exception as error:  # noqa: BLE001 - vLLM's generate/processor failed: this cell refuses, by name
        return unavailable(f"{type(error).__name__}: {error}")
    return {"available": True, "reason": None, "logprobs": logprobs}


def _public(cell: Dict[str, Any]) -> Dict[str, Any]:
    out = {k: v for k, v in cell.items() if k != "logprobs"}
    if cell.get("available"):
        out["tokens"] = int(sum(t.numel() for t in cell["logprobs"]))
        out["logprobs"] = [[float(v) for v in t.tolist()] for t in cell["logprobs"]]
    return out


def encoder_share(production: Dict[str, Any], matched: Dict[str, Any]) -> Dict[str, Any]:
    """production minus matched_enc_sampler, for k3 and clip fraction; only when both drifts were measured."""
    if not (production.get("available") and matched.get("available")):
        missing = [n for n, d in (("production", production), ("matched_enc_sampler", matched)) if not d["available"]]
        return {"kl": None, "clip": None, "available": False, "reason": f"not measured: {', '.join(missing)}"}
    return {
        "kl": production["k3"] - matched["k3"],
        "clip": production["clip_frac"] - matched["clip_frac"],
        "available": True,
        "reason": None,
    }


def encoder_distance(
    trainer: Optional[Embeddings], sampler: Optional[Embeddings], reasons: Dict[str, Optional[str]]
) -> Dict[str, Any]:
    """The trainer encoder's output against the sampler's (stage 1's metrics): merger, per image, each deepstack level.

    Stage 2's own encoder-level yardstick: the KL drifts say how much an encoder change moves the LMs, this says how
    far the two encoders' outputs are apart on the very images stage 2 scores.
    """
    from arctic_platform.correctness.diagnostics import vision_metrics

    if trainer is None or sampler is None:
        missing = [side for side, e in (("trainer", trainer), ("sampler", sampler)) if e is None]
        return unavailable("no " + " and no ".join(f"{s} encoder output ({reasons.get(s)})" for s in missing))
    try:
        result: Dict[str, Any] = {"available": True, "reason": None}
        result["merger"] = vision_metrics.compare(torch.cat(trainer.merger), torch.cat(sampler.merger))
        result["merger_per_image"] = [vision_metrics.compare(t, s) for t, s in zip(trainer.merger, sampler.merger)]
        for k, (t, s) in enumerate(zip(trainer.deepstack, sampler.deepstack)):
            result[f"deepstack_{k}"] = vision_metrics.compare(t, s)
        return result
    except Exception as error:  # noqa: BLE001 - e.g. shapes differ: this comparison only, by name
        return unavailable(f"encoder outputs not comparable ({type(error).__name__}: {error})")


# The sampler side of rung e: the shipped vLLM switch (``inference/vllm/fp32_vision.py``), read by the engine's tower.
SAMPLER_FP32_VISION_ENV = "ARCTIC_FP32_VISION"


@contextlib.contextmanager
def sampler_fp32_vision():
    """Rung e on the sampler: ``ARCTIC_FP32_VISION=1`` for the block (restored after), so the engine built in it runs
    its vision tower in fp32 and returns the embeddings in the LM's dtype; yields the env a sampler job sets."""
    previous = os.environ.get(SAMPLER_FP32_VISION_ENV)
    os.environ[SAMPLER_FP32_VISION_ENV] = "1"
    try:
        yield {SAMPLER_FP32_VISION_ENV: "1"}
    finally:
        if previous is None:
            os.environ.pop(SAMPLER_FP32_VISION_ENV, None)
        else:
            os.environ[SAMPLER_FP32_VISION_ENV] = previous


def sampler_tower_dtype(rungs) -> torch.dtype:
    """The sampler's vision tower dtype in stage 2: fp32 under rung e (as stage 1's), else bf16 as shipped."""
    return torch.float32 if "e" in rungs else torch.bfloat16


def stage2(args, config) -> Dict[str, Any]:
    """Stage 2. ``--rungs`` b, c, f and g change the TRAINER's vision tower, through stage 1's functions (rung a,
    the loader's table-dtype hook, stays the default: the shipped trainer). Rung e, as in stage 1, puts BOTH vision towers in fp32 (the
    LMs stay bf16): the trainer's through ``fp32_vision``, the sampler's through ``ARCTIC_FP32_VISION=1``; no
    Triton setting is changed and the trainer's attention is not pinned (that is rung c)."""
    if "e" not in args.rungs:
        return _stage2(args, config, None)
    with sampler_fp32_vision() as fp32_env:
        return _stage2(args, config, dict(fp32_env))


def stage2_tf32(tower_dtype: torch.dtype, device: str) -> Dict[str, Any]:
    """``{"job": flags, "trainer_tower": flags}`` (``vision_parity.tf32_flags``) for stage 2's config."""
    from arctic_platform.correctness.diagnostics import vision_parity as vp
    from arctic_platform.model.implementations.moe.vlm import fp32_vision_precision

    job = vp.tf32_flags()
    if tower_dtype != torch.float32:
        return {"job": job, "trainer_tower": job}
    with fp32_vision_precision(device):
        return {"job": job, "trainer_tower": vp.tf32_flags()}


def apply_trainer_rungs(lm, grids: torch.Tensor, device: str, rungs) -> Dict[str, Any]:
    """Stage 1's rungs c / e / f on the stage-2 trainer model's vision tower (the LM stays bf16, as trained).

    e: the tower in fp32 (the trainer option ``fp32_vision``: ``moe.vlm.run_frozen_vision_in_fp32``); c / e: its
    attention pinned to vLLM's ViT op
    (``vision_parity.apply_attention_pin``); f: vLLM's position-embedding form (``vision_parity.apply_rung_f``,
    replaces the loader's table-dtype hook). Returns what ran: ``{tower_dtype, attn_pin, pos_embed}``.
    """
    from arctic_platform.correctness.diagnostics import vision_parity as vp

    visual = lm.model.visual
    dtype = torch.float32 if "e" in rungs else torch.bfloat16
    if "e" in rungs:
        # The trainer option fp32_vision on the stage-2 model: its get_image_features runs the tower in fp32 with
        # autocast off; the tower is cast now (the same cast), before rung f reads the table's dtype.
        from arctic_platform.model.implementations.moe.vlm import cast_frozen_vision_to_fp32
        from arctic_platform.model.implementations.moe.vlm import run_frozen_vision_in_fp32

        visual.requires_grad_(False)
        try:
            cast_frozen_vision_to_fp32(visual)
            run_frozen_vision_in_fp32(lm)
        except ValueError as error:
            raise vp.ProbeRefusal(f"rung e: the shipped fp32_vision refuses {type(lm).__name__}: {error}") from None
    pos_embed = vp.apply_rung_f(visual, grids, device) if "f" in rungs else None
    from arctic_platform.correctness.diagnostics import vision_rotary

    attn_pin = vp.apply_attention_pin(visual, dtype, device, rungs) if "c" in rungs else None
    rotary = vision_rotary.apply_rung_g(visual, grids, dtype, device) if "g" in rungs else None
    return {"tower_dtype": dtype, "attn_pin": attn_pin, "pos_embed": pos_embed, "rotary": rotary}


def check_trainer_rungs(lm, applied: Dict[str, Any]) -> None:
    """After the trainer tower ran: the pinned attention ran in every block (c / e), vLLM's form ran (f)."""
    from arctic_platform.correctness.diagnostics import vision_ladder
    from arctic_platform.correctness.diagnostics import vision_parity as vp

    pin = applied["attn_pin"]
    if pin is not None and vision_ladder.ran_backend(lm.model.visual) != pin["backend"]:
        raise vp.ProbeRefusal(f"rung c/e: the stage-2 trainer's pinned attention did not run in every block ({pin})")
    pos = applied["pos_embed"]
    if pos is not None and pos["calls"] < 1:
        raise vp.ProbeRefusal(
            "rung f: the stage-2 trainer tower's forward did not take vLLM's position-embedding path"
        )
    from arctic_platform.correctness.diagnostics import vision_rotary

    vision_rotary.check_ran(lm.model.visual)


def _stage2(args, config, sampler_env) -> Dict[str, Any]:
    from arctic_platform.correctness.diagnostics import vision_parity as vp

    images = vp.load_images(args.images)
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise vp.ProbeRefusal("--device cuda but torch sees no CUDA device")
    if args.continuation_tokens < 1:
        raise vp.ProbeRefusal(f"--continuation-tokens {args.continuation_tokens} must be at least 1")
    pixels, grids, how = vp.trainer_media(args.model, config, images, args.rungs, device)
    if "d" in args.rungs:
        raise vp.ProbeRefusal(
            "rung d (batch-invariant sampler kernels) is not wired into stage 2: stage 2's rungs change the trainer's "
            "vision tower only; d would need VLLM_BATCH_INVARIANT=1 before stage 2's vllm.LLM engine and tower start"
        )
    merge = int(config.vision_config.spatial_merge_size)
    tokens = vp.image_tokens(config)
    if vp.is_tiny(args.model):
        config = tiny_lm_config(config)
        lm = build_trainer_lm(config, device, table_dtype_interpolation="a" in args.rungs)
    else:
        lm = checkpoint_trainer_lm(args.model, config, device, table_dtype_interpolation="a" in args.rungs)
    applied = apply_trainer_rungs(lm, grids, device, args.rungs)
    pixels = pixels.to(torch.bfloat16)
    prompt = vp.build_prompt(grids, merge, args.prompt_turns, tokens)
    text_prompts = read_text_prompts(args.text_prompts, config, args.model)
    backend, backend_reason = sampler_backend(args, config, lm)
    vocab = int(config.text_config.vocab_size)
    exclude = set(tokens) | {int(getattr(config, "video_token_id", -1) or -1)}

    # The continuation tokens, fixed before any cell runs: sampled by the sampler on GPU, seeded random ids on tiny.
    def continuation_for(ids, image_grids, image_pixels, index):
        seed = int(args.seed) + index
        if vp.is_tiny(args.model) or backend is None:
            return seeded_continuation(args.continuation_tokens, seed, vocab, sorted(exclude)), "seeded random ids"
        try:
            return backend.sample(ids, image_grids, image_pixels, args.continuation_tokens, seed), "sampled by vLLM"
        except vp.ProbeRefusal:
            raise
        except Exception as error:  # noqa: BLE001
            raise vp.ProbeRefusal(
                f"vLLM could not sample the continuation ({type(error).__name__}: {error})"
            ) from None

    continuation, how_tokens = continuation_for(prompt, grids, pixels, 0)
    text_continuations = [continuation_for(p, None, None, 1 + i)[0] for i, p in enumerate(text_prompts)]
    positions, _ = vp.trainer_positions(prompt + continuation, grids, merge, tokens[0])

    enc: Dict[str, Optional[Embeddings]] = {"trainer": None, "sampler": None}
    enc_reason: Dict[str, Optional[str]] = {"trainer": None, "sampler": backend_reason}
    try:
        enc["trainer"] = trainer_embeddings(lm, pixels, grids)
    except vp.ProbeRefusal as refusal:
        enc_reason["trainer"] = str(refusal)
    except Exception as error:  # noqa: BLE001 - OOM or any failure of the extra tower forward: refuse by name
        enc_reason["trainer"] = f"trainer tower forward failed ({type(error).__name__}: {error})"
    if enc["trainer"] is not None:
        check_trainer_rungs(lm, applied)  # a rung that did not take refuses the whole cell by name
    if backend is not None:
        try:
            enc["sampler"] = backend.encode(pixels, grids)
        except vp.ProbeRefusal as refusal:
            enc_reason["sampler"] = str(refusal)
        except Exception as error:  # noqa: BLE001 - vLLM's processor/tower failed: refuse the encoder by name
            enc_reason["sampler"] = f"{type(error).__name__}: {error}"

    def trainer_cell(source: str):
        def run():
            if source == "trainer":
                return [trainer_lm_logprobs(lm, prompt, continuation, positions, grids, pixels=pixels)]
            if enc[source] is None:
                raise vp.ProbeRefusal(f"no {source} encoder output: {enc_reason[source]}")
            return [trainer_lm_logprobs(lm, prompt, continuation, positions, grids, embeddings=enc[source])]

        return run

    def sampler_cell(source: str, injected: bool = False):
        def run():
            if backend is None:
                raise vp.ProbeRefusal(backend_reason)
            if source == "sampler" and not injected:
                return [backend.score(prompt, continuation, grids, pixels=pixels)]
            if enc[source] is None:
                raise vp.ProbeRefusal(f"no {source} encoder output: {enc_reason[source]}")
            return [backend.score(prompt, continuation, grids, embeddings=enc[source])]

        return run

    cells = {
        cell_name("trainer", "trainer"): _cell(trainer_cell("trainer")),
        cell_name("sampler", "trainer"): _cell(trainer_cell("sampler")),
        cell_name("trainer", "sampler"): _cell(sampler_cell("trainer")),
        cell_name("sampler", "sampler"): _cell(sampler_cell("sampler")),
    }
    # The matched pair for the sampler's encoder: the sampler LM on the very tensors the trainer LM gets (vLLM's
    # image_embeds input), NOT on its own tower's run over the images.
    matched_cell = _cell(sampler_cell("sampler", injected=True))

    # The injection self-check: the trainer LM on its own embeddings, through the injection path, against its
    # normal path. Then a known perturbation of the injected embeddings must move the logprobs.
    own_cell = cells[cell_name("trainer", "trainer")]
    if not own_cell.get("available"):
        why = f"enc_trainer__lm_trainer did not run: {own_cell.get('reason')}"
        self_check, perturbation = unavailable(why), unavailable(why)
    elif enc["trainer"] is None:
        why = f"no trainer encoder output: {enc_reason['trainer']}"
        self_check, perturbation = unavailable(why), unavailable(why)
    else:
        try:
            self_check, perturbation = trainer_checks(
                lm, prompt, continuation, positions, grids, enc["trainer"], own_cell
            )
        except Exception as error:  # noqa: BLE001 - OOM or any failure of an extra forward: refuse by name
            why = f"the trainer's injection checks failed ({type(error).__name__}: {error})"
            self_check, perturbation = unavailable(why), unavailable(why)

    sampler_self_check = sampler_injection_check(
        backend,
        backend_reason,
        cells[cell_name("sampler", "sampler")],
        enc["sampler"],
        enc_reason["sampler"],
        matched_cell,
    )

    text_drift: Optional[Dict[str, Any]] = None
    text_cells: Dict[str, Any] = {}

    def text_sampler():
        if backend is None:
            raise vp.ProbeRefusal(backend_reason)
        return [backend.score(p, c, None) for p, c in zip(text_prompts, text_continuations)]

    if text_prompts:
        text_cells = {
            "lm_trainer": _cell(
                lambda: [
                    trainer_lm_logprobs(lm, p, c, _text_positions(len(p) + len(c)), None)
                    for p, c in zip(text_prompts, text_continuations)
                ]
            ),
            "lm_sampler": _cell(text_sampler),
        }
        text_drift = drift_between(text_cells, "lm_trainer", "lm_sampler")

    production = drift_between(cells, cell_name("trainer", "trainer"), cell_name("sampler", "sampler"))
    matched_sampler = drift_between(
        {"lm_trainer": cells[cell_name("sampler", "trainer")], "lm_sampler": matched_cell},
        "lm_trainer",
        "lm_sampler",
    )
    matched_trainer = drift_between(cells, cell_name("trainer", "trainer"), cell_name("trainer", "sampler"))
    deepstack = list(getattr(config.vision_config, "deepstack_visual_indexes", None) or [])
    return {
        "stage": 2,
        "cells": {name: _public(cell) for name, cell in cells.items()},
        "drift": {
            "production": production,
            "matched_enc_sampler": matched_sampler,
            "matched_enc_trainer": matched_trainer,
            "text": text_drift,
        },
        "encoder_share": encoder_share(production, matched_sampler),
        # The encoders alone: their outputs compared directly, and each LM fed both (no LM swap in the pair).
        "encoder_distance": encoder_distance(enc["trainer"], enc["sampler"], enc_reason),
        "encoder_only": {
            "lm_trainer": drift_between(cells, cell_name("trainer", "trainer"), cell_name("sampler", "trainer")),
            "lm_sampler": drift_between(
                {"enc_trainer": cells[cell_name("trainer", "sampler")], "enc_sampler": matched_cell},
                "enc_trainer",
                "enc_sampler",
            ),
            "how": "lm_trainer: enc_trainer__lm_trainer vs enc_sampler__lm_trainer; lm_sampler: the sampler LM on the "
            "trainer's vs the sampler's encoder output, both through vLLM's image_embeds input",
        },
        "injection_self_check": self_check,
        # Summary field names: passed only when bitwise equal; detected only when the perturbation moved the LM.
        "self_check": {**self_check, "passed": bool(self_check.get("bitwise_equal") is True)},
        "perturbation": {**perturbation, "detected": bool(perturbation.get("moved") is True)},
        "sampler_injection_self_check": sampler_self_check,
        "matched_enc_sampler_cells": {
            "how": "lm_trainer(enc_sampler) vs lm_sampler(enc_sampler): the sampler LM got the same tensors as the "
            "trainer LM, through vLLM's image_embeds input (not its own tower on the images)",
            "lm_trainer": cell_name("sampler", "trainer"),
            "lm_sampler_injected": _public(matched_cell),
        },
        "sampler_tower_comparison": getattr(backend, "tower_comparison", None)
        or unavailable("no engine tower comparison ran"),
        "perturbation_check": perturbation,
        "encoders": {
            side: (
                {
                    "available": True,
                    "reason": None,
                    "deepstack_levels": len(e.deepstack),
                    "tokens": int(sum(t.shape[0] for t in e.merger)),
                }
                if e is not None
                else unavailable(enc_reason[side] or "not run")
            )
            for side, e in enc.items()
        },
        "text_cells": {name: _public(cell) for name, cell in text_cells.items()} or None,
        "tokens": {
            "continuation_tokens": args.continuation_tokens,
            "how": how_tokens,
            "seed": args.seed,
            "prompt_tokens": len(prompt),
            "text_prompts": len(text_prompts),
        },
        "config": {
            "attn_backend_trainer": str(getattr(lm.config, "_attn_implementation", None)),
            "dtype_trainer": "bfloat16",
            "dtype_sampler": "bfloat16" if backend is not None else None,
            # Both vision towers' dtypes: fp32 under rung e on each side (the LMs above stay bf16).
            "dtype_sampler_tower": vp.dtype_name(sampler_tower_dtype(args.rungs)) if backend is not None else None,
            # What the engine's own tower reports (visual.dtype through LLM.apply_model); None when unreachable.
            "dtype_sampler_engine_tower": (getattr(backend, "tower_comparison", None) or {}).get(
                "engine_visual_dtype"
            ),
            "attn_backend_sampler": getattr(backend, "attn_backend", None),
            # The mm_encoder_attn_backend the engine and the rebuilt tower were asked for (rung e), else None.
            "sampler_vit_backend": getattr(backend, "vit_backend", None),
            # The job's TF32 settings, and those the trainer tower ran with (under e the shipped fp32_vision forward
            # turns TF32 off around the tower: moe.vlm.fp32_vision_precision).
            "tf32": {
                **stage2_tf32(applied["tower_dtype"], device),
                "sampler": vp.sampler_tf32(
                    getattr(backend, "vit_backend", None) or getattr(backend, "attn_backend", None),
                    backend is not None,
                ),
            },
            "rungs": list(args.rungs),
            "rung_effects": vp._rung_effects(2, args.rungs),
            # The trainer's vision tower as the rungs left it (the LM above stays bf16), and the sampler's tower.
            "dtype_trainer_tower": vp.dtype_name(applied["tower_dtype"]),
            "attn_backend_trainer_tower": vp._attn_backend(lm.model.visual),
            "attn_precision_trainer_tower": vp._attn_precision(lm.model.visual, applied["tower_dtype"], device),
            "trainer_tower": vp._tower_label(
                applied["tower_dtype"], vp._attn_precision(lm.model.visual, applied["tower_dtype"], device)
            ),
            "attn_pin": applied["attn_pin"],
            "pos_embed": {k: v for k, v in (applied["pos_embed"] or {}).items() if k != "last"} or None,
            "rotary": dict(applied["rotary"]) if applied.get("rotary") is not None else None,
            "attn_precision_sampler": (
                vp.vision_ladder_precision(
                    getattr(backend, "attn_backend", None), sampler_tower_dtype(args.rungs), device
                )
                if backend is not None
                else None
            ),
            "sampler_env": dict(sampler_env) if sampler_env else None,
            "sampler_batch_invariant": None,
            "device": device,
            "image_grid_thw": grids.tolist(),
            "preprocessing": how,
            "deepstack_visual_indexes": deepstack,
            "text_layers": int(config.text_config.num_hidden_layers),
            "sampler": getattr(backend, "name", None),
            "sampler_reason": backend_reason,
            "sampler_engine": getattr(backend, "engine_config", None),
        },
    }


def trainer_checks(lm, prompt, continuation, positions, grids, own, own_cell):
    """The injection self-check and the perturbation checks of the trainer LM (they read its cell's logprobs)."""
    normal = own_cell["logprobs"][0]
    injected = trainer_lm_logprobs(lm, prompt, continuation, positions, grids, embeddings=own)
    moved = trainer_lm_logprobs(lm, prompt, continuation, positions, grids, embeddings=own.perturbed(PERTURBATION))
    self_check = {
        "bitwise_equal": bool(torch.equal(normal, injected)),
        "max_abs": float((normal - injected).abs().max()),
        "how": "trainer LM fed its own tower output through mm_encoder_outputs vs its pixel path",
    }
    perturbation = {
        "delta": PERTURBATION,
        "moved": bool(not torch.equal(normal, moved)),
        "max_abs": float((normal - moved).abs().max()),
        "how": f"every injected merger feature + {PERTURBATION}",
        "deepstack": None,
    }
    if own.deepstack:
        # Deepstack alone, by DEEPSTACK_PERTURBATION (it is added to bf16 residual hidden states, so a 1e-2 nudge can
        # round away).
        nudged = Embeddings(own.merger, [t + DEEPSTACK_PERTURBATION for t in own.deepstack], "trainer deepstack")
        ds_moved = trainer_lm_logprobs(lm, prompt, continuation, positions, grids, embeddings=nudged)
        perturbation["deepstack"] = {
            "delta": DEEPSTACK_PERTURBATION,
            "moved": bool(not torch.equal(normal, ds_moved)),
            "max_abs": float((normal - ds_moved).abs().max()),
            "how": f"every injected deepstack feature + {DEEPSTACK_PERTURBATION}, merger unchanged",
        }

    return self_check, perturbation


def sampler_injection_check(backend, backend_reason, own_cell, own_embeddings, encoder_reason, injected_cell) -> Dict:
    """The sampler LM on its own encoder's output, through its embedding-input path, against its own pixel path.

    ``matched_enc_sampler`` pairs lm_trainer(enc_sampler) (the sampler embeddings injected) with lm_sampler(enc_sampler)
    (the sampler's own path, from the images): the pair is matched only if vLLM's embedding input reproduces its own
    path on the very embeddings the trainer LM got. Bitwise equality says it does; any difference is in the JSON.
    """
    if backend is None:
        return unavailable(backend_reason)
    if own_embeddings is None:
        return unavailable(f"no sampler encoder output: {encoder_reason}")
    if not own_cell.get("available"):
        return unavailable(f"enc_sampler__lm_sampler did not run: {own_cell.get('reason')}")
    # The sampler's embedding-input run is the matched cell's: reuse its logprobs, never run the request again (a
    # failing request would fail twice); if that cell refused, so does this check, with the cell's reason.
    if not injected_cell.get("available"):
        return unavailable(f"the embedding-input run did not complete: {injected_cell.get('reason')}")
    injected = injected_cell["logprobs"][0]
    normal = own_cell["logprobs"][0]
    return {
        "available": True,
        "reason": None,
        "bitwise_equal": bool(torch.equal(normal, injected)),
        "max_abs": float((normal - injected).abs().max()),
        "how": "sampler LM fed its own encoder output through its embedding input vs its own path from the images",
    }


def _text_positions(length: int) -> torch.Tensor:
    """M-RoPE positions of a text-only prompt: every channel counts 0..length-1."""
    return torch.arange(length).unsqueeze(0).expand(3, -1).clone()


def checkpoint_trainer_lm(model: str, config, device: str, *, table_dtype_interpolation: bool = True):
    """A checkpoint's whole Transformers model in bf16, with the loader's own vision hooks attached."""
    from transformers import AutoModelForImageTextToText

    from arctic_platform.correctness.diagnostics.vision_parity import ProbeRefusal
    from arctic_platform.model.loaders.huggingface import _attach_vlm_media_support

    try:
        lm = AutoModelForImageTextToText.from_pretrained(model, torch_dtype=torch.bfloat16)
    except (OSError, ValueError) as error:
        raise ProbeRefusal(f"could not load {model!r} ({type(error).__name__}: {error})") from None
    lm = lm.to(device).eval()
    _attach_vlm_media_support(lm)
    if not table_dtype_interpolation:
        visual = lm.model.visual
        for key, hook in list(visual._forward_pre_hooks.items()):
            if getattr(hook, "__name__", "") == "cast_interpolation_weights":
                del visual._forward_pre_hooks[key]
                visual._forward_pre_hooks_with_kwargs.pop(key, None)
    return lm
