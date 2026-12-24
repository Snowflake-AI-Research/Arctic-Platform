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

"""vLLM's side of stage 2 (the encoder x LM swap), on CUDA. Never run on the host it was written on (no GPU).

- Encoder: vLLM's own ``Qwen3_VisionTransformer`` built and loaded as stage 1 builds it
  (``vision_parity_vllm.build_sampler_tower``, which refuses a partial load by name), on vLLM's own pixels (its
  processor's raw patches, ``FusedMMInputNorm.forward_cuda``): the sampler's encoder end to end. The stage-2
  ``sampler_injection_self_check`` says whether the engine fed these embeddings reproduces its own path.
  Its output is ``cat([merger] + deepstack, dim=-1)`` (``vllm/model_executor/models/qwen3_vl.py``).
- LM, production path: ``vllm.LLM`` on the images themselves (vLLM's processor, tower and LM).
- LM on given embeddings: vLLM's ``image_embeds`` input (``Qwen3VLForConditionalGeneration._process_image_input``
  takes them verbatim; ``_compute_deepstack_embeds`` splits the deepstack levels off the last dim), with
  ``enable_mm_embeds=True``.
- Scoring: teacher forcing through ``prompt_logprobs=0`` (the logprob of each given prompt token) over prompt +
  continuation; sampling: ``SamplingParams(seed=..., min_tokens=max_tokens=n, ignore_eos=True)``.
"""

from __future__ import annotations

import os
from typing import Any
from typing import List

import torch

from arctic_platform.correctness.diagnostics import vision_parity as vp
from arctic_platform.correctness.diagnostics import vision_parity_vllm as vv
from arctic_platform.correctness.diagnostics.vision_swap import Embeddings
from arctic_platform.correctness.diagnostics.vision_swap import SamplerBackend
from arctic_platform.correctness.diagnostics.vision_swap import to_model

GIB = 1 << 30
# Left free for the trainer LM's activations and the CUDA context, on top of what vLLM's budget takes.
TRAINER_HEADROOM_BYTES = 6 * GIB
MIN_UTILIZATION = 0.10
MAX_MODEL_LEN = 16384


def engine_budget(free_bytes: int, total_bytes: int, headroom_bytes: int = TRAINER_HEADROOM_BYTES) -> float:
    """``gpu_memory_utilization`` for an engine started when *free_bytes* of *total_bytes* are free (the trainer is
    already loaded). vLLM 0.35.0 asks for ``utilization * total`` and raises at startup when free memory is below it
    (``vllm/v1/worker/utils.py``), so the budget is ``(free - headroom) / total``, rounded DOWN to 0.01."""
    if total_bytes <= 0:
        raise vp.ProbeRefusal("the GPU reports no memory")
    utilization = int(max(0.0, (free_bytes - headroom_bytes) / total_bytes) * 100) / 100
    if utilization < MIN_UTILIZATION:
        raise vp.ProbeRefusal(
            f"only {free_bytes / GIB:.1f} of {total_bytes / GIB:.1f} GiB are free after the trainer LM loaded; "
            f"vLLM's engine cannot get a {MIN_UTILIZATION:.2f} budget with {headroom_bytes / GIB:.0f} GiB left to the "
            "trainer"
        )
    return utilization


def cuda_memory() -> tuple:
    """``(free_bytes, total_bytes)`` of the current CUDA device (replaced in tests)."""
    return torch.cuda.mem_get_info()


class VllmBackend(SamplerBackend):
    name = f"vllm {vp.VLLM_VERSION}"

    def __init__(self, args, config, trainer_lm):
        if vp.is_tiny(args.model):
            raise vp.ProbeRefusal(
                "vLLM's engine loads a checkpoint; the tiny model has none, so its sampler cells do not run"
            )
        from vllm import LLM

        # ``LLM.apply_model`` ships a closure to the engine core; under V1 multiprocessing vLLM refuses that without
        # this flag (vllm/v1/serial_utils.py). Set for this probe's own engine only (it is a research probe that
        # serialises its own closure); without it the engine-tower comparison could only ever be "unavailable".
        os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
        self.config = config
        # Rung e: vLLM's vision tower in fp32, as stage 1's (vision_swap.sampler_tower_dtype). The engine's tower gets
        # there through ARCTIC_FP32_VISION=1 (set by vision_swap.stage2 before this engine is built), which refuses
        # FlashAttention, so the engine and the probe's rebuilt tower take the fp32 ViT backend a user configures
        # (vp.sampler_vit_backend: --sampler-vit-backend, default TORCH_SDPA) through the same setting.
        from arctic_platform.correctness.diagnostics.vision_swap import sampler_tower_dtype

        self.tower_dtype = sampler_tower_dtype(getattr(args, "rungs", ()))
        self.vit_backend = vp.sampler_vit_backend(args) if self.tower_dtype == torch.float32 else None
        fp32_engine = {"mm_encoder_attn_backend": self.vit_backend} if self.vit_backend is not None else {}
        self.images = vp.load_images(args.images)
        self.trainer_visual = trainer_lm.model.visual
        self.model = args.model
        free, total = cuda_memory()
        utilization = engine_budget(free, total)
        self.engine_config = {
            "gpu_memory_utilization": utilization,
            "free_gib_at_engine_build": round(free / GIB, 2),
            "total_gib": round(total / GIB, 2),
            "trainer_headroom_gib": TRAINER_HEADROOM_BYTES / GIB,
            "max_model_len": MAX_MODEL_LEN,
            "enforce_eager": True,
            "how": "the engine is built after the trainer LM loaded, with (free - headroom) / total as its budget",
            "vision_tower_dtype": vp.dtype_name(self.tower_dtype),
            **fp32_engine,
        }
        self.llm = LLM(
            model=args.model,
            dtype="bfloat16",
            seed=int(args.seed),
            enable_mm_embeds=True,
            limit_mm_per_prompt={"image": max(1, len(self.images))},
            enable_prefix_caching=False,
            gpu_memory_utilization=utilization,
            max_model_len=MAX_MODEL_LEN,
            enforce_eager=True,
            **fp32_engine,
        )
        self.tower_comparison = None
        self.raw_patches = None

    attn_backend = None
    raw_patches = None
    tower_dtype = torch.bfloat16  # the shipped sampler's; __init__ sets fp32 under rung e
    vit_backend = None  # the platform's default; __init__ sets the configured fp32 backend under rung e

    def sampler_pixels(self, grids) -> torch.Tensor:
        """The pixels vLLM's engine gives its tower: its processor's raw patches (``mm_device_do_normalize``),
        normalised by ``FusedMMInputNorm`` on the path the engine runs here (``forward_cuda`` on CUDA), as stage 0's
        sampler side makes them. Their grids must be the trainer's (else the swap is not of the same images)."""
        from vllm.model_executor.layers.fusion.mm_input_norm import FusedMMInputNorm

        raw, s_grids, processor = vp.checkpoint_sampler_raw_patches(self.model, self.config, self.images)
        if not torch.equal(s_grids.cpu(), grids.cpu()):
            raise vp.ProbeRefusal(
                f"vLLM's processor gives image_grid_thw {s_grids.tolist()}, the trainer {grids.tolist()}: "
                "not the same images, no swap"
            )
        self.raw_patches = raw  # kept: the engine's own tower normalises these itself (compare_with_engine_tower)
        return vp.sampler_normalise(raw, processor, self.config, FusedMMInputNorm, torch.bfloat16, vv.DEVICE)

    def encode(self, pixels, grids) -> Embeddings:
        """vLLM's tower output per image on vLLM's own pixels (``sampler_pixels``; *pixels*, the trainer's, are not
        used), captured with stage 1's forward wraps (``run_sampler``): the merger and each deepstack merger. A stage
        the wraps did not see refuses the encoder by name."""
        pixels = self.sampler_pixels(grids)
        # Under rung e built in bf16 as the engine builds it, then cast by the shipped switch (build_sampler_tower).
        tower = vv.build_sampler_tower(
            self.trainer_visual, self.config, self.tower_dtype, model=self.model, vit_backend=self.vit_backend
        )
        self.attn_backend = str(getattr(tower, "attn_backend", None))
        vision = self.config.vision_config
        levels = len(getattr(vision, "deepstack_visual_indexes", None) or [])
        names = {"merger": "merger", **{f"deepstack_{k}": f"deepstack_merger_list.{k}" for k in range(levels)}}
        tower_pixels, _ = to_model(tower, pixels, None)  # the tower's device and dtype
        out, reasons = vv.run_sampler(tower, tower_pixels, grids, names)
        missing = [stage for stage in names if stage not in out]
        if missing:
            raise vp.ProbeRefusal(
                "vLLM's tower output not captured for " + ", ".join(f"{s} ({reasons.get(s)})" for s in missing)
            )
        merge = int(vision.spatial_merge_size)
        sizes = (grids.prod(-1) // merge // merge).tolist()
        merger = out["merger"].to(torch.bfloat16).cpu()
        deepstack = [out[f"deepstack_{k}"].to(torch.bfloat16).cpu() for k in range(levels)]
        embeddings = Embeddings(list(torch.split(merger, sizes)), deepstack, "vLLM Qwen3_VisionTransformer")
        try:  # a side comparison: whatever happens in it, the encoder's embeddings stand
            self.tower_comparison = self.compare_with_engine_tower(pixels, grids, embeddings, self.raw_patches)
        except Exception as error:  # noqa: BLE001
            reason = f"engine tower comparison failed ({type(error).__name__}: {error})"
            self.tower_comparison = {"available": False, "reason": reason}
        return embeddings

    def compare_with_engine_tower(self, pixels, grids, embeddings, raw=None) -> dict:
        """The rebuilt tower's output (``embeddings``) against the engine's own tower (``LLM.apply_model``).

        The engine's tower normalises its input itself (``visual.input_norm``, ``mm_device_do_normalize``), so each
        tower is fed what its own norm expects: the raw patches *raw* cast to ``input_norm.input_dtype`` when the norm
        is real, the already-normalised *pixels* when it is the identity (``input_dtype`` None). Which one is
        recorded in ``fed``. Feeding normalised pixels to a real norm would normalise twice and report a false
        mismatch. Needs ``VLLM_ALLOW_INSECURE_SERIALIZATION=1`` (set in ``__init__``).

        ``run`` returns a dict, not a tuple: under V1 multiprocessing the result crosses the engine boundary as a
        ``UtilityResult``, whose type info (``vllm/v1/serial_utils.py`` ``_encode_type_info_recursive``) recurses
        into lists and dicts only, so a tuple's tensor would come back as a raw ``[dtype, shape, data]`` list. Every
        step, the comparison included, is inside the ``try``: any failure makes this comparison unavailable with a
        reason and never touches the encoder."""
        pixels = pixels.to(torch.bfloat16).cpu()
        raw = None if raw is None else raw.cpu()
        grids = grids.cpu()
        missing_raw = "the engine's tower has a real input norm and the raw patches are unknown"

        def run(model):
            visual = getattr(getattr(model, "model", model), "visual", None) or model.visual
            device = next(visual.parameters()).device
            input_dtype = getattr(getattr(visual, "input_norm", None), "input_dtype", None)
            dtype = str(visual.dtype).replace("torch.", "")
            if input_dtype is not None:
                if raw is None:
                    return {"out": None, "fed": None, "missing": missing_raw, "dtype": dtype}
                x, kind = raw.to(device, input_dtype), "raw patches (the tower's input_norm normalises them)"
            else:
                x, kind = pixels.to(device, visual.dtype), "normalised pixels (the tower's input_norm is the identity)"
            with torch.no_grad():
                return {"out": visual(x, grid_thw=grids.tolist()).cpu(), "fed": kind, "missing": None, "dtype": dtype}

        try:
            (result,) = self.llm.apply_model(run)
        except Exception as error:  # noqa: BLE001 - e.g. engine core in another process: a reason, not a crash
            return {"available": False, "reason": f"engine tower not reachable ({type(error).__name__}: {error})"}
        try:
            engine_dtype = result.get("dtype")
            if result.get("missing"):
                return {"available": False, "reason": result["missing"], "engine_visual_dtype": engine_dtype}
            theirs, kind = result["out"], result["fed"]
            if not isinstance(theirs, torch.Tensor):
                raise TypeError(f"the engine tower's output came back as {type(theirs).__name__}, not a tensor")
            ours = embeddings.concatenated().to(torch.bfloat16).cpu()
            if ours.shape != theirs.shape:
                return {
                    "available": True,
                    "reason": None,
                    "bitwise_equal": False,
                    "max_abs": None,
                    "fed": kind,
                    "engine_visual_dtype": engine_dtype,
                    "how": f"shapes differ: rebuilt {tuple(ours.shape)}, engine {tuple(theirs.shape)}",
                }
            return {
                "available": True,
                "reason": None,
                "fed": kind,
                "engine_visual_dtype": engine_dtype,
                "bitwise_equal": bool(torch.equal(ours, theirs)),
                "max_abs": float((ours.float() - theirs.float()).abs().max()),
                "how": "stage 1's rebuilt tower vs the engine's own tower (LLM.apply_model), each fed what its own "
                "input norm expects",
            }
        except Exception as error:  # noqa: BLE001 - a failed side comparison: this comparison only, by name
            return {"available": False, "reason": f"engine tower comparison failed ({type(error).__name__}: {error})"}

    def _request(self, ids: List[int], grids, pixels, embeddings) -> Any:
        """The request vLLM's processor expects. vLLM 0.35.0 always applies its prompt updates
        (``BaseMultiModalProcessor._maybe_apply_prompt_updates``, no check whether the prompt is already expanded),
        and Qwen3-VL's image update replaces each single ``image_token_id`` by ``grid.prod() / merge**2`` of them
        (``Qwen3VLMultiModalProcessor._get_prompt_updates``). That holds for pixel items and for ``image_embeds``
        dict items alike (the count comes from the item's ``image_grid_thw``). So the prompt sent has ONE image
        token per image inside its vision start/end tokens (``collapse_image_tokens``); ``check_expanded`` then
        requires vLLM's expansion to equal the trainer's ids."""
        request: dict = {
            "prompt_token_ids": collapse_image_tokens(ids, self.config, 0 if grids is None else len(grids))
        }
        if embeddings is not None:
            request["multi_modal_data"] = {
                "image": {"image_embeds": embeddings.concatenated().to(torch.bfloat16), "image_grid_thw": grids}
            }
        elif pixels is not None:
            # The production path: vLLM processes the images itself and expands their placeholders.
            request["multi_modal_data"] = {"image": list(self.images)}
        return request

    def score(self, prompt, continuation, grids, *, pixels=None, embeddings=None) -> torch.Tensor:
        from vllm import SamplingParams

        ids = list(prompt) + list(continuation)
        params = SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0.0)
        (out,) = self.llm.generate([self._request(ids, grids, pixels, embeddings)], params, use_tqdm=False)
        check_expanded(out.prompt_token_ids, ids)
        values = []
        for position in range(len(prompt), len(ids)):
            entry = out.prompt_logprobs[position]
            values.append(float(entry[ids[position]].logprob))
        return torch.tensor(values, dtype=torch.float32)

    def sample(self, prompt, grids, pixels, n: int, seed: int) -> List[int]:
        from vllm import SamplingParams

        params = SamplingParams(max_tokens=n, min_tokens=n, ignore_eos=True, seed=int(seed), temperature=1.0)
        (out,) = self.llm.generate([self._request(prompt, grids, pixels, None)], params, use_tqdm=False)
        check_expanded(out.prompt_token_ids, list(prompt))
        tokens = list(out.outputs[0].token_ids)
        if len(tokens) != n:
            raise vp.ProbeRefusal(f"vLLM sampled {len(tokens)} continuation tokens, not {n}")
        return tokens


def collapse_image_tokens(ids: List[int], config, images: int) -> List[int]:
    """The trainer's expanded ids with each image's run of image tokens, inside ``<vision_start> .. <vision_end>``,
    replaced by one image token: the unexpanded prompt vLLM's processor expands itself. Refuses by name when the
    runs do not match the images (a run outside its vision start/end tokens, or a different count)."""
    ids = list(ids)
    if images == 0:
        return ids
    image, start, end = vp.image_tokens(config)
    out: List[int] = []
    runs = 0
    position = 0
    while position < len(ids):
        token = ids[position]
        if token != image:
            out.append(token)
            position += 1
            continue
        stop = position
        while stop < len(ids) and ids[stop] == image:
            stop += 1
        if position == 0 or ids[position - 1] != start or stop >= len(ids) or ids[stop] != end:
            raise vp.ProbeRefusal(f"image tokens at position {position} are not inside <vision_start> .. <vision_end>")
        out.append(image)
        runs += 1
        position = stop
    if runs != images:
        raise vp.ProbeRefusal(f"the prompt holds {runs} image token runs for {images} images")
    return out


def check_expanded(vllm_ids, trainer_ids: List[int]) -> None:
    """vLLM's expanded prompt ids must be the trainer's, token for token; else refuse with the first difference."""
    theirs, ours = list(vllm_ids), list(trainer_ids)
    if theirs == ours:
        return
    first = next((i for i, (a, b) in enumerate(zip(theirs, ours)) if a != b), min(len(theirs), len(ours)))
    vllm_token = theirs[first] if first < len(theirs) else "end"
    trainer_token = ours[first] if first < len(ours) else "end"
    raise vp.ProbeRefusal(
        f"vLLM's expanded prompt ids differ from the trainer's at position {first} (vLLM {vllm_token}, trainer "
        f"{trainer_token}; lengths {len(theirs)} vs {len(ours)}); the paired continuation cannot be scored"
    )
