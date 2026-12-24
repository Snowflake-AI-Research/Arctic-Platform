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

"""The sampler side of the vision parity probe: vLLM's own ``Qwen3_VisionTransformer`` on CUDA.

Imported only when ``vision_parity.vllm_status`` says vLLM can run (vllm 0.35.0 importable, CUDA present). The tower
is built inside a one-rank model-parallel group as vLLM's model classes build it (``norm_eps`` from the config's
``rms_norm_eps``), given the trainer tower's weights through vLLM's own ``load_weights`` (``AutoWeightsLoader`` with
``hf_to_vllm_mapper``), and run with the same pixel tensor. ``load_weights`` returns the names it loaded; any tower
parameter it did not load, or any loaded name that is not a tower parameter, refuses the cell by name: a partly
loaded tower would give sampler numbers that mean nothing. The trainer's ``state_dict`` keys are checked too: a key
``load_weights`` rejects (it raises) or skips silently (a ``*.bias`` vLLM's module does not hold) refuses by name. The one-rank process group listens on a free port picked
at call time, never a fixed one.

Stage capture. vLLM's ``@support_torch_compile`` (``vllm/compilation/decorators.py``) replaces ``__call__`` of
``Qwen3_VisionPatchEmbed`` and ``Qwen3_VisionBlock``: it calls ``self.forward`` (or a compiled graph) directly, so
``nn.Module`` forward hooks never fire on those modules. The probe therefore wraps each stage module's ``forward``
on the instance (``self.forward`` is what both the decorator and ``nn.Module`` call); a stage whose wrapped forward
did not run says so in ``reasons``.

Rung d (``batch_invariant=True``) turns on vLLM's own batch-invariant mode before the tower is built
(``VLLM_BATCH_INVARIANT=1``, ``init_batch_invariance``): its aten overrides are process-wide and vLLM has no switch
to turn them off, so the probe turns it on only after the trainer side has been captured.

Never run on the host it was written on (no GPU): ``tests/correctness/test_vision_parity_gpu.py``
(``require_torch_gpu``) is the first check, run on a GPU host; the CPU tests drive this module with fakes.
"""

from __future__ import annotations

import json
import os
import socket
from typing import Any
from typing import Callable
from typing import Dict
from typing import Iterable
from typing import List
from typing import Optional
from typing import Tuple

import torch

from arctic_platform.correctness.diagnostics.vision_metrics import compare

# (model, vision-config fingerprint, dtype, batch_invariant) -> (trainer tower the weights came from, vLLM tower).
_BUILT: Dict[Tuple[str, str, str, bool], Tuple[Any, Any]] = {}
# The sampler tower's device and class. The probe runs vLLM's ``Qwen3_VisionTransformer`` on CUDA; the CPU tests set
# ``DEVICE = "cpu"`` and a ``TOWER_CLASS`` (vLLM's own tower with its custom ops on their native forwards, or a fake)
# to drive this module without a GPU.
DEVICE = "cuda"
TOWER_CLASS: Optional[Any] = None


def _vllm_config(vit_backend: Optional[str] = None):
    """The vLLM config the probe's own towers are built under. With *vit_backend* it carries a multimodal config
    whose ``mm_encoder_attn_backend`` is *vit_backend*: the setting an engine user passes (``LLM(...,
    mm_encoder_attn_backend=...)``), read by vLLM's ``get_vit_attn_backend`` when the tower is built. Without it the
    tower takes the platform's default (FLASH_ATTN on CUDA, TORCH_SDPA on CPU)."""
    from vllm.config import DeviceConfig
    from vllm.config import VllmConfig

    config = VllmConfig(device_config=DeviceConfig(device=DEVICE))
    if vit_backend is not None:
        from types import SimpleNamespace

        from vllm.config.multimodal import MultiModalConfig

        # Only the multimodal config is read while a vision tower is built (vision.get_multimodal_config).
        config.model_config = SimpleNamespace(multimodal_config=MultiModalConfig(mm_encoder_attn_backend=vit_backend))
    return config


def free_port() -> int:
    """A TCP port nothing on this host listens on right now (the OS picks it)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _refusal(message: str) -> Exception:
    from arctic_platform.correctness.diagnostics.vision_parity import ProbeRefusal

    return ProbeRefusal(message)


def _init_parallel_state() -> None:
    """A one-rank distributed and model-parallel environment, as vLLM's own layers need."""
    from vllm.config import set_current_vllm_config
    from vllm.distributed.parallel_state import ensure_model_parallel_initialized
    from vllm.distributed.parallel_state import init_distributed_environment
    from vllm.distributed.parallel_state import model_parallel_is_initialized

    if model_parallel_is_initialized():
        return
    method = f"tcp://127.0.0.1:{free_port()}"
    backend = "nccl" if DEVICE == "cuda" else "gloo"
    with set_current_vllm_config(_vllm_config()):
        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(backend=backend, world_size=1, rank=0, init_method=method)
        init_distributed_environment(
            world_size=1, rank=0, local_rank=0, distributed_init_method=method, backend=backend
        )
        ensure_model_parallel_initialized(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)


def enable_batch_invariance() -> Dict[str, Any]:
    """Rung d: vLLM's batch-invariant kernels, turned on the way vLLM's worker turns them on. Process-wide."""
    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    import vllm.envs as vllm_envs
    from vllm.model_executor.determinism import batch_invariant

    if not bool(vllm_envs.VLLM_BATCH_INVARIANT):
        raise _refusal("rung d: vLLM does not see VLLM_BATCH_INVARIANT=1 (its envs were read before the probe set it)")
    batch_invariant.init_batch_invariance()
    return {
        "VLLM_BATCH_INVARIANT": True,
        "how": "vllm.model_executor.determinism.batch_invariant.init_batch_invariance",
    }


def config_key(model: str, config, dtype: torch.dtype, batch_invariant: bool) -> Tuple[str, str, str, bool]:
    """The tower cache key: model name, the vision config's full contents, dtype and rung d."""
    vision = config.vision_config
    contents = vision.to_dict() if hasattr(vision, "to_dict") else dict(vars(vision))
    fingerprint = json.dumps(
        {"vision": contents, "rms_norm_eps": getattr(config, "rms_norm_eps", None)}, sort_keys=True, default=str
    )
    return (str(model), fingerprint, str(dtype), bool(batch_invariant))


def check_loaded(tower, loaded: Optional[Iterable[str]]) -> List[str]:
    """The names ``load_weights`` loaded, checked against the tower's parameters; refuses on any missing or extra."""
    if loaded is None:
        raise _refusal(f"{type(tower).__name__}.load_weights returned no loaded names; cannot tell what it loaded")
    loaded = set(loaded)
    parameters = {name for name, _ in tower.named_parameters()}
    missing = sorted(parameters - loaded)
    extra = sorted(loaded - parameters)
    if missing or extra:
        raise _refusal(
            f"vLLM's {type(tower).__name__} loaded {len(loaded & parameters)} of {len(parameters)} parameters: "
            f"missing {missing}, extra {extra}"
        )
    return sorted(loaded)


def _vllm_name(tower, key: str) -> Optional[str]:
    """The tower parameter a trainer (Transformers) key loads into, through the tower's ``hf_to_vllm_mapper``."""
    mapper = getattr(tower, "hf_to_vllm_mapper", None)
    if mapper is None:
        return key
    mapped = mapper._map_name(key)
    if isinstance(mapped, tuple):  # (name, shard id) in some vLLM versions
        mapped = mapped[0]
    return mapped


def check_trainer_keys(tower, trainer_keys: Iterable[str], loaded: Iterable[str]) -> None:
    """Every trainer ``state_dict`` key must have been loaded, and every loaded name must come from a trainer key.

    ``AutoWeightsLoader`` skips some keys silently (for example ``*.bias`` its modules do not hold); such a trainer
    weight is never compared, so the cell refuses naming it. A loaded name no trainer key maps to refuses too.
    """
    loaded = set(loaded)
    keys = list(trainer_keys)
    skipped = sorted(key for key in keys if _vllm_name(tower, key) not in loaded)
    sources = {_vllm_name(tower, key) for key in keys}
    unsourced = sorted(loaded - sources)
    if skipped or unsourced:
        raise _refusal(
            f"vLLM's {type(tower).__name__} did not load every trainer weight: trainer keys not loaded {skipped}, "
            f"loaded names from no trainer key {unsourced}"
        )


def build_sampler_tower(
    trainer_visual,
    config,
    dtype: torch.dtype,
    *,
    model: str = "",
    batch_invariant: bool = False,
    tower_class=None,
    vit_backend: Optional[str] = None,
):
    """vLLM's ``Qwen3_VisionTransformer`` holding the trainer tower's weights, in *dtype*, on ``DEVICE`` (CUDA).

    fp32 (rung e) is the shipped sampler path: the tower is built and loaded in bf16, as the engine builds it, with
    the ViT backend a user of ``ARCTIC_FP32_VISION`` must configure (``mm_encoder_attn_backend`` = *vit_backend*,
    default ``DEFAULT_SAMPLER_VIT_BACKEND``; vLLM's CUDA default FLASH_ATTN has no fp32 path), then cast by the
    switch's own function (``fp32_vision.cast_vision_tower_to_fp32``: weights, and the rotary cache recomputed in
    fp32); a backend that switch refuses refuses the cell by name. Off rung e *vit_backend* (None: the platform's
    default, as the shipped bf16 sampler) is passed through the same setting.

    Cached per ``config_key`` and backend; a cached tower is reused only for the very trainer tower its weights came
    from.
    """
    from arctic_platform.correctness.diagnostics.vision_parity import DEFAULT_SAMPLER_VIT_BACKEND

    if dtype == torch.float32 and vit_backend is None:
        vit_backend = DEFAULT_SAMPLER_VIT_BACKEND
    key = (*config_key(model, config, dtype, batch_invariant), vit_backend)
    cached = _BUILT.get(key)
    if cached is not None and cached[0] is trainer_visual:
        return cached[1]
    from vllm.config import set_current_vllm_config

    _init_parallel_state()
    tower_class = tower_class or TOWER_CLASS
    if tower_class is None:
        from vllm.model_executor.models.qwen3_vl import Qwen3_VisionTransformer as tower_class

    shipped_fp32 = dtype == torch.float32
    final_dtype, dtype = dtype, (torch.bfloat16 if shipped_fp32 else dtype)
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with set_current_vllm_config(_vllm_config(vit_backend)), torch.device(DEVICE):
            tower = tower_class(config.vision_config, norm_eps=getattr(config, "rms_norm_eps", 1e-6), prefix="visual")
    finally:
        torch.set_default_dtype(previous)
    state = trainer_visual.state_dict()
    weights = ((name, tensor.detach().to(device=DEVICE, dtype=dtype)) for name, tensor in state.items())
    try:
        loaded = tower.load_weights(weights)
    except Exception as error:  # noqa: BLE001 - a rejected trainer key refuses the cell by name, not "unavailable"
        parameters = {name for name, _ in tower.named_parameters()}
        unknown = sorted(key for key in state if _vllm_name(tower, key) not in parameters)
        raise _refusal(
            f"vLLM's {type(tower).__name__}.load_weights rejected the trainer's weights "
            f"({type(error).__name__}: {error}); trainer keys with no tower parameter: {unknown}"
        ) from None
    check_loaded(tower, loaded)
    check_trainer_keys(tower, state.keys(), loaded)
    tower = tower.to(device=DEVICE, dtype=dtype).eval()
    if vit_backend is not None and backend_name(tower) != str(vit_backend).upper():
        raise _refusal(
            f"vLLM's tower was built with mm_encoder_attn_backend={vit_backend} but runs {backend_name(tower)}"
        )
    if shipped_fp32:
        from arctic_platform.inference.vllm.fp32_vision import cast_vision_tower_to_fp32

        try:
            cast_vision_tower_to_fp32(tower)
        except RuntimeError as error:
            raise _refusal(f"rung e: the shipped ARCTIC_FP32_VISION cast refused vLLM's tower: {error}") from None
        if tower.dtype != final_dtype:
            raise _refusal(f"rung e: vLLM's tower is {tower.dtype} after the shipped cast, not {final_dtype}")
    _BUILT[key] = (trainer_visual, tower)
    return tower


def _wrap_forward(module, record: Callable[[tuple, dict, Any], None], attr: str = "forward") -> Callable[[], None]:
    """Replace *module*'s ``forward`` (or method *attr*) on the instance with one that records its call; returns the
    undo."""
    had_own = attr in module.__dict__
    own = module.__dict__.get(attr)
    original = getattr(module, attr)

    def forward(*args, **kwargs):
        output = original(*args, **kwargs)
        record(args, kwargs, output)
        return output

    setattr(module, attr, forward)

    def undo():
        if had_own:
            setattr(module, attr, own)
        else:
            delattr(module, attr)

    return undo


def _capture(stage: str, kind: str, captured: Dict[str, torch.Tensor]):
    def record(args, kwargs, output):
        if kind == "pre":
            value = args[0] if args else kwargs.get("x", kwargs.get("hidden_states"))
        elif kind == "rotary":
            value = kwargs.get("rotary_pos_emb_cos")
            if value is None and len(args) > 2:
                value = args[2]
        else:
            value = output[0] if isinstance(output, (tuple, list)) else output
        if torch.is_tensor(value) and stage not in captured:
            captured[stage] = value.detach().clone()

    return record


def run_sampler(
    tower, pixels: torch.Tensor, grids: torch.Tensor, names: Dict[str, Any]
) -> Tuple[Dict[str, torch.Tensor], Dict[str, str]]:
    """``(stage -> output [tokens, features], stage -> why it has no output)`` of one call of vLLM's tower."""
    modules = dict(tower.named_modules())
    captured: Dict[str, torch.Tensor] = {}
    reasons: Dict[str, str] = {}
    undo = []
    for stage, target in names.items():
        kind, module_name = target if isinstance(target, tuple) else ("post", target)
        if kind == "method":  # a method of the tower itself (rung a: fast_pos_embed_interpolate's output)
            if not callable(getattr(tower, module_name, None)):
                reasons[stage] = f"vLLM's {type(tower).__name__} has no method {module_name!r}"
                continue
            undo.append(_wrap_forward(tower, _capture(stage, "post", captured), attr=module_name))
            continue
        if module_name not in modules:
            reasons[stage] = f"vLLM's {type(tower).__name__} has no module {module_name!r}"
            continue
        undo.append(_wrap_forward(modules[module_name], _capture(stage, kind, captured)))
    try:
        with torch.no_grad():
            tower(pixels.to(DEVICE), grids.tolist())
    finally:
        for step in reversed(undo):
            step()
    for stage, target in names.items():
        if stage not in captured and stage not in reasons:
            kind, module_name = target if isinstance(target, tuple) else ("post", target)
            what = {"pre": "input", "rotary": "rotary_pos_emb_cos argument", "post": "output", "method": "output"}[
                kind
            ]
            reasons[stage] = (
                f"vLLM's {type(tower).__name__}.{module_name} forward did not run with a tensor {what} "
                "(not called, or called through a compiled graph)"
            )
    return {k: v.float().reshape(-1, v.shape[-1]) for k, v in captured.items()}, reasons


def capture_sampler(
    trainer_visual,
    config,
    pixels: torch.Tensor,
    grids: torch.Tensor,
    names: Dict[str, Any],
    *,
    model: str = "",
    batch_invariant: bool = False,
    vit_backend: Optional[str] = None,
) -> Tuple[Dict[str, torch.Tensor], str, Dict[str, str]]:
    """Every stage's output of vLLM's tower on *pixels* (all images in one call), its attention backend, and why
    any stage has no output."""
    tower = build_sampler_tower(
        trainer_visual, config, pixels.dtype, model=model, batch_invariant=batch_invariant, vit_backend=vit_backend
    )
    ran_dtype = getattr(tower, "dtype", pixels.dtype)
    if ran_dtype != pixels.dtype:
        raise _refusal(f"vLLM's tower is {ran_dtype}, not the {pixels.dtype} it was built for")
    out, reasons = run_sampler(tower, pixels, grids, names)
    return ({k: v.to(pixels.dtype) for k, v in out.items()}, backend_name(tower), reasons)


def backend_name(tower) -> str:
    """vLLM's ViT attention backend of *tower* by its enum name (``FLASH_ATTN``, ``TRITON_ATTN``, ``TORCH_SDPA``)."""
    backend = getattr(tower, "attn_backend", None)
    return str(getattr(backend, "name", backend))


def packed_floor(
    trainer_visual,
    config,
    pixels: torch.Tensor,
    grids: torch.Tensor,
    names: Dict[str, Any],
    *,
    model: str = "",
    batch_invariant: bool = False,
    vit_backend: Optional[str] = None,
):
    """The sampler's first image encoded alone against the same image packed with the others, per stage.

    Only per-token stages are compared (the first image's tokens are a prefix of the packed call's).
    """
    tower = build_sampler_tower(
        trainer_visual, config, pixels.dtype, model=model, batch_invariant=batch_invariant, vit_backend=vit_backend
    )
    patches = int(grids[0].prod())
    alone, _ = run_sampler(tower, pixels[:patches], grids[:1], names)
    packed, _ = run_sampler(tower, pixels, grids, names)
    floor: Dict[str, Any] = {}
    for stage, value in alone.items():
        if stage in packed:
            floor[stage] = compare(packed[stage][: value.shape[0]].to(pixels.dtype), value.to(pixels.dtype))
    return floor
