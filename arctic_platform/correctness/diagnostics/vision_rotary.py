# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
#
# The vLLM formulas below are copied from vLLM 0.35.0 (Apache-2.0, Copyright contributors to the vLLM project):
# vllm/model_executor/layers/rotary_embedding/base.py (_compute_inv_freq, _compute_cos_sin_cache, the cast to the
# build dtype), vllm/model_executor/models/qwen3_vl.py (get_rope call, rot_pos_ids, rot_pos_emb) and
# vllm/model_executor/layers/rotary_embedding/common.py (ApplyRotaryEmb.forward_static / forward_cuda).
"""Rung g of the vision fix ladder: the trainer tower's rotary computed as vLLM 0.35.0's Qwen3-VL tower computes it.

What differs between the two sides:

1. inv_freq. Transformers keeps ``rotary_pos_emb.inv_freq`` as a non-persistent float buffer, so any
   ``module.to(torch.bfloat16)`` rounds it to bf16, and a later ``.to(torch.float32)`` does not undo that. Training
   keeps it fp32 (``from_pretrained`` keeps the init's fp32 buffer), so after its ``visual.to(torch.bfloat16)``
   rounding the probe rebuilds the buffer in fp32 (``init_trainer_rotary_fp32``). vLLM recomputes inv_freq in fp32
   when the tower is built (``_compute_inv_freq``) and never rounds it. ``inv_freq_record`` measures this.
2. The cos/sin table. vLLM builds a ``[max_position=8192, rotary_dim]`` fp32 table and casts it to the dtype the
   tower is built in (``torch.get_default_dtype()``: bf16 in the bf16 cell, fp32 under rung e); the trainer computes
   cos/sin in fp32 from its positions and never rounds them.
3. The rotation. vLLM on CUDA runs ``vllm_flash_attn``'s Triton rotary kernel (x, cos, sin loaded and computed in
   fp32, stored in x's dtype); on CPU ``ApplyRotaryEmb.forward_static`` with ``enable_fp32_compute=False`` (products
   in x's dtype). Transformers' ``apply_rotary_pos_emb_vision`` upcasts q, k, cos, sin to fp32, then rounds once.
4. theta. vLLM's vision ``get_rope`` passes no ``rope_theta``: base 10000. Transformers reads the vision config's
   ``rope_parameters["rope_theta"]``. Equal on the configs seen so far; recorded so a config where they differ shows.

Rung g replaces, on the trainer only, the rotary module's forward (vLLM's table in the tower dtype, looked up at the
trainer's positions) and the rotation (vLLM's own op). The positions stay the trainer's; ``positions_match`` says
whether they equal vLLM's ``rot_pos_ids`` order. On CUDA the rotation is vLLM's fused Triton kernel itself; if it
cannot be imported, rung g refuses by name (no reference form is claimed bitwise to it).
"""

import contextlib
import sys
from typing import Any
from typing import Dict
from typing import List
from typing import Optional

import torch

# vLLM 0.35.0 qwen3_vl.py:638-643: get_rope(head_size=head_dim, max_position=8192, is_neox_style=True,
# rope_parameters={"partial_rotary_factor": 0.5}) -> base 10000 (rotary_embedding/__init__.py:51).
VLLM_MAX_POSITION = 8192
VLLM_BASE = 10000.0
VLLM_PARTIAL_ROTARY_FACTOR = 0.5
CUDA_KERNEL = "vllm.vllm_flash_attn.layers.rotary.apply_rotary_emb (Triton rotary_kernel, ops/triton/rotary.py)"
CPU_FORM = "vllm ApplyRotaryEmb.forward_static (rotary_embedding/common.py, enable_fp32_compute=False)"

# Tests replace this to drive the CUDA path without vLLM's Triton kernel.
CUDA_ROTARY_FACTORY = None


def _refusal(message: str) -> Exception:
    from arctic_platform.correctness.diagnostics.vision_parity import ProbeRefusal

    return ProbeRefusal(message)


def vllm_cos_sin_cache(head_dim: int, dtype: torch.dtype, device, base: float = VLLM_BASE) -> torch.Tensor:
    """vLLM's ``cos_sin_cache`` buffer: ``cat(cos, sin)`` of ``[8192, rotary_dim/2]`` each, cast to *dtype*.

    base.py:81-104 (fp32 inv_freq, fp32 positions, einsum, cos/sin) and :59-64 (``cache.to(dtype)``), built on the
    device vLLM's tower is built on (the probe and the engine build it under ``torch.device``).
    """
    rotary_dim = int(head_dim * VLLM_PARTIAL_ROTARY_FACTOR)
    with torch.device(device):
        inv_freq = 1.0 / (base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))
        t = torch.arange(VLLM_MAX_POSITION, dtype=torch.float)
        freqs = torch.einsum("i,j -> ij", t, inv_freq)
        cache = torch.cat((freqs.cos(), freqs.sin()), dim=-1)
    return cache.to(dtype)


def vllm_rot_pos_ids(grids: List[List[int]], merge: int) -> torch.Tensor:
    """vLLM's ``rot_pos_ids`` for every grid, concatenated (qwen3_vl.py:697-733): ``[N, 2]`` (h, w)."""
    out = []
    for t, h, w in grids:
        hpos = torch.arange(h).reshape(h, 1).expand(h, w)
        wpos = torch.arange(w).reshape(1, w).expand(h, w)
        ids = []
        for pos in (hpos, wpos):
            ids.append(pos.reshape(h // merge, merge, w // merge, merge).permute(0, 2, 1, 3).flatten())
        ids = torch.stack(ids, dim=-1)
        out.append(ids.repeat(t, 1) if t != 1 else ids)
    return torch.cat(out, dim=0)


def vllm_cos_sin(cache: torch.Tensor, positions: torch.Tensor):
    """qwen3_vl.py:747-750: ``cos[pos_ids].flatten(1)``, ``sin[pos_ids].flatten(1)``: ``[N, rotary_dim]`` each."""
    cos, sin = cache.chunk(2, dim=-1)
    positions = positions.to(cache.device)
    return cos[positions].flatten(1), sin[positions].flatten(1)


def vllm_rotate_native(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """``ApplyRotaryEmb.forward_static(x, cos, sin, is_neox_style=True, enable_fp32_compute=False)`` (common.py)."""
    cos = cos.unsqueeze(-2).to(x.dtype)
    sin = sin.unsqueeze(-2).to(x.dtype)
    x1, x2 = torch.chunk(x, 2, dim=-1)
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    return torch.cat((o1, o2), dim=-1)


def cuda_rotary():
    """vLLM's fused rotary for CUDA (``ApplyRotaryEmb.forward_cuda``), or a refusal naming it."""
    if CUDA_ROTARY_FACTORY is not None:
        return CUDA_ROTARY_FACTORY()
    try:
        from vllm.vllm_flash_attn.layers.rotary import apply_rotary_emb
    except Exception as error:  # noqa: BLE001 - no vLLM / no Triton: refuse by name, never substitute a form
        raise _refusal(
            f"rung g: vLLM's CUDA rotary is the fused kernel {CUDA_KERNEL}; it cannot be imported here "
            f"({type(error).__name__}: {error}) and no reference form is claimed bitwise to it"
        ) from None

    def rotate(x, cos, sin):  # forward_cuda: [1, seq, heads, head_dim], neox (interleaved=False)
        return apply_rotary_emb(x[None], cos, sin, False)[0]

    return rotate


def trainer_inv_freq_formula(visual) -> Optional[torch.Tensor]:
    """The fp32 inv_freq Transformers computes for the tower's config (before any module cast)."""
    rotary = getattr(visual, "rotary_pos_emb", None)
    compute = getattr(type(rotary), "compute_axial_rope_parameters", None)
    if compute is None:
        return None
    return compute(visual.config)[0]


def init_trainer_rotary_fp32(visual) -> bool:
    """Rebuild the tower's rotary ``inv_freq`` (and ``original_inv_freq``) in fp32, as ``from_pretrained`` leaves it.

    The probe rounds the seeded or loaded tower to bf16 with a module cast, which also rounds these non-persistent
    buffers; a training load keeps the fp32 values the rotary's ``__init__`` computed. This recomputes them with the
    rotary's own formula on the buffer's device. False (nothing changed) if the tower has no such rotary.
    """
    rotary = getattr(visual, "rotary_pos_emb", None)
    compute = getattr(type(rotary), "compute_axial_rope_parameters", None)
    if compute is None or not hasattr(rotary, "inv_freq"):
        return False
    device = rotary.inv_freq.device
    inv_freq, rotary.attention_scaling = compute(rotary.config, device)
    inv_freq = inv_freq.to(device=device, dtype=torch.float32)
    rotary.register_buffer("inv_freq", inv_freq, persistent=False)
    if hasattr(rotary, "original_inv_freq"):
        rotary.register_buffer("original_inv_freq", inv_freq.clone(), persistent=False)
    return True


def inv_freq_record(visual) -> Optional[Dict[str, Any]]:
    """How far the trainer's inv_freq buffer is from its own fp32 formula and from vLLM's (bits, count, max rel)."""
    rotary = getattr(visual, "rotary_pos_emb", None)
    buffer = getattr(rotary, "inv_freq", None)
    if buffer is None:
        return None
    buffer = buffer.detach().float().cpu()
    formula = trainer_inv_freq_formula(visual)
    head_dim = buffer.numel() * 4
    rotary_dim = int(head_dim * VLLM_PARTIAL_ROTARY_FACTOR)
    vllm = 1.0 / (VLLM_BASE ** (torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))
    theta = (getattr(visual.config, "rope_parameters", None) or {}).get("rope_theta")

    def diff(other):
        if other is None or other.shape != buffer.shape:
            return None
        return {
            "bits_diff": int((other.view(torch.int32) != buffer.view(torch.int32)).sum()),
            "max_rel": float(((buffer - other).abs() / other.abs()).max()),
        }

    return {
        "n": buffer.numel(),
        "trainer_buffer_vs_trainer_fp32_formula": diff(formula),
        "trainer_buffer_vs_vllm": diff(vllm),
        "bf16_rounded": bool(torch.equal(buffer, buffer.bfloat16().float())),
        "theta_trainer": theta,
        "theta_sampler": VLLM_BASE,
    }


def apply_rung_g(visual, grids: torch.Tensor, dtype: torch.dtype, device: str) -> Dict[str, Any]:
    """Rung g on the trainer tower *visual*: vLLM's cos/sin table (in *dtype*) and vLLM's rotation op.

    The rotary module's forward returns vLLM's table at the trainer's positions in Transformers' layout
    (``cat(cos_hw, cos_hw)``, fp32 holding the table's values); each attention module runs with its modeling
    module's ``apply_rotary_pos_emb_vision`` swapped for vLLM's op for the duration of its own forward (rung c's pin
    looks the function up per call, so c and g compose). Returns the record for ``config.rotary``.
    """
    rotary = getattr(visual, "rotary_pos_emb", None)
    attentions = [m for m in visual.modules() if type(m).__name__.endswith("VisionAttention")]
    if rotary is None or not attentions:
        raise _refusal(f"rung g: {type(visual).__name__} has no rotary_pos_emb / vision attention to replace")
    module = sys.modules.get(type(attentions[0]).__module__)
    if getattr(module, "apply_rotary_pos_emb_vision", None) is None:
        raise _refusal(f"rung g: {type(attentions[0]).__module__} has no apply_rotary_pos_emb_vision to replace")
    head_dim = attentions[0].head_dim
    on_cuda = str(device).startswith("cuda")
    rotate = cuda_rotary() if on_cuda else vllm_rotate_native
    cache = vllm_cos_sin_cache(head_dim, dtype, device)
    merge = int(visual.config.spatial_merge_size)
    record: Dict[str, Any] = {
        "form": CUDA_KERNEL if on_cuda else CPU_FORM,
        "table_dtype": str(dtype).replace("torch.", ""),
        "base": VLLM_BASE,
        "max_position": VLLM_MAX_POSITION,
        "positions_match": None,
        "rotary_calls": 0,
        "rotation_calls": 0,
        "modules": len(attentions),
    }
    expected = vllm_rot_pos_ids(grids.tolist(), merge)

    def rotary_forward(x, position_ids):
        positions = position_ids.long()
        record["positions_match"] = bool(torch.equal(positions.cpu(), expected))
        cos, sin = vllm_cos_sin(cache, positions)
        record["rotary_calls"] += 1
        return torch.cat([cos, cos], dim=-1).float(), torch.cat([sin, sin], dim=-1).float()

    def apply(q, k, cos, sin):
        half = cos.shape[-1] // 2
        c, s = cos[..., :half].to(dtype), sin[..., :half].to(dtype)  # exact: the table's own values
        record["rotation_calls"] += 1
        return rotate(q, c, s), rotate(k, c, s)

    rotary.forward = rotary_forward
    for attn in attentions:
        original = attn.forward

        def forward(*args, _original=original, **kwargs):
            with _swapped(module, "apply_rotary_pos_emb_vision", apply):
                return _original(*args, **kwargs)

        attn.forward = forward
    visual._probe_rotary = record
    return record


@contextlib.contextmanager
def _swapped(module, name: str, value):
    previous = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, previous)


def check_ran(visual) -> None:
    """After the trainer ran under rung g: vLLM's table and rotation ran in every block, else refuse by name."""
    record = getattr(visual, "_probe_rotary", None)
    if record is None:
        return
    if record["rotary_calls"] < 1 or record["rotation_calls"] < record["modules"]:
        raise _refusal(f"rung g: the trainer's forward did not take vLLM's rotary path in every block ({record})")
