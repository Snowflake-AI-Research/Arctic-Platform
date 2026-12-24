"""The probe's rung e runs the shipped trainer option ``fp32_vision``'s cast (``moe.vlm.cast_frozen_vision_to_fp32``),
not probe-only code. Rungs b (normalisation) and c (attention pin) are probe-only. CPU only.
"""

import torch

from arctic_platform.correctness.diagnostics import vision_parity as vp
from arctic_platform.model.implementations.moe import vlm


def test_rung_e_is_fp32_visions_cast(monkeypatch):
    casts = []
    real = vlm.cast_frozen_vision_to_fp32
    monkeypatch.setattr(vlm, "cast_frozen_vision_to_fp32", lambda visual: (casts.append(visual), real(visual)))
    trainer = vp.build_trainer_tower(vp.tiny_config(), torch.float32, "cpu")
    assert casts == [trainer]
    assert all(p.dtype == torch.float32 and not p.requires_grad for p in trainer.parameters())
    bf16 = vp.build_trainer_tower(vp.tiny_config(), torch.bfloat16, "cpu")
    assert len(casts) == 1 and all(p.dtype == torch.bfloat16 for p in bf16.parameters())
