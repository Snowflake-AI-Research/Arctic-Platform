"""Writes ``inkling2_export_{bf16,mxfp8}.safetensors``: the tiny Inkling 2 trainer's real ``hf`` sync export, and
``inkling2_export_full.safetensors``: every tensor of the tiny trainer with a vision tower (``full_export``).

Each file holds the MoE tensors (gate and routed experts) of layers 0 and 1, as ``iter_model_weights`` yields them
in that export layout, in the order the trainer sends them (``metadata["order"]``). The vLLM-side receiver test
(``test_inkling2_full_sync.py``, in the vLLM venv, which has no DeepSpeed for the trainer model) feeds them; the
trainer-side test (``tests/model/test_inkling2_weight_export.py``) checks the trainer still exports exactly these.

Run from the repo root in the training venv: ``python -m tests.inference.weight_sync.fixtures.make_inkling2_export``.
"""

from pathlib import Path

import torch

FIXTURES = Path(__file__).parent
LAYERS = (0, 1)
SEED = 11


def kept(name: str) -> bool:
    return ".mlp.gate." in name or ".mlp.experts." in name and any(f".layers.{i}." in name for i in LAYERS)


def trainer_export(layout: str) -> list[tuple[str, torch.Tensor]]:
    from arctic_platform.model import sync_export_layout
    from arctic_platform.model.implementations.inkling2.modeling_inkling2 import Inkling2ForCausalLMPrimeRL
    from arctic_platform.model.implementations.moe.deepspeed_integration import build_iter_full_hf_weights
    from tests.model.test_inkling2_training import tiny_config

    torch.manual_seed(SEED)
    model = Inkling2ForCausalLMPrimeRL(tiny_config()).to(torch.bfloat16)
    with sync_export_layout(model, None if layout == "bf16" else layout):
        return [
            (name, tensor.detach().clone())
            for name, tensor in build_iter_full_hf_weights(model)()
            if kept(name) and any(f".layers.{i}." in name for i in LAYERS)
        ]


def full_export() -> list[tuple[str, torch.Tensor]]:
    """Every tensor the tiny trainer with a vision tower sends in the ``"mxfp8"`` layout (embed, attention shards,
    attn/mlp queries, norms, experts, lm_head, ``model.visual.*``), in send order."""
    from arctic_platform.model import sync_export_layout
    from arctic_platform.model.implementations.moe.deepspeed_integration import build_iter_full_hf_weights
    from tests.model.test_inkling2_vision import vision_model

    torch.manual_seed(SEED)
    model = vision_model().to(torch.bfloat16)
    with sync_export_layout(model, "mxfp8"):
        return [(name, tensor.detach().clone()) for name, tensor in build_iter_full_hf_weights(model)()]


def main() -> None:
    from safetensors.torch import save_file

    for layout in ("bf16", "mxfp8"):
        tensors = trainer_export(layout)
        save_file(
            {name: tensor.contiguous() for name, tensor in tensors},
            FIXTURES / f"inkling2_export_{layout}.safetensors",
            metadata={"order": ",".join(name for name, _ in tensors)},
        )
    tensors = full_export()
    save_file(
        {name: tensor.contiguous() for name, tensor in tensors},
        FIXTURES / "inkling2_export_full.safetensors",
        metadata={"order": ",".join(name for name, _ in tensors)},
    )


if __name__ == "__main__":
    main()
