"""Writes ``inkling2_export_{bf16,mxfp8}.safetensors``: the tiny Inkling 2 trainer's real ``hf`` sync export, and
``inkling2_export_full.safetensors``: every tensor of the tiny trainer with a vision tower (``full_export``).

Each file holds the MoE tensors (gate and routed experts) of layers 0 and 1, as ``iter_model_weights`` yields them
in that export layout, in the order the trainer sends them (``metadata["order"]``). The vLLM-side receiver test
(``test_inkling2_full_sync.py``, in the vLLM venv, which has no DeepSpeed for the trainer model) feeds them; the
trainer-side test (``tests/model/test_inkling2_weight_export.py``) checks the trainer still exports exactly these.

Run from the repo root in the training venv: ``python -m tests.inference.weight_sync.fixtures.make_inkling2_export``.

The tiny trainer's weights come from ``torch.manual_seed`` and fp32 ``normal_`` on CPU, rounded to bf16. On x86
PyTorch's vectorized CPU kernels (AVX2: SLEEF ``log`` / ``cos`` / ``sin`` in ``normal_``) can land an fp32 draw one ulp
off the portable scalar kernel, which flips a bf16 bit now and then; so the export always runs in a child process
on PyTorch's portable ``DEFAULT`` CPU kernels (``ATEN_CPU_CAPABILITY=default``, no CUDA): ``exported``.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import torch

FIXTURES = Path(__file__).parent
LAYERS = (0, 1)
SEED = 11


def kept(name: str) -> bool:
    return ".mlp.gate." in name or ".mlp.experts." in name and any(f".layers.{i}." in name for i in LAYERS)


def trainer_export(layout: str, **overrides) -> list[tuple[str, torch.Tensor]]:
    """The gate and experts of layers 0-1 of the tiny trainer (``tiny_config(**overrides)``) in *layout*."""
    from arctic_platform.model import sync_export_layout
    from arctic_platform.model.implementations.inkling2.modeling_inkling2 import Inkling2ForCausalLMPrimeRL
    from arctic_platform.model.implementations.moe.deepspeed_integration import build_iter_full_hf_weights
    from tests.model.test_inkling2_training import tiny_config

    torch.manual_seed(SEED)
    model = Inkling2ForCausalLMPrimeRL(tiny_config(**overrides)).to(torch.bfloat16)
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


def text_export(**overrides) -> list[tuple[str, torch.Tensor]]:
    """Every tensor the tiny text-only trainer (``tiny_config(**overrides)``) sends in the ``"mxfp8"`` layout, in send
    order. Not a committed fixture: the Hopper tests make it at Humming's shapes (``exported("text", ...)``)."""
    from arctic_platform.model import sync_export_layout
    from arctic_platform.model.implementations.inkling2.modeling_inkling2 import Inkling2ForCausalLMPrimeRL
    from arctic_platform.model.implementations.moe.deepspeed_integration import build_iter_full_hf_weights
    from tests.model.test_inkling2_training import tiny_config

    torch.manual_seed(SEED)
    model = Inkling2ForCausalLMPrimeRL(tiny_config(**overrides)).to(torch.bfloat16)
    with sync_export_layout(model, "mxfp8"):
        return [(name, tensor.detach().clone()) for name, tensor in build_iter_full_hf_weights(model)()]


REPO = FIXTURES.parents[3]
KINDS = ("bf16", "mxfp8", "full")


def _cpu_capability() -> str:
    return torch.backends.cpu.get_cpu_capability()


def _save(kind: str, path: Path, overrides: dict) -> None:
    """In this process: write ``kind``'s export (``"full"``, ``"text"`` or a ``trainer_export`` layout) to ``path``."""
    from safetensors.torch import save_file

    if kind == "full":
        assert not overrides, "full_export takes no config overrides"
        tensors = full_export()
    else:
        tensors = text_export(**overrides) if kind == "text" else trainer_export(kind, **overrides)
    save_file(
        {name: tensor.contiguous() for name, tensor in tensors},
        path,
        metadata={"order": ",".join(name for name, _ in tensors), "cpu_capability": _cpu_capability()},
    )


def exported(kind: str, path: Path, **overrides) -> list[tuple[str, torch.Tensor]]:
    """``kind``'s export (of ``tiny_config(**overrides)``), made in a child process on PyTorch's portable ``DEFAULT``
    CPU kernels and no CUDA, written to ``path`` and read back in send order. Refuses if the child did not run on the
    ``DEFAULT`` kernels."""
    from safetensors import safe_open

    env = dict(os.environ, ATEN_CPU_CAPABILITY="default", CUDA_VISIBLE_DEVICES="")
    module = "tests.inference.weight_sync.fixtures.make_inkling2_export"
    command = [sys.executable, "-m", module, kind, str(path), json.dumps(overrides)]
    subprocess.run(command, cwd=REPO, env=env, check=True)
    with safe_open(str(path), "pt") as f:
        metadata = f.metadata()
        if "AVX" in metadata["cpu_capability"]:
            raise RuntimeError(f"{kind} export ran on CPU capability {metadata['cpu_capability']}, not DEFAULT")
        return [(name, f.get_tensor(name)) for name in metadata["order"].split(",")]


def main() -> None:
    if len(sys.argv) == 4:
        _save(sys.argv[1], Path(sys.argv[2]), json.loads(sys.argv[3]))
        return
    for kind in KINDS:
        exported(kind, FIXTURES / f"inkling2_export_{kind}.safetensors")


if __name__ == "__main__":
    main()
