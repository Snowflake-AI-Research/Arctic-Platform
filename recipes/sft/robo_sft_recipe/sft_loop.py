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
"""CaPtain robot-agent SFT (Qwen3.5-4B, multimodal) on the on-prem Arctic SFT client.

Reproduces the CaPtain SFT recipe (HF Trainer + DeepSpeed ZeRO-3) through
``ArcticSFTClient``: the client is CPU-only, tokenizes with the Qwen3.5 processor
(images included), and sends each optimizer step as ``gas`` microbatches of
``dp`` rows. The server shards the rows over the training GPUs.

Data handling (chat template, assistant-only labels, prefix-pack ``supervise_turns``, the text-hint mask,
per-row ``loss_weight``) is *not* re-implemented: it is imported unchanged from a CaPtain checkout
(``--captain-repo``), so the tokens and labels are byte-identical to the original trainer.

Loss: ``sft_ce`` with ``logits_optimization=memory`` (supervised positions only, never the full
``[T, 248k]`` logits) and ``meta["loss_token_normalizer"] = C``, i.e. ``sum(token NLL) / C`` on every step,
exactly CaPtain's ``--loss-tokens-per-step``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from arctic_platform.client import ArcticSFTClientConfig
from arctic_platform.client import OnPremConfig
from arctic_platform.client import TrainingConfig
from arctic_platform.sft import ArcticSFTClient

IGNORE_INDEX = -100
# Files copied next to the exported weights so the checkpoint loads with AutoProcessor / vLLM.
NON_WEIGHT_GLOBS = (
    "*.json",
    "*.jinja",
    "*.txt",
    "merges.txt",
    "vocab.json",
    "tokenizer*",
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--captain-repo", type=Path, required=True, help="CaPtain checkout (provides sft/train/train_sft.py)"
    )
    ap.add_argument("--model", type=Path, required=True, help="HF dir of the (untied-lm_head) Qwen3.5-4B")
    ap.add_argument("--data", type=Path, nargs="+", required=True, help="CaPtain SFT jsonl file(s)")
    ap.add_argument("--image-root", type=Path, required=True, help="dir the row image paths are relative to")
    ap.add_argument("--checkpoint-dir", type=Path, required=True, help="output dir (DeepSpeed state + hf/ export)")
    ap.add_argument("--training-gpus", type=int, default=8, help="data-parallel world size on this node")
    ap.add_argument("--rows-per-step", type=int, default=16, help="global batch: rows per optimizer step")
    ap.add_argument("--epochs", type=float, default=15.0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup-steps", type=int, default=10)
    ap.add_argument("--max-length", type=int, default=66048)
    ap.add_argument("--mask-text-hints", type=float, default=0.2)
    ap.add_argument("--qa-loss-weight", type=float, default=0.5)
    ap.add_argument(
        "--loss-tokens-per-step",
        type=float,
        required=True,
        help="C from CaPtain sft/train/sup_tokens.py for THIS data at world size = rows-per-step",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument(
        "--sequential",
        action="store_true",
        help="file order, epoch after epoch (CaPtain SFT_SAMPLING=sequential over a mix_order.py file)",
    )
    ap.add_argument("--prefetch-workers", type=int, default=16)
    ap.add_argument("--prefetch-steps", type=int, default=2, help="steps tokenized ahead of the trainer")
    ap.add_argument("--resume-step", type=int, default=0, help="resume from <checkpoint-dir>/checkpoint-<N>")
    ap.add_argument(
        "--wait-for-images",
        action="store_true",
        help="block (instead of failing) while a step's images are still being downloaded",
    )
    ap.add_argument("--max-steps", type=int, default=0, help="stop early after N steps (smoke test)")
    ap.add_argument("--skip-steps", type=int, default=0, help="debug: start fresh weights at step N of the schedule")
    ap.add_argument("--save-every", type=int, default=0, help="also save a resumable checkpoint every N steps")
    ap.add_argument("--metrics-file", type=Path, default=None)
    return ap.parse_args()


def import_captain(repo: Path):
    sys.path.insert(0, str(repo / "sft" / "train"))
    sys.argv, argv = sys.argv[:1], sys.argv
    try:
        import train_sft  # noqa: PLC0415
    finally:
        sys.argv = argv
    return train_sft


def _pad_rows(rows: list[torch.Tensor], pad_value, length: int) -> torch.Tensor:
    return torch.stack(
        [torch.cat([r, torch.full((length - r.shape[0],) + r.shape[1:], pad_value, dtype=r.dtype)]) for r in rows]
    )


def make_microbatch(items: list[dict], pad_id: int) -> dict:
    """One wire microbatch: one leading row per sample, so the server can split rows over DP ranks.

    Vision tensors are row-aligned (``pixel_values`` ``[B, P, D]`` zero-padded, ``image_grid_thw`` ``[B, N, 3]``
    zero-padded); the server flattens them back (``arctic_platform.sft.processor.unpad_vision_inputs``).
    """
    length = max(it["input_ids"].shape[0] for it in items)
    mb = {
        "input_ids": _pad_rows([it["input_ids"] for it in items], pad_id, length),
        "attention_mask": _pad_rows([it["attention_mask"] for it in items], 0, length),
        "labels": _pad_rows([it["labels"] for it in items], IGNORE_INDEX, length),
    }
    if any("loss_weight" in it for it in items):
        mb["loss_weights"] = torch.stack(
            [torch.full((length,), float(it.get("loss_weight", 1.0)), dtype=torch.float32) for it in items]
        )
    if all("mm_token_type_ids" in it for it in items):
        mb["mm_token_type_ids"] = _pad_rows([it["mm_token_type_ids"] for it in items], 0, length)
    if any("pixel_values" in it for it in items):
        d = next(it["pixel_values"].shape[1] for it in items if "pixel_values" in it)
        max_p = max(it["pixel_values"].shape[0] for it in items if "pixel_values" in it)
        max_n = max(it["image_grid_thw"].shape[0] for it in items if "image_grid_thw" in it)
        pv = torch.zeros(len(items), max_p, d, dtype=torch.bfloat16)
        thw = torch.zeros(len(items), max_n, 3, dtype=torch.long)
        for i, it in enumerate(items):
            if "pixel_values" in it:
                pv[i, : it["pixel_values"].shape[0]] = it["pixel_values"].to(torch.bfloat16)
                thw[i, : it["image_grid_thw"].shape[0]] = it["image_grid_thw"]
        mb["pixel_values"], mb["image_grid_thw"] = pv, thw
    return mb


def make_step_batch(items: list[dict], dp: int, pad_id: int, normalizer: float) -> dict:
    """One optimizer step -> ``gas`` microbatches of ``dp`` rows each.

    Rows are ordered by length before slicing so a microbatch pads little (every rank waits for the longest row of
    its microbatch anyway). Which rows belong to the step is decided before this and is unaffected.
    """
    if len(items) % dp:
        raise ValueError(f"rows-per-step {len(items)} must be a multiple of training-gpus {dp}")
    items = sorted(items, key=lambda it: it["input_ids"].shape[0])
    return {
        "batch": [make_microbatch(items[i : i + dp], pad_id) for i in range(0, len(items), dp)],
        "meta": {"pad_token_id": pad_id, "loss_token_normalizer": float(normalizer)},
        "processing": {
            "loss_fn": "sft_ce",
            "config": {"logits_optimization": "memory", "logits_optimization_peak_mem_size_in_gib": 4},
        },
    }


def step_order(
    n_rows: int, rows_per_step: int, total_steps: int, seed: int, sequential: bool = False
) -> list[list[int]]:
    """Epochs without replacement, chunked into optimizer steps: file order (``sequential``) or a seeded shuffle
    per epoch (HF Trainer's RandomSampler)."""
    order: list[int] = []
    epoch = 0
    while len(order) < total_steps * rows_per_step:
        perm = list(range(n_rows))
        if not sequential:
            random.Random(seed * 1_000_003 + epoch).shuffle(perm)
        order.extend(perm)
        epoch += 1
    return [order[s * rows_per_step : (s + 1) * rows_per_step] for s in range(total_steps)]


def client_config(args: argparse.Namespace, total_steps: int) -> ArcticSFTClientConfig:
    gas = args.rows_per_step // args.training_gpus
    ds_config = {
        "train_micro_batch_size_per_gpu": 1,
        "gradient_accumulation_steps": gas,
        "train_batch_size": args.rows_per_step,
        "gradient_clipping": 1.0,
        "zero_optimization": {
            "stage": 3,
            "overlap_comm": True,
            "contiguous_gradients": True,
            "offload_optimizer": {"device": "none"},
            "offload_param": {"device": "none"},
        },
        "optimizer": {
            "type": "AdamW",
            "params": {"lr": args.lr, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0},
        },
        # linear warmup from 0, cosine to 0: the HF Trainer "cosine" schedule of the original run
        "scheduler": {
            "type": "WarmupCosineLR",
            "params": {
                "total_num_steps": total_steps,
                "warmup_num_steps": args.warmup_steps,
                "warmup_min_ratio": 0.0,
                "cos_min_ratio": 0.0,
                "warmup_type": "linear",
            },
        },
    }
    return ArcticSFTClientConfig(
        model_name=str(args.model),
        seed=args.seed,
        max_seq_len=args.max_length,
        training_gpus=args.training_gpus,
        sampling_gpus=0,
        backend=OnPremConfig(colocate=False),
        training=TrainingConfig(
            checkpoint_path=str(args.checkpoint_dir),
            ds_config=ds_config,
            ds_worker_config={
                "attn_implementation": args.attn,
                "enable_gradient_checkpointing": True,
                "zorro_train_enable": False,
                # load the vision tower too, and keep it frozen (CaPtain --freeze-vision)
                "modality": "vision_language",
                "freeze_vision": True,
                # stock bf16 residual stream, as the original HF Trainer run
                "fp32_parity": False,
            },
        ),
    )


def finalize_hf_checkpoint(model_dir: Path, hf_dir: Path) -> None:
    """Make the server's HF export loadable by AutoProcessor / vLLM exactly like the base model dir.

    * The export writes fp32 master weights; cast to bf16 (the dtype CaPtain evaluates and ships).
    * Its config.json drops ``tie_word_embeddings: false`` (this model has an untied lm_head), which would make
      vLLM tie the head to the embeddings and silently ignore the trained ``lm_head.weight``; use the base config
      (the exported tensor names are identical to the base checkpoint's).
    * Copy tokenizer / processor / chat-template files.
    """
    from safetensors.torch import load_file  # noqa: PLC0415
    from safetensors.torch import save_file  # noqa: PLC0415

    weights = hf_dir / "model.safetensors"
    state = {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in load_file(str(weights)).items()}
    save_file(state, str(weights), metadata={"format": "pt"})
    for pattern in NON_WEIGHT_GLOBS:
        for f in model_dir.glob(pattern):
            if f.is_file() and f.name != "model.safetensors.index.json":
                shutil.copy2(f, hf_dir / f.name)


def main() -> None:
    args = parse_args()
    captain = import_captain(args.captain_repo)
    from transformers import AutoProcessor  # noqa: PLC0415

    processor = AutoProcessor.from_pretrained(str(args.model), trust_remote_code=True)
    rows = captain.load_rows(list(args.data))
    ds = captain.RolloutSFTDataset(
        rows,
        processor,
        args.image_root,
        args.max_length,
        mask_p=args.mask_text_hints,
        mask_seed=0,
        qa_loss_weight=args.qa_loss_weight,
    )
    tok = processor.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    total_steps = math.ceil(args.epochs * len(ds) / args.rows_per_step)
    total_steps_run = min(total_steps, args.max_steps) if args.max_steps else total_steps
    order = step_order(len(ds), args.rows_per_step, total_steps, args.seed, args.sequential)
    print(f"[robo-sft] rows={len(ds)} steps={total_steps} (running {total_steps_run}) C={args.loss_tokens_per_step}")

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.metrics_file or (args.checkpoint_dir / "metrics.jsonl")
    client = ArcticSFTClient(client_config(args, total_steps))
    start = args.skip_steps
    if args.resume_step:
        res = client.load_checkpoint(path=str(args.checkpoint_dir), step=args.resume_step)
        start = int(res.get("global_step") or args.resume_step)
        print(f"[robo-sft] resumed {res}", flush=True)
    item_pool = ThreadPoolExecutor(max_workers=args.prefetch_workers)
    step_pool = ThreadPoolExecutor(max_workers=max(1, args.prefetch_steps))

    def wait_for_images(step: int) -> None:
        missing = [p for i in order[step] for p in rows[i].get("images") or [] if not (args.image_root / p).exists()]
        while missing:
            print(f"[robo-sft] step {step + 1}: waiting for {len(missing)} images", flush=True)
            time.sleep(30)
            missing = [p for p in missing if not (args.image_root / p).exists()]

    def build(step: int):
        if args.wait_for_images:
            wait_for_images(step)
        items = list(item_pool.map(lambda i: ds[i], order[step]))
        return make_step_batch(items, args.training_gpus, pad_id, args.loss_tokens_per_step)

    try:
        pending = {
            s: step_pool.submit(build, s) for s in range(start, min(start + args.prefetch_steps, total_steps_run))
        }
        for step in range(start, total_steps_run):
            batch = pending.pop(step).result()
            nxt = step + args.prefetch_steps
            if nxt < total_steps_run:
                pending[nxt] = step_pool.submit(build, nxt)
            t0 = time.time()
            out = client.train_step(batch)
            m = out.get("metrics") or {}
            if step == 0:
                print("[robo-sft] metric keys:", sorted(m), "| out keys:", sorted(out), flush=True)
            # the server reports the step's global token-mean NLL as `loss`; the supervised-token count is known here
            tokens = float(sum(int((mb["labels"][:, 1:] != IGNORE_INDEX).sum()) for mb in batch["batch"]))
            ce_sum = float(_first(m["loss"])) * tokens
            rec = {
                "step": step + 1,
                # CaPtain logs sum(NLL)/C; the mean over this step's supervised tokens is ce_sum / tokens
                "loss": ce_sum / args.loss_tokens_per_step,
                "token_mean_nll": ce_sum / max(tokens, 1.0),
                "supervised_tokens": tokens,
                "grad_norm": _first(m.get("grad_norm")),
                "learning_rate": _first(m.get("last_lr")),
                "sec": round(time.time() - t0, 1),
                "time": round(time.time(), 1),
            }
            print(json.dumps(rec), flush=True)
            with metrics_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            if args.save_every and (step + 1) % args.save_every == 0 and step + 1 < total_steps_run:
                client.save_checkpoint(path=str(args.checkpoint_dir), step=step + 1, save_total_limit=2)
        final = args.checkpoint_dir / "final"
        res = client.save_checkpoint(path=str(final), step=total_steps_run, export_hf=True)
        print("[robo-sft] saved", res)
        finalize_hf_checkpoint(args.model, Path(res["hf_path"]))
        print(f"[robo-sft] HF checkpoint (weights + processor files): {res['hf_path']}")
    finally:
        step_pool.shutdown(wait=False, cancel_futures=True)
        item_pool.shutdown(wait=False, cancel_futures=True)
        client.shutdown()


def _first(x):
    if isinstance(x, (list, tuple)):
        return x[0] if x else None
    return x


if __name__ == "__main__":
    main()
