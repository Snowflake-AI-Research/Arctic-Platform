# Robot-agent SFT (Qwen3.5-4B, multimodal) — on-prem

Fine-tunes Qwen3.5-4B on CaPtain
code-as-policy agent trajectories (robot-manipulation chat turns with camera
images) through `ArcticSFTClient` and the **on-prem** backend. The client is
CPU-only: it tokenizes (chat template + images), builds the loss mask, and sends
each optimizer step as microbatches; the in-process Ray server shards rows over
the training GPUs and runs DeepSpeed ZeRO-3.

This is the first on-prem SFT recipe and the first one that sends images. The
default arguments reproduce CaPtain's one-task overfit run (`libero_object_8`,
128 rows, 15 epochs, 120 optimizer steps).

## What the recipe reuses from CaPtain, unchanged

`sft_loop.py` imports `RolloutSFTDataset` from a CaPtain checkout
(`--captain-repo`, file `sft/train/train_sft.py`). Chat templating, image
preprocessing, assistant-only labels, prefix-pack `supervise_turns` and the
text-hint mask (`--mask-text-hints`) are therefore the original code, not a port.

## What the recipe needed from the server (this branch)

| Change | Why |
|---|---|
| `loader_options` `modality="vision_language"` (`ds_worker_config["modality"]`) | The default loader uses `AutoModelForCausalLM`, which keeps only the text decoder of Qwen3.5. This loads `AutoModelForImageTextToText`, vision tower included. |
| `freeze_vision=True` | Freezes every `visual`/`vision` parameter (CaPtain `--freeze-vision`). |
| `pixel_values` / `image_grid_thw` / `mm_token_type_ids` forwarded by `run_sft_pipeline` | Before this only text keys reached the model. |
| Row-aligned vision wire layout (`unpad_vision_inputs`) | The server `tensor_split`s every tensor on dim 0 over DP ranks and GAS. Qwen-VL's flat `[n_patches, D]` layout cannot be split by rows, so the client sends `pixel_values [B, P, D]` and `image_grid_thw [B, N, 3]`, zero-padded, and each rank flattens its own rows. |
| `meta["loss_token_normalizer"]` (`sft_ce` only) | Replaces the per-step token count by a constant `C`, i.e. loss `= sum(token NLL) / C` on every step (CaPtain `--loss-tokens-per-step`). Without it `sft_ce` divides by that step's own token count. |
| `vocab_size` fallback to `text_config` | The multimodal config nests it. |
| Optional `batch["loss_weights"]` `[B, S]` (`sft_ce`) | Per-row `loss_weight` of the full CaPtain mix (packed visual-QA rows); scales each target's NLL. |
| Rank-uniform LM-head tiles (`uniform_tile_shards`) | Under ZeRO-3 every tile gathers the `lm_head` weight collectively. Ranks whose rows needed a different number of tiles deadlocked; the tile count is now the max over ranks and rows are zero-padded to it. |
| `loss_fn="sao_pg"` (`arctic_platform/sft/sao_loss.py`) | CaPtain's RL policy-gradient loss (score-centred top-k correction, ratio band, k3 KL to a frozen in-worker reference), with all per-token coefficients computed by the client. |
| `meta["pre_scale_grads"]`, `save(checkpoint_type="weights-only")` | Rescale the held gradients before a backward (round-wise gradient accumulation across calls); export bf16 HF safetensors without optimizer state (weight refit to vLLM). |

Tests: `tests/sft/test_sft_vision.py`, `tests/sft/test_sao_loss.py`.

## Mapping to the original trainer

| CaPtain (HF Trainer + DeepSpeed, 16 GPUs) | This recipe (on-prem, 8 GPUs) |
|---|---|
| per-device batch 1, no accumulation, 16 ranks | 8 ranks x `gas=2` (`--rows-per-step 16`): same 16 rows per optimizer step |
| `C` from `sup_tokens.py`, world size 16 | pass the same `--loss-tokens-per-step` (14407.8 for the overfit data) |
| cosine, 10 warmup steps, lr 1e-5, clip 1.0 | DeepSpeed `WarmupCosineLR`, same numbers |
| logits only at supervised positions (`logits_to_keep`) | `sft_ce` + `logits_optimization="memory"` (the `[T, 248k]` logits are never built) |
| ZeRO-3, bf16, gradient checkpointing, sdpa | same |

The on-prem backend runs on **one node**, so this uses 8 GPUs where the original
used 16. Rows within a step are sorted by length before being cut into
microbatches (less padding); which rows form a step is unchanged. Row sampling
uses Python's RNG, not torch's, so the epoch order differs from the original run
even though both sample without replacement. `--sequential` keeps file order
instead (CaPtain `SFT_SAMPLING=sequential` over a pre-ordered mix).

## Paper-scale run (16 GPUs, two nodes)

With a Ray cluster spanning two 8-GPU nodes (`RAY_ADDRESS` set), the full
CaPtain mix (24,440 rows, agent trajectories plus loss-weighted visual QA)
runs as in the paper: 16 ranks x 1 row, 1.5 epochs = 2292 steps, 30 warmup
steps, file order:

```bash
python recipes/sft/robo_sft_recipe/sft_loop.py --captain-repo <captain> --model <qwen35-4b-untied> \
  --data sft_mix16.jsonl --image-root <captain-sft-data> --checkpoint-dir runs/sft-paper \
  --training-gpus 16 --rows-per-step 16 --epochs 1.5 --warmup-steps 30 --sequential \
  --save-every 200 --loss-tokens-per-step 13205.9
```

The per-step loss tracks the original HF Trainer run to within about 1%
(steps 1-30), at about 8 s per step.

## Run

```bash
uv pip install -e '.[sft]' pillow torchvision flash-linear-attention
# C for your data and world size = rows-per-step (16 here):
python <captain>/sft/train/sup_tokens.py data.jsonl <model_dir> 16     # C_weighted_per_step

python recipes/sft/robo_sft_recipe/sft_loop.py \
  --captain-repo <captain> --model <qwen35-4b-untied> \
  --data data/overfit_obj8.jsonl --image-root <captain-sft-data> \
  --checkpoint-dir runs/overfit-arctic --loss-tokens-per-step 14407.8
```

`--model` must be the CaPtain base with an **untied lm_head**
(`sft/scripts/untie_base.py` in CaPtain). The final export is written to
`<checkpoint-dir>/final/checkpoint-<N>/hf/` as bf16 safetensors with the base
`config.json` (the server's export drops `tie_word_embeddings: false`, which
would make vLLM discard the trained `lm_head`) and the tokenizer/processor files,
so it can be served by vLLM and loaded by CaPtain's eval unchanged.

Expect about 4 min of start-up and first-step compilation, then ~40 s per step
for the overfit data on 8x80 GB GPUs. `flash-linear-attention` matters: without it
the Qwen3.5 gated-delta layers fall back to a reference PyTorch kernel and a step
takes several times longer.

Per-step records go to `<checkpoint-dir>/metrics.jsonl` (`loss` is
`sum(NLL)/C`, as CaPtain logs it; `token_mean_nll` is the per-token mean).
