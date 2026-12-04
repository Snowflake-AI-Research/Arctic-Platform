# Robot-agent SFT (Qwen3.5-4B, multimodal) — on-prem

Fine-tunes Qwen3.5-4B on CaPtain code-as-policy agent trajectories (robot-manipulation chat turns with camera images)
through `ArcticSFTClient` and the on-prem backend. The client is CPU-only: it tokenizes (chat template + images),
builds the loss mask and sends each optimizer step as microbatches; the Ray server shards the rows over the training
GPUs and runs DeepSpeed ZeRO-3.

The default arguments reproduce CaPtain's one-task overfit run (`libero_object_8`, 128 rows, 15 epochs, 120 steps).
With two 8-GPU nodes in one Ray cluster the same script runs the full CaPtain mix ([below](#paper-scale-run)).

## Reused from CaPtain

`sft_loop.py` imports `RolloutSFTDataset` from a CaPtain checkout (`--captain-repo`, `sft/train/train_sft.py`). Chat
templating, image preprocessing, assistant-only labels, prefix-pack `supervise_turns`, the text-hint mask
(`--mask-text-hints`) and per-row `loss_weight` are the original code, not a port.

## What the recipe needed from the SDK

| Change | Why |
|---|---|
| Loader options `modality="vision_language"`, `freeze_vision` | The default loader builds `AutoModelForCausalLM`, which drops Qwen3.5's vision tower. These load `AutoModelForImageTextToText` and freeze the tower. |
| `arctic_platform.sft.vision`: `pack_vision_inputs` / `unpad_vision_inputs` | Image tensors on the wire keep one leading row per sample (`pixel_values [B, P, D]`, `image_grid_thw [B, N, 3]`), because the server splits every tensor on dim 0 over ranks. The client packs, the server restores the flat Qwen-VL layout. `pixel_values`, `image_grid_thw` and `mm_token_type_ids` are forwarded to the model. |
| `meta["loss_token_normalizer"]` (`sft_ce`) | Divides by a constant `C` instead of the step's own token count (CaPtain `--loss-tokens-per-step`). |
| `batch["loss_weights"]` `[B, S]` (`sft_ce`) | Per-token loss weights (CaPtain's weighted visual-QA rows). |
| Rank-uniform LM-head tiles (`uniform_tile_shards`) | Under ZeRO-3 every tile gathers the `lm_head` weight collectively. Ranks that needed a different tile count deadlocked; the count is now the max over ranks and rows are zero-padded to it. |
| Right-padding trim | After the DP split a rank drops the pad columns beyond its own longest row. |
| `loss_fn="sao_pg"` (`arctic_platform/sft/sao_loss.py`) | CaPtain's RL policy-gradient loss (ratio band, score-centred top-k correction, k3 KL to a frozen in-worker reference). The client sends the per-token coefficients. |
| `meta["pre_scale_grads"]`, `save(checkpoint_type="weights-only")` | Rescale held gradients before a backward (round-wise accumulation across calls); write bf16 HF safetensors without optimizer state (weight refit to vLLM). |

Tests: `tests/sft/test_sft_vision.py`, `tests/sft/test_sao_loss.py`.

## Mapping to the original trainer

| CaPtain (HF Trainer + DeepSpeed, 16 GPUs) | This recipe |
|---|---|
| per-device batch 1, 16 ranks | `--training-gpus 16 --rows-per-step 16` (or 8 ranks x `gas=2`) |
| `C` from `sup_tokens.py` | `--loss-tokens-per-step` (14407.8 for the overfit data, 13205.9 for the full mix) |
| cosine, lr 1e-5, clip 1.0 | DeepSpeed `WarmupCosineLR`, same numbers |
| logits only at supervised positions | `sft_ce` with `logits_optimization="memory"` |
| ZeRO-3, bf16, gradient checkpointing, sdpa | same |

Rows inside a step are sorted by length before being cut into microbatches (less padding); which rows form a step is
unchanged. Epoch order uses Python's RNG, so it differs from the original run; `--sequential` keeps file order
instead (CaPtain `SFT_SAMPLING=sequential` over a `mix_order.py` file).

## Run

```bash
uv pip install -e '.[sft]' pillow torchvision flash-linear-attention
python <captain>/sft/train/sup_tokens.py data.jsonl <model_dir> 16     # C for this data, world size = rows-per-step

python recipes/sft/robo_sft_recipe/sft_loop.py \
  --captain-repo <captain> --model <qwen35-4b-untied> \
  --data data/overfit_obj8.jsonl --image-root <captain-sft-data> \
  --checkpoint-dir runs/overfit-arctic --loss-tokens-per-step 14407.8
```

`--model` must be the CaPtain base with an untied `lm_head` (`sft/scripts/untie_base.py` in CaPtain). The final export
is `<checkpoint-dir>/final/checkpoint-<N>/hf/`: bf16 safetensors, the base `config.json` (the server's export drops
`tie_word_embeddings: false`, which would make vLLM discard the trained `lm_head`) and the tokenizer/processor files.
vLLM and CaPtain's eval load it unchanged.

`flash-linear-attention` matters: without it the Qwen3.5 gated-delta layers fall back to a reference PyTorch kernel
that is several times slower. Expect about 4 min of start-up, then ~40 s per step for the overfit data on 8 GPUs.

Per-step records go to `<checkpoint-dir>/metrics.jsonl`: `loss` is `sum(NLL)/C` as CaPtain logs it, `token_mean_nll`
the per-token mean.

## Paper-scale run

On a Ray cluster spanning two 8-GPU nodes (`RAY_ADDRESS` set), the full CaPtain mix (24,440 rows) trains for 1.5 epochs
= 2,292 steps of 16 rows, ~8 s per step:

```bash
python recipes/sft/robo_sft_recipe/sft_loop.py --captain-repo <captain> --model <qwen35-4b-untied> \
  --data sft_mix16.jsonl --image-root <captain-sft-data> --checkpoint-dir runs/sft-paper \
  --training-gpus 16 --rows-per-step 16 --epochs 1.5 --warmup-steps 30 --sequential \
  --save-every 200 --loss-tokens-per-step 13205.9
```

Over the first 220 steps the per-step loss matches the original HF Trainer run to a median of 0.5%. `--resume-step N`
continues from `<checkpoint-dir>/checkpoint-N`; `--wait-for-images` blocks while a step's images are still downloading.
