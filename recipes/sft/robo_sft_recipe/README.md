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

## Citation and licenses

This recipe re-implements the SFT stage of **CaPtain** on Arctic. The method, data mix, hyperparameters and the code it
imports are the work of the CaPtain authors, Yijia Fan, Xilin He, Yilei Jiang, Dongming Wu, Jiaxu Wang and
Xiangyu Yue ([paper](https://arxiv.org/abs/2610.40799), [code](https://github.com/waltstephen/CaPtain),
[project page](https://waltstephen.github.io/captain/)). If you use this recipe, please cite them:

```bibtex
@misc{fan2026captainpipelineposttrainingcodeaspolicy,
      title={CaPtain: A Pipeline for Post-Training Code-as-Policy Robot Agents},
      author={Yijia Fan and Xilin He and Yilei Jiang and Dongming Wu and Jiaxu Wang and Xiangyu Yue},
      year={2026},
      eprint={2610.40799},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2610.40799},
}
```

Each piece keeps its own license. Nothing in the second to fifth rows is part of this repository.

| Piece | Authors / source | License | How it is used here |
|---|---|---|---|
| This recipe and the SDK changes | Snowflake | Apache-2.0 (repository `LICENSE`) | the code in this repository |
| CaPtain code (`sft/train/train_sft.py`, `sup_tokens.py`, `untie_base.py`) | CaPtain authors | MIT, Copyright (c) 2026 the authors | imported at run time from your CaPtain checkout (`--captain-repo`); its hyperparameters are reproduced here. The notice is in [`NOTICE`](NOTICE) |
| CaPtain SFT data (24,440 rows) | CaPtain authors | MIT, plus third-party sets and terms listed below | read from `--data` and `--image-root`; not distributed here |
| Base model [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | Qwen team, Alibaba Cloud | Apache-2.0 | `--model`; untied with CaPtain's `untie_base.py`; not distributed here |
| LIBERO scene renders in the data | [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) authors | MIT (as stated on the CaPtain data card) | part of the data |

Read the data card's "Licenses and terms" before you train on the data or share what you train. In short, as it states:

- The agent trajectories were generated with OpenAI models, and OpenAI's terms of use apply to the generated outputs,
  in particular for training models that compete with them.
- The visual-QA images under `images/qa_general/` are third-party and are **not** covered by the data's MIT license.
  Terms differ by source: for example CC BY 4.0 (CLEVR, TextCaps), ODC-BY 1.0 (PixMo-Points), Apache-2.0 (Robo2VLM),
  GPL-3.0 (ChartQA), CC BY-NC 4.0 (ShareGPT4V), and research-use-only terms (InfographicVQA, ST-VQA); COCO images
  follow the Flickr terms of use. Some items contain personal data already present in their sources.
- CaPtain states that the released model weights follow the base model's license, Apache-2.0. Whether the weights you
  train from this data may be used or released commercially depends on the terms above; check them for your use.

This README is not legal advice. The authoritative text is the data card and the license of each source.

## What the recipe needed from the SDK

| Change | Why |
|---|---|
| Loader options `modality="vision_language"`, `freeze_vision` | The default loader builds `AutoModelForCausalLM`, which drops Qwen3.5's vision tower. These load `AutoModelForImageTextToText` and freeze the tower. |
| Images in `run_sft_pipeline` and the on-prem DP split | Images ride as the media leaves of `docs/packing.md` (`pixel_values`, `image_grid_thw`, `image_row_ids`). Given a list of microbatches and `meta["spatial_merge_size"]`, the server cuts each microbatch's images with their rows (`split_media_batch`) instead of refusing them. `run_sft_pipeline` checks them (`check_media`), forwards `pixel_values`, `image_grid_thw` and `mm_token_type_ids` to the model, and still refuses video and any other media. |
| `meta["loss_token_normalizer"]` (`sft_ce`) | Divides by a constant `C` instead of the step's own token count (CaPtain `--loss-tokens-per-step`). |
| `batch["loss_weights"]` `[B, S]` (`sft_ce`) | Per-token loss weights (CaPtain's weighted visual-QA rows). |
| Rank-uniform LM-head tiles (`uniform_tile_shards`) | Under ZeRO-3 every tile gathers the `lm_head` weight collectively. Ranks that needed a different tile count deadlocked; the count is now the max over ranks and rows are zero-padded to it. |
| Right-padding trim | After the DP split a rank drops the pad columns beyond its own longest row. |

Tests: `tests/sft/test_sft_vision.py`, `tests/sft/test_sft_wire_support.py`.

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
