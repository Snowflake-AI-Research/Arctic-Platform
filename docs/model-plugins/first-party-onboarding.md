# First-party Day-0/Day-1 model onboarding on the shared model contract

| | |
|---|---|
| Status | **Proposal + production integration** (validated end-to-end on `meta-models/Muse-Glimmer-30B` up to 256K context on 8×H200) |
| Builds on | [Model plugin specification (draft 1.1)](spec.md) · [Built-in coverage survey](coverage.md) |
| Reference 1P model | [`arctic_platform/model/implementations/muse_glimmer/`](../../arctic_platform/model/implementations/muse_glimmer/) |
| Production bridge | [`arctic_platform/model/loaders/contract.py`](../../arctic_platform/model/loaders/contract.py) (`ContractModelAdapter`, `WeightExportContract`) |
| Agent skill | [`.agents/skills/onboard-model/SKILL.md`](../../.agents/skills/onboard-model/SKILL.md) |

## 1. Thesis: why "Agent + Shared Contract" beats "Agent alone"

Coding agents can already draft boilerplate fast, so the natural question is: *why introduce a shared model contract
instead of simply having an agent onboard each new Hugging Face release directly into the existing `huggingface` or
custom MoE loaders?*

Three concrete realities answer that question:

### A. Even a dense VLM already in `transformers` hits four scale-out traps on the stock `huggingface` loader
Taking `meta-models/Muse-Glimmer-30B` (already shipped in `transformers==5.25.0` and `vllm==0.35.0`) as an empirical
test case against the stock `huggingface` loader:

1. **Immediate load failure:** `AutoModelForCausalLM.from_pretrained` raises `ValueError: Unrecognized configuration
   class MuseGlimmerConfig` because `huggingface.py` only selects `AutoModelForImageTextToText` for models with a
   registered `MediaSpec`.
2. **Silent numerical corruption under chunked LM heads:** At `vocab_size = 202,048` and long context (`32K–256K`),
   materializing full logits OOMs; you must chunk. Both `patches.lm_head` (`chunked_lm_head_logprobs`) and
   `sft_ce_sum_from_hidden` multiply `hidden @ lm_head.weight.T` directly, silently dropping `output_multiplier = 0.196`
   and `final_logit_softcapping = 20.0` (measured `0.049` NLL error even at random init, and large divergence on
   trained weights). On the shared contract, `ComputesLogits.compute_logits` runs inside every chunk so SFT and RL
   remain exact at 256K.
3. **Blocked SP scale-out on narrow GQA:** Production `run_sequence_parallel_grpo` (`_TokenLocalEngine`) rejects stock
   HF `CausalLMOutputWithPast` models (it requires token-local dict `{"logprobs": ...}`), and standard head-parallel
   Ulysses SP caps 2-KV-head models (`32 Q / 2 KV`) at `sp_size = 2`—blocking 128K–256K single-node scale-out.
4. **Wasted VRAM & ZeRO-3 risk on vision towers:** `AutoModelForImageTextToText` loads all 1.8B ViT-G/14 parameters as
   trainable, wasting optimizer/VRAM and risking ZeRO-3 unused-parameter deadlocks on text-only runs. The contract's
   `[checkpoint] passthrough` keeps all 809 vision tensors out of training while preserving them byte-for-byte in every
   exported HF checkpoint.

### B. Where the shared contract wins vs where stock `huggingface` is enough

| Model class | Recommended path | Why |
|---|---|---|
| Plain dense text model in HF (Llama / standard Qwen3: no softcap/multiplier, `num_kv_heads >= sp_size`, no hybrid layers, no VLM tower) | Existing `huggingface` loader | Zero new modeling code needed; already gets Liger, PEFT, compile. |
| Dense/VLM with scale-out traps (narrow GQA `sp > kv_heads`, custom `compute_logits` softcap/multiplier, hybrid sliding/NoPE/conv/linear attention, pass-through VLM/MTP towers) | **1P `model_contract` (`builtin/<family>`)** | ~190 LOC single-GPU PyTorch gets FA3 varlen, KV-rep SP up to 8, exact chunked `compute_logits`, native `run_sequence_parallel_grpo` + `run_sft_pipeline`, and vision pass-through. |
| MoE, hybrid SSM/linear attention, or novel architectures not well-served by stock HF (`Qwen4`, `GLM-5.3`, `Inkling 2`, `DeepSeek V4`, `Nemotron-H`, `LFM2`, `gpt-oss`, future releases) | **1P `model_contract` (`builtin/<family>`)** | Eliminates copying 1,500–3,000 lines of bespoke distributed code per family; ends the N-way maintenance tax across Transformers/vLLM/DeepSpeed upgrades. |
| External customer / private architectures | **3P plugin (`custom/<org>/<model>`)** | Exact same interface, host, loader, and conformance suite—battle-tested daily by 1P models. |

### C. Why the contract makes autonomous agents dramatically more reliable
Without a strict contract, an agent touching 20–50 files across custom loaders, SP/EP wrappers, and weight-sync hooks
has a huge search space and slow GPU-only debugging. With the shared contract:
- The agent writes **~150–250 lines of plain single-GPU PyTorch** in one directory (zero `torch.distributed`).
- It iterates in seconds against a **14-tier `--json` conformance CLI** (math, packing, chunking, recompute,
  meta-build, dtype marks, checkpoint/sync, RL step, SP/EP, meta-device `--weights` on 60B+ checkpoints, GPU DeepSpeed,
  and live vLLM RL loop).
- Every platform fast path added once behind the hooks (FA3/FA4, KV-head replication SP, DeepEP/SonicMoE, LoRA)
  upgrades every model on the contract automatically.

```mermaid
flowchart LR
    HF["Hugging Face repo URL"] --> AG["Coding agent<br/>(.agents/skills/onboard-model)"]
    AG --> IMPL["In-tree 1P implementation<br/>arctic_platform/model/implementations/&lt;family&gt;/<br/>(manifest.toml + ~200 LOC PyTorch)"]
    IMPL --> CONF["14-tier conformance CLI (--json)<br/>CPU → --weights (60B+ meta) → GPU DeepSpeed → vLLM RL loop"]
    CONF -.->|"file:line + hint"| AG
    CONF --> PROD["Production ContractModelAdapter<br/>DeepSpeedWorker · run_sft_pipeline · run_sequence_parallel_grpo · WeightExportContract"]
    PROD --> PR["Draft PR + catalog entry"]
```

## 2. Two trust tiers on one interface (no separate package for 1P)

| Dimension | 3P External Plugin (`custom/<org>/<model>`) | 1P In-Tree Model (`builtin/<family>`) |
|---|---|---|
| Location | Customer wheel (`pyproject.toml` + `entry_points`) | In-tree `arctic_platform/model/implementations/<family>/` |
| Discovery | `importlib.metadata.entry_points` | `register_builtin(...)` in `builtin_contracts.py` |
| Import sandbox (`static` tier) | Strict: `arctic_platform.model_plugin` public API only | Trusted: may call internal platform kernels/fast paths |
| Production runtime | `model_contract` loader + `ContractModelAdapter` | Same `model_contract` loader + `ContractModelAdapter` |
| Conformance & GPU gates | All 14 tiers (`static` through GPU DeepSpeed + vLLM) | Identical 14 tiers + production `run_sequence_parallel_grpo` / `Driver` gate |

## 3. Production integration delivered in this branch

1. **In-tree `builtin/<family>` registry (`manifest.py`, `plugin.py`, `conformance.py`):** Zero-package registration,
   composite VLM `vocab_size` handling via `get_text_config()`, and separated chat-layer parsers in `sampler_launch`.
2. **Production `ContractModelAdapter` + `model_contract` loader (`arctic_platform/model/loaders/contract.py`):**
   - Auto-selected by `ds_worker_dense_model_spec` / `dense_model_spec` for registered builtin checkpoints (or explicit
     `model_provider="model_contract"`).
   - Speaks all three production execution paths natively:
     - **`run_sft_pipeline` (`sft` and `sft_ce`):** chunked CE through `ComputesLogits.compute_logits` (and wired into
       `sft_ce_sum_from_hidden` in `arctic_platform/sft/processor.py` so `sft_ce` never drops softcapping/scaling).
     - **`run_pipeline` (non-SP RL):** supports both `dss_compute_logprobs=True` (zero full logits) and logits output.
     - **`run_sequence_parallel_grpo` (SP GRPO):** accepts `_TokenLocalEngine`'s pre-sharded `[1, T_local]` inputs,
       recovers global `cu_seqlens` across `sp_group` (including odd-length alignment padding tails), and returns
       `{"logprobs": local_logprobs}` with `verify_sequence_parallel_reduction` + ZeRO-2 `mpu`.
   - Registers `WeightExportContract(hf=..., vllm=...)` (supporting both ZeRO-0/1/2 and layer-wise ZeRO-3 gather) and
     implements `save_pretrained` (preserving pass-through vision tensors + plugin stamp), wired into
     `DeepSpeedWorker.get_weights()` and `DeepSpeedWorker.export_hf_checkpoint()`.
   - Declares contract MoE layers inside `initialize_training_engine` (`arctic_platform/common/deepspeed_engine.py`).
3. **Platform fast paths behind contract hooks:**
   - **FlashAttention-3 / FA2 varlen** behind `AttentionModule.mix` (`attention.py`) for CUDA BF16/FP16 full and
     sliding-window attention.
   - **KV-head replication under SP** behind `AttentionMixer` / `head_parallel_attention` (`parallel.py`, `mixers.py`),
     enabling `sp_size > num_key_value_heads` whenever `num_attention_heads % sp_size == 0` and
     `sp_size % num_key_value_heads == 0`.
   - **Meta-device dtype casting before allocation (`build.py:materialize`):** casts on `meta` prior to `to_empty()`,
     eliminating the 3× FP32+BF16 peak VRAM spike during real 30B+ checkpoint loads.

## 4. Roadmap: remaining Day-1 upgrades (zero model rewrites)

1. **P1 — Platform MoE fast path behind `StackedExpertLayer`:** Expose `DeepEP`/`UCCL` all-to-all dispatch and
   `torch._grouped_mm` / `SonicMoE` behind `experts_core` (spec §16 Q1).
2. **P2 — First-class LoRA / PEFT tier:** Wire `mark(module, lora_target=True)` into PEFT adapter injection (including
   expert LoRA) with a `peft_lora` conformance tier checking frozen-base gradients and vLLM LoRA weight-sync parity.
3. **P3 — Unified chat & multimodal manifest derivation:** Auto-populate `CHAT_MODELS` and `media_prompts` from
   `builtin_plugins()`, and add an optional `VisionEncoder` protocol for Day-1 vision-tower training beyond Day-0
   pass-through.
4. **P4 — Additional memory & numerics controls:** Fused Liger/Triton CE for standard `lm_head` models, selective AC
   module roles, activation CPU offload, FP8/MXFP4 frozen bases, and `vllm_aligned` numerics toggles.

## 5. Production validation & benchmarks: `meta-models/Muse-Glimmer-30B` (8×H200)

Onboarded [`meta-models/Muse-Glimmer-30B`](https://huggingface.co/meta-models/Muse-Glimmer-30B) (29.6B VLM: 27.85B
text + 1.8B ViT-G/14 vision tower, 59.6 GB BF16, 52 layers, 32 Q / 2 KV heads, hybrid sliding-window RoPE + full NoPE,
gated attention, `output_multiplier = 0.196`, `final_logit_softcapping = 20.0`) directly in-tree in ~190 LOC PyTorch +
25 LOC prefix converter (zero distributed code).

### Correctness & integration matrix

| Check | Result |
|---|---|
| CPU conformance + `--weights <Muse-Glimmer-30B>` (all 1,436 tensors, SP=2 & SP=4 KV replication) | **PASS** (12/12) |
| CUDA conformance (`sp2`, `sp4`, DeepSpeed ZeRO-1 & ZeRO-3 GRPO) | **PASS** (13/13) |
| Production `ds_worker_dense_model_spec` → `run_sft_pipeline` (`sft` & `sft_ce` compute mode) vs HF | **PASS** (`< 1e-5` loss diff; `WeightExportContract` + vision pass-through round-trip verified) |
| Production `run_pipeline` (`compute_logprobs` + `grpo`, both `dss_compute_logprobs=True` & logits mode) | **PASS** (`< 1e-5` log-prob parity) |
| Production **`run_sequence_parallel_grpo`** + ZeRO-2 `mpu` + `verify_sequence_parallel_reduction` (4 GPUs: `SP=2`, `SP=4 even`, **`SP=4 odd` alignment padding**) | **PASS** (loss `< 1e-5`, every parameter grad `< 1e-4`, `_global_grad_norm` `< 1e-4` vs unsharded) |
| FlashAttention-3 varlen vs SDPA (BF16 full & sliding window) | **PASS** (max diff `0.0039`, 1 BF16 ULP) |
| 3-step vLLM 0.35.0 RL loop (`sample → parity → GRPO → live weight sync → prefix cache reset`) | **PASS** (`max |diff| < 0.012` across all 4 steps) |
| **Real 30B production `ArcticInference` `Driver` (TP=2):** `get_chat_support`, `media_modalities`, streaming `ChatPrompt` (`reasoning_delta` + `content_delta`), image & video `Driver.generate` | **PASS** (`image: 200092`, `video: 200091`; exact math, image & video outputs) |
| **Real 30B trainer (`run_sequence_parallel_grpo`, odd unaligned tokens) vs TP=2 vLLM 0.35.0:** | **PASS** — **SP=4:** median `0.00000`, mean `0.00397`; **SP=8:** median `0.00000`, mean `0.00319` |
| **Real 30B 60 GB sharded HF export (`builtin/muse_glimmer` stamp + 809 vision tensors):** | **PASS** — 59.55 GB / 1,436 tensors exported in 43 s, passed `conformance --weights` |

### Real 29.6B `Muse-Glimmer-30B` scale-out performance on 1×8 H200 (BF16, FA3 varlen, full AC, chunked fp32 LM head)

MFU is reported both as pure GEMM (`6 · N · T / (8 · 989 TF)`) and attention-inclusive (`+ 13 full + 39 sliding causal
attention FLOPs`).

| Config | Context `T` (global / per GPU) | Step time | Throughput | MFU (`6NT` / `+attn`) | Peak VRAM / GPU |
|---|---:|---:|---:|---:|---:|
| **ZeRO-2 `DP=2 × SP=4`** (`run_sequence_parallel_grpo`, KV-rep) | 16,384 (8K/DP, 2K/GPU) | 1.70 s | 9,623 tok/s | 20.3% / 20.8% | 125.5 GiB |
| **ZeRO-2 `DP=1 × SP=8`** (`run_sequence_parallel_grpo`, KV-rep) | 16,384 (2K/GPU) | 1.73 s | 9,450 tok/s | 20.0% / 20.8% | 125.5 GiB |
| **ZeRO-2 `DP=1 × SP=8`** | 32,768 (4K/GPU) | 2.73 s | 11,992 tok/s | 25.3% / 27.5% | 125.5 GiB |
| **ZeRO-2 `DP=1 × SP=8`** | 65,536 (8K/GPU) | 5.20 s | 12,604 tok/s | 26.6% / 30.6% | 125.5 GiB |
| **ZeRO-3 `DP=1 × SP=8`** | 32,768 (4K/GPU) | 2.88 s | 11,388 tok/s | 24.1% / 26.1% | 70.6 GiB |
| **ZeRO-3 `DP=1 × SP=8`** | 65,536 (8K/GPU) | 5.45 s | 12,029 tok/s | 25.4% / 29.2% | 73.9 GiB |
| **ZeRO-3 `DP=1 × SP=8`** | **131,072 (128K, 16K/GPU)** | **9.98 s** | **13,129 tok/s** | **27.7% / 34.6%** | **80.5 GiB** |
| **ZeRO-3 `DP=1 × SP=8`** | **262,144 (256K, 32K/GPU)** | **22.22 s** | **11,796 tok/s** | **24.9% / 38.0%** | **100.9 GiB** |

**Key perf takeaways:**
- **98.2% SP scaling efficiency** moving from `DP=2 × SP=4` (`9,623 tok/s`) to `DP=1 × SP=8` (`9,450 tok/s`) at 16K
  global tokens—even with KV-head replication over 2 KV heads.
- **256K full context (`262,144` tokens)** trains comfortably on a single 8×H200 node at **`100.9 GiB` peak VRAM**
  (39 GiB headroom) and **`38.0%` total MFU** with full activation checkpointing.
