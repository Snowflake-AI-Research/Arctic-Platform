# First-party Day-0/Day-1 model onboarding on the shared model contract

| | |
|---|---|
| Status | **Proposal + reference implementation** (validated end-to-end on `meta-models/Muse-Glimmer-30B`) |
| Builds on | [Model plugin specification (draft 1.1)](spec.md) · [Built-in coverage survey](coverage.md) |
| Reference 1P model | [`arctic_platform/model/implementations/muse_glimmer/`](../../arctic_platform/model/implementations/muse_glimmer/) |
| Agent skill | [`.agents/skills/onboard-model/SKILL.md`](../../.agents/skills/onboard-model/SKILL.md) |

## 1. Thesis: one shared contract for 1P and 3P models

The model plugin contract in [`arctic_platform/model_plugin/`](../../arctic_platform/model_plugin/) was originally
designed so **third-party customers** can bring private architectures to Cortex Training as standalone Python packages
without forking Arctic Platform.

That exact same abstraction solves the biggest bottleneck in **first-party Day-0/Day-1 open-source model onboarding**
(Qwen4, Mistral 5, Muse Glimmer, Gemma 4, LFM2, etc.) — and is the missing primitive for autonomous **Hugging Face URL
to draft PR** agent pipelines:

- **Today (bespoke per-family onboarding):** Every new architecture touches 15–50 files across 6 subsystems (a new
  loader under `arctic_platform/model/loaders/`, custom SP/EP/packing/recompute plumbing, checkpoint converters,
  `common/profiles/`, `inference/server/{chat,media_prompts}.py`, and ad-hoc test scripts). Because each family invents
  its own wiring and lacks a uniform oracle, onboarding is slow and hard for coding agents to automate reliably.
- **With the shared contract:** A new 1P architecture lives directly in-tree under
  `arctic_platform/model/implementations/<family>/` (**no separate wheel, `pyproject.toml`, or `entry_points`**),
  implements ~150–250 lines of plain single-GPU PyTorch against typed protocols (`CausalLM`, `ComputesLogits`,
  `AttentionModule`, `SequenceMixingModule`, `RoutedModule`, `StackedMoEModule`), and iterates against a **14-tier
  machine-readable conformance CLI (`--json`)** that catches math, packing, chunking, recompute, meta-build, weight
  conversion, SP/EP, real-checkpoint, and vLLM parity bugs automatically.

```mermaid
flowchart LR
    HF["Hugging Face repo URL"] --> AG["Coding agent<br/>(.agents/skills/onboard-model)"]
    AG --> IMPL["In-tree 1P implementation<br/>arctic_platform/model/implementations/&lt;family&gt;/<br/>(manifest.toml + ~200 LOC PyTorch)"]
    IMPL --> CONF["14-tier conformance CLI (--json)<br/>CPU tiers → --weights (60B+ meta) → GPU DeepSpeed → vLLM RL loop"]
    CONF -.->|"file:line + hint"| AG
    CONF --> PROD["Unified model_contract loader<br/>+ FA3 / KV-rep SP / DeepEP / vLLM"]
    PROD --> PR["Draft PR + catalog entry"]
```

## 2. Two trust tiers on one interface (no separate package for 1P)

1P and 3P models share the **exact same protocols, host runtime, production loader, admission checks, and conformance
tiers**, differing only in packaging and import sandboxing:

| Dimension | 3P External Plugin (`custom/<org>/<model>`) | 1P In-Tree Model (`builtin/<family>`) |
|---|---|---|
| Location | Customer wheel (`pyproject.toml` + `entry_points`) | In-tree `arctic_platform/model/implementations/<family>/` |
| Discovery | `importlib.metadata.entry_points` | `register_builtin(...)` in `builtin_contracts.py` |
| Import sandbox (`static` tier) | Strict: `arctic_platform.model_plugin` public API only | Trusted: may call internal platform kernels/fast paths |
| Production loader | Unified `model_contract` loader (`arctic_platform/model/loaders/contract.py`) | Same unified `model_contract` loader |
| Conformance & GPU gates | All 14 tiers (`static` through GPU DeepSpeed + vLLM) | Identical 14 tiers (plus real-weights step on H200) |

## 3. What this refresh already delivers

To prove the 1P path end-to-end rather than leaving it on paper, this branch implements six foundational upgrades on
top of draft 1.1:

1. **In-tree `builtin/<family>` registry (`manifest.py`, `plugin.py`, `conformance.py`):** Accepts `builtin/<family>`
   manifests with zero packaging boilerplate, skips the 3P external-import sandbox in `static` while keeping every
   correctness tier active, and fixes traceback file:line attribution for in-tree model files.
2. **Composite VLM config support in conformance (`conformance.py`):** Resolves `vocab_size` via `get_text_config()`
   for multimodal checkpoints (`MuseGlimmerConfig`, `Qwen3_5Config`, `Gemma3Config`, etc.) so both tiny fixtures and
   `--weights` work natively on VLM checkpoints while preserving vision towers via `[checkpoint] passthrough`.
3. **Unified `model_contract` production loader (`arctic_platform/model/loaders/contract.py` + `common/profiles/model_contract.py`):**
   `build_model(ModelSpec)` auto-resolves any registered 1P builtin or 3P plugin by `hf_model_type` /
   `hf_text_model_type`, enforces `check_job_request` admission, loads sharded checkpoints under SP/EP or ZeRO-3, and
   applies activation checkpointing.
4. **Fused FlashAttention-3 / FA2 varlen behind `AttentionModule.mix` (`attention.py`):** Automatically dispatches CUDA
   BF16/FP16 attention (full and sliding window) to O(T)-memory `flash_attn_varlen_func`, falling back to SDPA on CPU
   and fp32. Every model using `platform:attention` inherits long-context speed and memory automatically.
5. **KV-head replication under Sequence Parallelism (`parallel.py`, `mixers.py`):** `AttentionMixer` now supports
   `sp_size > num_key_value_heads` whenever `num_attention_heads % sp_size == 0` and
   `sp_size % num_key_value_heads == 0` (replicating K/V before `seq_to_heads`, with autograd reducing gradients back).
   This unlocks SP=4 and SP=8 on narrow-GQA models such as Muse-Glimmer-30B (32 Q / 2 KV heads).
6. **Separated chat-parser launch metadata (`manifest.py`, `sampler.py`):** `SamplerSpec` accepts optional
   `reasoning_efforts` and `thinking_optional`, and `sampler_launch` separates chat-layer parsers (`reasoning_parser`,
   `tool_call_parser`, `chat_parser`) from `vllm.EngineArgs` so `LLM(**launch.engine_args)` works cleanly.

## 4. Proposal: additional upgrades for full Day-0 → Day-1 1P parity

With the foundation above, a new dense or hybrid model can reach **Day-0 functional + FA3 + SP + ZeRO-3 + vLLM RL** in
hours. To graduate 1P contract models to **Day-1 production parity** with hand-tuned custom loaders — *without
rewriting any model code* — we propose five platform-side additions:

### P1. Platform fast-path MoE core behind `StackedExpertLayer` (highest impact for MoE)
- Expose the platform's existing `DeepEP` / `UCCL` all-to-all dispatch and `torch._grouped_mm` / `SonicMoE` kernels
  behind `StackedExpertLayer` / `experts_core` (spec §16 Q1), controlled through `ModelContractOptions`
  (`moe.comm_backend`, `moe.grouped_mm`, `moe.sonicmoe`, `moe.freeze_router`).
- **Payoff:** Every 1P MoE model written with plain `experts_core` gets production EP throughput automatically; adding
  a new MoE family no longer requires copying 1,000+ lines of distributed MoE boilerplate.

### P2. First-class LoRA / PEFT wiring and conformance tier
- Wire `mark(module, lora_target=True)` into PEFT adapter injection (including expert LoRA for `StackedExpertLayer`)
  and add a `peft_lora` conformance tier checking frozen-base gradients, adapter-only checkpoint export, and vLLM LoRA
  weight-sync log-prob parity.
- **Payoff:** Cortex Training serves LoRA as the primary customer mode for large models; making LoRA a platform tier
  means every Day-0 contract model gets verified LoRA support on Day-1.

### P3. Unified serving, chat, and multimodal metadata from one declaration
- Today, onboarding a model still updates `arctic_platform/inference/server/chat.py` (`CHAT_MODELS`),
  `media_prompts.py` (`_placeholder_ids`), and `tests/inference/streaming/test_chat_models.py` separately from the model
  definition.
- **Proposal:** Let `CHAT_MODELS` and `media_prompts._placeholder_ids` consult `builtin_plugins()` automatically from
  `[sampler]` and an optional `[media]` manifest block (or `MediaSpec` hook on `ModelPlugin`).
- For **Day-1 multimodal training** (beyond Day-0 vision pass-through), add an optional `VisionEncoder` protocol to
  `model_plugin/interfaces.py` that plugs into `arctic_platform/common/packing/media_spec.py`, `DummyVisionForwardMixin`
  (ZeRO lockstep), and `keep_attention_local_in` (Ulysses SP isolation).

### P4. Shared memory & numerics controls behind the host
- Wire `fused_cross_entropy` (Liger / Triton chunked CE) into `token_logprobs` for standard `lm_head` models (keeping
  chunked `compute_logits` for models with custom softcapping/multipliers like Muse Glimmer).
- Expose selective activation checkpointing via lightweight module roles (`mark(mod, ac_role="attn" | "mlp" | "moe")`)
  and activation CPU offload in `recompute.py`, plus `lm_head.fp32` / `vllm_aligned` parity toggles.
- Support optional quantized frozen bases (FP8 / MXFP4 with LoRA) via `mark(dtype="fp8")`.

### P5. End-to-end agentic onboarding loop (HF URL → verified draft PR)
- Pair [`.agents/skills/onboard-model/SKILL.md`](../../.agents/skills/onboard-model/SKILL.md) with a GPU-attached
  coding runner on an H200 GPU node:
  1. **Inspect:** Fetch `config.json`, `model.safetensors.index.json`, and Transformers/vLLM model definitions.
  2. **Scaffold:** Emit `arctic_platform/model/implementations/<family>/` against the shared contract.
  3. **Tight CPU loop:** Iterate against `conformance --spec ... --weights <hf_dir> --json` until all CPU + real-weights
     meta checks pass (typically minutes).
  4. **GPU & vLLM gate:** Run `--device cuda` (NCCL SP/EP + DeepSpeed ZeRO-1/3), tiny-fixture 3-step vLLM RL loop, and
     a 1-node real-weights parity + training + export smoke test.
  5. **Open PR & hand off:** Open a draft PR with the conformance report attached, ready for human review and the
     existing model-upload / catalog promotion pipeline.

## 5. End-to-end validation: `meta-models/Muse-Glimmer-30B`

To validate both the shared contract and the agent workflow on a brand-new, non-trivial open-source release, we
onboarded [`meta-models/Muse-Glimmer-30B`](https://huggingface.co/meta-models/Muse-Glimmer-30B) (29.6B dense VLM,
59.6 GB BF16, 52 layers) directly in-tree at `arctic_platform/model/implementations/muse_glimmer/`:

- **Architecture features exercised:** composite VLM checkpoint (`model.language_model.*` + 809 pass-through ViT-G/14
  vision tensors), weightless normed embeddings, four centered sandwich RMSNorms per layer with distinct pre/post eps,
  hybrid `[sliding_attention × 3, full_attention]` with per-layer RoPE/NoPE, weightless fp32 QK-norm + `qk_scale_factor`,
  sigmoid attention output gate, narrow GQA (32 Q / 2 KV heads), and `compute_logits` (`output_multiplier` + tanh
  `final_logit_softcapping`).
- **Model code written:** ~190 lines of plain single-GPU PyTorch (`modeling.py`) + ~25 lines of prefix conversion
  (`weights.py`) + manifest & conformance fixture. Zero `torch.distributed` or DeepSpeed code in the model.
- **Real bugs caught automatically by the contract & tests:**
  1. Composite VLM `config.vocab_size` lookup in `conformance.py` (fixed via `get_text_config()`).
  2. `sampler_launch` passing chat-layer `reasoning_parser` / `tool_call_parser` into `vllm.EngineArgs` (fixed in
     `sampler.py`).
  3. Subtle in-vocab media-token embedding discrepancy between HF's outer VLM forward and vLLM's `MuseGlimmerForCausalLM`
     during RL sampling (caught at step 1 of the vLLM RL loop test; resolved so all 4 steps match within `0.01`).
- **Verified results on 8×H200 (`torch 2.14.0+cu130`, `transformers 5.25.0`, `vllm 0.35.0`, `deepspeed 0.20.3`):**

| Check | Result |
|---|---|
| CPU conformance + `--weights <Muse-Glimmer-30B>` (all 1,436 tensors, SP=2 & SP=4 KV replication) | **PASS** (12/12) |
| CUDA conformance (`sp2`, `sp4`, DeepSpeed ZeRO-1 `rl_training`, ZeRO-3 `rl_training_zero3`) | **PASS** (13/13) |
| Production `build_model(ModelSpec)` via unified `model_contract` loader + pass-through round-trip | **PASS** |
| FlashAttention-3 varlen vs SDPA parity (BF16 full & sliding window) | **PASS** (max diff `0.0039`, 1 BF16 ULP) |
| 3-step vLLM 0.35.0 RL loop (`sample → log-prob parity → GRPO → live weight sync → reset prefix cache`) | **PASS** (max diff `< 0.012` across all 4 steps) |
| **Real 29.6B (59.6 GB BF16) vLLM 0.35.0 serving (TP=2):** text, ATEM chat+reasoning, multimodal ViT-G/14 image | **PASS** (loaded in 5.0 s; correct math & image reasoning) |
| **Real 29.6B (59.6 GB BF16) 8×H200 training (DP=2 × SP=4 KV-rep, ZeRO-3, FA3 varlen, AC):** | **PASS** — loaded in 20.9 s (27.96 GiB/GPU); **vLLM log-prob parity median `0.00000`, mean `0.00397`** across 50 generated tokens; 3 steps at `T=4096` (`2.11 s/step`, `62.5 GiB` peak VRAM, NLL `0.5510 → 0.2414`); exported 59.55 GB / 1,436 tensors (all 809 vision tensors preserved + `builtin/muse_glimmer` stamp) and passed `--weights` |
