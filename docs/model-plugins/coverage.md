# Model plugin coverage of the built-in implementations

How much of each built-in model implementation in `arctic_platform/model/implementations` (main @ `75cd04e`, 13 implementations) can be delivered on the shared model contract (draft 1.1: [spec](spec.md); see [feature-coverage.md](feature-coverage.md) for the code-backed production readiness deep dive and [first-party-onboarding.md](first-party-onboarding.md) for validated 8×H200 benchmarks on `Muse-Glimmer-30B`), and what each one is missing.

- **Median coverage across all 13 built-in implementations:** **90%** today (up from **70%** at survey time and **75%** after the first contract extensions).
- **9 of 12** causal/VLM families now reach **90%–95%** coverage (and **7 of 12** have **0 missing capabilities** under the shared rubric); only `dflash2` (45%, speculative draft training over a frozen target) is fundamentally outside contract 1.x.

## What the survey shows

1. **The model math fits.** Attention variants, linear attention, short convolutions, hyper-connections, qk-norms, partial and NoPE rotary, sigmoid and biased routing, shared experts, muP and softcapping all land in model code or existing hooks.
2. **Contract extensions closed the structural blockers.** Checkpoint naming (`[checkpoint] layer_pattern` + layer `-1` converters), cross-layer state under sequence parallelism, config-derived pass-through (`ModelPlugin.passthrough`), quantized source checkpoints (`[checkpoint] dtype`), mixer-less layers (`"none"`), and per-token routing context closed the first wave of blockers.
3. **Production fast paths & runtime wiring are now landed in this PR.** `model_contract` loader (`ContractModelAdapter` + `WeightExportContract`), FlashAttention-3/FA2 varlen behind `AttentionModule.mix`, KV-head replication SP (`head_parallel(..., replicate_smaller_heads=True)`), `grouped_swiglu_experts` (`torch._grouped_mm`), `nccl`/`deepep`/`uccl` EP dispatch (`StackedExpertLayer.dispatch` / `ep_comm_backend`), sharded meta-device checkpoint loading (`load_sharded_hf_checkpoint`) + cast-on-`meta` `materialize()`, constant-memory streaming sharded `save_hf_checkpoint`, vocab-tiled `LinearLogitTransform` LM head, first-class linear LoRA (`peft.py` + `peft_lora` tier), and `VisionEncoder`/`inputs_embeds` multimodal hooks moved median coverage from **75% → 90%**.
4. **Remaining gaps are specialized kernels and frozen quantized bases.** Specialized precompiled kernels (sparse MLA, DeepSeek-V4 sparse attention, Triton Mamba2 SSD / `causal_conv1d`, SonicMoE), frozen FP8/MXFP4 base LoRA, stacked-expert LoRA, Engram 200 GB row-sharded tables, and selective sub-layer AC / CPU offload remain open for future contract iterations.

## Per implementation

Coverage = `(supported + 0.5 × partial) / capabilities needed`, rounded to the nearest 5% (half-to-even). **S / P / M**: supported, partial (works through a fallback path or with a limit), missing. **Survey** is the original score at survey time (`75cd04e`); **Coverage** reflects the contract and platform capabilities landed in this PR.

| Implementation | Coverage | Survey | S / P / M | Production readiness today | Biggest remaining gap |
|---|---:|---:|---|---|---|
| `inkling` | 95% `█████████▌` | 85% | 13 / 2 / 0 | Ready (untested on real weights) | Remote-code-free tokenizer check; align-mode sampler replay |
| `nemotron_h` | 95% `█████████▌` | 75% | 13 / 2 / 0 | Ready (with vendored SSD kernel) | Mamba2 SSD ships in a precompiled wheel; align-mode sampler replay |
| `afmoe` | 90% `█████████` | 75% | 17 / 3 / 0 | Ready (BF16 full-param & linear LoRA) | Selective AC / CPU offload; stacked-expert LoRA |
| `glm4_moe` | 90% `█████████` | 70% | 15 / 3 / 0 | Ready (BF16 full-param & linear LoRA, sharded load) | Selective AC / CPU offload; stacked-expert LoRA |
| `glm52` | 90% `█████████` | 80% | 10 / 1 / 1 | Ready (BF16 full-param; reference sparse MLA) | Frozen FP8 base weights for LoRA; FlashMLA/tilelang sparse MLA |
| `minimax_m2` | 90% `█████████` | 70% | 13 / 3 / 0 | Ready (BF16 full-param & linear LoRA, sharded load) | Selective AC / CPU offload; stacked-expert LoRA |
| `qwen3_moe` | 90% `█████████` | 70% | 13 / 3 / 0 | Ready (BF16 full-param & linear LoRA, SP > 4, 235B sharded) | Selective AC / CPU offload; stacked-expert LoRA |
| `qwen35` | 90% `█████████` | 75% | 13 / 1 / 1 | Ready (BF16 full-param & linear LoRA, SP > 2) | Fine-grained runtime FP8 storage/matmul; align-mode sampler replay |
| `qwen38` | 90% `█████████` | 80% | 12 / 4 / 0 | Likely (BF16; replicated n-gram table) | Frozen n-gram table replicated across ranks; QSA top-k recompute replay |
| `deepseek_v4` | 85% `████████▌` | 70% | 12 / 3 / 1 | Likely (BF16 dequantized; eager sparse attn) | No platform sparse-attention kernel; runtime MXFP4 experts & frozen FP8 LoRA |
| `glm53` | 80% `████████` | 65% | 10 / 4 / 1 | Likely (Triton/PyTorch kernels) | Precompiled KDA & sparse-MLA kernels; frozen FP8 LoRA |
| `deepseek_v41` | 75% `███████▌` | 65% | 11 / 2 / 3 | Blocked on Engram | Engram: ~200 GB of frozen FP8 tables with no sharded-table primitive |
| `dflash2` | 45% `████▌` | 45% | 4 / 0 / 5 | Out of scope for 1.x | Custom speculative-draft objective over a frozen target model |

*(For comparison, our validated first-party reference model `muse_glimmer` — 29.6B VLM, 32Q/2KV, 262K vocab + softcap/multiplier — is at **100%** and proven end-to-end up to 256K full-param and LoRA on 8×H200.)*

## What is missing, and who should own it

A **plugin extension** is a hook worth adding to the contract; a **platform capability** stays platform-owned and is exposed to plugins.

### Plugin extensions

| Gap | What | Needed by | Note |
|---|---|---|---|
| Checkpoint naming | A plugin-declared layer-name pattern and a converter for tensors outside decoder layers. | `qwen35`, `qwen38`, `nemotron_h`, `inkling`, `deepseek_v4`, `deepseek_v41`, `glm53` | **Addressed:** `[checkpoint] layer_pattern`; converters also see layer `-1` |
| Cross-layer state under SP | Let a mixer hand tensors to later layers (compressed KV, top-k) under sequence parallelism, beyond `mix`'s single output. | `deepseek_v41`, `glm53` | **Addressed:** `mix` takes `**state` and returns `(output, *extras)`; producer and consumer share a policy |
| Config-derived pass-through | Pass-through patterns computed from the config, for MTP layers stored as `model.layers.N`. | `glm52`, `glm53` | **Addressed:** `ModelPlugin.passthrough(config)` |
| Quantized source checkpoints | Declare a quantized source (FP8, MXFP4) that the converter dequantizes, with bf16 exports. | `deepseek_v4`, `deepseek_v41` | **Addressed:** `[checkpoint] dtype`; exports drop `quantization_config` |
| Layers without a sequence mixer | Allow token-wise layer types, such as MoE-only blocks. | `nemotron_h` | **Addressed:** layer type `"none"` |
| Per-token context for routing | Hash-routed layers need `input_ids` inside `route`. | `deepseek_v4` | **Addressed:** `route` forwards extra arguments |
| Recompute replay beyond MoE | Generalise the routing tape to other discrete choices, such as a sparse-attention indexer's top-k. | `qwen38` | Open for discussion |
| State-passing sequence parallelism | A collective that carries recurrent state between ranks, for linear-attention layers. | `qwen38` | Open for discussion |
| Sharded frozen tables, build-time tokenizer | A row-sharded frozen lookup table with id exchange, and build-time access to the tokenizer. | `deepseek_v41` | Open for discussion |
| Post-weight-sync hook | Let the sampler model refresh caches derived from its weights after each sync. | `glm53` | Open for discussion |
| Module roles | Declare roles (attention projection, experts, token-wise FFN) for selective checkpointing and tiled MLP. | all | Open for discussion (performance) |

### Platform capabilities

| Gap | What | Needed by | Status in this PR |
|---|---|---|---|
| Production wiring | Loader, SFT/RL/SP GRPO, DeepSpeedWorker, and WeightExportContract integration. | all | **Addressed:** `model_contract` loader + `ContractModelAdapter` + `production_adapter` & `production_sp_grpo` conformance tiers |
| Fused attention behind the platform core | FlashAttention varlen and sliding window behind `AttentionModule.mix`. | all attention families | **Addressed:** FA3/FA2 varlen behind `AttentionModule.mix` + `bf16_flash_parity` CUDA conformance tier |
| Fast expert parallelism | DeepEP/UCCL/NCCL all-to-all dispatch and grouped-GEMM experts core behind `StackedExpertLayer`. | all MoE families | **Addressed:** `grouped_swiglu_experts` (`torch._grouped_mm`, 15.05× faster on 64-expert H200) + `StackedExpertLayer(dispatch="all_gather"|"nccl"|"deepep"|"uccl")` / `ep_comm_backend` (bit-exact `0.00000` diff on 2×H200) |
| Sharded checkpoint load & streaming export | Rank-local meta allocation on load and constant-memory streaming sharded export. | `glm4_moe`, `minimax_m2`, `qwen3_moe` 235B, `afmoe` Large | **Addressed:** `load_sharded_hf_checkpoint` + cast-on-`meta` `materialize()` + constant-memory streaming `save_hf_checkpoint` |
| KV-head replication in SP | Allow `sp_size > num_key_value_heads` in `AttentionMixer` and custom head-parallel mixers. | `qwen3_moe`, `afmoe`, `qwen35`, `muse_glimmer` | **Addressed:** generalized `head_parallel(..., replicate_smaller_heads=True)` (validated up to SP=8 over 2 KV heads) |
| LM head vocabulary tiling | Vocab-tiled streaming log-sum-exp composing with output scaling and softcapping. | all | **Addressed:** `LinearLogitTransform` → `chunked_lm_head_logprobs` (halves peak LM-head VRAM at 262K vocab); activation CPU offload remains future work |
| Platform attention variants | Sparse MLA, DeepSeek V4 sparse attention and FP8 indexers as platform-owned kernels a plugin can call. | `deepseek_v4`, `deepseek_v41`, `glm52`, `glm53` | Future |
| Triton kernels for recurrent layers | Causal convolution and Mamba2 SSD without precompiled wheels. | `qwen35`, `nemotron_h`, `glm53` | Future |
| Sampler router replay for hybrids | vLLM 0.33+ captures routing with prefix caching on; stateful layers need align-mode state caching. | `qwen35`, `qwen38`, `nemotron_h`, `inkling`, `glm53` | Contract path added (admission, launch, example, `--vllm` `sampler_parity`); real hybrid layers may still need vLLM state fixes |
| FP8 storage and GEMMs | An fp8 dtype mark and platform fp8 linear for frozen bases. | `deepseek_v4`, `deepseek_v41`, `glm52`, `glm53`, `qwen35` | Future (mostly with quantized-base LoRA) |

### Out of scope / partial for 1.x

| Gap | What | Needed by | Status in this PR |
|---|---|---|---|
| LoRA (`peft`) | Adapter injection on `mark(mod, lora_target=True)`, merged HF/vLLM export, `peft_lora` tier. | `qwen3_moe`, `glm4_moe`, `minimax_m2`, `afmoe`, `qwen35`, `inkling`, `glm52`, `glm53`, `deepseek_v4`, `deepseek_v41`, `muse_glimmer` | **Addressed for linear modules** (`peft.py`, `peft_lora` tier, validated on 29.6B Muse-Glimmer up to 256K); stacked-expert LoRA remains future |
| Multimodal training | Day-0 vision pass-through + Day-1 `VisionEncoder` / `inputs_embeds` hooks. | `qwen35`, `qwen38`, `deepseek_v41`, `glm53`, `muse_glimmer` | **Contract hooks added** (`VisionEncoder`, `inputs_embeds`, `[media]` manifest); full VLM packing/vision-tower recipes remain per-model |
| Custom objectives and composite models | Draft-model training over a frozen target. | `dflash2` | Out of scope for 1.x |
| Trainer TP / PP | Training parallelism is ZeRO DP + SP + EP. | — | Out of scope for 1.x |

## Evidence by implementation

Partial, missing, and newly addressed capabilities, with the code that needs them. Paths are relative to `arctic_platform/model/implementations/` unless they start with another package.

<details><summary><code>inkling</code>: 95% (13 supported, 2 partial, 0 missing; survey 85%)</summary>

Full and sliding attention with a learned relative-position bias; short convolutions on K and V and around attention and MLP; sigmoid MoE with router-gated shared experts; muP logits.

| Status | Capability | Status / what is missing | Verdict | Evidence |
|---|---|---|---|---|
| Supported (was Missing) | Checkpoint layout | **Addressed in this PR:** `[checkpoint] layer_pattern`, and converters for tensors outside decoder layers. | extension | `inkling/weights.py:42-63` |
| Supported (was Partial) | Expert-parallel performance | **Addressed in this PR:** `StackedExpertLayer(dispatch="deepep"|"uccl"|"nccl")` / `ep_comm_backend` + `grouped_swiglu_experts` (chunked DeepEP token windows remain a future tuning). | platform | `inkling/modeling_inkling.py:127-161` |
| Partial | Tokenizer without remote code | A custom vLLM tokenizer mode suggests the HF tokenizer may not pass the weights-directory check. Not verified. | extension | `inference/server/config.py:186` |
| Partial | Sampler router replay | Short-convolution state on the sampler needs align-mode prefix caching for vLLM to capture routing. | platform | `spec §7.7` |

</details>

<details><summary><code>nemotron_h</code>: 95% (13 supported, 2 partial, 0 missing; survey 75%)</summary>

Hybrid of Mamba2, GQA attention without RoPE and MoE-only blocks; LatentMoE with relu^2 experts and sigmoid group-limited routing.

| Status | Capability | Status / what is missing | Verdict | Evidence |
|---|---|---|---|---|
| Supported (was Missing) | Checkpoint layout | **Addressed in this PR:** `[checkpoint] layer_pattern`, and converters for tensors outside decoder layers. | extension | `nemotron_h/converting_nemotron_h.py:13-16` |
| Supported (was Partial) | Attention kernel | **Addressed in this PR:** FA3/FA2 varlen behind `AttentionModule.mix`. | platform | `layers/attn.py` |
| Supported (was Partial) | Decoder layers with no sequence mixer | **Addressed in this PR:** layer type `"none"`. | extension | `nemotron_h/modeling_nemotron_h.py:324-337` |
| Supported (was Partial) | Expert-parallel performance | **Addressed in this PR:** `StackedExpertLayer(dispatch="deepep"|"uccl"|"nccl")` dispatches arbitrary `experts_core` tokens (including latent activations) via DeepEP/UCCL. | platform | `moe/layers/moe.py:1429-1484` |
| Partial | Mamba2 SSD kernel | The Triton SSD ships inside `mamba_ssm`, a precompiled wheel external plugins cannot depend on (in-tree 1P models can call it). | platform | `nemotron_h/modeling_nemotron_h.py:66-67` |
| Partial | Sampler router replay | Mamba state needs align-mode prefix caching. | platform | `spec §7.7` |

</details>

<details><summary><code>afmoe</code>: 90% (17 supported, 3 partial, 0 missing; survey 75%)</summary>

Sliding and global attention 3:1 with NoPE on global layers, per-head qk-norm and a sigmoid output gate, sandwich fp32 norms, muP embeddings, sigmoid MoE with shared experts.

| Status | Capability | Status / what is missing | Verdict | Evidence |
|---|---|---|---|---|
| Supported (was Partial) | Attention kernel | **Addressed in this PR:** FA3/FA2 varlen with sliding window behind `AttentionModule.mix`. | platform | `afmoe/modeling_afmoe.py:207-230` |
| Supported (was Partial) | Expert-parallel dispatch | **Addressed in this PR:** `StackedExpertLayer(dispatch="deepep"|"uccl"|"nccl")` / `ep_comm_backend`. | platform | `loaders/generic_moe.py:46` |
| Supported (was Partial) | Grouped GEMM / experts core | **Addressed in this PR:** `grouped_swiglu_experts` (`torch._grouped_mm`; SonicMoE remains future). | platform | `moe/layers/moe.py:365-384` |
| Supported (was Partial) | Sequence parallelism | **Addressed in this PR:** KV-head replication in `head_parallel(..., replicate_smaller_heads=True)` removes the 4-KV-head cap. | platform | `moe/sequence_parallel.py:41-50` |
| Supported (was Partial) | Checkpoint load at scale | **Addressed in this PR:** `load_sharded_hf_checkpoint` + cast-on-`meta` `materialize()` + constant-memory streaming export. | platform | `moe/hf_loader.py:123-264` |
| Supported (was Partial) | LM head | **Addressed in this PR:** `LinearLogitTransform` → vocab-tiled `chunked_lm_head_logprobs`. | platform | `gpu/lm_head.py` |
| Partial (was Missing) | LoRA | **Linear LoRA addressed in this PR** (`peft.py`, `peft_lora`); stacked-expert LoRA remains future. | platform | `model/patches/peft.py:172-190` |
| Partial | Activation checkpointing modes | Full per-layer checkpointing only; selective targets and CPU offload remain future. | platform / extension | `model/config.py:81-103` |
| Partial | Weight-sync transport | Functional with per-expert HF names; packed vLLM transport is not yet used. | platform | `moe/vllm_weights.py` |

</details>

<details><summary><code>glm4_moe</code>: 90% (15 supported, 3 partial, 0 missing; survey 70%)</summary>

GQA with qkv bias and partial rotary; dense first layers then sigmoid MoE with correction bias and one shared expert; MTP layer ignored.

| Status | Capability | Status / what is missing | Verdict | Evidence |
|---|---|---|---|---|
| Supported (was Missing) | Checkpoint load at real size | **Addressed in this PR:** `load_sharded_hf_checkpoint` + cast-on-`meta` `materialize()` + streaming export. | platform | `moe/hf_loader.py:123-264` |
| Supported (was Partial) | Attention kernel | **Addressed in this PR:** FA3/FA2 varlen behind `AttentionModule.mix`. | platform | `layers/attn.py:95-111` |
| Supported (was Partial) | Expert-parallel dispatch | **Addressed in this PR:** `StackedExpertLayer(dispatch="deepep"|"uccl"|"nccl")` / `ep_comm_backend`. | platform | `loaders/generic_moe.py:46` |
| Supported (was Partial) | Grouped GEMM / experts core | **Addressed in this PR:** `grouped_swiglu_experts` (`torch._grouped_mm`; SonicMoE remains future). | platform | `moe/layers/moe.py:365-384` |
| Supported (was Partial) | LM head | **Addressed in this PR:** vocab-tiled `chunked_lm_head_logprobs`. | platform | `loaders/generic_moe.py:51-53` |
| Partial (was Missing) | LoRA | **Linear LoRA addressed in this PR** (`peft.py`, `peft_lora`); stacked-expert LoRA remains future. | platform | `model/patches/peft.py:172-190` |
| Partial | Activation checkpointing modes | Full per-layer only; selective AC and CPU offload remain future. | platform / extension | `model/config.py:81-103` |
| Partial | Weight-sync transport | Functional with per-expert HF names. | platform | `moe/vllm_weights.py` |

</details>

<details><summary><code>glm52</code>: 90% (10 supported, 1 partial, 1 missing; survey 80%)</summary>

MLA with DSA sparse attention (q/k 576 wide, v 512), IndexShare between layers, dense first layers, sigmoid MoE with correction bias and shared experts.

| Status | Capability | Status / what is missing | Verdict | Evidence |
|---|---|---|---|---|
| Supported (was Partial) | Expert-parallel performance | **Addressed in this PR:** `StackedExpertLayer(dispatch="deepep"|"uccl"|"nccl")` + `grouped_swiglu_experts` (SonicMoE remains future). | platform | `glm52/model_builder.py:66-79` |
| Supported (was Partial) | MTP layer at `model.layers.N` | **Addressed in this PR:** `ModelPlugin.passthrough(config)`. | extension | `correctness/harness/inference.py:611-620` |
| Partial | Sparse-MLA kernels | The built-in defaults to the pure-PyTorch reference, which a plugin can match; opt-in tilelang/FlashMLA kernels are not exposed. | platform | `loaders/glm_moe_dsa.py:60` |
| Missing | Frozen FP8 base weights | No fp8 storage or fp8 linear; needed only for quantized-base LoRA mode. | out of scope | `glm52/.../sparse_mla_attention.py:212-238` |

</details>

<details><summary><code>minimax_m2</code>: 90% (13 supported, 3 partial, 0 missing; survey 70%)</summary>

GQA (48/8 heads) with per-layer qk-norm and partial rotary; every layer MoE with 256 experts, sigmoid routing with bias.

| Status | Capability | Status / what is missing | Verdict | Evidence |
|---|---|---|---|---|
| Supported (was Missing) | Checkpoint load at real size | **Addressed in this PR:** `load_sharded_hf_checkpoint` + cast-on-`meta` `materialize()` + streaming export. | platform | `moe/hf_loader.py:123-264` |
| Supported (was Partial) | Attention kernel | **Addressed in this PR:** FA3/FA2 varlen behind `AttentionModule.mix`. | platform | `layers/attn.py:95-111` |
| Supported (was Partial) | Expert-parallel dispatch | **Addressed in this PR:** `StackedExpertLayer(dispatch="deepep"|"uccl"|"nccl")` / `ep_comm_backend`. | platform | `loaders/generic_moe.py:46` |
| Supported (was Partial) | Grouped GEMM / experts core | **Addressed in this PR:** `grouped_swiglu_experts` (`torch._grouped_mm`; SonicMoE remains future). | platform | `moe/layers/moe.py:365-384` |
| Supported (was Partial) | LM head | **Addressed in this PR:** vocab-tiled `chunked_lm_head_logprobs`. | platform | `loaders/generic_moe.py:51-53` |
| Partial (was Missing) | LoRA | **Linear LoRA addressed in this PR** (`peft.py`, `peft_lora`); stacked-expert LoRA remains future. | platform | `model/patches/peft.py:172-190` |
| Partial | Activation checkpointing modes | Full per-layer only. | platform / extension | `model/config.py:81-103` |
| Partial | Weight-sync transport | Functional; avoids the built-in's ArcticInference alias. | platform | `minimax_m2/vllm_weights.py:15-57` |

</details>

<details><summary><code>qwen3_moe</code>: 90% (13 supported, 3 partial, 0 missing; survey 70%)</summary>

GQA transformer with per-head qk-norm and RoPE scaling; every layer MoE with softmax top-k and no shared expert.

| Status | Capability | Status / what is missing | Verdict | Evidence |
|---|---|---|---|---|
| Supported (was Partial) | Attention kernel | **Addressed in this PR:** FA3/FA2 varlen behind `AttentionModule.mix`. | platform | `layers/attn.py:95-111` |
| Supported (was Partial) | Expert-parallel dispatch | **Addressed in this PR:** `StackedExpertLayer(dispatch="deepep"|"uccl"|"nccl")` / `ep_comm_backend`. | platform | `loaders/generic_moe.py:46` |
| Supported (was Partial) | Grouped GEMM / experts core | **Addressed in this PR:** `grouped_swiglu_experts` (`torch._grouped_mm`; SonicMoE remains future). | platform | `moe/layers/moe.py:365-384` |
| Supported (was Partial) | Sequence parallelism | **Addressed in this PR:** KV-head replication in `head_parallel(..., replicate_smaller_heads=True)` removes the 4-KV-head cap. | platform | `moe/sequence_parallel.py:41-50` |
| Supported (was Partial) | Checkpoint load at scale | **Addressed in this PR:** `load_sharded_hf_checkpoint` + streaming export supports 235B without full-model rank allocation. | platform | `moe/hf_loader.py:123-264` |
| Supported (was Partial) | LM head | **Addressed in this PR:** vocab-tiled `chunked_lm_head_logprobs`. | platform | `gpu/lm_head.py` |
| Partial (was Missing) | LoRA, including expert LoRA | **Linear LoRA addressed in this PR** (`peft.py`, `peft_lora`); stacked-expert LoRA remains future. | platform | `model/patches/peft.py:172-190` |
| Partial | Activation checkpointing modes | Full per-layer only. | platform / extension | `model/config.py:81-103` |
| Partial | Weight-sync transport | Per-expert HF names; functional. | platform | `moe/vllm_weights.py` |

</details>

<details><summary><code>qwen35</code>: 90% (13 supported, 1 partial, 1 missing; survey 75%)</summary>

GatedDeltaNet linear attention with gated full attention (partial RoPE, sigmoid output gate), MoE with a sigmoid-gated shared expert; VLM checkpoints with vision and MTP towers.

| Status | Capability | Status / what is missing | Verdict | Evidence |
|---|---|---|---|---|
| Supported (was Missing) | VLM checkpoint layout | **Addressed in this PR:** `[checkpoint] layer_pattern` + pass-through vision/MTP + `[media]` manifest. | extension | `qwen35/.../modeling_qwen3_5_moe.py:999-1011` |
| Supported (was Partial) | Attention kernel | **Addressed in this PR:** FA3/FA2 varlen behind `AttentionModule.mix`. | platform | `qwen35/.../modeling_qwen3_5_moe.py:505-551` |
| Supported (was Partial) | Attention sequence parallelism | **Addressed in this PR:** KV-head replication in `head_parallel(..., replicate_smaller_heads=True)` scales 2 KV heads to SP=4/8. | platform | `qwen35/sequence_parallel.py:49-62` |
| Supported (was Partial) | Expert-parallel performance | **Addressed in this PR:** `grouped_swiglu_experts` + `deepep`/`uccl`/`nccl` EP dispatch. | platform | `moe/layers/moe.py:543-644` |
| Partial | Sampler router replay | GatedDeltaNet state needs align-mode prefix caching. | platform | `spec §7.7` |
| Missing | Fine-grained runtime FP8 storage/matmul | Dequant-on-load BF16 works via `[checkpoint] dtype`; keeping runtime FP8 storage/matmuls for frozen-base LoRA remains future. | platform | `fp8.py:156-195` |

</details>

<details><summary><code>qwen38</code>: 90% (12 supported, 4 partial, 0 missing; survey 80%)</summary>

GatedDeltaNet with QSA gated sparse attention, hyper-connections, per-layer n-gram embeddings with a dilated short convolution, 512-expert MoE.

| Status | Capability | Status / what is missing | Verdict | Evidence |
|---|---|---|---|---|
| Supported (was Missing) | Checkpoint layout | **Addressed in this PR:** `[checkpoint] layer_pattern`, and converters for tensors outside decoder layers. | extension | `qwen38/converting_qwen4_exp.py:24-55` |
| Supported (was Partial) | Expert-parallel performance | **Addressed in this PR:** `grouped_swiglu_experts` + `deepep`/`uccl`/`nccl` EP dispatch (SonicMoE remains future). | platform | `moe/layers/moe.py:543-644` |
| Partial | Sparse-attention top-k on recompute | Only MoE routing is replayed on recompute; the QSA indexer's discrete choice can flip under nondeterministic kernels. | extension | `qwen38/qsa_flex.py:640` |
| Partial | GatedDeltaNet sequence parallelism | Head-parallel works; FLA's state-passing policy needs a collective that carries recurrent state. | extension | `qwen38/context_parallel.py:94` |
| Partial | Frozen n-gram table | Works, but replicated on every rank: no vocabulary-parallel embedding. | platform | `qwen38/modeling_qwen4_exp.py:50-122` |
| Partial | Sampler router replay | GatedDeltaNet and convolution state need align-mode prefix caching. | platform | `spec §7.7` |

</details>

<details><summary><code>deepseek_v4</code>: 85% (12 supported, 3 partial, 1 missing; survey 70%)</summary>

One shared K=V head with sinks, sliding-window plus compressed sparse attention with an FP8 indexer, hyper-connection residual streams, hash-routed first layers, sqrtsoftplus MoE; FP8/MXFP4 checkpoint.

| Status | Capability | Status / what is missing | Verdict | Evidence |
|---|---|---|---|---|
| Supported (was Missing) | Checkpoint names | **Addressed in this PR:** `[checkpoint] layer_pattern`, and converters for tensors outside decoder layers. | extension | `deepseek_v4/converting_deepseek_v4.py:4-6` |
| Supported (was Partial) | Hash-routed layers | **Addressed in this PR:** `route` forwards extra arguments, such as `input_ids`. | extension | `deepseek_v4/moe.py:166-172` |
| Supported (was Partial) | FP8/MXFP4 source checkpoint | **Addressed in this PR:** `[checkpoint] dtype`; exports drop `quantization_config`. | extension | `models/.../modeling_deepseek_v4.py:177-195` |
| Partial | Sparse-attention kernel | Plugin must provide an eager or Triton path; the platform's tilelang/FlashMLA/cuDNN kernels are not exposed. | platform | `kernels/deepseek_v4/dsv4_sparse_attn.py:22` |
| Partial | Expert-parallel dispatch, MXFP4 experts | DeepEP/UCCL dispatch is now supported; runtime MXFP4 experts and a sqrtsoftplus grouped GEMM remain partial. | platform | `deepseek_v4/moe.py:117-139` |
| Partial | Layer-type names | The built-in adds names to transformers' allowed list at import time; legal only if the runtime ships transformers 5.15 or later. | platform | `configuration_deepseek_v4.py:13-19` |
| Missing | Frozen FP8/MXFP4 bases | Quantized frozen-base LoRA mode. | out of scope | `fp8.py:96-147` |

</details>

<details><summary><code>glm53</code>: 80% (10 supported, 4 partial, 1 missing; survey 65%)</summary>

Hybrid of KDA linear attention and MLA with DSA, hyper-connections with Triton kernels, sigmoid MoE; composite VLM with MTP layers and an optional frozen FP8 checkpoint.

| Status | Capability | Status / what is missing | Verdict | Evidence |
|---|---|---|---|---|
| Supported (was Missing) | Checkpoint names | **Addressed in this PR:** `[checkpoint] layer_pattern`. | extension | `glm53/converting_glm5_next.py:26-27` |
| Supported (was Partial) | IndexShare under SP | **Addressed in this PR:** `mix` takes `**state` and returns `(output, *extras)`. | extension | `glm53/context_parallel.py:611-614` |
| Supported (was Partial) | MTP layers | **Addressed in this PR:** `ModelPlugin.passthrough(config)`. | extension | `correctness/harness/inference.py:611-620` |
| Supported (was Partial) | Expert-parallel performance | **Addressed in this PR:** `grouped_swiglu_experts` + `deepep`/`uccl`/`nccl` EP dispatch. | platform | `moe/layers/moe.py:913` |
| Partial | KDA kernels | `fla` Triton is fine; `causal_conv1d` is a precompiled wheel external plugins cannot depend on (in-tree 1P models can call it). | platform | `glm53/context_parallel.py:782,869` |
| Partial | Sparse-MLA kernels | `flashinfer`/`FlashMLA` are precompiled and not exposed; a tiled reference exists. | platform | `glm53/context_parallel.py:370-540` |
| Partial | Sampler router replay | KDA state needs align-mode prefix caching; the built-in relies on platform vLLM patches. | platform | `inference/server/weight_sync/receiver.py:419-421` |
| Partial | Sampler weight-sync caches | vLLM keeps merged conv and fp32 indexer copies the platform refreshes after each sync; plugins have no post-sync hook. | extension | `inference/server/weight_sync/receiver.py:385-411` |
| Missing | Frozen FP8 linears | Quantized frozen-base LoRA mode. | out of scope | `glm53/modeling_glm5_next.py:42-82` |

</details>

<details><summary><code>deepseek_v41</code>: 75% (11 supported, 2 partial, 3 missing; survey 65%)</summary>

The V4 attention lineage with cross-layer shared compressed KV and top-k, shifted hyper-connections, Engram hashed n-gram FP8 tables, all-routed MoE; VLM wrapper checkpoint.

| Status | Capability | Status / what is missing | Verdict | Evidence |
|---|---|---|---|---|
| Supported (was Missing) | Checkpoint names | **Addressed in this PR:** `[checkpoint] layer_pattern`, and converters for tensors outside decoder layers. | extension | `deepseek_v41/converting_deepseek_v41.py:164-169` |
| Supported (was Partial) | Cross-layer shared attention state | **Addressed in this PR:** `mix` takes `**state` and returns `(output, *extras)`. | extension | `deepseek_v41/attention.py:77-99` |
| Supported (was Partial) | FP8 source checkpoint | **Addressed in this PR:** `[checkpoint] dtype`; exports drop `quantization_config`. | extension | `deepseek_v41/dequantize.py:35-41` |
| Partial | Sparse-attention kernel | Eager path only. | platform | `deepseek_v41/attention.py:49-54` |
| Partial | Expert-parallel dispatch, MXFP4 experts | DeepEP/UCCL dispatch is now supported; runtime MXFP4 experts remain partial. | platform | `deepseek_v41/moe.py:70-77` |
| Missing | Engram tables | Two ~98 GB FP8 tables, row-sharded across EP ranks with an id all-to-all in the built-in; the contract can only shard stacked experts. | extension + platform | `deepseek_v41/engram.py:389-495` |
| Missing | Engram token map at load | Built from the tokenizer with remote code; plugins get no build-time access to the weights directory or tokenizer. | extension | `deepseek_v41/deepspeed_integration.py:110-136` |
| Missing | Frozen MXFP4 experts | Quantized frozen-base LoRA mode. | out of scope | `deepseek_v41/moe.py:70-77` |

</details>

<details><summary><code>dflash2</code>: 45% (4 supported, 0 partial, 5 missing; survey 45%)</summary>

Not a model family: speculative-decoding draft training over a frozen target model, with a custom objective.

| Status | Capability | Status / what is missing | Verdict | Evidence |
|---|---|---|---|---|
| Missing | Frozen target model and hidden-state capture | The contract describes one model family; a composite teacher plus draft is outside it. | out of scope | `loaders/dflash2.py:104-108` |
| Missing | Custom loss | Custom losses are out of scope for 1.x. | out of scope | `dflash2/online.py:124-181` |
| Missing | Stochastic anchor sampling | Conformance requires deterministic forwards. | out of scope | `dflash2/online.py:103-112` |
| Missing | Draft-only export | Exports are full-model HF directories. | out of scope | `dflash2/online.py:184-207` |
| Missing | Serving as a vLLM speculative draft | The contract has no draft-model concept. | out of scope | `inference/vllm/config.py:134` |

</details>

## How this was measured

- Three reviewers initially read the 13 built-in implementations (`main @ 75cd04e`) independently against draft 1.1 with one shared rubric, citing file and line for every capability.
- A capability counts as **supported** when a model can express it cleanly with the contract and platform fast paths as implemented; **partial** when it works through a slower fallback path or with a limit (e.g., linear LoRA without stacked-expert LoRA, or full per-layer AC without selective AC); **missing** when the contract cannot express it.
- Each capability newly implemented in this PR (production `ContractModelAdapter` wiring, FA3/FA2 varlen attention, KV-head replication SP, `grouped_swiglu_experts`, `nccl`/`deepep`/`uccl` EP dispatch, sharded meta-device checkpoint load + streaming export, vocab-tiled `LinearLogitTransform` LM head, and linear LoRA) was re-scored conservatively against the exact same per-model capability lists above, moving median coverage from **70% (survey)** → **75% (early extensions)** → **90% (this PR)**.
- End-to-end production validation on real weights has been run on `meta-models/Muse-Glimmer-30B` (see [first-party-onboarding.md](first-party-onboarding.md)); the 13 survey rows reflect rubric re-scoring of those existing built-ins rather than ports of all 13.
