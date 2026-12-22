# Shared Model Contract: Production Feature Coverage & Engineering Deep Dive

| | |
|---|---|
| Purpose | Technical verification guide for reviewers evaluating whether the `model_contract` stack (`arctic_platform/model_plugin/` + `arctic_platform/model/loaders/contract.py`) meets production training, memory, throughput, weight-sync, and serving requirements |
| Companion docs | [Model plugin specification (draft 1.1)](spec.md) · [First-party onboarding & benchmarks](first-party-onboarding.md) · [Built-in architecture survey](coverage.md) · [Option matrix](../models/matrix.md) |
| Reference 1P model | [`arctic_platform/model/implementations/muse_glimmer/`](../../arctic_platform/model/implementations/muse_glimmer/) (`meta-models/Muse-Glimmer-30B`, 29.6B VLM) |

---

## Executive Readiness Scorecard

Every row below maps a production systems requirement to its **exact implementation symbol**, **verified evidence**,
**automated conformance gate**, and **honest limits**.

| Capability | Status | Exact Code Path | Verified Scale / Benchmark | Automated Gate | Known Limits / Caveats |
|---|---|---|---|---|---|
| **Production training bridge** (SFT, `sft_ce`, non-SP RL, SP GRPO, DeepSpeedWorker) | **Production** | `ContractModelAdapter` (`model/loaders/contract.py`), `dense_spec.py`, `sft/processor.py`, `worker/deepspeed_worker.py` | 29.6B `Muse-Glimmer-30B` up to 256K on 8×H200; all 6 contract models | `production_adapter`, `production_sp_grpo` | Trainer TP/PP not in scope for 1.x |
| **Zero-spike meta-device checkpoint loading** (60B–400B scale) | **Production** | `build.py:materialize()`, `weights.py:load_sharded_hf_checkpoint()`, `_load_zero3()`, `iter_checkpoint_layers()` | Real 59.55 GB 30B loads in 11.8–15.1 s on 8×H200 without FP32+BF16 spike | `meta_build` (asserts GPU alloc `<= 2.2×` BF16 weight bytes), `weights_directory` | ZeRO-3 does not support MoE (DeepSpeed limit; MoE scales via EP) |
| **Constant-memory streaming sharded HF export** | **Production** | `weights.py:save_hf_checkpoint()` (`max_shard_bytes`), `ContractModelAdapter.save_pretrained()` | **59.55 GB / 1,436 tensors** → 13 × 5 GiB shards in **43.4 s**, **`+0.00 GiB` maxRSS delta** (`0.97 GiB` steady RSS) | `checkpoint_and_sync`, `test_streaming_sharded_save_hf_checkpoint_with_passthrough_and_inplace_overwrite` | In-place overwrite over source pass-through files preloads pass-through tensors before replacing source files |
| **Live vLLM weight sync & prefix-cache invalidation** | **Production** | `WeightExportContract(hf, vllm)` (`contract.py`), `weights.py:iter_hf_weights()`, `peft.py:iter_merged_hf_weights()` | Real 30B trainer vs vLLM median log-prob diff **`0.00000`**; 627 clean merged LoRA keys in **`0.14 s`** | `checkpoint_and_sync`, `sampler_parity` (`--device cuda --vllm`) | Packed custom-transport formats (beyond per-tensor HF names) remain optional |
| **First-class LoRA / PEFT** (train, merged export, adapter save) | **Production (linears)** | `peft.py` (`apply_lora`, `iter_merged_hf_weights`, `save_lora_adapter`), `marks.py:lora_target_modules()` | **29.6B `r=16` (0.375% trainable)** on 8×H200 ZeRO-2: `63.1 GiB` @ 16K, **`88.8 GiB` @ 256K**; merged export verified | `peft_lora`, `test_muse_glimmer_lora_end_to_end_via_dense_model_spec_and_export` | Stacked-expert LoRA and frozen FP8/MXFP4 base LoRA are future work |
| **FlashAttention-3 / FA2 varlen** (full + sliding window) | **Production** | `attention.py:varlen_causal_attention()`, `AttentionModule.mix()` | 256K context @ 38.0% MFU on 8×H200; zero dense $T 	imes T$ mask allocation | `bf16_flash_parity` (CUDA fwd + every parameter grad vs eager SDPA) | Sparse MLA / DeepSeek-V4 sparse attention kernels remain future work |
| **Sequence parallelism & narrow-GQA KV replication** | **Production** | `parallel.py:seq_to_heads()`, `head_parallel(..., replicate_smaller_heads=True)`, `previous_tokens()` | **98.2% SP scaling** (`DP=2×SP=4` `9,623 tok/s` → `SP=8` `9,450 tok/s`) over **2 KV heads** | `sp*`, `sp*+ep*`, `production_sp_grpo` (odd unaligned lengths) | Requires `num_q_heads % sp == 0` and (`kv % sp == 0` or `sp % kv == 0`) |
| **Vocab-tiled large-vocab LM head & output transforms** | **Production** | `interfaces.py:LinearLogitTransform`, `host.py:token_logprobs()` → `gpu/lm_head.py:chunked_lm_head_logprobs()` | **`16.06 GiB → 8.12 GiB`** LM-head peak activation delta at `V=262,144, T=4096`; `13,341 tok/s` @ 64K | `logprob_chunking`, `bf16_flash_parity`, `test_linear_logit_transform_parity_cpu_and_cuda` | Under ZeRO-3 falls back to token-chunked `compute_logits` (per-chunk param gather) |
| **High-throughput MoE** (grouped GEMM + DeepEP/UCCL/NCCL EP + router replay) | **Production** | `experts.py:grouped_swiglu_experts()`, `expert_parallel()`, `StackedExpertLayer(dispatch=...)`, `routing.py` | **`15.05×` speedup** (`4.32 ms` vs `65.01 ms`, 64 experts H200); **bit-exact `0.00000` diff** on `all_gather`, `nccl`, `deepep` (2×H200) | `ep*`, `sp*+ep*`, `router_replay`, `rl_training`, `test_grouped_swiglu_experts_parity_cpu_and_cuda` | SonicMoE kernel & per-job DeepEP SM/chunk tuning remain future work |
| **Multimodal VLM pass-through & Day-1 encoder hooks** | **Production (Day-0) + Hooks (Day-1)** | `[checkpoint] passthrough`, `ModelPlugin.passthrough()`, `[media]` manifest, `interfaces.py:VisionEncoder`, `inputs_embeds` | 809 ViT-G/14 tensors excluded from training, preserved byte-for-byte in export; image + video TP=2 serving PASS | `weights_directory`, `test_gpu_muse_glimmer.py`, `test_muse_glimmer_multimodal_inputs_embeds_and_vision_encoder` | Full multimodal sequence-packing & vision-tower training recipes remain per-model |
| **Single-source-of-truth registries & zero-torch discovery** | **Production** | `model_plugin/__init__.py` (PEP 562), `manifest.py:builtin_manifests()`, `plugin.py:infer_parallelism()`, `chat.py`, `media_prompts.py` | `builtin_manifests()` imports **zero `torch`**; `CHAT_MODELS` & `_placeholder_ids` auto-derived; `412/412` chat tests PASS | `test_builtin_manifest_discovery_and_optional_runtime_release`, `test_auto_inferred_parallelism_matches_declared`, `test_option_registry_light_imports.py` | Custom mixers with non-standard head layouts may still supply explicit `parallelism()` |
| **Activation checkpointing & precision marks** | **Production** | `recompute.py:apply_activation_checkpointing()`, `marks.py:mark()`, `cast_model()`, `optimizer_groups()` | Full per-layer AC with deterministic routing replay verified up to 256K; mixed `fp32`/`bf16` preserved across save/load | `activation_checkpointing`, `dtype_marks` | Selective sub-layer AC module roles & activation CPU offload are future work |

---

## 1. Production Training Stack Integration (`ContractModelAdapter`)

A frequent criticism of plugin architectures is that they only work inside a toy driver loop and diverge from the real
production training stack. In this branch, **`model_contract` is a first-class registered loader**
(`arctic_platform/model/loaders/contract.py`) that integrates directly with every production trainer entry point:

1. **Automatic & explicit loader selection (`arctic_platform/model/dense_spec.py`):**
   - `dense_model_spec()` and `ds_worker_dense_model_spec()` call `resolve_plugin(model_type)` /
     `resolve_plugin(text_model_type)`. Any registered `builtin/<family>` checkpoint automatically routes to
     `ModelSpec(loader="model_contract", ...)` with zero user-config changes.
   - Unregistered 3P external plugins can either install their `arctic_platform.model_plugins` entry point or pass
     `loader_options={"plugin_target": "my_pkg:PLUGIN"}` directly.
   - Legacy HF monkey-patches (`patches.liger`, `patches.compile`, `patches.lm_head`, `patches.tiled_mlp`,
     `patches.activation_offload`, `patches.zorro_train`) are explicitly rejected at spec validation time
     (`_validate_spec`) so silent double-patching is impossible.
2. **Native SFT (`run_sft_pipeline` — both `sft` and `sft_ce`):**
   - When `loss_fn="sft"`, `ContractModelAdapter.forward` computes next-token shift labels with packed document-boundary
     masking (`position_ids[:, 1:] == 0 → IGNORE_INDEX`), runs `token_logprobs`, and returns
     `CausalLMOutputWithPast(loss=loss, logits=None)` — never materializing full `[B, S, V]` logits.
   - When `loss_fn="sft_ce"` with `logits_optimization="compute" | "memory"`, `sft_ce_sum_from_hidden`
     (`arctic_platform/sft/processor.py`) checks `isinstance(model, ComputesLogits)` and calls `token_logprobs` directly
     on `ContractModelAdapter` (which exposes `.lm_head`, `.ap_logit_scale`, and `.ap_logit_softcap`), preserving
     softcapping/multipliers while using vocab-tiled CE.
3. **Native non-SP RL (`run_pipeline`):**
   - Supports both `dss_compute_logprobs=True` (returning `{"logprobs": ...}` without full logits, with per-token
     `temperature` support) and standard `CausalLMOutputWithPast(logits=...)`.
4. **Native SP GRPO (`run_sequence_parallel_grpo` + `_TokenLocalEngine`):**
   - Accepts `_TokenLocalEngine`'s already sequence-sharded `[1, T_local]` inputs, `position_ids`, `shift_labels`, and
     `routed_experts`.
   - Reconstructs global `cu_seqlens` across `sp_group` via `_gather_sp_positions(position_ids, sp_group)`, **correctly
     handling odd/unaligned sequence lengths padded to a multiple of `sp_size`** (verified on multi-GPU CUDA in
     `production_sp_grpo` with unaligned valid token counts).
   - Works natively with DeepSpeed ZeRO-2 `mpu` (`setup_parallel_groups`) and passes
     `sp_utils.verify_sequence_parallel_reduction` out of the box.
5. **DeepSpeedWorker & MoE engine integration:**
   - `ContractModelAdapter` registers `WeightExportContract(hf=..., vllm=...)` (`_register_contract_weight_export`) and
     implements `save_pretrained`, consumed directly by `DeepSpeedWorker.get_weights()` and
     `DeepSpeedWorker.export_hf_checkpoint()` (`arctic_platform/worker/deepspeed_worker.py`).
   - `arctic_platform/common/deepspeed_engine.py:initialize_training_engine` declares contract MoE modules to DeepSpeed
     so ZeRO-1/2 partition and reduce expert parameters over the expert-data-parallel group rather than the full world.

---

## 2. Constant-Memory Checkpoint Loading & Streaming Sharded Export

For 30B–400B models, naive load/save code OOMs either GPU HBM (allocating FP32 before casting to BF16) or host RAM
(materializing the full state dict in Python before writing safetensors). Every step of the contract's I/O lifecycle is
engineered for bounded memory:

### Load path (`build.py` + `weights.py`)
1. **Meta-device construction & cast-before-allocate (`build.py:materialize`):**
   - Models are instantiated under `torch.device("meta")` (`build(..., meta=True)`).
   - `materialize(model, device, dtype)` casts every parameter/buffer to the target dtype (honoring `mark(..., dtype="fp32")`) **while still on `meta`** before calling `model.to_empty(device=device)` and `init_buffers(model)`.
   - *Real production bug caught & locked down:* Previously, casting after `to_empty()` caused a 3× peak VRAM spike (FP32 allocation + BF16 copy) that OOM'd real 30B loading on H200. `check_meta_build` now explicitly asserts CUDA peak allocation stays within `2.2×` of BF16 weight bytes.
2. **Rank-local sharded load (`load_sharded_hf_checkpoint`):**
   - **Expert Parallelism:** `prepare_model` shards stacked expert parameters on `meta` *before* `materialize()`, so each rank allocates only its `num_experts / ep_size` local experts plus replicated non-expert weights. `_local_experts()` slices incoming checkpoint expert tensors to this rank's block during layer streaming.
   - **ZeRO-3 (`_load_zero3`):** builds under `deepspeed.zero.Init`, gathers one parameter at a time via `deepspeed.zero.GatheredParameters([target], modifier_rank=0)` while streaming decoder layers, and immediately re-partitions.
3. **One-layer-at-a-time disk streaming (`iter_checkpoint_layers`):**
   - Maps checkpoint tensor names to decoder-layer indices using `[checkpoint] layer_pattern` (refusing unrecognized `layers.<n>.` names so a bad regex can never silently lump the whole model together).
   - Reads only one decoder layer's safetensors slices at a time (`peak extra RAM = 1 decoder layer`), converts via `convert_layer_to_prime(layer, idx, config)`, and rejects missing or leftover tensors.
   - **Pass-through exclusion:** tensors matching `[checkpoint] passthrough` or `plugin.passthrough(config)` (e.g., 809 ViT-G/14 vision tensors or MTP heads) are never read into GPU memory during load; only their `(name → source_file)` mapping is recorded on `base_model._ap_passthrough`.

### Export path (`save_hf_checkpoint` + `WeightExportContract`)
1. **Layer-by-layer streaming gather (`iter_hf_weights` / `iter_merged_hf_weights`):**
   - Iterates decoder layers in order (`-1, 0, 1, ..., L-1`), gathering only one layer's ZeRO-3 (`GatheredParameters`) or EP (`dist.all_gather`) parameters at a time, converting via `convert_layer_to_hf`, dropping `weight_sync=False` tensors when `for_sampler=True`, and deduplicating tied weights (`tied_aliases`).
2. **Incremental `max_shard_bytes` disk flushing (`save_hf_checkpoint`):**
   - Buffers at most one shard (`shard_bytes <= max_shard_bytes`) on CPU, flushes immediately to `.tmp-shard-NNNNN.safetensors` with plugin stamp metadata (`arctic_plugin`, `arctic_plugin_version`, `arctic_plugin_contract`), clears `shard_buf`, and continues to the next layer.
   - **Host memory complexity:** $O(	ext{max\_shard\_bytes} + 1	ext{ layer})$ — completely independent of total model size (whether 30B or 800B).
   - **Streaming pass-through copy:** when exporting to a fresh directory, pass-through tensors (vision/MTP) are opened one source safetensors file at a time (`safe_open`) and pushed directly through the same bounded shard flusher. When overwriting the source directory in place, pass-through tensors are read first before atomic `.tmp-shard-*.replace(...)` rename.
   - **LoRA-aware full checkpoint export:** when called on a PEFT-wrapped model (`ContractModelAdapter.save_pretrained`), `save_hf_checkpoint` automatically invokes `iter_merged_hf_weights` and reads/updates `_ap_passthrough` on `base_model`, exporting a clean, merged, pass-through-preserving HF checkpoint.
   - **Measured on real 59.55 GB `Muse-Glimmer-30B` (1,436 tensors: 627 text + 809 vision):** exported 13 × 5 GiB shards in **43.4 s** with **`+0.00 GiB` maxRSS delta** and **`0.97 GiB` steady RSS**; exported directory passed `conformance --weights`.
3. **Zero-disk live vLLM weight sync (`WeightExportContract(vllm)`):**
   - Streams `(hf_name, full_tensor)` directly over NCCL / `apply_model(load_weights)` with zero disk writes, skipping `weight_sync=False` buffers and pass-through vision towers.
   - Tested live against vLLM 0.35 in both `sampler_parity` (`--device cuda --vllm`) and 3-step `test_muse_glimmer_rl_loop_with_vllm_sampler`.

---

## 3. First-Class LoRA / PEFT (`arctic_platform/model_plugin/peft.py`)

LoRA is no longer an out-of-scope flag — it is wired end-to-end across admission, model building, SFT, SP GRPO, live
vLLM weight sync, and sharded HF checkpoint export:

1. **Declarative target selection (`mark(module, lora_target=True)`):**
   - Models mark LoRA-eligible linear projections once in `modeling.py` (e.g., `q_proj`, `k_proj`, `v_proj`, `o_proj`,
     `output_gate_proj`, `gate_proj`, `up_proj`, `down_proj` in `muse_glimmer/modeling.py`) and set
     `[capabilities] peft = true` in `manifest.toml`.
   - `apply_lora(model, plugin, peft_config)` validates `capabilities.peft`, auto-derives `target_modules` from
     `lora_target_modules(model)` (unless overridden), wraps the model via `peft.get_peft_model(LoraConfig(...))`,
     freezes all non-LoRA parameters, and forwards `ap_logit_scale` / `ap_logit_softcap` onto the wrapper so
     vocab-tiled CE stays active.
2. **Non-destructive merged HF/vLLM weight export (`iter_merged_hf_weights`):**
   - Calls `model.merge_adapter()`, streams weights from `unwrap_contract_model(model)` through `iter_hf_weights`,
     drops `lora_*` tensors, strips `.base_layer.` segments, and **clones merged `.base_layer.` tensors before
     `finally: model.unmerge_adapter()`**.
   - *Subtle production bug prevented:* Without cloning merged `.base_layer.` tensors, any caller that collects the
     stream (`dict(...)` / async weight sync) receives live views that `unmerge_adapter()` mutates *in place* back to
     unmerged base weights when the generator exits! The `peft_lora` conformance tier caught this immediately and locks
     it down permanently by asserting `merged_logits == live_peft_logits` within `1e-4`.
3. **Adapter-only checkpointing & full merged checkpointing:**
   - `save_lora_adapter(model, path)` writes lightweight `adapter_config.json` + adapter weights.
   - `ContractModelAdapter.save_pretrained(path, max_shard_bytes=...)` streams a full merged, stamped HF checkpoint
     (preserving pass-through vision tensors) that reloads cleanly into a plain non-PEFT model.
4. **Measured on real 29.6B `Muse-Glimmer-30B` (`r=16, alpha=32`, 8×H200, ZeRO-2):**
   - Trainable parameters: **`104.79M / 27.96B` (`0.375%`)**.
   - Peak VRAM drops from `125.5 GiB` (full-param ZeRO-2) to **`63.1 GiB`** (`DP=2×SP=4` @ 16K, `11,839 tok/s`),
     **`66.1 GiB`** (`SP=8` @ 64K, `11,448 tok/s`), **`72.0 GiB`** (`SP=8` @ 128K, `10,752 tok/s`), and **`88.8 GiB`**
     at **256K (`262,144`) context** (`9,587 tok/s`) — all under ZeRO-2 with zero ZeRO-3 overhead.
   - `WeightExportContract(vllm)` yields all **627 clean merged HF keys** (`0` `lora_` or `.base_layer.` leaks) in
     **`0.14 s`**.

---

## 4. Fast Attention & Narrow-GQA Sequence Parallelism

1. **FlashAttention-3 / FA2 varlen behind `AttentionModule.mix` (`arctic_platform/model_plugin/attention.py`):**
   - Automatically resolves `flash_attn_3` (Hopper H100/H200) → `flash_attn` (FA2) → PyTorch SDPA fallback (`_get_flash_varlen_func`).
   - Supports packed variable-length batches via `cu_seqlens` and arbitrary `sliding_window` (`window_size=(w - 1, 0)`)
     with **zero dense $T 	imes T$ attention mask allocation** (eliminating the ~4 GiB/layer mask OOM at 64K+).
   - Setting `AP_PLUGIN_EAGER_ATTENTION=1` forces the reference SDPA path, which `bf16_flash_parity` uses on CUDA to
     verify exact forward + backward gradient parity between FA3 varlen and eager SDPA.
2. **Generalized `head_parallel(..., replicate_smaller_heads=True)` (`arctic_platform/model_plugin/parallel.py`):**
   - `seq_to_heads(group, tensor, replicate_if_needed=True)` checks whether `num_heads >= sp_size` (standard Ulysses
     all-to-all scatter across heads) or `num_heads < sp_size and sp_size % num_heads == 0` (repeats heads by
     `sp_size // num_heads` before all-to-all, automatically summing gradients across replicas in backward!).
   - Both `AttentionMixer` and custom head-parallel mixers share this exact primitive.
   - **Real 30B proof (`32 Q / 2 KV` heads):** `DP=2×SP=4` (`9,623 tok/s`) → `DP=1×SP=8` (`9,450 tok/s`) achieves
     **98.2% SP scaling efficiency** over 2 KV heads, unlocking **128K (`80.5 GiB`) and 256K (`100.9 GiB`, `38.0% MFU`)**
     single-node training on 8×H200.
3. **Halo & cross-layer state SP:**
   - `previous_tokens(group, tensor, count)` + `SequenceWindow` handle short-conv / causal sliding kernels with exact
     halo gradient backprop across SP ranks.
   - `mix(*tensors, cu_seqlens, shard, **state) -> (output, *extras)` lets producer layers forward sharded state
     (e.g., compressed KV or top-k indices) to consumer layers under SP.

---

## 5. Memory-Safe Large-Vocab LM Head & Output Transforms

Many modern LLMs/VLMs (`Muse-Glimmer`, `Gemma`, `muP` models) combine huge vocabularies (`200K–262K`) with logit scaling
and/or tanh softcapping. Materializing `[T, V]` FP32 logits at 256K × 262K would require **> 250 GiB**, while legacy
fused LM heads silently dropped `output_multiplier` and `final_logit_softcapping`.

1. **Declarative `LinearLogitTransform` (`interfaces.py`, `host.py`):**
   - Models expose `ap_logit_scale: float` and `ap_logit_softcap: float | None` alongside a standard `nn.Linear`
     `lm_head` (and plain models without `ComputesLogits` qualify automatically with `scale=1.0, softcap=None`).
   - On CUDA (non-ZeRO-3), `token_logprobs` automatically dispatches to
     `arctic_platform.model.implementations.gpu.lm_head.chunked_lm_head_logprobs(hidden * scale, lm_head.weight, ...,
     token_chunk_size=chunk_size, vocab_chunk_size=32768, fp32_lm_head=fp32_lm_head, softcap=softcap)`.
   - **Compute vs precision design:** The projection runs in **BF16 Tensor Cores** (`fp32_lm_head=False` by default,
     matching vLLM and eager `nn.Linear` speed, with `ModelContractOptions.fp32_lm_head=True` available when strict FP32
     matmul parity is desired), while softcapping, online log-sum-exp, softmax, and gradient accumulation always run in
     **FP32**.
   - Setting `AP_PLUGIN_EAGER_LOGPROBS=1` forces token-chunked `compute_logits`, which `bf16_flash_parity` and
     `test_linear_logit_transform_parity_cpu_and_cuda` compare against on both forward log-probs and every gradient.
2. **Measured impact at Muse-Glimmer-30B shape (`T=4096, D=5120, V=262,144`):**
   - **Peak LM-head activation delta:** **`16.06 GiB`** (eager) → **`8.12 GiB`** (vocab-tiled `vocab_chunk=32768`) —
     **cutting peak LM-head VRAM in half** (and reducing logit scratch tiles by ~10×).
   - **End-to-end 30B ZeRO-2 SP=8 @ 64K:** `4.91 s/step` (`13,341 tok/s`, `43.4% MFU`, `116.8 GiB` peak) vs eager
     `4.81 s/step` (within 2% of eager throughput while preventing OOM spikes on large-vocab models).

---

## 6. High-Throughput MoE: Grouped GEMM, DeepEP/UCCL/NCCL EP Dispatch & Router Replay

1. **Fused grouped GEMM (`experts.py:grouped_swiglu_experts`):**
   - Packs tokens routed to local experts `[shard.start, shard.start + shard.per_rank)` and executes **3 fused
     `torch._grouped_mm` calls** on CUDA BF16/FP16 (with exact per-expert `F.linear` fallback on CPU / FP32).
   - **Measured on H200 (64 experts, `T=4096, D=2048, I=768, top-8`, BF16 fwd+bwd):** **`4.32 ms`** vs `65.01 ms`
     Python loop (**`15.05×` speedup**), with **`0.00000` max diff** on `dw1`, `dw2`, `dw3`, and `dweights` (`0.00781`
     fwd, `0.01562` `dx`).
2. **Zero-code-change EP dispatch backends (`StackedExpertLayer.dispatch` / `ModelContractOptions.ep_comm_backend`):**
   - `dispatch="all_gather"` (default): works on CPU Gloo and CUDA NCCL with zero extra dependencies.
   - `dispatch="nccl" | "deepep" | "uccl"`: delegates to `arctic_platform/model/implementations/moe/distributed/ep_backend.py`
     (`ncclep`, `deepep`, `ucclep`), sending **only the tokens routed to each rank's local experts**
     ($O(T \cdot k / 	ext{EP})$ communication instead of $O(T \cdot 	ext{EP})$ all-gather), executing the plugin's
     unmodified `experts_core` on pre-grouped local tokens, and running differentiable all-to-all `combine_tokens` back.
   - Overridable at job time via `ModelContractOptions.ep_comm_backend` (`moe.comm_backend = yes` in
     `docs/models/matrix.md`).
   - **Verified on 2×H200 NVLink (EP=2, 8 experts, BF16 fwd+bwd):** `all_gather`, `nccl`, and `deepep` all match the
     unsharded reference with **`0.00000` max diff** on forward output, `dx`, `dweights`, `dw1`, and `dw2`.
3. **Deterministic router replay (`routing.py`):**
   - `choose_experts(scores, top_k, routed)` honors sampler-recorded expert IDs while routing `ROUTER_REPLAY_FRESH`
     (`-1`) positions freshly.
   - `RoutingTape` integrates with `apply_activation_checkpointing` so backward recomputation replays the exact forward
     routing decisions without drift across DeepSpeed ZeRO-1/2 DP×SP×EP steps.

---

## 7. Single-Source-of-Truth Registration, Light Imports & Multimodal Hooks

1. **Zero-torch discovery (`model_plugin/__init__.py`, `manifest.py:builtin_manifests`):**
   - `arctic_platform/model_plugin/__init__.py` uses PEP 562 lazy `__getattr__` so control-plane, option-registry, and
     inference-server callers can import `builtin_manifests()` without pulling in `torch`, `deepspeed`, or `vllm`.
   - Verified by a clean-interpreter subprocess test (`assert "torch" not in sys.modules`) and
     `tests/common/test_option_registry_light_imports.py`.
2. **Auto-derived serving chat & media registries (`chat.py`, `media_prompts.py`):**
   - `CHAT_MODELS` (`arctic_platform/inference/server/chat.py`) automatically reads `[sampler]` (`vllm_architecture`,
     `vllm_architectures`, `reasoning_parser`, `tool_call_parser`, `reasoning_efforts`, `thinking_optional`) from every
     `builtin/*` manifest.
   - `_placeholder_ids` (`arctic_platform/inference/server/media_prompts.py`) automatically reads `[media]`
     (`image_token_id_field`, `video_token_id_field`, `spatial_merge_size_field`) from every `builtin/*` manifest.
   - Adding a new 1P model requires **zero manual edits** to `chat.py` or `media_prompts.py`.
3. **Auto-inferred `ParallelismInfo` (`plugin.py:infer_parallelism`):**
   - Builds the model once on `meta` and inspects bound `SequenceMixingModule` and `ExpertLayer` instances to infer
     `layer_types`, attention/mixer `heads`, `sliding_windows`, `moe_layers`, `num_experts`, and `top_k` automatically.
4. **Multimodal Day-0 + Day-1 hooks:**
   - **Day-0:** `[checkpoint] passthrough` and `ModelPlugin.passthrough(config)` keep vision/MTP towers out of training
     while preserving them byte-for-byte in exported HF checkpoints.
   - **Day-1:** `VisionEncoder` protocol (`image_token_id`, `video_token_id`, `encode_media(pixel_values, grid_thw)`) +
     optional `inputs_embeds`, `pixel_values`, `image_grid_thw` through `ContractModelAdapter.forward` and
     `host.forward` allow models to scatter visual embeddings into image/video token slots cleanly.

---

## 8. Numerics, Precision Marks, Activation Checkpointing & Quantized Sources

- **Hierarchical marks (`marks.py`):** `mark(module_or_tensor, dtype="fp32", weight_sync=False, weight_decay=...,
  lora_target=True, frozen=True)` propagates from parent modules down to leaves, survives `cast_model`, `materialize`,
  and `shard_experts`, and feeds `optimizer_groups()` (`weight_decay`, `frozen`) and `iter_hf_weights()`
  (`weight_sync=False`).
- **Activation checkpointing (`recompute.py`):** `apply_activation_checkpointing(model)` wraps every decoder layer with
  `use_reentrant=False` and `CheckpointFrame` tracking so stateful/routed layers behave identically during forward and
  backward recomputation.
- **Quantized source checkpoints (`weights.py`):** declaring `[checkpoint] dtype = "bfloat16"` allows loading FP8 or
  uint8-packed (MXFP4) source checkpoints where `convert_layer_to_prime` dequantizes layer-by-layer on load and exports
  strip `quantization_config`.

---

## 9. Complete 18-Tier Conformance Verification Matrix

Run locally or on GPUs via:
```bash
# CPU + real checkpoint meta check (14 tiers on Muse-Glimmer)
python -m arctic_platform.model_plugin.conformance   --plugin arctic_platform.model.implementations.muse_glimmer:PLUGIN   --spec arctic_platform/model/implementations/muse_glimmer/conformance.toml   --weights /path/to/checkpoint --json

# Full GPU + vLLM live weight-sync suite (18 tiers on Muse-Glimmer)
python -m arctic_platform.model_plugin.conformance   --plugin arctic_platform.model.implementations.muse_glimmer:PLUGIN   --spec arctic_platform/model/implementations/muse_glimmer/conformance.toml   --device cuda --vllm
```

| # | Tier | Device | Exact Failure Modes Caught |
|---:|---|---|---|
| 1 | `load` | CPU | Import errors, broken config/build, misspelled `conformance.toml` fixture keys |
| 2 | `static` | CPU | Manifest schema errors, private platform imports (for 3P `custom/*`), unbound mixers/layers, invalid SP divisibility |
| 3 | `reference_parity` | CPU/CUDA | Forward math drift vs independent Hugging Face eager reference |
| 4 | `packing` | CPU/CUDA | Cross-document state/attention leakage in packed batches (logits **and** every gradient) |
| 5 | `logprob_chunking` | CPU/CUDA | Non-token-wise `compute_logits`, chunk-boundary errors (values & grads) |
| 6 | `activation_checkpointing` | CPU/CUDA | Non-recomputable layers, double side-effects, buffer mutation during backward |
| 7 | `meta_build` | CPU/CUDA | Uninitialized non-checkpointed buffers (`ap_init_buffers`), **FP32+BF16 GPU allocation spikes (`> 2.2×`)** |
| 8 | `dtype_marks` | CPU/CUDA | `dtype="fp32"` marks lost on BF16 cast or broken across save/reload/sync |
| 9 | `checkpoint_and_sync` | CPU/CUDA | Asymmetric `convert_layer_to_hf`/`to_prime`, broken streaming sharding, missing plugin stamp, leaked `weight_sync=False` |
| 10 | `rl_step` | CPU/CUDA | Masking/packing mismatch under platform `grpo_loss` (loss & every gradient) |
| 11 | `production_adapter` | CPU/CUDA | Drift in real `build_model(loader="model_contract")`, `run_sft_pipeline` (`sft` & `sft_ce`), `run_pipeline` (GRPO), or `WeightExportContract` |
| 12 | `peft_lora` | CPU/CUDA | Unfrozen base params, zero-init drift, leaked base grads, **merged export view-aliasing on `unmerge_adapter()`**, broken `save_lora_adapter` |
| 13 | `router_replay` | CPU/CUDA | MoE router ignoring replayed IDs or mishandling `ROUTER_REPLAY_FRESH` |
| 14 | `sp*` / `ep*` / `sp*+ep*` | CPU (Gloo) / CUDA (NCCL) | Wrong head slicing, broken KV-head replication, halo off-by-one, wrong expert shard offsets, broken AC + SP/EP collectives |
| 15 | `weights_directory` | CPU (`meta`) | Real 30B–400B checkpoint shape/name mismatch, broken `layer_pattern`/pass-through, missing shards, remote-code tokenizer |
| 16 | `bf16_flash_parity` | CUDA | Divergence between BF16 FA3/FA2 varlen + vocab-tiled `chunked_lm_head_logprobs` and eager SDPA/logits (fwd & every grad) |
| 17 | `rl_training` & `rl_training_zero3` | CUDA (multi-GPU) | Multi-step DeepSpeed ZeRO-1 (DP×SP×EP) and ZeRO-3 (dense SP) loss/parameter drift vs unsharded AdamW |
| 18 | `production_sp_grpo` & `sampler_parity` (`--vllm`) | CUDA (multi-GPU / vLLM) | `_TokenLocalEngine` odd-length SP padding/reduction bugs; trainer vs vLLM log-prob drift before & after GRPO step + live weight sync + prefix-cache reset |

---

## 10. Honest Gap Matrix: What Is NOT Yet Covered

Reviewers evaluating whether a specific workload fits `model_contract` today should check this explicit boundary list:

| Capability | Current Status | Notes / Path Forward |
|---|---|---|
| **Stacked-expert LoRA** | Not yet supported | `peft.py` covers all `nn.Linear` projections (`q/k/v/o/gate/up/down`, output gates); LoRA over 3D stacked `[E, I, D]` expert tensors is a clean follow-up behind `StackedExpertLayer`. |
| **Frozen FP8 / MXFP4 base LoRA** | Not yet supported | Source FP8/MXFP4 checkpoints dequantize to BF16 on load today; keeping quantized frozen weights for LoRA needs an `fp8` linear mark + quantized matmul wrapper. |
| **Selective activation checkpointing & CPU offload** | Full per-layer AC only | `apply_activation_checkpointing` checkpoints every decoder layer; module-role selective AC and activation CPU offload are future options on `ModelContractOptions`. |
| **SonicMoE & DeepEP SM/chunk tuning** | `grouped_swiglu_experts` + `nccl`/`deepep`/`uccl` live | `moe.comm_sms` and `moe.comm_token_chunk` use backend defaults today (`docs/models/matrix.md`). |
| **Specialized attention / SSM kernels** | FA3/FA2 varlen live | Sparse MLA, DeepSeek-V4 sparse attention, and Triton Mamba2 SSD / causal-conv1d kernels can be exposed behind `Mixer` / `AttentionModule` without changing the contract. |
| **Custom vLLM packed weight transport** | Per-tensor HF stream live | Streaming `(hf_name, tensor)` covers all built-in vLLM models cleanly; packed-tensor transport remains an internal optimization behind `WeightExportContract`. |
| **Trainer TP / PP & custom draft-model losses** | Out of scope for 1.x | Trainer parallelism is ZeRO DP + SP + EP; speculative draft models over frozen teachers (`dflash2`) remain custom loaders. |
