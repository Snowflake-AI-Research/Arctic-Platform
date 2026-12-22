---
name: onboard-model
description: Onboard a new first-party model architecture from a Hugging Face link directly into Arctic Platform using the shared model contract (builtin/<family>), 18-tier conformance CLI, GPU DeepSpeed + vLLM RL loop tests, and real-weights H200 verification.
---

# Onboard a First-Party Model Architecture (`builtin/<family>`)

Use this skill when given a Hugging Face model URL or repo ID (e.g. `meta-models/Muse-Glimmer-30B`) to produce a
verified, draft-PR-ready first-party implementation inside `Arctic-Platform` without creating a separate plugin package.

Read `docs/model-plugins/spec.md` and `docs/model-plugins/first-party-onboarding.md` first. Use
`arctic_platform/model/implementations/muse_glimmer/` as the canonical dense/VLM in-tree template (and
`examples/model_plugins/olmoe/` or `examples/model_plugins/gpt_oss/` for MoE / custom-attention patterns).

## Step 1: Inspect the Hugging Face Model & Upstream Support

1. Inspect the checkpoint metadata without downloading full weights yet:
   - Read `config.json` (`model_type`, `text_config`, `vision_config`, `architectures`, `layer_types`, head counts,
     `sliding_window`, `rope_parameters`, `tie_word_embeddings`, output scaling/softcapping, quantization).
   - Read `model.safetensors.index.json` to map exact tensor prefixes (`model.layers.*` vs
     `model.language_model.layers.*` vs `backbone.layers.*`), non-layer weights, and pass-through towers (vision,
     audio, MTP).
   - Read `chat_template.jinja` and `tokenizer_config.json` for reasoning effort levels, tool-call format, and special
     tokens.
2. Check pinned `transformers` and `vllm` in the repo environment (`pyproject.toml`):
   - Confirm whether `transformers` provides the config & reference model class (`modeling_<family>.py`).
   - Confirm whether `vllm` provides the built-in architecture class (`ModelRegistry.get_supported_archs()`),
     reasoning parser (`ReasoningParserManager.list_registered()`), and tool parser (`ToolParserManager.list_registered()`).
   - If vLLM already serves the architecture, you need **zero vLLM model code** — just set
     `[sampler] vllm_architecture = "..."` and ensure `convert_layer_to_hf` emits exact HF checkpoint names.

## Step 2: Implement the In-Tree 1P Contract Model

Create `arctic_platform/model/implementations/<family>/` (no `pyproject.toml`, no separate wheel):

1. `manifest.toml` (single source of truth for training, serving chat config, and multimodal placeholders):
   - Set `name = "builtin/<family>"`, `contract = "1.1"`, `hf_model_types = [...]` (`runtime_release` is omitted for
     in-tree `builtin/*` models).
   - Map every `layer_types` kind to `"platform:attention"`, `"plugin"`, or `"none"`.
   - Set `[capabilities]` (`training`, `sampling`, `packing`, `sequence_parallel`, `expert_parallel`, `router_replay`,
     and `peft = true` whenever LoRA target linears are marked).
   - Set `[checkpoint] layer_pattern` and `passthrough` regexes for any non-trained towers (e.g. vision, MTP).
   - Set `[sampler]` (`vllm_architecture`, optional `vllm_architectures` for extra aliases, `tensor_parallel`,
     `prefix_caching`, `reasoning_parser`, `tool_call_parser`, `thinking_optional`, `[sampler.reasoning_efforts]`) —
     `arctic_platform/inference/server/chat.py` auto-derives `CHAT_MODELS` from this table with zero torch import.
   - If multimodal, add `[media]` (`image_token_id_field`, `video_token_id_field`, `spatial_merge_size_field`) —
     `arctic_platform/inference/server/media_prompts.py` auto-derives `_placeholder_ids` from this table.
   - Add recommended `[profiles.h200-training-full]`.
2. `modeling.py` (~150–250 lines of plain single-GPU PyTorch, **no `torch.distributed`**):
   - Subclass `AttentionModule` for standard/sliding/GQA attention (gets FlashAttention-3 varlen + Ulysses SP with
     KV-head replication automatically via `head_parallel(..., replicate_smaller_heads=True)`).
   - Implement typed protocols from `arctic_platform.model_plugin`: `CausalLM`, `LinearLogitTransform`
     (`ap_logit_scale`, `ap_logit_softcap` for automatic vocab-tiled CUDA CE) or `ComputesLogits`,
     `InitializesBuffers` (`ap_init_buffers` for non-checkpointed RoPE `inv_freq`), optional `VisionEncoder` /
     `inputs_embeds` for Day-1 VLM training, and for MoE `RoutedModule` + `StackedMoEModule` calling
     `grouped_swiglu_experts` (`torch._grouped_mm`) inside `experts_core`.
   - Mark LoRA-eligible linear modules (`mark(proj, lora_target=True)`), fp32-only modules/buffers
     (`mark(self, dtype="fp32")`), or non-synced trainer state (`skip_weight_sync`).
   - Ensure decoder layer `i` lives under `model.layers.<i>.*` and `forward(input_ids, position_ids, *, cu_seqlens)`
     returns final hidden states `[1, T_local, D]`.
3. `weights.py` (only if HF checkpoint names differ from `model.layers.<i>.*`, e.g. `model.language_model.*` or
   per-expert keys): implement exact inverses `convert_layer_to_hf` and `convert_layer_to_prime`.
4. `reference.py`: independent oracle loading weights into Hugging Face's stock `modeling_<family>` with
   `attn_implementation="eager"`.
5. `__init__.py`: construct `PLUGIN = register_builtin(ModelPlugin(...))` (`parallelism` can be omitted — the platform
   auto-infers `ParallelismInfo` on `meta` via `infer_parallelism()`), and import `<family>` in
   `arctic_platform/model/implementations/builtin_contracts.py`.
6. `conformance.toml`: tiny fixture covering every layer/MLP type, with `sequence_lengths` crossing every shard
   boundary for `sp_sizes` (include `sp_size > num_key_value_heads` if testing KV-head replication).

## Step 3: Iterate Against the 18-Tier Conformance CLI (Closed Agent Loop)

Run all CPU tiers with `--json` for structured failure attribution (`location`, `detail`, `hint`):

```bash
python -m arctic_platform.model_plugin.conformance   --plugin arctic_platform.model.implementations.<family>:PLUGIN   --spec arctic_platform/model/implementations/<family>/conformance.toml   --json
```

Iterate until **every CPU tier passes** (`static`, `reference_parity`, `packing`, `logprob_chunking`,
`activation_checkpointing`, `meta_build`, `dtype_marks`, `checkpoint_and_sync`, `rl_step`, `production_adapter`,
`peft_lora`, `sp*`, `ep*`).

Then point `--weights` at the real Hugging Face directory (meta-device check — runs on CPU even for 100B+ models) and
verify all tensor names, shapes, pass-through rules, and `trust_remote_code=False` tokenizer:

```bash
python -m arctic_platform.model_plugin.conformance   --plugin arctic_platform.model.implementations.<family>:PLUGIN   --spec arctic_platform/model/implementations/<family>/conformance.toml   --weights /path/to/real-hf-checkpoint   --tier weights_directory
```

## Step 4: Wire Repo Tests & Static Checks

Because `chat.py` and `media_prompts.py` auto-derive from `builtin_manifests()`, **no manual edits to `chat.py` or
`media_prompts.py` are needed**. Complete the test coverage:

1. Add the architecture(s) to `LOADER_ARCHITECTURES["model_contract"]` and `TEMPLATE_EFFORTS` in
   `tests/inference/streaming/test_chat_models.py`, and add `modeling.py` to `.pre-commit-config.yaml`'s mypy
   interfaces hook.
2. Add `tests/model_plugin/test_<family>.py` covering:
   - CPU conformance (including `production_adapter`, `peft_lora`, SP/EP),
   - `dense_model_spec` / `build_model(ModelSpec)` resolving `"model_contract"` (full-param + LoRA + `inputs_embeds`),
   - GPU DeepSpeed ZeRO-1, ZeRO-3, `production_sp_grpo`, and vLLM RL loop.
3. Add an opt-in real-checkpoint serving/multimodal test `tests/inference/streaming/test_gpu_<family>.py` gated on
   `ARCTIC_RUN_GPU_TESTS=1` (following `test_gpu_muse_glimmer.py`).

## Step 5: GPU & Real-Weights Verification (on H200 Node)

1. Run full 18-tier GPU + vLLM conformance (`--device cuda --vllm`):
   ```bash
   python -m arctic_platform.model_plugin.conformance      --plugin arctic_platform.model.implementations.<family>:PLUGIN      --spec arctic_platform/model/implementations/<family>/conformance.toml      --device cuda --vllm
   ```
   This verifies `meta_build` BF16 allocation budget, `bf16_flash_parity`, `rl_training`, `rl_training_zero3`,
   `production_sp_grpo` (with odd unaligned lengths), and `sampler_parity` (vLLM GRPO + live weight sync).
2. Run pytest on `tests/model_plugin/test_<family>.py`, `tests/common/test_option_registry*.py`,
   `tests/model/test_option_profiles.py`, and `tests/inference/streaming/test_chat_models.py`.
3. Run a **real-weights H200 validation**:
   - Run `ARCTIC_RUN_GPU_TESTS=1 ARCTIC_TEST_MODEL_PATH=/path/to/ckpt pytest tests/inference/streaming/test_gpu_<family>.py`.
   - Benchmark real weights through `dense_model_spec` → `build_model` → `run_sequence_parallel_grpo` (ZeRO-2 / ZeRO-3
     + LoRA), verify trainer vs vLLM log-prob parity, and verify streaming `save_hf_checkpoint` export with `--weights`.

## Step 6: Open Draft PR

Include in the PR body:
- Exact conformance summary (CPU, `--weights`, `--device cuda --vllm`),
- Real-weights parity (`mean`/`median`/`max` log-prob diff), full-param & LoRA step time / tok/s / peak VRAM, and
  streaming export verification,
- Any Day-1 follow-ups explicitly noted.
