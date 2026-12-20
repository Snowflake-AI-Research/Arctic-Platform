---
name: onboard-model
description: Onboard a new first-party model architecture from a Hugging Face link directly into Arctic Platform using the shared model contract (builtin/<family>), 14-tier conformance CLI, GPU DeepSpeed + vLLM RL loop tests, and real-weights H200 verification.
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

1. `manifest.toml`:
   - Set `name = "builtin/<family>"`, `contract = "1.1"`, `hf_model_types = [...]`.
   - Map every `layer_types` kind to `"platform:attention"`, `"plugin"`, or `"none"`.
   - Set `[checkpoint] layer_pattern` and `passthrough` regexes for any non-trained towers (e.g. vision, MTP).
   - Set `[sampler]` (`vllm_architecture`, `tensor_parallel`, `prefix_caching`, `reasoning_parser`, `tool_call_parser`,
     `thinking_optional`, `[sampler.reasoning_efforts]`) and recommended `[profiles.h200-training-full]`.
2. `modeling.py` (~150–250 lines of plain single-GPU PyTorch, **no `torch.distributed`**):
   - Subclass `AttentionModule` for standard/sliding/GQA attention (gets FlashAttention-3 varlen + Ulysses SP with
     KV-head replication automatically).
   - Implement typed protocols from `arctic_platform.model_plugin`: `CausalLM`, optional `ComputesLogits` (output
     scaling / softcapping), `InitializesBuffers` (`ap_init_buffers` for non-checkpointed RoPE `inv_freq`), and for MoE
     `RoutedModule` + `StackedMoEModule` (`choose_experts`).
   - Mark any fp32-only modules/buffers (`mark(self, dtype="fp32")`) or non-synced trainer state (`skip_weight_sync`).
   - Ensure decoder layer `i` lives under `model.layers.<i>.*` and `forward(input_ids, position_ids, *, cu_seqlens)`
     returns final hidden states `[1, T_local, D]`.
3. `weights.py` (only if HF checkpoint names differ from `model.layers.<i>.*`, e.g. `model.language_model.*` or
   per-expert keys): implement exact inverses `convert_layer_to_hf` and `convert_layer_to_prime`.
4. `reference.py`: independent oracle loading weights into Hugging Face's stock `modeling_<family>` with
   `attn_implementation="eager"`.
5. `__init__.py`: construct `PLUGIN = register_builtin(ModelPlugin(...))`, and import `<family>` in
   `arctic_platform/model/implementations/builtin_contracts.py`.
6. `conformance.toml`: tiny fixture covering every layer/MLP type, with `sequence_lengths` crossing every shard
   boundary for `sp_sizes` (include `sp_size > num_key_value_heads` if testing KV-head replication).

## Step 3: Iterate Against the Conformance CLI (Closed Agent Loop)

Run all CPU tiers with `--json` for structured failure attribution (`location`, `detail`, `hint`):

```bash
python -m arctic_platform.model_plugin.conformance   --plugin arctic_platform.model.implementations.<family>:PLUGIN   --spec arctic_platform/model/implementations/<family>/conformance.toml   --json
```

Iterate until **every CPU tier passes** (`static`, `reference_parity`, `packing`, `logprob_chunking`,
`activation_checkpointing`, `meta_build`, `dtype_marks`, `checkpoint_and_sync`, `rl_step`, `sp*`, `ep*`).

Then download or point `--weights` at the real Hugging Face directory (meta-device check — runs on CPU even for 100B+
models) and verify all tensor names, shapes, pass-through rules, and `trust_remote_code=False` tokenizer:

```bash
python -m arctic_platform.model_plugin.conformance   --plugin arctic_platform.model.implementations.<family>:PLUGIN   --spec arctic_platform/model/implementations/<family>/conformance.toml   --weights /path/to/real-hf-checkpoint   --tier weights_directory
```

## Step 4: Wire Inference Chat / Media & Repo Tests

1. Add the vLLM architecture(s) to `CHAT_MODELS` in `arctic_platform/inference/server/chat.py` (with verified
   `reasoning_parser`, `tool_call_parser`, `reasoning_efforts`, and `thinking_optional`).
2. If multimodal, register placeholder token IDs in `arctic_platform/inference/server/media_prompts.py` (and a
   `MediaSpec` in `arctic_platform/common/packing/media_spec.py` when multimodal training is enabled).
3. Add the architecture(s) to `LOADER_ARCHITECTURES["model_contract"]` and `TEMPLATE_EFFORTS` in
   `tests/inference/streaming/test_chat_models.py`, and add `modeling.py` to `.pre-commit-config.yaml`'s mypy
   interfaces hook.
4. Add `tests/model_plugin/test_<family>.py` covering:
   - CPU conformance (including SP/EP),
   - `build_model(ModelSpec)` resolving `"model_contract"` and round-tripping pass-through tensors,
   - GPU DeepSpeed ZeRO-1 & ZeRO-3 multi-GPU training (`conformance.check_rl_training`),
   - 3-step vLLM RL loop (`sample → log-prob parity → GRPO step → live weight sync → prefix-cache reset`).

## Step 5: GPU & Real-Weights Verification (on H200 Node)

1. Run GPU conformance (`--device cuda`):
   ```bash
   python -m arctic_platform.model_plugin.conformance      --plugin arctic_platform.model.implementations.<family>:PLUGIN      --spec arctic_platform/model/implementations/<family>/conformance.toml      --device cuda
   ```
2. Run pytest on `tests/model_plugin/test_<family>.py`, `tests/common/test_option_registry*.py`,
   `tests/model/test_option_profiles.py`, and `tests/inference/streaming/test_chat_models.py`.
3. Run a **real-weights H200 validation**:
   - Serve the real checkpoint in vLLM (verify text, chat/reasoning, and multimodal if VLM) and capture sampler
     log-probs.
   - Load the real checkpoint via `load_sharded_hf_checkpoint` under DeepSpeed ZeRO-3 (or EP for MoE) + SP + FA3 +
     activation checkpointing.
   - Verify trainer vs vLLM log-prob parity on the real weights, run 3 training steps verifying loss decreases and
     bounded VRAM, export a full sharded HF checkpoint preserving pass-through tensors + plugin stamp, and verify
     `--weights <exported_dir>` passes.

## Step 6: Open Draft PR

Include in the PR body:
- Exact conformance summary (CPU, `--weights`, `--device cuda`),
- vLLM 3-step RL loop + real-weights parity (`mean`/`median`/`max` log-prob diff), step time, peak VRAM, and export
  verification,
- Any Day-1 follow-ups (e.g. LoRA, vision-tower training, DeepEP/SonicMoE) explicitly noted.
