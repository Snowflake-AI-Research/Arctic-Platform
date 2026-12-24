# Correctness Code Map

**This checkout registers seven correctness tests, including two reinforcement-learning (RL) comparisons.** `single-step-grads`, `single-step-optimizer`, `checkpoint-resume-loss`, `inference-checkpoint-loss`, `e2e-sft-train-validate`, `rl-weight-sync` and `rl-router-replay` are the registered IDs. The first five tests retain their existing workload identities and prerequisites. The two RL tests require narrowly scoped, opt-in trainer/sampler evidence: actual tensor-send and receiver-write records for weight synchronization, and received routing plus forward/backward router invocations for replay. CLI discovery and help do not import these observers; ordinary training and sampling calls leave them disabled.

Start with [the operator guide](running-tests.md). All paths below are relative to `arctic_platform/correctness/`.

| Area | Responsibility |
| --- | --- |
| `__main__.py`, `api.py` | Operator CLI, external config discovery, selection, and shared Python run interface. |
| `checks/fwd_bwd.py` | `single-step-grads` comparison. |
| `checks/fwd_bwd_step.py`, `checks/optimizer_state.py` | `single-step-optimizer` and optimizer artifact/norm validation. |
| `checks/checkpoint_resume.py` | `checkpoint-resume-loss`: uninterrupted versus resumed training, saved checkpoint identity and restored-state gates. |
| `checks/inference_checkpoint_loss.py` | `inference-checkpoint-loss`: answer-token loss from training and sampling the saved checkpoint, export schema coverage and owned teardown. |
| `checks/e2e_sft_train_validate.py` | `e2e-sft-train-validate`: the same ordered SFT inputs in HF and Arctic Platform; compact reference identity and final training/validation verdicts. |
| `harness/config.py`, `harness/sft.py` | Reviewed specs, placement arms, reproducible synthetic inputs, and configured training data. |
| `harness/runner.py`, `harness/execution.py` | Prepared-reference regression, sequencing, and CLI/report dispatch. |
| `harness/gateway.py` | Supervised training lifecycle, payloads, save/catalog identity helpers, gateway ownership, and cleanup. |
| `harness/cortex.py` | Reviewed fixture admission, training transport contracts, and explicitly requested microbatch packing. |
| `harness/inference.py`, `harness/optimizer.py` | Checkpoint export/decoding, native first-two optimizer capture, tensor-name alignment and complete participation coverage. First-two capture is not required by later-check training. |
| `harness/lora.py` | Upstream PEFT reference adapters, content verification, and correctness-owned local target loading of the same adapter. Hosted shared-adapter loading is not admitted. No deterministic recipes or SAVE0 execution. |
| `harness/storage.py`, `harness/report.py` | Compact reference records, checkpoint ownership, fast scratch containment, and reports. |
| `reference/` | Independent single-GPU reference, one-step AdamW, model features, process determinism, and Qwen4 loading. |
| `onboarding/` | Explicit sizing, calibration, fixture publication, and reference preparation. |
| `selftest/library.py`, `selftest/check_suite.py` | Synthetic CPU coverage in one library, collected by one driver with each section's original fixture boundaries. No bundled real recipe dependencies. |
| `diagnostics/` | Stdlib dispatcher (`__main__`) and its diagnostics: `lm_head_chunking` (altered-workload diagnostic only); `vision_parity` (trainer vs vLLM 0.35.0 vision path: stage 0 preprocessing / prompt ids / M-RoPE, stage 1 per-stage tower outputs, rungs a to g), with `vision_metrics` (rel_l2, cosines, bits_diff_frac, max_abs, nonfinite) and `vision_parity_vllm` (vLLM tower capture by forward wraps, refuses a partial weight load; CUDA in the probe, driven on CPU with native custom ops by `tests/correctness/test_vision_parity_sampler.py`; GPU test `tests/correctness/test_vision_parity_gpu.py`); `vision_ladder` (the rungs' switches: attention pin, position-embedding forms, precision records), `vision_rotary` (the trainer's rotary in fp32 inv_freq, rung g's vLLM rotary), `vision_pos_embed_triton` (a port of vLLM's position-embedding Triton kernel for rung f on CUDA) and `vision_swap` (stage 2: trainer and vLLM encoders swapped into each other's language model, with `vision_swap_vllm` for vLLM's engine). |

**Configs, specs, and compact records are operator inputs, not bundled assets.** Explicit single-config runs accept `--test-spec`; multi-config runs use locally generated matching default specs. Heavyweight scratch and model assets remain under `/data-fast`.

**Checkpoint helpers support the optimizer, resume and inference checks.** Later-check selftests add focused checkpoint identity/restoration, exporter schema/teardown, and SFT trajectory/reference-record controls to the retained baseline; retired debug campaigns are not restored.

**The five non-RL tests retain their correctness-owned capture; the RL tests use opt-in production observers.** The correctness-owned gateway collects participation for the first two comparisons only. Later-only selection does not acquire the first-two BF16 or runtime-capture requirement. An installed target runtime, compatible model assets and check-specific execution prerequisites remain necessary.
