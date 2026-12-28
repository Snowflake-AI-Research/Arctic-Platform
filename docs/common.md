# Shared server infrastructure (`arctic_platform.common`)

Protocol-agnostic GPU backend used by **RL** today and intended for forthcoming
**SFT**: DeepSpeed workers, the Ray server, Ray cluster helpers, loss
registries, and batch utils. RL-specific protocol docs: [`rl.md`](rl.md).
SFT client/API docs will land with the SFT PR.

```
arctic_platform/common/
├── deepspeed_worker.py   # Ray actor: DeepSpeed train / log-prob engines
├── ray_server.py         # In-process Ray server
├── ray_cluster.py        # Ray bootstrap (attach or spawn)
├── server.py             # Minimal ArcticRLServerState base
├── registry.py           # LOSS_FNS / POST_PROCESSORS
├── packing/              # token-budget packer (see packing.md)
└── utils/
    ├── batch.py          # shard, merge, metric aggregation
    ├── server_models.py  # JobConfig, request models
    ├── ray_pg.py         # colocate placement groups
    ├── cuda_ipc.py       # CUDA-IPC weight sync
    ├── debug.py          # determinism, timers, memory
    └── record_replay.py  # optional record/replay harness
```

Prefer `arctic_platform.common.*` imports. Back-compat shims still exist under
`arctic_platform.rl.{ray_server,deepspeed_worker}`.

`packing/` is the token-budget layout library (`pack_microbatch`, `token_shard`,
`window_row_pieces`). The contract is [packing.md](packing.md). It is not wired
into `run_pipeline`. DSS imports `arctic_platform.common.packing` and keeps no
copy. `rl/processors/packing.py` (`pack_sequences`) is a separate on-prem layout
and is unchanged.
`model/implementations/gpu/packing.py` re-exports `IGNORE_INDEX` and
`cu_seqlens_from_position_ids` from this package.

## Ray server

`arctic_platform.common.ray_server` runs in-process: the client creates an
`ArcticRLRayServerState` actor (job creation) and an `ArcticRLRayServer`
wrapper (typed async ops). At least one
of `training_gpus`, `sampling_gpus`, `log_prob_gpus` must be > 0. The server
lazy-imports inference deps only when sampling/log-prob GPUs are requested.

## Job types

Created with `initialize` (`JobConfig.job_type`):

| `job_type` | Engine | When |
|------------|--------|------|
| `training` | DeepSpeed + optimizer | `training_gpus > 0` |
| `sampling` | vLLM + ArcticInference | `sampling_gpus > 0` |
| `log_prob` | DeepSpeed forward-only **or** vLLM | `log_prob_gpus > 0` |

Log-prob backend: DeepSpeed when a DS config is provided for that job; vLLM
when only `vllm_config` is set. Engine choice is also controlled by the client
`log_prob_engine`.

Client create order is `sampling` → `log_prob` → `training` so the training
NCCL rendezvous is last.

**Sequence parallelism is currently supported only by training engines using ZeRO stage 2.** The sequence-parallel degree (`sp_size`) may exceed one for the training job, but a separate `log_prob` or reference job must use `sp_size=1`. Do not reuse the actor's parallelism configuration for the reference engine. `JobConfig` rejects an unsupported reference configuration before creating workers.

**An execution failure in a sequence-parallel model request terminates all training workers.** Cancelling a Ray request does not interrupt a worker blocked inside a distributed collective. The server kills the training actors without restart, retains the original request error, and rejects further training operations. Collective preflight rejections and checkpoint or weight-transfer errors do not kill the actors. Partial gradients from a failed model request cannot be reused: destroy the failed job, create a replacement job from the last completed checkpoint, and obtain a new server proxy for its worker handles. Destroying the old training job clears its cached handles and failure flags; it does not attach the old proxy to the replacement workers.

`checkpoint_path` is **required** for new training jobs (asserted at init and
at save).

## Server ops (`ArcticRLRayServer`)

| Method | Job(s) | Purpose |
|--------|--------|---------|
| `health` | — | Liveness |
| `destroy` | any | Tear down |
| `get_job_status` / `status` | — | Job status / GPU counts + job map |
| `forward_backward` | training | Forward + backward |
| `forward` | training or log_prob | Forward only |
| `step` | training | Optimizer step |
| `save` | training | Checkpoint (`path` body overrides job dir) |
| `load_checkpoint` | training | Restore engine state for resume; returns `global_step` |
| `empty_training_cache` | training | Clear caches |
| `generate` | sampling | Rollouts |
| `log_probs` | log_prob | Reference / old log-probs |
| `weight_sync` | training + sampling | Trainer → sampler sync |
| `weight_norm` | training + sampling | Debug: norm after sync |
| `reset_prefix_cache` | sampling | Prefix cache reset |
| `sleep_inference` / `wake_inference` | sampling | VRAM time-sharing |
| `sleep_training` / `wake_training` | training | Offload / reload |
| `sleep_log_prob` / `wake_log_prob` | log_prob | Sleep / wake |

## DeepSpeed worker

`DeepSpeedWorker` is a single-GPU Ray actor
(`arctic_platform.common.deepspeed_worker`).

**Engine modes**

- **`training`** — full DeepSpeed engine with optimizer (`ds_config` +
  `training_config` + `ds_worker_config`).
- **`log_prob`** — forward-only (`log_prob_config`); no optimizer state.

**Pipeline dispatch** (per `fwd_bwd` call, from `processing.loss_fn`):

```text
loss_fn → run_pipeline (arctic_platform.rl GRPO, …)
```

A forthcoming SFT PR will add an SFT loss path (`sft` / `sft_ce`) on the same
worker; that API is not present in this tree yet.

If `ds_worker_config["zorro_train_enable"]` is true at init, the worker patches
the HF model for ZoRRo Train (see [`rl.md`](rl.md#zorro-train)).

## Config blobs

Forwarded in the `initialize` payload (`JobConfig`):

| Key | Used by | Purpose |
|-----|---------|---------|
| `model_name` | all | HF model id |
| `job_type` | init | `training` / `sampling` / `log_prob` |
| `ds_config` | training, log_prob (DS) | DeepSpeed JSON (micro-batch, ZeRO, bf16, …) |
| `training_config` | training | Optimizer, LR schedule, `training_horizon`, `max_length`, GAS |
| `log_prob_config` | log_prob (DS) | Forward-only DS settings |
| `ds_worker_config` | training / log_prob (DS) | `attn_implementation`, `zorro_train_enable`, checkpointing, … |
| `vllm_config` | sampling / log_prob (vLLM) | vLLM engine config |
| `arctic_inference_config` | sampling / log_prob (vLLM) | ZoRRo Inference, speculative decoding |
| `checkpoint_path` | training | Checkpoint directory |
| `full_determinism`, `seed` | training | Reproducibility |

`training_horizon` is the LR scheduler's total optimizer-step count
(DeepSpeed `total_num_steps`).

`build_model_config()` merges `vllm_config` with ArcticInference signals from
`arctic_inference_config` (e.g. `zorro_inference.enable` → `use_fca=True`).

### Gradient Accumulation Precision

**The shared engine builder adds an FP32 accumulation default only for supported BF16 configurations.** `build_deepspeed_config()` uses the effective precision after configuration overrides; FP16 and FP32 retain DeepSpeed's native accumulation defaults. `DeepSpeedWorker.ds_training_config()` keeps its existing FP32 default for supported BF16, FP16 and FP32 ZeRO configurations. Both entry points set `grad_accum_dtype` to `"fp32"` when the key is missing or `null`, whether the `data_types` block is absent, empty, or carries only other fields. Mixed-precision ZeRO stage 0 and BF16 ZeRO stage 1 with gradient norms disabled and no CPU optimizer offload retain native defaults because DeepSpeed refuses FP32 accumulation. Every other field of a supplied block is kept, and the caller's block is not mutated.

**Set `data_types.grad_accum_dtype` explicitly to select a different accumulation precision.** An explicit value always wins; the FP32 default written out in full is:

```json
{
  "data_types": {
    "grad_accum_dtype": "fp32"
  }
}
```

**BF16 model precision and gradient-accumulation precision are separate choices.** The setting above accumulates gradients in FP32 without changing BF16 model weights. An explicit `"bf16"` accumulation setting is preserved. A caller that initializes DeepSpeed directly, without AP's builder or worker, gets DeepSpeed's own default, which accumulates in the model dtype.

**Regression coverage.** Worker tests cover an absent block, supplied blocks without `grad_accum_dtype` (`null`, `{}`, `{"grad_accum_dtype": null}`, other fields only), and explicit `"bf16"` and `"fp32"` values. Builder and worker tests verify effective precision overrides, the builder's native FP16/FP32 defaults, the worker's retained FP32 default, and preservation of explicit accumulation dtypes. A BF16 linear-layer control with ZeRO stage 2, eight microsteps and gradient accumulation of four requires identical losses and gradient norms for the worker default, an empty supplied block, and explicit FP32. These tests do not claim that BF16 and FP32 accumulation are equivalent or validate large-model convergence.

### GLM-5.3 Sparse Attention

**The GLM-5.3 loader's `attn_implementation` selects automatic or forced sparse attention.** The selection reaches every sparse layer, including with sequence parallelism disabled (SP1):

- `sparse_mla` (default): prefer installed FlashInfer on compatible Hopper inputs, then installed FlashMLA on a supported layout, then reference attention.
- `flashinfer`: require the installed FlashInfer FA3 kernel, Hopper and its supported 512-channel BF16/FP16 layout; raise if unavailable or incompatible.
- `flashmla`: require the installed FlashMLA sparse kernel, Hopper or datacenter Blackwell and its supported layout; raise if unavailable or incompatible.

**Backend execution errors propagate rather than switching kernels.** Device eligibility is checked before layout and package eligibility; CUDA classification and compute capability are cached once per concrete device per process. Compute-capability major 9 means Hopper and major 10 means datacenter Blackwell. Backend execution is logged once per sparse layer. See [the dispatch implementation](../arctic_platform/model/implementations/glm53/context_parallel.py).

### Looped Layers

**`text_config_overrides.layer_loop` runs a block of a model's layers more than once per forward pass.** `{"start": 20, "length": 24, "passes": 2}` runs layers 0 to 43, then layers 20 to 43 again, then the rest. `start` counts the checkpoint's layers from 0. The checkpoint is the stock one; no unrolled copy is uploaded.

**Set the same loop on the trainer and on every sampler.** It goes in the training options (`ds_worker_config` on-prem) and in the sampler's `vllm_config`:

```json
{
  "text_config_overrides": {
    "layer_loop": {"start": 20, "length": 24, "passes": 2}
  }
}
```

- Both engines build the unrolled stack, 88 layers for a 64-layer model here, and number its layers in the order they run.
- Every pass has its own LoRA adapter and its own KV cache or recurrent state. Weight sync, checkpoints and served adapters name adapters by unrolled layer, so an adapter fits only the loop it was trained with.
- A looped sampler accepts an adapter trained without the loop, and applies it to the wrong layers without an error. A sampler without the loop refuses a live sync from a looped trainer, but ignores the extra layers of an adapter it loads from a file.
- The trainer holds the looped weights once. The sampler loads them once per pass.
- Compute, activation memory and cache grow with the number of unrolled layers. Size `max_seq_len` and the batch for the longer stack.

**Only LoRA training is supported.** A loop without a `peft_config` is refused, because full-weight sync sends a shared weight once and would leave the sampler's later passes on the old weights. The supported family is dense Qwen3.5 (`qwen3_5` and `qwen3_5_text` configs, which includes Qwen3.8-27B); others are refused before their weights load.

## Weight Conversion Cache

Converted checkpoints are published as complete directories. Node-local caches use a writer lock; shared caches use global rank 0 as the writer.

Shared-cache launchers should choose a new `DSS_WEIGHT_CONVERSION_ATTEMPT_ID` for every retry. Distributed loading establishes an identity collectively before checkpoint discovery when the launcher does not supply one.

**Distributed weight loading requires every process-group rank.** The Qwen and GLM `load_dcp_from_hf` entry points use the default process group's barriers and distributed checkpoint reader, including for native checkpoints that need no conversion. Call these loaders on every rank, in the same order. A subset of ranks must not use these collective load entry points.

Heartbeats start only after a conversion is selected. Before selection, independent source discovery and model setup are bounded by `DSS_WEIGHT_CONVERSION_TIMEOUT` (default 3600 seconds), not a separate startup deadline. A launcher with a known startup budget may set `DSS_WEIGHT_CONVERSION_WRITER_START_TIMEOUT` explicitly. After observing progress, a waiter fails if the writer stops publishing heartbeats for 120 seconds.

Shared-cache cleanup reclaims workspaces with durable failure records or a confirmed dead owner on the current host. A remote hard-killed writer with no failure record cannot be distinguished from a live writer stalled in filesystem I/O; its workspace is retained. Remove that workspace only after confirming the owning attempt has terminated. Node-local retries reclaim old workspaces while holding their exclusive writer lock.

## Metric aggregation

Workers emit paired metrics `{name}.sum` / `{name}.tokens`:

1. Per-rank microbatches → `combine_metric_microbatches`
2. Across DP ranks on the server → `combine_metric_shards`

Resulting client metric:

```text
metrics["loss"] = Σ(loss.sum) / Σ(loss.tokens)   # global token-mean
```

Empty token count → `0.0`. Same convention for SFT and GRPO losses.

## Colocation

With `colocate=True`:

- Per-node `STRICT_PACK` placement groups (`utils/ray_pg.py`)
- Fractional Ray GPU accounting across training / sampling / log-prob
- vLLM sleep mode enabled; weight sync via NCCL or CUDA-IPC. The CUDA-IPC vs CPU-file strategy (`cuda_ipc` / `low_memory`) is on the training `JobConfig` at `initialize` and reused by every `weight_sync`; a `WeightSyncRequest` may set either field to override one call. `colocate` is server-creation state.

## Environment variables

| Variable | Purpose |
|----------|---------|
| `ARL_WEIGHT_SYNC_PORT` | NCCL weight-sync base port (default `29600`) |
| `MASTER_PORT` | DeepSpeed rendezvous (default `29500`; log-prob DS often `29501`) |
| `ARL_RAY_TEMP_DIR` | Ray temp dir prefix |
| `ARL_RAY_MIN_WORKER_PORT` / `ARL_RAY_MAX_WORKER_PORT` | Ray worker port range |
| `RAY_PORT` / `RAY_DASHBOARD_PORT` | Ray head |
| `ARL_LOG_DP_SHARD_TOKENS` | Debug per-DP token stats |
| `ARCTIC_INFERENCE_ENABLED` | Set when `arctic_inference_config` is present |
| `ARCTIC_EXPERT_CHECKPOINT_SYNC_BYTES` | Bytes written between sync/page-cache eviction operations for AP rank-local expert shards; default `16777216` (16 MiB), `0` syncs only at completion. DeepSpeed owns dense/optimizer-file durability. |
| `ARCTIC_EXPERT_CHECKPOINT_VERIFY` | `1` (default) reads every AP expert tensor back and checks its SHA-256 digest, adding a full shard read per saving rank. `0` skips full digest verification but retains ZIP-offset, tensor metadata, and first/last-byte checks. Only `0` and `1` are accepted. |
| `NCCL_TOPO_FILE` | Stale inherited `/proc/self/fd/*` values are dropped in the worker (avoids OFI topology deadlock) |

## Gotchas

- Concurrent jobs on one host: use distinct `MASTER_PORT` /
  `ARL_WEIGHT_SYNC_PORT`.
- Training-only servers must keep `sampling_gpus=0` unless inference deps
  are installed.
- `checkpoint_path` is mandatory for new training jobs.

## Registry

`arctic_platform.common.registry` holds shared `LOSS_FNS` and
`POST_PROCESSORS`. SFT and RL processors register via decorators;
`resolve_fn()` also accepts dotted import paths.
