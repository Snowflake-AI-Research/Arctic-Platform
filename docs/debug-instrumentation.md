# Opt-In Debug Instrumentation

The `arctic_platform.debug` libraries observe native training initialization, router replay and weight transfer. Native entry points call descriptive `maybe_...` helpers. With their options absent, the helpers leave native arguments, objects, tensor iteration and cleanup behavior unchanged. The separate model-inventory helper reads metadata only when called explicitly.

## Initialization Traces

Set the DeepSpeed configuration option `arctic_platform_zero_initialization_trace` to an object with `request_id` and `output_dir`. The request ID must contain only letters, digits, underscores or hyphens, and the evidence directory must resolve under `/data-fast`. The initialization context removes this private option from the configuration sent to DeepSpeed.

The trace binds the installed ZeRO optimizer's source SHA256, rank, process and allocation events. Its request-scoped observer does not replace `torch.zeros` globally, and it restores the optimizer method after success or failure. A trace is observation, not a capacity guarantee or numerical result.

## Router Replay Traces

Set the DeepSpeed configuration option `arctic_platform_router_replay_trace` to an object with `request_id` and `output_dir`. The request ID must contain 1 to 128 letters, digits, underscores or hyphens, and the evidence directory must resolve under `/data-fast`. The helper consumes this private option before passing configuration to DeepSpeed. The trace observes received routing indices and training calls; it does not replace native routing or establish numerical parity by itself.

## Weight Transfer Observation

Set `ARCTIC_INFERENCE_WEIGHT_SYNC_VERIFY=1` in the training worker's environment to record exact SHA256 manifests of the tensors passed to its existing `WeightSender.send`. The observer hashes bounded chunks of logical tensor bytes before and after the single native send and reports a mutation if those bytes change. It also hashes and rechecks the source files of the selected sender and export method.

The send result gains `sent_manifest`, `trainer_parameters` and `evidence_sources`. No extra send, receiver replay, sampler replacement or collective is introduced. This sender-only evidence does not prove receiver correctness. Enabled observation rejects ZeRO-3 post-gather views and expert-parallel parameter holdings because a single sender cannot prove their complete inventory. Hashing adds overhead and is intended for diagnosis, not ordinary training.

The native broadcast path has a separate receiver observer. The DeepSpeed option `arctic_platform_weight_sync_verify=true` enables verification in a dedicated trainer process and is removed before DeepSpeed sees the configuration. An explicit false option does not clear an already enabled environment variable. This training option does not automatically configure a native sampler.

For ordinary native callers, explicitly set `sampling.vllm.extra_env["ARCTIC_INFERENCE_WEIGHT_SYNC_VERIFY"] = "1"` to enable receiver verification in inference workers and their vLLM children. The correctness harness does this through [`maybe_configure_broadcast_sampling`](../arctic_platform/debug/weight_sync.py) when its gateway is called with `weight_sync_verification=True`; that helper is not automatic native sampler wiring.

Set `ARCTIC_PLATFORM_WEIGHT_SYNC_SHADOW_MAX_BYTES` to a positive integer byte limit to bound resident private backing storage used by receiver shadow replay; the default is 1,073,741,824 bytes (1 GiB). Native callers can set this variable explicitly in `sampling.vllm.extra_env`. Only the correctness harness's sampler-configuration helper reconciles the calling process's limit with `sampling.vllm.extra_env`, propagating a configured limit and rejecting conflicting values. This is not a cross-process check of independently configured trainers and samplers. Receiver observation replays supported writes into private storage and compares their bytes; it does not perform another network transfer. This path allocates shadow storage, unlike the read-only model-inventory helper below. Quantized receiver observation supports only the native FP8 in-place updater. CPU controls do not establish deployed receiver or GPU correctness.

## Native Inference Startup

Inference startup uses the existing native error handler, not a separate debug producer or warmup observer. The plugin installs the native handler before version and platform checks. `InferenceWorker` creates an attempt-local directory, sets the internal `ARCTIC_ENGINE_STARTUP_ERROR_DIR` for child error records, appends the earliest recorded root cause to a generic startup error, and clears the environment variable and directory after each attempt. Do not configure this internal directory manually.

`ARCTIC_VLLM_ENGINE_STARTUP_ATTEMPTS` controls the maximum startup attempts (default 5). `ARCTIC_VLLM_ENGINE_STARTUP_RETRY_BASE_S` controls retry backoff (default 1.0 seconds). Retries apply only to address-in-use failures; semi-persistent startup uses its own retry handling. These are native runtime controls, not opt-ins for experiment-specific startup or warmup instrumentation.

## Native Model Inventory

Call [`observe_native_model_inventory`](../arctic_platform/debug/initialization_memory.py) with an existing PyTorch module to inspect its registered parameters, buffers, module aliases and backing-storage metadata. The helper does not load a checkpoint, allocate model tensors or run distributed collectives. PyTorch imports are deferred until the helper is called.

The returned inventory distinguishes logical tensor bytes from backing-storage bytes. Distributed tensor (DTensor) entries retain the global shape, actual device-mesh identity, membership contents and placement, and rank-local tensor metadata; meta tensors have no backing-storage entry. Membership is read once per DTensor entry, and transient membership views are not retained or assigned identities. Storage identities and object identities are process-local, not identifiers for comparison across workers.

For before/after snapshots, pass the same `retained_objects` list to both calls and keep the list alive through the intervening operation. Retaining the objects prevents Python from reusing their identities. An optional flat `checkpoint_destinations` dictionary joins detached destination views to the storage ledger; the dictionary does not prove that every checkpoint tensor has a destination.

The result always reports `snapshot_only=True`, `capacity_admitted=False` and `runtime_admitted=False`. The inventory does not estimate initialization peaks, authorize an allocation or replace native model construction and checkpoint loading.

## Dependency Boundaries

Native training, inference and checkpoint loading remain responsible for their own behavior. These observers do not supply replacement workers, sampler pools, transfer schedules or model loaders. Correctness-harness participation capture and reduced-fixture admission belong to the correctness package, not production debug modules. Unsupported native capabilities must remain explicit prerequisites.

## Validation

CPU controls check disabled imports, native argument/result identity, source hashes, trace restoration and read-only model/storage metadata. They do not establish GPU kernel, distributed execution, receiver deployment or large-model capacity correctness.
