# Cortex-training as an Arctic-Platform backend

Run SkyRL RL recipes against Cortex-training GPUs without changing SkyRL. The
driver is CPU-only; every GPU op (training fwd/bwd/step, sampling generate,
weight-sync) is dispatched to Cortex sub-jobs over SnowAPI.

## Install

```bash
pip install "arctic-platform[cortex]"
```

The `[cortex]` extra is the client-only install from
[#75](https://github.com/Snowflake-AI-Research/Arctic-Platform/pull/75): it
skips DeepSpeed, `transformers`, Ray and vLLM.

## Supported training regime

Cortex sub-jobs expose training + sampling + weight-sync. Policy log-probs
use the training `forward` operation. There is no reference forward, no
disk-shared weight reload, and no colocation lifecycle. That constrains what
runs correctly here:

* **`fwd_no_grad` returns the server logprobs in the caller's columns.**
  A non-ZoRRo response is full width `[B, S]`, and column `t` is the log
  probability of token `t + 1`, the same predict-next frame as the on-prem
  forward. SkyRL shifts that onto the token itself. Rows are left-aligned on
  the way out, because the packer rejects leading padding, and the response
  is scattered back onto the caller's columns. Padding comes back as `0`.
  The last real column is the roll-wrap value, and the loss mask there is 0.
  A ZoRRo response stays in the client layout and scores each response token
  itself, with `0` on the prompt columns. The logprobs come back under
  `batch["logprobs"]` and `batch["log_probs"]`. A width other than the
  caller's `attention_mask` raises.
* **Log-prob calls keep arrival order.** `to_cortex_fwd_payload` stamps
  `balance_batch` false and does not send `prompt_group_ids`.
* **Non-ZoRRo clipping needs a declared frame.** `meta["loss_frame"]` says
  where the request's per-token tensors sit. `predict_next` sends them as they
  are. `token_aligned` (SkyRL's aligned forward) moves `loss_mask`,
  `advantages` and `old_log_probs` one column left together, so each stays on
  the logit that scores its token, and each must span the full width of
  `input_ids`. With a declared frame, `old_log_probs` is sent as
  `old_log_probs_shifted`. With no declared frame the request drops them and
  the server re-derives π_old from the live forward, because the frame cannot
  be guessed here. The SkyRL shim declares `token_aligned` when a request
  declares none, so SkyRL's own old log-probs reach the server. That needs the Snowflake SkyRL fork (commit `46403111` or later; `e8d3ad63` moves them onto the token) which sends them on the token; upstream `skyrl-v0.3.0` sends them predict-next (see the SkyRL Cortex README). An explicit `old_log_probs_shifted` argument wins.
* **ZoRRo training sends that snapshot.** `fwd_bwd` places it on
  `context.old_log_probs_shifted`, in the caller's columns and unshifted,
  because ZoRRo log-probs sit on the response token they score. A ZoRRo
  request that declares `loss_frame="predict_next"` is refused at the client.
  There is
  still no reference forward, so a multi-epoch update against a frozen
  policy is not available.
* **No KL-to-reference.** There are no reference log-probs to build the term
  from, so `use_kl_loss` / `use_kl_in_reward` must be off. Asking for them
  raises from `_CortexClientShim.fwd_no_grad` rather than substituting zeros,
  which would reduce the KL to a function of the current policy alone.
* **Weight sync via NCCL only.** `save_weights` (SkyRL's disk-based reload)
  raises; use `sync_weights()` or `save_checkpoint()`.
* **`wake_*` / `sleep_*` are no-ops.** Cortex sub-jobs are always awake; the
  transport short-circuits these ops.

## Operational limits

### Router-replay Wire Contract

**Replay coordination belongs to DSSST1 frame metadata, not the model batch.** For both `forward` and `forward-backward`, serialize `router_replay` next to `response_options` in the frame metadata. Keep tensor inputs and per-row `rr_sample_ids`, `rr_replay_meta` and `rr_discard` in the model payload. Chunk envelopes wrap that completed frame without changing its metadata.

```python
frame = wire.dumps(
    batch,
    metadata=dict(
        response_options=dict(format="dssst1", delivery="chunked"),
        router_replay=dict(sampling_job_id="zone-sampling-id", identity_version=1),
    ),
)
```

**The transport translates public sampler IDs using successful bootstrap responses.** `bootstrap-router-replay` accepts public source and target sub-job IDs and returns `sampling_job_id`. The transport caches that zone sampler ID under the pair `(public_training_id, public_sampling_id)`. For subsequent `forward` and `forward-backward` requests, only that matching pair is translated; other pairs, other operations and the caller's original request remain unchanged. A request without a cached mapping retains its supplied ID rather than guessing another sampler.

**The consuming zone implements this contract.** Its [metadata reader](https://github.com/snowflake-eng/dss-platform/blob/c4e35f9403972f66404e1dc2ca6bb535fea1d92e/dss/ray_dss/zones/api_v0.py#L995) extracts `router_replay.sampling_job_id`; its [forward/backward handler](https://github.com/snowflake-eng/dss-platform/blob/c4e35f9403972f66404e1dc2ca6bb535fea1d92e/dss/ray_dss/zones/api_v0.py#L2529) resolves the zone pair from that metadata, and its [bootstrap response](https://github.com/snowflake-eng/dss-platform/blob/c4e35f9403972f66404e1dc2ca6bb535fea1d92e/dss/ray_dss/zones/api_v0.py#L3343) returns the sampler ID. `tests/client/test_cortex_sampler_identity.py` decodes transmitted single and multi-chunk frames after bootstrap and checks the zone-visible sampler ID. `tests/client/test_cortex_forward.py` verifies frame metadata, per-row replay fields and input immutability.

### Resource And Delivery Limits

* **8 GPUs per account.** The GSM8K recipe asks for 4 training + 4 sampling,
  which is exactly the cap, so two runs cannot coexist.
* **A response is capped at 128 MiB.** `post=["compute_logprobs"]` returns a
  logprob and an entropy per token, ~18 B/token, so a step is limited to
  roughly 4900 sequences. The recipe preflights this.
* **Large responses are not reliably delivered well below that cap.** At
  ~108 MiB per response the first transfer succeeds and the second fails with
  `Connection lost: SSL shutdown timed out`, surfacing as a `WireError` about a
  truncated DSSST1 payload: the chunk set is left incomplete and decoded
  anyway. Reproduced twice at `TRAIN_BSZ=1024`, which is why the GSM8K recipe
  ships a smaller default. Tracked as
  [#99](https://github.com/Snowflake-AI-Research/Arctic-Platform/issues/99).
* **A job holds its GPUs until it is cancelled or the server reclaims it.**
  SkyRL never calls `shutdown()`, so the Cortex entrypoint cancels the jobs its
  driver created when the driver exits: on completion, on an exception, on
  Ctrl-C, and on SIGTERM, including during the placement wait. A driver killed
  outright (`kill -9`, OOM, a lost pod) cannot cancel anything. The server
  reclaims that job once it has been idle for `backend.idle_timeout_seconds`,
  30 minutes by default. `list_jobs_request()` / `cancel_job_request()` sent
  through `CortexTransport.call()` release it sooner.
* **Holding a job across a long placement wait.** `ArcticClient(config,
  wait=False)` returns once the job is requested; `wait_until_ready()` blocks
  until it runs. The caller holds the client for the whole wait, so a `with`
  block or `try`/`finally` around both cancels the job however the wait ends.

## What's provided

* **Unified client** —
  [`arctic_platform.client.ArcticRLClient`](../arctic_platform/client/rl.py)
  routes to `CortexTransport` whenever `backend` is a `CortexConfig`.
  `CortexConfig` is a `pydantic-settings` model, so it hydrates from
  `ARCTIC_CORTEX_*` env vars — explicit constructor and YAML values always win.
* **SkyRL entrypoint** —
  [`arctic_platform.integrations.skyrl.entrypoint`](../arctic_platform/integrations/skyrl/entrypoint.py),
  named by the recipe as `trainer.override_entrypoint`. SkyRL's own Arctic
  entrypoint is pinned to the legacy `arctic_platform.rl` client factory, so
  this module swaps that one name for a Cortex client built on
  `arctic_platform.client` and leaves the legacy package untouched. Choosing
  the entrypoint is what chooses Cortex; no environment variable decides it.
* **Client shim** —
  [`arctic_platform.integrations._cortex_dispatch`](../arctic_platform/integrations/_cortex_dispatch.py)
  presents the client surface SkyRL expects over `AsyncArcticRLClient`.
* **Payload lowering** —
  [`arctic_platform.integrations._cortex_shared`](../arctic_platform/integrations/_cortex_shared.py)
  reshapes SkyRL's batch into Cortex's wire format and left-aligns each row,
  which the server's microbatch packer requires.
* **SkyRL driver shim** —
  [`arctic_platform.integrations.skyrl`](../arctic_platform/integrations/skyrl/__init__.py)
  provides `install_cortex_driver_shims()` to patch out SkyRL's
  `peer_access_supported` probe (hangs a CPU-only driver). Invoked
  automatically by `python -m arctic_platform.integrations.skyrl`.
* **Recipe** —
  [`recipes/rl/skyrl/simple_gsm8k_cortex/`](../recipes/rl/skyrl/simple_gsm8k_cortex/README.md),
  SkyRL GRPO on GSM8K, with a measured reference curve.
* **TRL recipe** —
  [`recipes/rl/trl/gsm8k_cortex/`](../recipes/rl/trl/gsm8k_cortex/README.md),
  TRL `AsyncGRPOTrainer` on GSM8K. The driver is CPU-only and ZoRRo is off.
  Trainer-π_old issues a real `/forward`. Logged `kl` is the per-step Schulman
  approximation. The pre-upstream-TRL 250-step reference run averaged `5.9e-4`
  for its first 20 steps and `1.8e-2` for its last 20; revalidate those values
  after changing the pinned TRL version.

## Env vars

Every field of `CortexConfig` reads from `ARCTIC_CORTEX_<FIELD>` via
`pydantic-settings`; the table is that mapping, not a separate contract. No
variable selects the backend — the caller does, and for SkyRL that is which
entrypoint the recipe names.

| Env var | Default | Description |
|---|---|---|
| `ARCTIC_CORTEX_HOST` | *(required for PAT auth)* | Snowflake host, e.g. `<account>.<region>.snowflakecomputing.com`. |
| `ARCTIC_CORTEX_BASE_URL` | *(optional)* | Direct/mock GS URL for dev; bypasses PAT auth (mutually exclusive with `_HOST`). |
| `ARCTIC_CORTEX_PAT` | *(required for PAT auth)* | Snowflake Programmatic Access Token. |
| `ARCTIC_CORTEX_DATABASE` | *(required for PAT auth)* | Snowflake database. |
| `ARCTIC_CORTEX_SCHEMA` | *(required for PAT auth)* | Snowflake schema. |
| `ARCTIC_CORTEX_ENDPOINT` | `cortex-training` | SnowAPI endpoint name. |
