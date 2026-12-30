# prime-rl on Snowflake Cortex

Train and serve a [PrimeIntellect prime-rl](https://github.com/PrimeIntellect-ai/prime-rl)
RL run on Snowflake Cortex, with **no fork of prime-rl**. This is the prime-rl analogue of
the `verl` adapter: prime-rl is user-supplied and version-pinned by the launcher, and this
package drives it from the outside.

prime-rl has no in-process plugin hook, so this is a **launcher**, not a registered backend.
`rl.py` reuses an unmodified prime-rl install — its `orchestrator` and `env-server` run as
subprocesses exactly as under prime-rl's own `rl` entrypoint — while the Cortex **worker**
(`worker.py`) stands in for both the trainer and the vLLM-shaped inference server: it serves
`/inference/v1/generate` + `/v1/chat/completions` + the admin routes to the orchestrator, and
on the training side it runs one forward-backward + optimizer step + weight sync per policy
version on the Cortex **training** sub-job, generating rollouts on the Cortex **sampling**
sub-job. Everything crosses the wire through `arctic_platform.client`.

## Install

```bash
# 1. The integration (this package) + Cortex client stack.
pip install "arctic-platform[prime-rl]"

# 2. prime-rl, user-supplied and pinned (brings its own verifiers / renderers / configs).
#    Follow prime-rl's install for its torch/vLLM closure; the pin below is what this
#    integration targets:
PRIME_RL=84e94bf05c29d73e293341b24f6eda2b15bbc900   # v0.9.1.dev234
pip install "prime-rl @ git+https://github.com/PrimeIntellect-ai/prime-rl@${PRIME_RL}"
```

`prime-rl` and its `verifiers` runtime are **not** dependencies of the `[prime-rl]` extra
(the same contract `[verl]` uses for verl): prime-rl's dependency closure — `prime-rl-configs`,
`verifiers`, `renderers`, `prime-pydantic-config`, and the torch/vLLM indexes — is wired by
prime-rl's own `[tool.uv.sources]`/workspace, which does not travel with a plain dependency
pin, so install prime-rl from its repo rather than relying on this extra to pull it.

Pins this integration targets:

| component | pin | source |
|---|---|---|
| prime-rl | `84e94bf05c` (v0.9.1.dev234) | `PrimeIntellect-ai/prime-rl` |
| verifiers | `da75527ca` (brought by prime-rl) | `PrimeIntellect-ai/verifiers` |

The reused prime-rl surface (`entrypoints.rl` config plumbing, `transports.batch.MicroBatch`,
`transports.weights.base` markers, `utils.pathing`) is internal to prime-rl; bump the pin
deliberately and re-run the dry run below after any bump.

The launcher also runs prime-rl versions with **per-sample rollout batches**: a
`prime_rl.transport` package (`TrainingBatch` of `TrainingSample`), per-env
`[[orchestrator.train.env]]` blocks, list `base_url`s, the `custom` loss and
`trainer.ref_kl.adv_clip`. `_prime_rl.py` detects the version and adapts to it. On such a
version:

- the orchestrator runs as `python -m prime_rl.orchestrator.orchestrator` and starts its env
  servers itself;
- the worker reads `rollouts/step_N/train_rollouts.bin` (the filesystem transport, which the
  launcher selects when the config picks none) and commits each policy with
  `broadcasts/step_N/STABLE` after syncing it to the sampler;
- `ipo` (with `ipo_threshold` and `kl_tau`) is the rl loss; there is no `cispo`;
- the orchestrator resumes from `ckpt.resume_step`, and saves a step as two files
  (`progress.pt`, `train_source.pt`). `[cortex.resume]` needs a version that marks a complete
  step checkpoint (`prime_rl.orchestrator.ckpt.DONE_MARKER`); on one without it resume is
  rejected (checkpoints still save).

`examples/qwen3.6-35b-a3b/math-logic-mopd-router-replay.toml` targets such a version. The other
examples target the pin.

The launcher host needs no GPU, but at this pin it needs a Linux install of prime-rl: two of
prime-rl's own import paths, which the unmodified orchestrator takes, are Linux/CUDA-only. The
`opd` scoring client imports vLLM's `GenerateResponse` (vLLM installs on Linux only), and
`prime_rl.transports.weights`' package `__init__` imports the GPU trainer stack (`flash_attn` via
`ring_flash_attn`). On macOS, put a module mirroring vLLM 0.31's
`vllm.entrypoints.scale_out.token_in_token_out.protocol.GenerateResponse` on the path, and stub
`prime_rl.trainer.lora` and `prime_rl.trainer.models` (e.g. from a `sitecustomize`); none of that
code runs on the launcher host. The `subprocess` env runtime also needs `uv` on `PATH`.

## Run

```bash
# SWE (r2e-gym with the agentic grading policy; sandbox via PrimeIntellect's sandbox
# service — verifiers' default `prime` runtime):
python -m arctic_platform.integrations.prime_rl.rl \
  @ arctic_platform/integrations/prime_rl/examples/qwen3.5-4b/swe-grade.toml

# Resolve-only, writes cortex_job_body.json (and the teacher job bodies) and exits:
python -m arctic_platform.integrations.prime_rl.rl @ <recipe>.toml --dry-run
```

A recipe's env packages must be installed in the launcher's venv (prime-rl's
`uv sync --all-packages` installs every env package); the launcher has no flag that installs them.

Cortex credentials come from `ARCTIC_CORTEX_*` (host, database, schema, PAT), read by
`CortexConnectionConfig`. The shipped SWE recipe serves `Qwen/Qwen3.5-4B` from the Cortex
model catalog (one 8-GPU training sub-job + one 8-GPU sampling sub-job).
`cortex.hardware` (e.g. `"B300"`) puts every job the launcher creates, the policy's and each
teacher's, on that GPU type; unset, Cortex uses its default.

## On-policy distillation

prime-rl's `opd` algorithm trains each sampled token toward a frozen teacher: the teacher
prefill-scores every rollout, and the token's training signal is `log pi_teacher - log pi`
(the `ref_kl` loss component). On Cortex each teacher is a Cortex **sampling sub-job** (its own
job's, or the policy's job's; see [Teacher layouts](#teacher-layouts)), fronted by a local **teacher proxy** (`teacher.py`) that the unmodified orchestrator talks to
as if it were a vLLM server. Per-env `algo` blocks give every env its own teacher
(multi-teacher OPD).

### Setup

Declare each teacher under `[[cortex.teachers]]` and point the envs' `algo.teacher` at its
proxy:

```toml
[[orchestrator.train.source]]
name = "math"
env.taskset.id = "i3_math"
algo.type = "opd"
algo.teacher.name = "math-teacher"                  # = cortex.teachers.name
algo.teacher.base_url = "http://localhost:8001/v1"  # = http://{host}:{port}/v1 of that teacher

[[cortex.teachers]]
name = "math-teacher"
port = 8001
model = "Qwen/Qwen3.8-27B"     # Cortex catalog model of the created sampling job
# external_stage_path = "@DB.SCHEMA.STAGE/path"   # start it from imported weights of `model`'s architecture
# checkpoint_id = "cp_..."     # or from a weights-only Cortex checkpoint of a fine-tune of `model`,
# source_job_id = "..."        #   saved by this training job (which may be cancelled since)
# job_id = "..."               # or attach to a running sampling job (never cancelled)
num_gpus = 8
vllm_config = { tensor_parallel_size = 2 }
```

The launcher validates that every `opd` env's `algo.teacher.base_url` is a configured proxy
and its `algo.teacher.name` the proxy's name, that every teacher scores some env, and that
names and ports are unique. A teacher's context (`max_seq_len`, default the orchestrator's
`seq_len` + 1) must exceed `seq_len`: Cortex scores a sequence only when it is shorter than
the window. Set it to the job's actual context when attaching with `job_id`.

Every teacher must share the policy's tokenizer, since it scores the policy's token ids.
prime-rl's scoring client parses the response with vLLM's `GenerateResponse`, so the
orchestrator's host needs prime-rl's vLLM installed. That is the case with prime-rl's own
install.

### Run

```bash
# One teacher (Qwen3.8-27B) on i3_math:
python -m arctic_platform.integrations.prime_rl.rl \
  @ arctic_platform/integrations/prime_rl/examples/qwen3.5-4b/math-i3-opd.toml

# Two envs, two teachers (per-env algo):
python -m arctic_platform.integrations.prime_rl.rl \
  @ arctic_platform/integrations/prime_rl/examples/qwen3.5-4b/math-logic-i3-mopd.toml
```

Both examples use `group_size = 1` and no difficulty filter: OPD needs no group baseline,
and there is no reward to filter on.

The launcher creates the policy job and every teacher job before waiting on any of them,
so they are placed in parallel. It records all of them in `cortex_job.json`. Once they run,
it starts one proxy per teacher and waits until each answers `/health`; a proxy reports
healthy after scoring one sequence end to end. Only then does it start the orchestrator.
On exit it cancels every job it created, unless `cortex.keep_job` is set. Proxy logs go to
`logs/teachers/<name>.log`.

### Teacher layouts

`cortex.teacher_layout` chooses where the teachers' sampling sub-jobs run:

- `separate` (the default): each teacher is a sampling-only job of its own, as above.
- `same_job`: every teacher is a sampling sub-job of the policy's job. The job holds the
  training sub-job (`training:0`), the policy's sampler (`sampling:0`), then one sampling
  sub-job per teacher in `[[cortex.teachers]]` order (`sampling:1`, `sampling:2`, ...). Each
  teacher sub-job is built as its separate job's would be: its own model, GPUs, context, vLLM
  settings and `external_stage_path` or `checkpoint_id`.

| | `separate` | `same_job` |
|---|---|---|
| Jobs to create, wait for and cancel | The policy's, plus one per teacher | The policy's |
| Placement | Each job on its own; one can idle while another queues | All sub-jobs placed together |
| Reuse | A teacher can attach to a running job (`job_id`) | Teachers live and die with the policy's job |
| Hardware | `cortex.hardware`, per job | `cortex.hardware`, shared by every sub-job |

Under `same_job` each proxy attaches to its sub-job of the policy's job and names it on every
scoring request, the worker names `sampling:0` on every generation, and weight syncs update
`sampling:0` only. A teacher cannot set `job_id`. The dry run writes the one job body with the
teachers in it; every launch logs each sub-job's GPUs. `cortex_job.json` records each teacher as
`{"job_id": <policy job>, "sub_job": "sampling:N", "created": ...}`.

### Teacher proxy

| route | answer |
|---|---|
| `GET /health` | `{"status": "ok"}` |
| `GET /v1/models` | the teacher (`id` = `name`, `root` = `model`, `max_model_len`) |
| `POST /inference/v1/generate` | prefill scoring only (`sampling_params.prompt_logprobs` must be set) |

Each scoring request becomes one Cortex generation of the token ids with
`{"max_tokens": 1, "temperature": 1.0, "prompt_logprobs": 0}`, which asks for the scored
token's own log-prob only. At most `max_concurrency` (64) requests are in flight per
teacher. The proxy checks every position: one entry per token, `None` first, the scored
token present, and a finite log-prob ≤ 0. Any gap fails the request. It answers with a vLLM
`GenerateResponse` whose `prompt_logprobs` is `[None, {"<token id>": {"logprob": ...}}, ...]`,
which is the shape prime-rl's `prefill_logprobs` flattens to one value per token. The proxy
also keeps its job alive with the same idle keepalive as the worker.

### Loss mapping

`ref_kl` tokens become the teacher term of Cortex's `grpo` loss. The term adds
`teacher_tau * clamp(log pi_teacher - log pi, -teacher_clip_negative, teacher_clip)` to the
token's advantage. In the payload, the loss mask is the union of the rl and ref_kl tokens.
ref_kl tokens carry a zero task advantage and their teacher log-prob in
`teacher_log_probs_shifted`; every other position is NaN, which the server skips. The
`processing.config` keys:

| key | rl only | with ref_kl |
|---|---|---|
| `use_cispo_loss`, `loss_agg_mode` | `true`, `token-mean` | same |
| `is_weight_clip_max` | the rl loss's cap | the rl loss's cap; `1e4` (prime-rl's ref_kl cap) when no env runs rl |
| `prob_diff_mask_max_pos/neg` | ipo's `eps` (or `ipo_threshold`) | same; no trust region when no env runs rl |
| `log_ratio_sq_coef` | ipo's `kl_tau`, where it has one | same |
| `teacher_tau` | — | `1`, or `N / n_ref_kl` in a step that mixes components |
| `teacher_clip`, `teacher_clip_negative` | — | `trainer.ref_kl.adv_clip` or `cortex.training.ref_kl.adv_clip` (default 5) |
| `prob_diff_mask_max_neg`, `log_ratio_sq_coef` | — | `0.2`, `1e-3` with `cortex.training.ref_kl.trust_region` |
| `prob_fall_mask_max` | — | `0.2` instead of `prob_diff_mask_max_neg`, with the trust region and the `prob_fall_mask_max` engine option |

When no env runs rl (every env distills), no token reaches `trainer.loss`, so any loss is
accepted there, including a `custom` one. A `custom` loss with rl tokens is rejected: Cortex
cannot run an imported loss function. `trust_region` defaults to on where prime-rl's own ref_kl
loss has a trust region (versions with `trainer.ref_kl`), off otherwise.

prime-rl normalizes each component by its own token count, while Cortex's token mean
divides by the union `N`. In a step that mixes components, the payload therefore scales rl
advantages by `N / n_rl` and sets `teacher_tau = N / n_ref_kl`. Before every optimizer step
the worker checks that the server's `teacher_term_token_count` equals the step's ref_kl
token count, and it fails the step otherwise. It logs `ref_kl`, the mean
`log pi_teacher - log pi`, as the native trainer does.

Differences from prime-rl's `ref_kl` loss at the pin:

- **Clip.** Cortex requires a finite clip on the teacher term. prime-rl has none;
  `adv_clip = 5` follows MOPD.
- **Trust region.** None by default. prime-rl drops ref_kl tokens whose probability fell
  more than 0.2 below the sampler's. `trust_region = true` approximates this with
  `prob_diff_mask_max_neg`, which only drops such tokens when their total advantage is
  negative, so it differs from prime-rl's mask. With the `prob_fall_mask_max` engine option
  (see [Engine options](#engine-options)) the trust region maps to `prob_fall_mask_max`, which
  drops them whatever the advantage's sign, as prime-rl does. Either way it also adds MOPD's
  `1e-3` squared-log-ratio term, which the pinned loss does not have.
- **Mixed runs.** In a run with rl envs too, the rl loss's ratio cap (and ipo's trust
  region) also apply to the ref_kl tokens.

### Limitations

- **Unsupported algorithms.** `opsd` is rejected, because it scores against the live
  policy, which the worker does not serve prompt log-probs for. `sft` and `echo` are also
  rejected (the `ce` component has no Cortex counterpart).
- **Response size.** The proxy uses Cortex's per-position `prompt_logprobs`: one JSON dict
  per token, about 60 bytes each through the proxy and more on Cortex's side. That is about
  6 MB for a 100k-token sample. The inference server has an opt-in dense format
  (`dss_prompt_logprobs_format = "dense"`), but no client decodes it yet.
- **Teacher capacity.** Teacher scoring adds one prefill per sample on the teacher's GPUs.
  Size `num_gpus` and `tensor_parallel_size` for prompt-plus-completion prefills of up to
  `seq_len` tokens.

## Training settings

- **Optimizer.** AdamW only, at a constant learning rate. `lr`, `betas1/2`, `weight_decay`
  and, where prime-rl has it, `eps` (else 1e-8) go to the training sub-job.
- **LM head.** `fused_lm_head_token_chunk_size` goes to the MoE provider's block, and also to
  the top level of the training config with `ep = 1`, where Cortex reads it.
  `trainer.model.fp32_lm_head` computes the LM head in fp32 on every sub-job the launcher
  creates, since Cortex copies nothing between sub-jobs: it sets `model_options.lm_head.fp32` on
  the training sub-job, the policy's sampling sub-job and each created teacher job (prime-rl's
  own launcher gives the teachers the policy's inference settings). Each sub-job also gets the
  spelling of Cortex builds without `model_options`: `fp32_lm_head` in the MoE provider's block
  (and at the top level with `ep = 1` or the default provider), `vllm_config.fp32_lm_head` on a
  sampler. An `fp32_lm_head` of its own in `cortex.training.prime_rl`, `cortex.training.extra`,
  `cortex.sampling.vllm_config` or a teacher's `vllm_config` must agree with it. An attached
  teacher (`job_id`) keeps the head it was created with.
- **Recurrent-state cache.** prime-rl's `inference.mamba_cache_dtype` (the `[inference]` block
  is removed on Cortex) becomes `cortex.mamba_cache_dtype`. Set to anything but `auto`, it is
  sent as vLLM's `mamba_cache_dtype` engine argument (`vllm_config.extra_engine_kwargs`) to the
  policy's sampling sub-job and each created teacher job, so `float32` keeps the recurrent state
  of hybrid models (the Gated DeltaNet layers of Qwen3.5/3.6) in fp32 between decode steps. The
  training sub-job has no such cache: its chunked kernel runs each sequence from a zero state.
  A sampler's own `extra_engine_kwargs.mamba_cache_dtype` must agree with it.
- **Frozen parameters.** Cortex trains every parameter by default, so `freeze_attention` is
  rejected, and so is `freeze_moe_router` unless the `moe.freeze_router` engine option is on
  (see [Engine options](#engine-options)). At the pin, `freeze_moe_router` defaults to frozen in
  RL, so MoE runs without the option set it to `false`.
- **Rendering.** The worker renders `/v1/chat/completions` with the orchestrator's renderer
  (`enable_thinking`, `thinking_retention`, ...). The orchestrator's `tokenizer.chat_template`
  (a template or its path) replaces the tokenizer's, for renderers that apply it. The token
  route (`/inference/v1/generate`) returns the sampler's token ids unchanged.
- **Weight sync.** After each optimizer step the worker asks Cortex to sync the weights to the
  sampling sub-job. The sync pauses the sampler's in-flight generations (`pause` strategy,
  `keep` mode), swaps the weights, clears the prefix cache and resumes. Clearing the cache
  preempts the in-flight generations: each keeps the tokens it has generated and re-prefills
  them under the new weights before it continues, so the KV of every continued generation is
  recomputed under the new policy. That is what `orchestrator.recompute_kv_on_update` asks of
  prime-rl's own inference server (pause in `keep` mode with `clear_cache`), so the setting is
  accepted. The worker logs the sampler's answer as `weight_sync/clear_cache` (and once, at the
  first sync, in its log), and with `recompute_kv_on_update` it fails the run when a sync kept
  the cache (a sampler build that does not clear it on a `keep` pause) and warns when the sync
  does not say.
- **Rejected orchestrator settings.** `kv_admission` reads the inference server's KV-cache
  metrics, which the worker does not serve. `dp_rank_count`, `router_url`, `elastic` and
  `admin_base_url` also stay unset: the worker is one endpoint.

### Engine options

Some prime-rl settings need training-engine features that not every Cortex build has. A run opts
into them by name, once its Cortex build supports them:

```toml
[cortex]
engine_options = ["moe.freeze_router", "prob_fall_mask_max"]
```

- `moe.freeze_router`: `trainer.model.freeze_moe_router = true` sets the training sub-job's
  `model_options.moe.freeze_router`, which keeps the MoE routers' weights fixed. Without the
  option, a frozen router is rejected.
- `prob_fall_mask_max`: the ref_kl trust region masks tokens with `prob_fall_mask_max = 0.2`, prime-rl's
  mask, instead of the `prob_diff_mask_max_neg` approximation.

Without the options, a training sub-job gets neither key, so a build that does not know them
still accepts the job.

### Router replay

With `trainer.enable_router_replay` (MoE provider only), the training forward routes every
token to the experts the sampler chose for it. The sampling sub-job captures the routing of
every generation of the token route (`/inference/v1/generate`) under a replay id unique to the
request (`dss_router_replay_id`, `rr1:...`), with the id of its trajectory (`dss_sample_id`),
and returns its record of the capture. String stops are sent as token sequences
(`dss_stop_token_sequences`), so a capture ends on a token boundary. The worker matches each
training row to a capture by its tokens, and the forward-backward names the capture
(`rr_sample_ids`) with the sampler's record of it (`rr_replay_meta`, one per row) and the
sampling job (`router_replay` in the training metadata). The training sub-job admits a row only
when its tokens are exactly the capture's prompt plus completion, and drops the routing once
used (`rr_discard`).

The turns of one rollout share its session (`X-Session-ID`). When a turn's prompt extends the
previous turn's prompt and completion, the request continues that turn's trajectory and names
its capture as the prefix (`dss_router_replay_prefix_id`). The sampler then forces the recorded
routes while it prefills the prefix, and the new capture is the prefix's plus the new tokens.
The rollout's requests are routed to one sampler replica (by trajectory), which holds the
prefix. A multi-turn row thus replays every token with the routing of the turn that sampled it,
as prime-rl's own router replay does. The superseded prefix capture is discarded. A prompt that
does not extend the previous turn (the rollout branched, e.g. after its context was rewritten)
starts a new trajectory, and the earlier branch keeps its capture for its own row.

Captures no row trained within `max_off_policy_steps + max_async_level + 2` steps (filtered,
failed or too off-policy rollouts) are discarded on the sampler, and so is everything still
held at exit. An off-policy row within that horizon still finds its capture.

Caveats:

- Replica affinity is soft. When a later turn lands on a replica that does not hold its prefix
  (or the prefix was evicted), the sampler recomputes the prefix's routing under the current
  weights instead. The worker counts these as `router_replay/prefix_misses`.
- A weight sync re-prefills in-flight generations (see Weight sync above), so the tokens they had
  generated before the sync carry the routing of the re-prefill, under the new weights.
- The chat-completions route (evals) captures nothing.

`[cortex.router_replay]` sets `mode`: `strict` (default) fails a step with a row that
matches no capture, and `best_effort` routes such rows with the trainer's gate (the worker logs
them as `router_replay/unmatched_samples`). It also sets the training- and sampling-side cache
sizes (5 and 20 GiB).

## Checkpoints and resume

prime-rl's `[ckpt]` / `[resume]` stay rejected: they configure the trainer's checkpoints
too, and here the trainer is the Cortex job. Use `[cortex.checkpoint]` and `[cortex.resume]`
instead. They apply to rl and opd runs alike.

### Checkpoints

`cortex.checkpoint.interval = N` saves every `N` steps and after the last step:

- **Cortex.** Right after a step's weight sync, the worker saves the training sub-job.
  `checkpoint_type` is `resumable` by default (weights plus optimizer and training state).
  `weights-only` saves Hugging Face weights, which a sampling job can start from.
- **Orchestrator.** The orchestrator checkpoints itself on the same interval, from
  `[ckpt]` on the orchestrator alone. It saves after shipping the step's batch:
  its progress counters and the train source's sampling state (rng and curricula).
  The orchestrator must save the last step when it ships it too, and then stop
  collecting rollouts and exit while the worker still trains; the launcher then waits
  up to `cortex.poll_timeout` for the worker to finish. An orchestrator that saves
  the last step only when it exits, after filling a batch past it, leaves the
  last checkpoint without its state (see below).
  The worker copies this state to `cortex_checkpoints/step_N/orchestrator/`, with every
  file of the step once its done marker stands, and copies again if the orchestrator
  rewrote the step meanwhile. The copy is needed because the orchestrator rewrites its
  latest checkpoint when it exits, by then from a sampling state that has moved on.
- **Probe.** The worker scores a fixed 64-token text on the sampler (prompt log-probs). The
  sampler holds the weights just synced from the training sub-job, so a resume can check
  the weights it loads against this probe.
- **Record.** The worker then appends one line to `cortex_checkpoints.jsonl` and fsyncs it:
  the step, the `cp_<uuid>` id, the job holding it, the training shape (model, GPUs,
  `sp_size`, `ep`, provider), the sha256 of each file of the orchestrator copy and the probe.
  That line commits the checkpoint. A crash before it leaves no record (the launcher removes
  the uncommitted copy); a torn last line is ignored, and dropped by the next append.

A record whose orchestrator state did not appear within 10 minutes is written without it,
with a warning. It cannot resume the run.

`cortex.checkpoint.keep_last = K` keeps the latest `K` resumable checkpoints and, with
`keep_interval = M`, every one at a multiple of `M`. After each save the worker deletes the
others from their job's store, then moves their records to
`cortex_checkpoints.superseded.jsonl` and removes their orchestrator state. A failed delete
keeps the record and is retried after the next save. Without `keep_last` nothing is pruned.

### Resume

Relaunch with the interrupted run's `run.name`, plus `[cortex.resume]`:

```bash
python -m arctic_platform.integrations.prime_rl.rl @ <recipe>.toml --run.name <name> \
  --cortex.resume.checkpoint latest          # or a step (120), or a cp_<uuid> id
# --cortex.resume.job attach                 # load into the previous launch's job, still running
# --cortex.resume.allow-weights-only         # accept losing the optimizer state
```

The launcher picks the record and checks it against the config. It rejects:

- another model, `sp_size`, `ep` or provider;
- a record without its orchestrator state, or whose state copy changed since the save (on
  the version above, also one without `train_source.pt`);
- a step at or past `max_steps`;
- a resume that would lose the optimizer state, without `allow_weights_only`. That is a
  `weights-only` checkpoint, or a training GPU count other than the record's (Cortex
  cannot re-shard the DP-sharded optimizer).

Then:

- **State past step N is dropped.** That covers rollouts and broadcasts (prime-rl's
  `clean_future_steps`) and orchestrator checkpoints the interrupted run had run ahead to.
  Records past N move to `cortex_checkpoints.superseded.jsonl`; their Cortex checkpoints
  stay in their job's store. Orchestrator copies no record references are removed. A dry
  run drops nothing.
- **The Cortex job.** `job = "new"` (the default) creates a job and loads from the record's
  job with `source_job_id`. That job need not still run. A GPU-count change creates it with
  `load_optimizer_states = false`. `job = "attach"` loads into `cortex.job_id`, or into the
  previous launch's job if it was not cancelled (`cortex_job.json` records cancellations).
  An attached job that the previous launch created is cancelled on exit, like a new one.
- **The worker** loads the checkpoint into the training sub-job and syncs it to the sampler
  before it serves anything. It repeats the record's probe and fails if the mean absolute
  log-prob difference exceeds `cortex.checkpoint.probe_tolerance` (default 0.02). It offers v_N as its startup broadcast, reads batches from N+1 and logs from step
  N+1. When the resume restores the optimizer state, the first step must bring the training
  sub-job to global step N+1.
- **The orchestrator** resumes from the record's copy: step N+1, its counters and sampling
  state, `policy.version = N`. On the pinned version it reads the copy as `resume.dir`; on
  the version above the launcher puts the copy back in the orchestrator's
  `checkpoints/step_N/` and sets `ckpt.resume_step = N`. It waits up to
  `cortex.poll_timeout` for v_N, because the worker offers it only after the load.
- **Teachers** are frozen and keep no state. They are re-created, or attached as configured;
  `job = "attach"` also reattaches teacher jobs of the previous launch that are still running.
  Under `same_job` they come with the policy's job. An attaching resume keeps the previous
  launch's `teacher_layout` and teacher order.
- **W&B.** The launch reuses the run id from `cortex_job.json`, so W&B resumes the same run.
- **Launch history.** Each launch appends its jobs to `cortex_jobs.jsonl`. On the version above
  the previous launch's logs move to `logs/attempt_K/`.

A fresh launch into a run dir that holds checkpoint records is refused: resume it, or set
`clean_output_dir`, which a resume refuses.

Limitations:

- **The trajectory.** It matches the uninterrupted run up to rollout nondeterminism. The
  orchestrator copy is taken after the step's batch is shipped, as in prime-rl, and a task
  counts as drawn once it is dispatched. The tasks in flight at the interruption are
  therefore not drawn again until the next epoch; as many new rollouts take their place.
  The first resumed batch is all fresh v_N rollouts, until the async pipeline refills.
- **W&B history.** W&B steps are monotonic: when the interrupted run had logged steps
  N+1..K, W&B drops the resumed run's N+1..K and keeps the interrupted run's values in the
  chart.
- **Weights-only resumes.** Cortex documents starting training only from a `resumable`
  checkpoint. Loading a `weights-only` one into a training sub-job (`allow_weights_only`) is
  unverified. Either way AdamW restarts from zero moments.
- **Live coverage.** Resuming into a new job (loading from a cancelled job's store) and
  into an attached job (runtime `/load`) were both run on Cortex. Weights-only resumes
  were not.
- **The probe** checks the weights through the sampler; the optimizer and step state are
  checked through the first step's global step, which a Cortex build may not report (then
  the worker warns).

## Sandboxes

The SWE recipes use PrimeIntellect's sandbox service — verifiers' default `prime` runtime —
so an external user reproduces SWE with PrimeIntellect's own sandbox. Point
`env.agent.runtime.*` at any other verifiers runtime (`docker`, `e2b`, `modal`, …) to use a
different sandbox backend.

## SWE grading policy

`swe-grade.toml` sets `env.agent.grading_policy = true` (off by default): the rollout is
terminated and its reward forced to 0 on a format-invalid turn (any non-OK renderer tool-call
parse status), a per-turn output-budget overrun (a turn finishing on `length`), or a framework
turn/token limit, and the disqualified fraction is logged as `grading_policy/disqualified`.

This is applied over the **unmodified public `verifiers`** by a startup monkey-patch shipped in
this package — `_grading_startup.py`, installed at the venv root with a `.pth` (`import … ;
apply()`) so it runs at every interpreter startup, including the EnvWorker subprocesses that
prime-rl spawns. There is **no verifiers fork** and nothing to pass at launch; the patch only
adds an `AgentConfig.grading_policy` field, a `parse_issues` carrier on each `Response`, two
response `@stop` predicates, and a disqualification branch in `Task.score`, and is a no-op unless
a recipe opts in. See `_grading_startup.py` for the exact seams.
