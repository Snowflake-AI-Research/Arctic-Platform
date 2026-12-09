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

## Run

```bash
# SWE (r2e-gym with the agentic grading policy; sandbox via PrimeIntellect's sandbox
# service — verifiers' default `prime` runtime):
python -m arctic_platform.integrations.prime_rl.rl \
  @ arctic_platform/integrations/prime_rl/examples/qwen3.5-4b/swe-grade.toml

# Resolve-only, writes cortex_job_body.json (and the teacher job bodies) and exits:
python -m arctic_platform.integrations.prime_rl.rl @ <recipe>.toml --dry-run
```

A math recipe runs the same way (`--env-package math-env`); the one for the current
math experiment is added here once its dataset is published.

Cortex credentials come from `ARCTIC_CORTEX_*` (host, database, schema, PAT), read by
`CortexConnectionConfig`. The shipped SWE recipe serves `Qwen/Qwen3.5-4B` from the Cortex
model catalog (one 8-GPU training sub-job + one 8-GPU sampling sub-job).

## On-policy distillation

prime-rl's `opd` algorithm trains each sampled token toward a frozen teacher: the teacher
prefill-scores every rollout, and the token's training signal is `log pi_teacher - log pi`
(the `ref_kl` loss component). On Cortex each teacher is its own Cortex **sampling job**,
fronted by a local **teacher proxy** (`teacher.py`) that the unmodified orchestrator talks to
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
  @ arctic_platform/integrations/prime_rl/examples/qwen3.5-4b/math-i3-opd.toml --env-package i3-math

# Two envs, two teachers (per-env algo):
python -m arctic_platform.integrations.prime_rl.rl \
  @ arctic_platform/integrations/prime_rl/examples/qwen3.5-4b/math-logic-i3-mopd.toml \
  --env-package i3-math --env-package i3-logic
```

Both examples use `group_size = 1` and no difficulty filter: OPD needs no group baseline,
and there is no reward to filter on.

The launcher creates the policy job and every teacher job before waiting on any of them,
so they are placed in parallel. It records all of them in `cortex_job.json`. Once they run,
it starts one proxy per teacher and waits until each answers `/health`; a proxy reports
healthy after scoring one sequence end to end. Only then does it start the orchestrator.
On exit it cancels every job it created, unless `cortex.keep_job` is set. Proxy logs go to
`logs/teachers/<name>.log`.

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
| `prob_diff_mask_max_pos/neg` | ipo's `eps` | same; no trust region when no env runs rl |
| `teacher_tau` | — | `1`, or `N / n_ref_kl` in a step that mixes components |
| `teacher_clip`, `teacher_clip_negative` | — | `cortex.training.ref_kl.adv_clip` (default 5) |
| `prob_diff_mask_max_neg`, `log_ratio_sq_coef` | — | `0.2`, `1e-3` with `cortex.training.ref_kl.trust_region` |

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
  `prob_diff_mask_max_neg`, which only drops tokens whose total advantage is negative. It
  also adds MOPD's `1e-3` squared-log-ratio term, which the pinned loss does not have.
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

### Checkpoints

prime-rl's `[ckpt]` / `[resume]` stay rejected. They configure both the trainer's and the
orchestrator's checkpoints, and here the trainer is the Cortex job. Instead,
`cortex.checkpoint.interval = N` saves the training sub-job every `N` steps and after the
last one, right after that step's weight sync. Each save is a Cortex `save` of
`checkpoint_type` `weights-only` (Hugging Face weights that a sampling job can start from)
or `resumable` (with the optimizer state). The save records its `cp_<uuid>` id, tag and
stage path in `cortex_checkpoints.jsonl` in the run's output dir.

Resuming a run is not implemented. It would need four things:

- a launcher that starts or attaches the training job from a `resumable` checkpoint
  (`load_checkpoint`);
- a weight sync to the sampler before serving;
- a worker that offers the resumed step's policy version instead of v0;
- the orchestrator's own state restored from a prime-rl orchestrator checkpoint, which in
  turn needs `[ckpt]` on the orchestrator side alone.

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
