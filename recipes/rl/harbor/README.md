# Harbor RL Post-Training on Cortex Training (`recipes/rl/harbor`)

You have iterated on your agent harness (prompts, tools, `SKILL.md`), evaluated it with `harbor run`, and scaled up a directory of Harbor tasks. **Now you want to train the model weights inside that exact harness and environment.**

With `arctic_platform.integrations.harbor` and `recipes/rl/harbor`, you do not rewrite your Harbor tasks, agent harness, or verifier into an RL-specific format. Point **`TRAIN_HARBOR_TASKS`** and **`EVAL_HARBOR_TASKS`** at your Harbor task directories and launch `recipes/rl/harbor/run_qwen35_4b.sh` from a CPU driver machine. Training and sampling run on `4 training + 4 sampling H200 GPUs` on Snowflake Cortex Training.

## How It Works

Every Harbor task already defines `instruction.md`, `environment/`, and `tests/test.sh`. Each rollout runs through `arctic_platform.integrations.harbor.adapter.HarborTrialAdapter` without any custom task glue:
1. **`Trial`**: Harbor's `Trial.create(trial_cfg)` $\to$ `trial.run()` starts the sandbox (`HARBOR_ENV`) and runs the agent (`HARBOR_AGENT`) pointed at `ChatCompletionsProxy` (`request.base_url`, `request.api_key`).
2. **Token Splicing**: `ChatCompletionsProxy` records every `/v1/chat/completions` call and splices the exact sampled token IDs across turns (`loss_mask = 1` on assistant turns, `0` on prompts and tool outputs).
3. **`Verifier`**: Harbor's `Verifier` executes the task's `tests/test.sh` and reads `/logs/verifier/reward.txt` or `reward.json`.

## Before You Start

The driver needs [`uv`](https://docs.astral.sh/uv/) and a SkyRL checkout; the launcher installs OpenHands and Harbor itself. Run the commands below from the root of this repository.

```bash
git clone --branch skyrl-v0.3.0 --depth 1 https://github.com/NovaSky-AI/SkyRL
export SKYRL_HOME=$PWD/SkyRL

# The launcher reads the Cortex connection only from these variables.
cfg=~/cortex-training-config.json
export ARCTIC_CORTEX_HOST=$(jq -r .host "$cfg") ARCTIC_CORTEX_DATABASE=$(jq -r .database "$cfg")
export ARCTIC_CORTEX_SCHEMA=$(jq -r .schema "$cfg") ARCTIC_CORTEX_PAT=$(jq -r .pat "$cfg")
```

Rollouts run in Snowflake Cortex Sandboxes. Add a [connection](https://docs.snowflake.com/en/developer-guide/python-connector/python-connector-connect#connecting-using-the-connections-toml-file) for your account to `~/.snowflake/connections.toml` and pass its name as `connection` below. Use one that logs in without a browser, such as a programmatic access token (`authenticator = "PROGRAMMATIC_ACCESS_TOKEN"`) or a key pair: a run logs in again every 20 minutes to keep its session valid, and an SSO (`externalbrowser`) connection may open a browser each time.

## Train on Your Harbor Tasks

### 1. Any Harbor Task Set

```bash
export TRAIN_HARBOR_TASKS=/path/to/train_harbor_tasks
export EVAL_HARBOR_TASKS=/path/to/eval_harbor_tasks
export HARBOR_ENV_KWARGS='{"base_image": "sandbox-base", "connection": "MY_CONN", "role": "MY_ROLE"}'
export HARBOR_SKILL=/path/to/SKILL.md   # optional: ":"-separated SKILL.md paths
export ARCTIC_CORTEX_JOB_COMMENT="<your name> harbor rl"

bash recipes/rl/harbor/run_qwen35_4b.sh trainer.max_training_steps=50
```

Each rollout runs in its own sandbox (`HARBOR_ENV=snowflake`, the default). `HARBOR_ENV_KWARGS` is a JSON object passed to that environment, like `harbor run --ek`:

- `connection` and `role`: the Snowflake connection name and the role the sandboxes run as.
- `base_image`: the image each task's `environment/Dockerfile` is replayed on, in place of its `FROM` image. The sandbox catalog image `sandbox-base` is Chainguard Linux with Python 3.11, pip, git, and `apk`, but no `apt-get`, so the Dockerfile's steps must work there. Replay handles one `FROM` stage with `RUN`, `COPY` and `ADD` of local files, `ENV`, `ARG`, `WORKDIR`, `USER`, and `ENTRYPOINT`. It refuses `RUN` flags, `COPY --from`, `ADD` from a URL or of an archive, and `SHELL`, and docker-compose tasks aren't supported.
- `egress_eai`: a comma-separated list of external access integrations the sandboxes may use. Without one, sandboxes reach Snowflake and public package registries but not GitHub or other hosts.

`HARBOR_VERIFIER_ENV` is a JSON object of strings added to every task's `[verifier.env]`, like `harbor run --ve`. A `${VAR}` value is filled in from the driver's environment when each rollout is graded, so a key can be referenced without writing it into the config. For example, tasks graded by `harbor-rewardkit` can use Claude on Cortex through its OpenAI-compatible endpoint. Sandboxes reach your account's host without an `egress_eai`; `LITELLM_LOCAL_MODEL_COST_MAP` keeps the judge from trying to download its price list from GitHub, which they can't reach:

```bash
export HARBOR_VERIFIER_ENV='{"REWARDKIT_JUDGE": "openai/claude-sonnet-4-6",
  "OPENAI_API_BASE": "https://<account host>/api/v2/cortex/v1", "OPENAI_API_KEY": "${ARCTIC_CORTEX_PAT}",
  "LITELLM_LOCAL_MODEL_COST_MAP": "True"}'
```

A run makes one pass over the training tasks, so it trains for at most (number of tasks) / `BATCH_SIZE` steps, whatever `trainer.max_training_steps` says, and then ends with `Training done!`: 100 tasks at the default 8 per step give 12 steps. Append `trainer.epochs=N` to pass over them `N` times.

To stop a run, press Ctrl-C or send the launcher `SIGTERM`. The driver cancels its Cortex jobs at once, then takes up to 2 minutes to stop the rollouts in flight and terminate their sandboxes. A driver killed with `kill -9` can't cancel them: they keep their GPUs until the server reclaims them after 30 idle minutes, unless you cancel them first with `cortex-training cancel`.

Before it provisions any GPUs, the launcher runs the first training task once with an agent that does nothing: the sandbox starts, the Dockerfile replays, a command runs, and the verifier grades the result. If any of that fails, the launcher exits with the cause. For example, a SWE-smith task without GitHub egress fails within seconds with `GitHub egress is not configured for this sandbox`. Set `HARBOR_SKIP_TASK_CHECK=1` to skip this check.

#### Evaluate

The launcher runs no evaluation unless you ask for one. Append `trainer.eval_before_train=true trainer.eval_interval=10` to evaluate the model on `EVAL_HARBOR_TASKS` before the first step and every 10 steps after it, one rollout per task at temperature 0.6. Each evaluation prints `eval/all/avg_score` in the log and saves its rollouts under `$CKPT_DIR/trajectories/step_<n>/eval/`. On the 32 SWE-smith eval tasks one evaluation takes about 3 minutes. `EVAL_HARBOR_TASKS` defaults to the training tasks, so set it before turning evaluation on.

To evaluate outside training, pass the environment's import path to `harbor run`. From the repository root, `uv run --extra harbor` provides the pinned `harbor` CLI with the environment importable:

```bash
uv run --extra harbor harbor run -p "$EVAL_HARBOR_TASKS" -a <your agent> -m <your model> \
  --env arctic_platform.integrations.harbor.snowflake_sandbox:SnowflakeSandboxEnvironment \
  --ek base_image=sandbox-base --ek connection=MY_CONN --ek role=MY_ROLE
```

To evaluate the model you trained with the agent you trained it in, [deploy its checkpoint](https://github.com/snowflakedb/cortex-training/blob/main/docs/guides/inference/deploy-model.md) and point the recipe's agent at the deployment. A run ends with a `weights-only` checkpoint: `cortex-training checkpoints JOB_UUID` lists it, where `JOB_UUID` is the `training=` job ID that the run logs, without the `:training:0` suffix. Use the deployment's `base_url`, its `sf-ct-...` ID as the model, and your PAT as the key. `--ak localization=true` makes the agent submit SWE-smith localization answers as it does in training; leave it out for other tasks.

```bash
export OPENAI_BASE_URL=<deployment base_url> OPENAI_API_KEY="$ARCTIC_CORTEX_PAT"
sdk="git+https://github.com/OpenHands/software-agent-sdk.git@85ecfd9333d2d2cc4404dd460fd38868d9b978e2"
PYTHONPATH=recipes/rl/harbor:recipes/rl/openhands/code_localization \
uv run --extra harbor --with "openhands-sdk @ $sdk#subdirectory=openhands-sdk" \
  --with "openhands-tools @ $sdk#subdirectory=openhands-tools" \
  harbor run -p "$EVAL_HARBOR_TASKS" -a harbor_rl.agent:OpenHandsHarborAgent -m sf-ct-DEPLOYMENT_UUID \
  --ak localization=true -n 8 \
  --env arctic_platform.integrations.harbor.snowflake_sandbox:SnowflakeSandboxEnvironment \
  --ek base_image=sandbox-base --ek connection=MY_CONN --ek role=MY_ROLE --ek egress_eai=MY_GITHUB_EAI
```

On the 32 SWE-smith eval tasks this scored a mean reward of `0.31` for the `Qwen/Qwen3.5-4B` base model and `2.10` for the checkpoint of the 25-step run below, in under 3 minutes each.

Snowflake allows 100 live sandboxes per owner, and suspended ones count. The environment creates at most 16 sandboxes at a time and keeps at most 90 live. It renews its Snowflake session while the run lasts, retries rate-limited creates, and terminates every sandbox it started when the run ends, including when the run fails. A driver that is killed outright can't do that, and the next launch warns when sandboxes it left behind would push you past the limit. When no other run is using the connection, terminate them:

```bash
uv run --extra harbor python -c "
from snowflake.sandbox import Sandbox
for s in Sandbox.list(connection='MY_CONN'):
    if s.status in ('ready', 'pending') and (s.name or '').startswith('harbor-rl-'):
        s.terminate()"
```

#### Tasks with their own images

A task whose `task.toml` sets `[environment] docker_image` to a sandbox image path (`/DB/SCHEMA/REPO/IMAGE:TAG`, an image already in a Snowflake image repository) runs on that image as is, even when `base_image` is set, and needs no `environment/Dockerfile`. The image's `WORKDIR`, `USER`, and `ENV` are not applied, so commands run as the sandbox's default user in its default directory. `prebuilt_image=/DB/SCHEMA/REPO/IMAGE:TAG` runs every task on one such image. Tasks with their own `docker_image` were run end to end with `harbor run` and in training, and `prebuilt_image` with `harbor run`, both on an image Snowflake already provides. To use an image of your own, first [push it to an image repository](https://docs.snowflake.com/en/developer-guide/snowpark-container-services/working-with-registry-repository) in your account; pushing your own image was not tested with this recipe.

The environment can also mirror each task's `FROM` image, or a `docker_image` from another registry, into a Snowflake image repository (`image_repo=DATABASE.SCHEMA.REPOSITORY`), and then applies the image's `WORKDIR`, `USER`, and `ENV`. Mirroring needs [`crane`](https://github.com/google/go-containerregistry/blob/main/cmd/crane/README.md) on the driver's `PATH`, WRITE on the repository for `role`, and a registry that accepts pushes from the driver's network. It has unit tests but was not run end to end for this release. The check above shows within a minute whether it works for your tasks, before any GPUs are provisioned.

### Where Rollouts Run

The agent's `terminal` tool and the verifier both run through the selected Harbor environment, so the agent works in the same filesystem that `tests/test.sh` grades. Each command runs to completion in a fresh shell: the working directory carries over between commands, but exported variables and background jobs do not. `file_editor` is not available because it would edit the training driver's filesystem instead.

The agent itself runs on the driver, and only its commands go to the environment. `HARBOR_AGENT` must be such a driver-side agent: the default `harbor_rl.agent:OpenHandsHarborAgent` or your own Harbor `BaseAgent` subclass (`module:Class`), which receives the rollout's model endpoint and key as the `base_url` and `api_key` constructor arguments. Harbor's installed agents (`openhands-sdk`, `mini-swe-agent`, `claude-code`, ...) run inside the environment, where task code could read that key, so the launcher and the adapter refuse them.

`HARBOR_ENV=host` runs tasks as subprocesses on the driver machine with no isolation. Task `RUN` lines, verifiers, and agent commands can read anything the driver's user can, so it is only for tasks you trust. It needs `HARBOR_ALLOW_HOST_EXEC=1`. Host commands get an allowlisted environment (`PATH`, locale, `TERM`, `TMPDIR`, plus any names in `HARBOR_HOST_ENV_PASSTHROUGH`), never the driver's `ARCTIC_*`, `WANDB_*`, or other credentials. All task paths are resolved and must stay inside the trial directory or the task's `environment/`.

A rollout whose trial ends without a verifier result (the sandbox never comes up, the Dockerfile fails to replay, the agent or the verifier crashes) is an error, not a reward of 0: it is saved as `$CKPT_DIR/trajectories/step_<n>/<phase>/<instance>_<n>.error` with Harbor's traceback and is masked out of the loss. If every rollout of a step errors, the step is rerun up to 3 times, after waits of 1, 2, and 4 minutes, so a brief sandbox outage doesn't end the run. If it still errors, the run stops with the first error.

### 2. SWE-smith Code Localization via Harbor

```bash
uv run recipes/rl/harbor/prepare_data.py \
  --export-swe-smith-to ~/data/swe-smith-harbor-tasks \
  --out ~/data/harbor-rl

export TRAIN_HARBOR_TASKS=~/data/swe-smith-harbor-tasks/train
export EVAL_HARBOR_TASKS=~/data/swe-smith-harbor-tasks/eval
export HARBOR_ENV_KWARGS='{"base_image": "sandbox-base", "connection": "MY_CONN", "role": "MY_ROLE", "egress_eai": "MY_GITHUB_EAI"}'
export ARCTIC_CORTEX_JOB_COMMENT="<your name> harbor localization"

bash recipes/rl/harbor/run_qwen35_4b.sh trainer.max_training_steps=100
```

Each task clones its repository from GitHub inside the sandbox, so `egress_eai` must name an external access integration that allows `github.com`; your account administrator creates it. The export writes 800 training tasks, enough for the 100 steps. A 25-step run of this example on Snowflake sandboxes averaged a reward of `0.59` over steps 1–10, `1.81` over steps 11–20, and `2.39` over steps 21–25, with a best step of `2.54` (the maximum is `3.0`). A 32-step run on the first 256 tasks, with `trainer.eval_before_train=true trainer.eval_interval=10`, averaged `0.74`, `1.77`, and `2.14` over steps 1–10, 11–20, and 21–30, and its eval score rose from `0.47` before training to `1.09`, `1.88`, `1.60`, and `2.04` after steps 10, 20, 30, and 32; 2,047 of 2,048 training rollouts were graded.

### 3. Tasks on Harbor Hub

With `HARBOR_ENV=hub`, [Harbor Hub](https://hub.harborframework.com) runs the sandboxes, the agent, and the verifier, and Cortex Training still trains and samples the model. Any dataset published on the Hub works without downloading or rebuilding its tasks:

```bash
export HARBOR_ENV=hub
export HARBOR_API_KEY=sk-harbor-...          # from https://hub.harborframework.com
export HARBOR_HUB_DATASET=terminal-bench/terminal-bench-2
export HARBOR_HUB_ORG=my-org                 # optional: bills the org instead of your personal workspace
export ARCTIC_CORTEX_JOB_COMMENT="<your name> harbor hub"

bash recipes/rl/harbor/run_qwen35_4b.sh trainer.max_training_steps=10
```

The launcher pins each task to the content hash it had when the data was prepared, so a dataset republished during the run doesn't change what you train on. `HARBOR_TASKS=a,b` keeps only some tasks and `HARBOR_HUB_EVAL_DATASET` sets the eval tasks, which default to the training tasks. `HARBOR_NUM_EVAL_TASKS=64` instead holds out 64 randomly chosen tasks of the dataset for eval and never trains on them, and `HARBOR_NUM_TRAIN_TASKS` keeps that many of the rest for training. A run ends after `EPOCHS` passes over the training tasks (1 by default), so raise it to train a small task set for more steps. Task directories that `harbor download` fetched, or any whose `task.toml` names a published task (`[task] name = "org/name"`), also run on the Hub from `TRAIN_HARBOR_TASKS`, so the same data trains on Snowflake sandboxes or on the Hub by changing only `HARBOR_ENV`.

Each group of `N_ROLLOUTS` rollouts of a task is one Hub job, linked from the log and from every saved trajectory. The Hub sends the agent's model calls back to the driver over a relay WebSocket the driver opens itself, so the driver needs no public address and the model never leaves Cortex. Before provisioning GPUs, the launcher checks that the organization exists and you belong to it, dry-runs a job, and lists any secret a task needs that the organization hasn't stored, with the `harbor hub secrets add` command that adds it; `HARBOR_SKIP_TASK_CHECK=1` skips the check.

The agent is one the Hub runs: `HARBOR_AGENT` names it, `pi` by default (`terminus-2`, `claude-code`, `codex`, ...). The Hub runs it inside the task's sandbox, which is safe here because its model calls go to the Hub relay: the driver adds the rollout's key when it forwards them, so nothing in the sandbox sees a driver or Cortex credential. `HARBOR_SKILL`, `HARBOR_ENV_KWARGS`, and `HARBOR_VERIFIER_ENV` configure the driver-side agent and the local environments, so the launcher refuses them with `HARBOR_ENV=hub`; set verifier keys as organization secrets instead.

When `pi` fills its context it replaces the history with a summary and carries on. Each rollout still trains as one row: the context it finished in, starting from the summary. The turns before the summary are not trained.

A rollout the Hub can't grade (its sandbox fails, the verifier times out) is saved as a `.error` file and masked out of the loss, and one that never called the model is rerun after 30, 60, and 120 seconds. A group with fewer than 75% of its rollouts graded is masked entirely, since its advantages would rest on one or two samples. The step fails only when nothing in it was graded.

An agent that gives up on a turn, by its own timeout or because its rollout was cancelled, cancels the generation on the driver, and no turn is longer than `MAX_GENERATE_LENGTH` whatever the agent asks for. Both keep the sampling engines from decoding turns nobody will read, which would otherwise hold up the weight sync at the end of the step.

To train a larger model, train a LoRA adapter; Cortex serves it from the sampling engines and syncs only the adapter after each step. Cortex checks the adapter's target modules against the model before provisioning GPUs; `Qwen/Qwen3.6-35B-A3B` takes only the attention projections, as a list of names:

```bash
MODEL=Qwen/Qwen3.6-35B-A3B LORA_RANK=32 LORA_ALPHA=32 LORA_TARGET_MODULES=q_proj,k_proj,v_proj,o_proj \
LR=1e-4 NUM_TRAIN_GPUS=2 NUM_SAMPLING_ENGINES=6 BATCH_SIZE=8 N_ROLLOUTS=4 MAX_TURNS=20 MAX_GENERATE_LENGTH=2048 \
bash recipes/rl/harbor/run_qwen35_4b.sh trainer.max_training_steps=20 trainer.algorithm.policy_loss_type=importance_sampling
```

`trainer.algorithm.policy_loss_type=importance_sampling` takes the policy ratio against the logprobs the sampler returned for each token, which the proxy records, instead of the trainer's own recomputation; it is Tinker's `importance_sampling` loss, and Cortex's `approx_kl` then reports how far the trainer and sampler disagree. A LoRA adapter needs a much higher learning rate than full fine-tuning. On `Qwen/Qwen3.5-4B` with rank 32 and this loss, reward on a fixed set of 8 tasks stayed flat at `LR=1e-5` and fell within two steps at `3.4e-4`, as the policy learned to end its turns early. At `1e-4` it rose from 0.39 to 0.68 over ten steps and then collapsed in one: every rollout ran to the turn limit, all groups scored 0, and with no advantage left there was no gradient to recover with. `3e-5` was stable.

For example, `Qwen/Qwen3.5-4B` with a rank-32 adapter, thinking off, and a held-out set of 57 `reasoning-gym` tasks the base model solved some but not all of the time went from 45% to 67% of held-out attempts fully solved after 5 steps:

```bash
HARBOR_HUB_DATASET=reasoning-gym/reasoning-gym-easy HARBOR_NUM_EVAL_TASKS=48 \
HARBOR_CHAT_TEMPLATE_KWARGS='{"enable_thinking": false}' HARBOR_AGENT_TIMEOUT_MULTIPLIER=2 HARBOR_MAX_CONCURRENT_ROLLOUTS=48 \
LORA_RANK=32 LORA_ALPHA=32 LR=5e-5 NUM_TRAIN_GPUS=2 BATCH_SIZE=6 N_ROLLOUTS=8 MAX_TURNS=4 MAX_GENERATE_LENGTH=4096 \
bash recipes/rl/harbor/run_qwen35_4b.sh trainer.max_training_steps=40 trainer.eval_interval=5 \
    trainer.eval_before_train=true trainer.algorithm.policy_loss_type=importance_sampling generator.eval_n_samples_per_prompt=2
```

Most of that gain was the agent learning to write its answer to the file the verifier reads: the base model often solved a task in its reply and stopped without saving the answer. When it did write one, it was right as often after training as before.

Hub runs a limited number of rollouts at once per organization (about 100 for ours), shared by every run in it, so a step of `BATCH_SIZE` $\times$ `N_ROLLOUTS` above that runs in waves. Hub's relay also refuses a run's model calls with `429 Too many pending inference requests` once too many are waiting on the sampling engines, and `pi` gives up on the rollout after three tries. A run evaluating hundreds of tasks at once hits this; `HARBOR_MAX_CONCURRENT_ROLLOUTS=64` holds back whole jobs until their rollouts fit.

A task's `[agent] timeout_sec` is usually set for a fast API model. A thinking policy sharing its sampling engines with a full step of rollouts can run past it, and the Hub then scores the rollout 0 as an `AgentTimeoutError` whatever the answer would have been. `HARBOR_AGENT_TIMEOUT_MULTIPLIER` scales every task's agent timeout, like `harbor run --agent-timeout-multiplier`; `reasoning-gym` tasks give the agent 120 seconds, and `HARBOR_AGENT_TIMEOUT_MULTIPLIER=5` gives it ten minutes.

Hub agents such as `pi` don't send `chat_template_kwargs`, so Qwen models think before every turn. `HARBOR_CHAT_TEMPLATE_KWARGS` is a JSON object the proxy uses for any template argument a request leaves out; `'{"enable_thinking": false}'` turns thinking off. On `Qwen/Qwen3.5-4B`, `reasoning-gym` rollouts went from a median of 169 seconds to 93, of which about 45 is the Hub sandbox starting and the agent installing.

## Two Ways to Customize Your Training Run

### Option A: Use the `cortex-training-rl` Skill

Install the **[`cortex-training-rl`](https://github.com/OpenHands/extensions/tree/main/skills/cortex-training-rl)** skill from `OpenHands/extensions` in OpenHands and tell your coding agent what you want to train:

> *"Use `/cortex-training-rl` to post-train `Qwen/Qwen3.5-4B` on my Harbor tasks in `~/my-harbor-tasks/train` and `~/my-harbor-tasks/eval` with `HARBOR_SKILL=~/my-skill/SKILL.md` and `MAX_TURNS=15` for 50 steps."*

The skill walks the agent through the same steps as this README: it checks Cortex GPU capacity and live jobs, prepares the data, launches the run detached, reports 10-step reward means and `.error` counts from `trajectories/step_*/`, draws `reward_graph.svg`, and stops the run so its Cortex job is cancelled.

### Option B: Tweak `recipes/rl/harbor/run_qwen35_4b.sh` Directly

Every harness setting, sandbox backend, model, and RL hyperparameter in `recipes/rl/harbor/run_qwen35_4b.sh` can be overridden via environment variables or trailing Hydra CLI flags (`"$@"`):

| What you want to change | Variable / Flag | Default | Example |
| :--- | :--- | :--- | :--- |
| **Task datasets** | `TRAIN_HARBOR_TASKS`, `EVAL_HARBOR_TASKS` | — | `~/tasks/train`, `~/tasks/eval` |
| **Harbor Hub dataset** (`HARBOR_ENV=hub`) | `HARBOR_HUB_DATASET`, `HARBOR_HUB_EVAL_DATASET` | — | `terminal-bench/terminal-bench-2` |
| **Agent skill (`SKILL.md`)** | `HARBOR_SKILL` | — | `~/skills/debug/SKILL.md:~/skills/git/SKILL.md` |
| **Agent tools** | `OPENHANDS_TOOLS` | `terminal` (+ finish tool) | `terminal,task_tracker` |
| **Agent system prompt** | `OPENHANDS_SYSTEM_PROMPT_FILE` | built-in prompt | `~/prompts/custom_agent.j2` |
| **Harbor agent class** | `HARBOR_AGENT` | `harbor_rl.agent:OpenHandsHarborAgent` (`pi` on the Hub) | `my_pkg:MyAgent` (a driver-side `BaseAgent`; see [Where Rollouts Run](#where-rollouts-run)), or a Hub agent name |
| **Harbor environment (`--env`)** | `HARBOR_ENV` / `HARBOR_ENV_KWARGS` | `snowflake` / — | `host` (trusted tasks only), `hub` (see [Tasks on Harbor Hub](#3-tasks-on-harbor-hub)) |
| **Verifier env (`--ve`)** | `HARBOR_VERIFIER_ENV` | — | `{"JUDGE_CONCURRENCY": "4"}` |
| **Base model** | `MODEL` | `Qwen/Qwen3.5-4B` | — |
| **LoRA adapter** | `LORA_RANK` / `LORA_ALPHA` / `LORA_TARGET_MODULES` | `0` (full weights) / `32` / `all-linear` | `32` / `32` / `q_proj,k_proj,v_proj,o_proj` |
| **GPU allocation (train / sample)** | `NUM_TRAIN_GPUS` / `NUM_SAMPLING_ENGINES` / `SAMPLING_TP` | `4` / `4` / `1` | `8` / `8` / `2` |
| **Passes over the training tasks** | `EPOCHS` | `1` | `10` |
| **Rollout concurrency** | `BATCH_SIZE` $\times$ `N_ROLLOUTS` | `8` $\times$ `8` (`64`/step) | `16` $\times$ `8` (`128`/step) |
| **Horizon & context length** | `MAX_TURNS` / `MAX_CONTEXT_LENGTH` | `10` / `32768` | `20` / `32768` |
| **Learning rate & RL loss** | `LR` / Hydra CLI args | `1.0e-6` (`gspo`) | `LR=3e-5 trainer.algorithm.policy_loss_type=importance_sampling` (LoRA) |
| **Attention & weight sync** | `ATTN_IMPLEMENTATION` / `WEIGHT_SYNC_BACKEND` | `flash_attention_3` / `nccl` | `flash_attention_2` (non-Hopper GPUs) |

This release was run end to end on Snowflake sandboxes with `base_image` and on `host`, with the defaults above and with `8` + `8` GPUs at `16` $\times$ `8` rollouts, and with evaluation during training. The launcher also accepts Harbor's other environments (`docker`, `modal`, `daytona`, `e2b`) and other models, but those weren't tested with this recipe.
