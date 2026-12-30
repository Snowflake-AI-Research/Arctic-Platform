# Post-Train on Harbor Hub Datasets with Cortex Training

Go straight from a dataset on [Harbor Hub](https://hub.harborframework.com) to a post-trained model. Harbor Hub runs your agent in each task's sandbox and grades every rollout with the task's own verifier, as `harbor run` would. Cortex Training samples the agent's responses and trains the model on the rewards. One command on your machine runs the loop: no tasks to port, no agent to reimplement, no sandboxes to host.

## Train Through Harbor Hub

```bash
pip install "cortex-training[harbor-hub]"
cortex-training login                  # a profile that signs in with a programmatic access token
export HARBOR_API_KEY=sk-harbor-...    # https://hub.harborframework.com

echo '{"num_eval_tasks": 96, "max_turns": 4, "groups_per_batch": 6, "max_steps": 20, "training_gpus": 2, "sampling_gpus": 4}' > config.json
ct train --harbor-hub-dataset reasoning-gym/reasoning-gym-easy --config config.json --check
ct train --harbor-hub-dataset reasoning-gym/reasoning-gym-easy --config config.json --detach
ct train-report ~/harbor-hub-runs/<run>
```

`--harbor-hub-dataset` is any dataset published on Harbor Hub, as `org/name[@version]`, or several separated by commas. Every other setting is in `config.json`; `{}` keeps the defaults, and [Settings](#settings) lists them. This config trains `Qwen/Qwen3.5-4B` with a LoRA adapter on 6 GPUs and evaluates on 96 tasks held out of training. In our two runs, the share of held-out attempts fully solved rose from 43% to 64% by step 5 and 69% by step 20 on average, in about two hours each; see [Results](#results).

`--check` takes about 15 seconds and requests no GPUs. It refuses an unknown or invalid setting by name, checks that Hub accepts your key, organization, agent, and every task, names any secret a task needs that you haven't stored on Hub with the `harbor hub secrets add` command that adds it, and checks the Cortex connection and, with `start_from`, the checkpoint. `--detach` runs the same checks, then trains in the background and prints the run directory. `ct train` takes the Cortex job from the [model catalog](https://github.com/snowflakedb/cortex-training/blob/main/model-catalog/README.md): how many GPUs, how the model is split across them, its context length, and its adapter. Settings in the config file change only their part of it. `--check` says if the run would have to wait for GPUs, and whether another type, chosen with `"hardware"`, is free.

`ct train-report <run directory>` shows whether the run is going, its step, its Cortex job and checkpoints, each step's metrics, and each evaluation's pass rate with its standard error, as JSON on stdout and a table on stderr. Inspect your rollouts in Harbor Hub: the log links each step's Hub jobs, and so does every saved rollout. Rollouts run in your key's personal workspace; to use your team's credits, set `"harbor_organization"`.

Each step runs `group_size` rollouts of each of `groups_per_batch` tasks, one Hub job per task, and trains a LoRA adapter on the rollouts' tokens with Cortex's GRPO loss, weighting each rollout by its reward minus the mean of its task's group. `"num_eval_tasks": 96` holds 96 tasks of the dataset out of training and evaluates on them before the first step, every `eval_every` steps, and after the last. With `"max_steps": 0`, a run only evaluates the model, which shows whether a dataset is neither too hard nor too easy for it before you train.

To stop a run, press Ctrl-C or `kill <pid>` (the pid is in the run directory). It cancels its Hub jobs and its Cortex job on the way out. A run killed with `kill -9` can't: its Cortex job keeps its GPUs until you resume the run, run `ct cancel <job id>` with the job `ct train-report` names, or Cortex reclaims it after `idle_timeout_minutes` (120) without a call.

To continue a run that stopped, for whatever reason, repeat its command with `--resume` and its `--run-dir`. It loads the last checkpoint with its optimizer state and goes on with the next step, on the tasks it would have trained on. Steps after the checkpoint run again; their first rollouts move to `set-aside/`. Raise `max_steps` to train a finished run for longer.

Without the Cortex Training CLI, install this repository with `pip install -e '.[harbor-hub]'`, export `ARCTIC_CORTEX_HOST`, `ARCTIC_CORTEX_DATABASE`, `ARCTIC_CORTEX_SCHEMA`, and `ARCTIC_CORTEX_PAT`, and run `python -m arctic_platform.integrations.harbor.training` with the same `--harbor-hub-dataset`, `--config`, `--check`, and `--run-dir` arguments; `python -m arctic_platform.integrations.harbor.report <run directory>` prints the report.

## How It Works

```mermaid
flowchart LR
  subgraph Driver["Your machine (CPU)"]
    L["Training loop"]
    P["Capture proxy<br/>(records sampled token IDs)"]
  end
  subgraph Cortex["Cortex Training (GPUs)"]
    TR["Training<br/>(LoRA or full weights)"]
    S["vLLM sampling engines"]
  end
  subgraph Hub["Harbor Hub"]
    J["One Hub job per task<br/>sandbox + agent + verifier"]
  end
  L -- "submit job: task, n rollouts" --> J
  J -- "agent's model calls<br/>(relay WebSocket, opened by the trainer)" --> P
  P -- "generate" --> S
  J -- "verifier rewards" --> L
  L -- "token IDs, advantages" --> TR
  TR -- "weight sync after each step" --> S
```

Each step submits one Hub job per task, asking for `group_size` rollouts of it. Hub starts each rollout's sandbox, runs the agent, and grades the result with the task's verifier. The agent's model calls come back to your machine over a relay WebSocket the trainer opens itself, so it needs no public address, and the proxy samples them from the current policy on Cortex while recording the exact token IDs. When the jobs finish, each rollout's reward minus its group's mean becomes its advantage, Cortex trains on those tokens and syncs the new weights to its sampling engines, and the next step begins. Nothing in the sandbox sees a Cortex credential, and the model never leaves Cortex.

## Results

`Qwen/Qwen3.5-4B` in non-thinking mode with a rank-32 LoRA adapter, the `pi` agent with up to 4 turns, 6 tasks × 8 rollouts per step at learning rate 5e-5: the command above. `reasoning-gym/reasoning-gym-easy` holds 288 puzzles from 96 families; the agent writes its answer to `/workspace/answer.txt`, and the verifier scores it from 0 to 1. 96 tasks were held out of training and attempted twice at each evaluation. Other instances of the same families were in training, so this measures generalization to new instances, not new families.

| Held-out, average of two runs | Base model | Step 5 | Step 10 | Step 15 | Step 20 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Fully solved, pass@1** | **43%** | **64%** | **63%** | **68%** | **69%** |
| ...in run 1 | 49% | 67% | 64% | 70% | 73% |
| ...in run 2 | 37% | 61% | 62% | 66% | 66% |
| Mean reward | 0.45 | 0.67 | 0.66 | 0.70 | 0.72 |
| Fully solved, pass@2 | 60% | 75% | 72% | 76% | 77% |

Measured task by task, pass@1 rose 21 points by step 5 and 26 by step 20, each with a standard error of about 3. A step took about three minutes, nearly all of it rollouts on Hub. Run 1 is the command above; run 2 had the same settings on an earlier version of this loop, with its adapter on every linear layer.

Sorting the held-out attempts by whether the agent wrote its answer file shows what it learned:

| Graded held-out attempts | Base model | Step 5 | Step 20 |
| :--- | :--- | :--- | :--- |
| Wrote the answer file | 66% (251 of 383) | 80% (307 of 383) | 85% (324 of 383) |
| ...and it was fully correct | 66% | 80% | 82% |

The base model often worked a puzzle out in its reply and stopped without the tool call that saves the answer, which scores 0. Training cut those attempts from 132 to 59, and its written answers also got more accurate. Either change alone would have taken pass@1 to about 55%; it took both to reach 69%.

## Training on Your Own Dataset

- **Pick tasks the model sometimes solves.** GRPO learns from differences within a group, so a task whose rollouts all fail or all pass contributes nothing but cost. A 4B model passed about 3% of Terminal-Bench 2 rollouts and about half of reasoning-gym's; `Qwen/Qwen3.6-35B-A3B` solved 91% of reasoning-gym before training. `"max_steps": 0` scores the base model on the held-out tasks in about 15 minutes.
- **Compare within a run.** Three runs measured the same base model on the same 96 held-out tasks at 49%, 49%, and 37% fully solved. Read gains against the evaluation before the first step of the same run, which `ct train-report` does.
- **Read the rollouts behind a gain.** Every saved rollout links to its Hub job, with the agent log, trajectory, and verifier output; sorting failures by kind is how the table above was made.
- **Leave thinking off for short tasks.** In thinking mode, the 4B model's rollouts took a median of 169 seconds; without it, 93 seconds, and much of that is Hub starting the sandbox and installing the agent, not the model.
- **Give `claude-code` turns to spare.** It exits with an error at its turn limit, and Hub then leaves the rollout ungraded, so it is left out of training instead of scoring 0. `ct train-report` counts these as `NonZeroAgentExitCodeError`; raise `max_turns`.
- **Scale timeouts if rollouts time out.** `AgentTimeoutError` in `ct train-report` means the policy, sharing its GPUs with a full step, answered too slowly for the task's limit; raise `agent_timeout_multiplier`.
- **Bracket the LoRA learning rate.** On longer terminal tasks with the 4B model at rank 32, 1e-5 to 4e-5 left reward flat for 20 steps, 3.4e-4 halved reward within two steps as the policy learned to end its turns early, and 1e-4 improved for ten steps on a fixed set of 8 tasks, then collapsed in one. On reasoning-gym, 5e-5 held its gain for all 20 steps. Two or three steps show whether a rate is too low or too high; only a longer run shows whether it stays stable.

- **Screen first, then train on what's in between.** Evaluate the base model on most of the dataset, four attempts per task: `{"max_steps": 0, "num_eval_tasks": 500, "eval_group_size": 4}`. Then set `"screened_by"` to that run's directory to train only on the tasks it solved sometimes but not always. A run that only evaluates uses no training GPUs, and with several datasets it reports each one's pass rate and how much of it Hub could grade.
- **Learn from a stronger model.** `"imitate"` names the directory of another run, such as a larger model's evaluation. Before RL, the model trains once on that run's solved rollouts, except those of the held-out tasks.
- **Leave out tasks that can't teach.** `"exclude_tasks"` drops tasks by name from training and evaluation, such as ones whose sandbox never starts. The held-out tasks are drawn before they are removed, so the rest of the held-out set stays the same.
- **Chain stages.** `"start_from"` starts a run from another run's last checkpoint (its run directory) or from any Cortex checkpoint (`{"job": ..., "checkpoint": ...}`, as in a run's `checkpoints.jsonl`), with a fresh optimizer. `--check` confirms the checkpoint exists and was trained with the same `model_name`, `lora_rank`, and `lora_target_modules`.

## Models and Agents

`model_name` is any model the [catalog](https://github.com/snowflakedb/cortex-training/blob/main/model-catalog/README.md) trains; `--check` refuses the rest, and models that are gated on Hugging Face until `HF_TOKEN` can read them. These have trained and saved a checkpoint through this recipe: `Qwen/Qwen3.5-4B`, `Qwen/Qwen3-8B`, `Qwen/Qwen3.6-35B-A3B`, `Qwen/Qwen3.8-27B`, `Qwen/Qwen4-35B-A3B`, `deepseek-ai/DeepSeek-V4.1-Flash-1017`, `google/gemma-4-31B-it`, and `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16`.

`harbor_agent` is an agent Hub runs. These have run through this recipe: `pi`, `terminus-2`, `claude-code`, `codex`, `opencode`, `mini-swe-agent`, and `openhands-sdk`.

## Coming from Tinker's Harbor Recipe

A [`tinker_cookbook.recipes.harbor_rl.train`](https://github.com/thinking-machines-lab/tinker-cookbook/tree/main/tinker_cookbook/recipes/harbor_rl) command with `harbor_hub=true` maps onto a config file: its `name=value` settings become JSON keys, `dataset` becomes `--harbor-hub-dataset`, and the Cortex profile replaces `TINKER_API_KEY`:

```bash
echo '{"model_name": "Qwen/Qwen3.5-4B", "groups_per_batch": 8, "group_size": 4}' > config.json
ct train --harbor-hub-dataset terminal-bench/terminal-bench-2 --config config.json --check
```

`eval_dataset`, `num_eval_tasks`, `eval_every`, `harbor_organization`, `harbor_agent`, `max_turns`, `max_tokens`, `lora_rank`, `learning_rate`, `seed`, `max_steps`, `save_every`, `wandb_project`, and `wandb_name` mean what they mean there, and the held-out tasks likewise don't depend on `seed`. What differs:

- The dataset must be published on Hub, as `org/name[@version]`. Folders of tasks and Harbor registry names (`name@version`) need Tinker's own-server or Modal setups, which have no equivalent here.
- Each task is pinned to the version it had when the run started, so a dataset republished mid-run doesn't change what trains.
- Some defaults differ: `learning_rate=5e-5` (LoRA on Cortex), `group_size=8`, `max_steps=50` rather than one pass over the dataset, and evaluation runs `eval_group_size=2` rollouts per task rather than 1.
- `log_path` is `--run-dir`, and `load_checkpoint_path` is `start_from`. Settings with no counterpart here, such as `kl_penalty_coef` or `renderer_name`, are refused by `--check`.
- Held-out results are `eval/solved` and `eval/reward` in `metrics.jsonl`, in place of `test/env/all/reward/total`, and checkpoints stay in Cortex.

## Settings

Set any of these in the config file; `ct train --check` prints all of them with the values the run will use.

| Setting | Default | |
| :--- | :--- | :--- |
| `num_eval_tasks` / `eval_dataset` | `0` / — | Tasks of each dataset held out for eval, or another dataset to evaluate on |
| `exclude_tasks` | `[]` | Tasks left out of training and evaluation, by `org/name` or `name` |
| `screened_by` | — | A run directory: train only on the tasks its last evaluation solved sometimes, but not always |
| `model_name` | `Qwen/Qwen3.5-4B` | Any model the catalog trains, or with `max_steps` 0, serves |
| `imitate` | — | A run directory: train on its solved rollouts before RL |
| `start_from` | — | A run directory, or `{"job": ..., "checkpoint": ...}`, to start from instead of `model_name`'s weights |
| `lora_rank` / `lora_target_modules` | catalog | `0` trains the full weights, as do models the catalog has no adapter for |
| `learning_rate` | `5e-5` | `5e-6` for full weights |
| `groups_per_batch` × `group_size` | `8` × `8` | Rollouts per step |
| `max_steps` | `50` | `0` only evaluates. Tasks are reshuffled after each pass over them |
| `harbor_agent` / `max_turns` | `pi` / `10` | The Hub agent and its turn limit. Agents without one, such as `codex`, run until they finish or time out |
| `harbor_organization` | your workspace | Hub organization the rollouts run in and bill to |
| `agent_timeout_multiplier` | `2.0` | Scales each task's agent timeout |
| `enable_thinking` | `false` | Qwen's thinking mode |
| `max_tokens` / `max_seq_len` | `4096` / catalog | Tokens per model call / per rollout. A length past the catalog's standard context takes its long-context job |
| `hardware` | `h200` | GPU type, such as `b300`. A model can have an adapter in the catalog on one type and only full weights on another |
| `training_gpus` / `sampling_gpus` | catalog | |
| `idle_timeout_minutes` | `120` | How long Cortex keeps the job without a call, such as while Hub queues rollouts |
| `eval_every` / `eval_group_size` | `5` / `2` | Held-out tasks are the same on every run, whatever `seed` |
| `seed` | `0` | Order of the training tasks |
| `save_every` | `5` | Steps between Cortex checkpoints; the last step always saves |
| `wandb_project` / `wandb_name` | — / — | Send metrics to Weights & Biases |
| `max_concurrent_rollouts` | `64` | Rollouts in flight at once |

## What a Run Writes

The run directory (`--run-dir`, by default `~/harbor-hub-runs/<dataset>-<time>`) holds:

- `config.json`: the dataset and every setting the run used.
- `run.log`: the run's log, with each step's summary and links to its Hub jobs. `output.log` has what a `--detach` run printed.
- `metrics.jsonl`: a line per step with the mean reward and the share of rollouts solved (reward of 1 or more) for training (`train/`) and evaluation (`eval/`), the share Hub graded, the loss, timings, and what Cortex reports under `cortex/`. `wandb_project` sends the same metrics to Weights & Biases.
- `trajectories/step_<n>/{train,eval}/`: each rollout's last request and reply with its reward and a link to its Hub job, or a `.error` file with the reason Hub gave if it failed.
- `tasks.json`: each dataset's training and held-out tasks, pinned to the versions the run used.
- `cortex_job` and `pid`: the run's Cortex job and process.
- `checkpoints.jsonl`: a line per saved checkpoint, `{"job": ..., "checkpoint": ..., "step": ...}`, which `start_from` takes.

`ct train-report` reads all of it, while the run goes or after. `--compare <other run>` also compares the two runs' last evaluations task by task. To have a coding agent run experiments for you, run `cortex-training skills install`: its skill has a guide to Harbor Hub training.

## How Rollouts Are Trained

The agent's model calls go to a local server that samples them from Cortex and keeps the sampled token IDs, so training sees exactly the tokens the model produced. It serves the OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages APIs, so agents such as `pi`, `codex`, and `claude-code` run unmodified. It reads tool calls in the format the model's chat template writes them, and `--check` refuses a model whose format it can't read.

A rollout's turns train as one sequence; tool output and the chat template's turn markers in it are not trained on. A template that rewrites earlier turns, as Qwen3's does by dropping their thinking, makes each turn a sequence of its own, trained on the prompt it was sampled from. Mixture-of-experts models train with the expert routing each rollout was sampled with, where the catalog's job turns that on. When `pi` fills its context and replaces its history with a summary, the rollout trains on the context it finished in.

A rollout that ends before its first model call is rerun after 30, 60, and 120 seconds. A rollout Hub can't grade (its sandbox fails, its agent runs out of time) is left out of training, and so is every rollout of a task with fewer than 75% graded, since its group mean would rest on one or two samples. If Hub grades none of a step's rollouts, as in an outage, the step runs again after one minute and then five before the run stops; an evaluation Hub grades none of is skipped.

Hub's relay refuses model calls once about 130 are waiting, and the agent then gives up on its rollout, so a run keeps at most `max_concurrent_rollouts` (64) rollouts in flight, admitting whole tasks as they fit. Hub also limits how many rollouts an organization runs at once, across all of its runs, so a large step runs in waves.

A task's agent timeout is usually set for a fast API model. A policy sharing its sampling GPUs with a full step of rollouts can run past it, and Hub then leaves the rollout ungraded, whatever its answer would have been; `agent_timeout_multiplier` scales the limit.
