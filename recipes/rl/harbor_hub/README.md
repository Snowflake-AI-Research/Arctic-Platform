# RL on Harbor Hub Tasks with Cortex Training (`recipes/rl/harbor_hub`)

Train a model on any dataset published on [Harbor Hub](https://hub.harborframework.com), in the agent and verifier the dataset was built for. Harbor Hub runs each task's sandbox, the agent, and the verifier; Cortex Training samples the agent's model calls and trains the model. The agent's calls reach your machine over a WebSocket it opens itself, so it needs no public address, and the model never leaves Cortex.

## Setup

From the root of this repository:

```bash
uv venv && source .venv/bin/activate
uv pip install -e '.[cortex]' -r recipes/rl/harbor_hub/requirements.txt

export HARBOR_API_KEY=sk-harbor-...   # https://hub.harborframework.com
# Your Cortex Training connection, or pass cortex_config=<connection JSON with host, pat, database, schema>.
export ARCTIC_CORTEX_HOST=... ARCTIC_CORTEX_DATABASE=... ARCTIC_CORTEX_SCHEMA=... ARCTIC_CORTEX_PAT=...
```

## Train

```bash
python -m recipes.rl.harbor_hub.train dataset=reasoning-gym/reasoning-gym-easy num_eval_tasks=48
```

Before it asks for any GPUs, the run checks that Hub accepts your key, organization, agent, and tasks, and names any secret a task needs that you haven't stored on Hub, with the `harbor hub secrets add` command that adds it. It then starts a Cortex job with 2 training and 4 sampling GPUs, which takes a few minutes to place.

Each step runs `group_size` rollouts of each of `groups_per_batch` tasks, one Hub job per task, and trains a LoRA adapter on the rollouts' tokens with Cortex's GRPO loss, weighting each rollout by its reward minus the mean of its task's group. `num_eval_tasks=48` holds 48 tasks of the dataset out of training and evaluates on them before the first step, every `eval_every` steps, and after the last.

To stop a run, press Ctrl-C or `kill` it. It cancels its Hub jobs and its Cortex job on the way out. A run killed with `kill -9` can't: its Cortex job keeps its GPUs until you cancel it with `cortex-training cancel`.

## Coming from Tinker's Harbor Recipe

A [`tinker_cookbook.recipes.harbor_rl.train`](https://github.com/thinking-machines-lab/tinker-cookbook/tree/main/tinker_cookbook/recipes/harbor_rl) command with `harbor_hub=true` runs here once you drop `harbor_hub=true`, since this recipe always runs on Hub, and set the Cortex connection in place of `TINKER_API_KEY`:

```bash
python -m recipes.rl.harbor_hub.train \
  dataset=terminal-bench/terminal-bench-2 \
  model_name=Qwen/Qwen3.5-4B \
  groups_per_batch=8 group_size=4
```

`dataset`, `eval_dataset`, `num_eval_tasks`, `eval_every`, `harbor_organization`, `harbor_agent`, `max_turns`, `max_tokens`, `lora_rank`, `learning_rate`, `seed`, `max_steps`, `save_every`, `log_path`, `wandb_project`, and `wandb_name` mean what they mean there, and the held-out tasks likewise don't depend on `seed`. What differs:

- `dataset` must be published on Hub, as `org/name[@version]`. Folders of tasks and Harbor registry names (`name@version`) need Tinker's own-server or Modal setups, which have no equivalent here.
- Each task is pinned to the version it had when the run started, so a dataset republished mid-run doesn't change what trains.
- The agent must call the OpenAI Chat Completions API. `pi` does; `claude-code`, which calls Anthropic's Messages API, doesn't.
- Some defaults differ: `learning_rate=5e-5` (LoRA on Cortex), `group_size=8`, `max_steps=50` rather than one pass over the dataset, and evaluation runs `eval_group_size=2` rollouts per task rather than 1.
- Settings with no counterpart here, such as `kl_penalty_coef`, `renderer_name`, or `load_checkpoint_path`, are refused before the run starts.
- Held-out results are `eval/solved` and `eval/reward` in `metrics.jsonl`, in place of `test/env/all/reward/total`, and checkpoints stay in Cortex.

## Settings

Pass any setting as `name=value`; `--help` lists them with their defaults.

| Setting | Default | |
| :--- | :--- | :--- |
| `dataset` | — | Hub dataset to train on, `org/name[@version]` |
| `num_eval_tasks` / `eval_dataset` | `0` / — | Tasks of `dataset` held out for eval, or another dataset to evaluate on |
| `model_name` | `Qwen/Qwen3.5-4B` | |
| `lora_rank` / `lora_target_modules` | `32` / `all-linear` | `lora_rank=0` trains the full weights |
| `learning_rate` | `5e-5` | |
| `groups_per_batch` × `group_size` | `8` × `8` | Rollouts per step |
| `max_steps` | `50` | Tasks are reshuffled after each pass over them |
| `harbor_agent` / `max_turns` | `pi` / `10` | The Hub agent and its turn limit; the agent must call the OpenAI Chat Completions API |
| `harbor_organization` | your workspace | Hub organization the rollouts run in and bill to |
| `agent_timeout_multiplier` | `2.0` | Scales each task's agent timeout |
| `enable_thinking` | `false` | Qwen's thinking mode |
| `max_tokens` / `max_seq_len` | `4096` / `32768` | Tokens per model call / per rollout |
| `training_gpus` / `sampling_gpus` | `2` / `4` | |
| `eval_every` / `eval_group_size` | `5` / `2` | Held-out tasks are the same on every run, whatever `seed` |
| `seed` | `0` | Order of the training tasks |
| `save_every` | `10` | Steps between Cortex checkpoints; the last step always saves |
| `log_path` / `wandb_project` | `~/harbor-hub-runs/<dataset>-<time>` / — | |

## What a Run Writes

`metrics.jsonl` in `log_path` has a line per step: the mean reward and the share of rollouts solved (reward of 1 or more) for training (`train/`) and evaluation (`eval/`), the share Hub graded, the loss, timings, and what Cortex reports for the step under `cortex/`. `wandb_project=...` sends the same metrics to Weights & Biases. `trajectories/step_<n>/{train,eval}/` holds each rollout's last request and reply with its reward and a link to its Hub job, or a `.error` file with the reason Hub gave if it failed. Cortex checkpoints are listed by `cortex-training checkpoints <job id>`, the job the run logs at the start.

## How Rollouts Are Trained

The agent's model calls go to a local OpenAI-compatible server that samples them from Cortex and keeps the sampled token IDs, so training sees exactly the tokens the model produced. A rollout's turns train as one sequence; tool output and the chat template's turn markers in it are not trained on. When `pi` fills its context and replaces its history with a summary, the rollout trains on the context it finished in.

A rollout that ends before its first model call is rerun after 30, 60, and 120 seconds. A rollout Hub can't grade (its sandbox fails, its verifier times out) is left out of training, and so is every rollout of a task with fewer than 75% graded, since its group mean would rest on one or two samples. If Hub grades none of a step's rollouts, as in an outage, the step runs again after one minute and then five before the run stops; an evaluation Hub grades none of is skipped.

Hub's relay refuses model calls once about 130 are waiting, and the agent then gives up on its rollout, so a run keeps at most `max_concurrent_rollouts` (64) rollouts in flight, admitting whole tasks as they fit. Hub also limits how many rollouts an organization runs at once, across all of its runs, so a large step runs in waves.

A task's agent timeout is usually set for a fast API model. A policy sharing its sampling GPUs with a full step of rollouts can run past it, and Hub then scores the rollout 0, whatever its answer would have been; `agent_timeout_multiplier` scales it.
