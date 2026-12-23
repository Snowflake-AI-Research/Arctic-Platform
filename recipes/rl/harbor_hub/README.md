# Post-Train on Harbor Hub Datasets with Cortex Training (`recipes/rl/harbor_hub`)

Go straight from a dataset on [Harbor Hub](https://hub.harborframework.com) to a post-trained model. Harbor Hub runs your agent in each task's sandbox and grades every rollout with the task's own verifier, as `harbor run` would. Cortex Training samples the agent's responses and trains the model on the rewards. One command on your machine runs the loop: no tasks to port, no agent to reimplement, no sandboxes to host.

## Train Through Harbor Hub

From the root of this repository:

```bash
uv venv && source .venv/bin/activate
uv pip install -e '.[cortex]' -r recipes/rl/harbor_hub/requirements.txt

export HARBOR_API_KEY=sk-harbor-...   # https://hub.harborframework.com
# Your Cortex Training connection, or pass cortex_config=<connection JSON with host, pat, database, schema>.
export ARCTIC_CORTEX_HOST=... ARCTIC_CORTEX_DATABASE=... ARCTIC_CORTEX_SCHEMA=... ARCTIC_CORTEX_PAT=...

python -m recipes.rl.harbor_hub.train \
  dataset=reasoning-gym/reasoning-gym-easy \
  num_eval_tasks=96 max_turns=4 groups_per_batch=6 max_steps=20
```

`dataset` is any dataset published on Harbor Hub, as `org/name[@version]`. This command trains `Qwen/Qwen3.5-4B` with a LoRA adapter and evaluates on 96 tasks held out of training. On our run, the share of held-out attempts fully solved rose from 37% to 61% by step 5 and 66% by step 20, in a little over two hours; see [Results](#results).

Inspect your rollouts in Harbor Hub: the log links each step's Hub jobs, and so does every saved rollout. Rollouts run in your key's personal workspace; to use your team's credits, add `harbor_organization=<org-name>`.

Check the run with `python -m recipes.rl.harbor_hub.report <log_path>`, which prints each evaluation's pass rate with its standard error; see [What a Run Writes](#what-a-run-writes).

Before it asks for any GPUs, the run checks that Hub accepts your key, organization, agent, and tasks, and names any secret a task needs that you haven't stored on Hub, with the `harbor hub secrets add` command that adds it. It then starts a Cortex job with 2 training and 4 sampling GPUs, which takes a few minutes to place. `dry_run=true` stops after those checks, and `max_steps=0` only evaluates the base model on the held-out tasks, which shows whether a dataset is neither too hard nor too easy for it before you train.

Each step runs `group_size` rollouts of each of `groups_per_batch` tasks, one Hub job per task, and trains a LoRA adapter on the rollouts' tokens with Cortex's GRPO loss, weighting each rollout by its reward minus the mean of its task's group. `num_eval_tasks=96` holds 96 tasks of the dataset out of training and evaluates on them before the first step, every `eval_every` steps, and after the last.

To stop a run, press Ctrl-C or `kill` it. It cancels its Hub jobs and its Cortex job on the way out. A run killed with `kill -9` can't: its Cortex job keeps its GPUs until you cancel it with `python -m recipes.rl.harbor_hub.cancel <job id>`, the job the run logs at the start.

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

| Held-out, 96 tasks × 2 | Base model | Step 5 | Step 10 | Step 15 | Step 20 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Fully solved, pass@1 | 37% | 61% | 62% | 66% | **66%** |
| Mean reward | 0.40 | 0.64 | 0.65 | 0.68 | 0.69 |
| Fully solved, pass@2 | 54% | 74% | 72% | 75% | 73% |

Each pass@1 has a standard error of about 3.5 points, so the gain is about five standard errors by step 5 and six by step 20. A step took about three minutes, nearly all of it rollouts on Hub.

Sorting the held-out attempts by whether the agent wrote its answer file shows what it learned:

| Graded held-out attempts | Base model | Step 5 | Step 20 |
| :--- | :--- | :--- | :--- |
| Wrote the answer file | 61% (116 of 191) | 79% (150 of 191) | 85% (164 of 192) |
| ...and it was fully correct | 61% | 78% | 77% |

The base model often worked a puzzle out in its reply and stopped without the tool call that saves the answer, which scores 0. Training cut those attempts from 75 to 28, and its written answers also got more accurate. Either change alone would have taken pass@1 to about 50%; it took both to reach 66%.

## Training on Your Own Dataset

- **Pick tasks the model sometimes solves.** GRPO learns from differences within a group, so a task whose rollouts all fail or all pass contributes nothing but cost. A 4B model passed about 3% of Terminal-Bench 2 rollouts and about half of reasoning-gym's; `Qwen/Qwen3.6-35B-A3B` solved 91% of reasoning-gym before training. `max_steps=0` scores the base model on the held-out tasks in about 15 minutes.
- **Compare within a run.** Two runs of the same base model on the same 96 held-out tasks measured 49% and 37% fully solved. Read gains against the evaluation before the first step of the same run, which `report` does.
- **Read the rollouts behind a gain.** Every saved rollout links to its Hub job, with the agent log, trajectory, and verifier output; sorting failures by kind is how the table above was made.
- **Leave thinking off for short tasks.** In thinking mode, the 4B model's rollouts took a median of 169 seconds; without it, 93 seconds, about 45 of which is Hub starting the sandbox and installing the agent.
- **Scale timeouts if rollouts time out.** `AgentTimeoutError` in `report` means the policy, sharing its GPUs with a full step, answered too slowly for the task's limit; raise `agent_timeout_multiplier`.
- **Bracket the LoRA learning rate.** On longer terminal tasks with the 4B model at rank 32, 1e-5 to 4e-5 left reward flat for 20 steps, 3.4e-4 halved reward within two steps as the policy learned to end its turns early, and 1e-4 improved for ten steps on a fixed set of 8 tasks, then collapsed in one. On reasoning-gym, 5e-5 held its gain for all 20 steps. Two or three steps show whether a rate is too low or too high; only a longer run shows whether it stays stable.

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
| `log_path` | `~/harbor-hub-runs/<dataset>-<time>` | |
| `wandb_project` / `wandb_name` | — / — | Send metrics to Weights & Biases |
| `cortex_config` | — | Cortex connection JSON, in place of the `ARCTIC_CORTEX_*` variables |
| `max_concurrent_rollouts` | `64` | Rollouts in flight at once |
| `dry_run` | `false` | Check the settings, the dataset on Hub, and the Cortex connection, then exit |

## What a Run Writes

`metrics.jsonl` in `log_path` has a line per step: the mean reward and the share of rollouts solved (reward of 1 or more) for training (`train/`) and evaluation (`eval/`), the share Hub graded, the loss, timings, and what Cortex reports for the step under `cortex/`. `wandb_project=...` sends the same metrics to Weights & Biases. `trajectories/step_<n>/{train,eval}/` holds each rollout's last request and reply with its reward and a link to its Hub job, or a `.error` file with the reason Hub gave if it failed. `cortex_job` holds the id of the run's Cortex job, and the run logs where Cortex stored each checkpoint as it saves it.

`python -m recipes.rl.harbor_hub.report <log_path>` summarizes a run, live or finished: the training metrics of each step, and for each evaluation the share of attempts solved with its standard error, the change from the first evaluation, and why rollouts failed.

To have a coding agent run experiments for you, point it at [`.agents/skills/harbor-hub-training`](../../../.agents/skills/harbor-hub-training/SKILL.md).

## How Rollouts Are Trained

The agent's model calls go to a local OpenAI-compatible server that samples them from Cortex and keeps the sampled token IDs, so training sees exactly the tokens the model produced. A rollout's turns train as one sequence; tool output and the chat template's turn markers in it are not trained on. When `pi` fills its context and replaces its history with a summary, the rollout trains on the context it finished in.

A rollout that ends before its first model call is rerun after 30, 60, and 120 seconds. A rollout Hub can't grade (its sandbox fails, its verifier times out) is left out of training, and so is every rollout of a task with fewer than 75% graded, since its group mean would rest on one or two samples. If Hub grades none of a step's rollouts, as in an outage, the step runs again after one minute and then five before the run stops; an evaluation Hub grades none of is skipped.

Hub's relay refuses model calls once about 130 are waiting, and the agent then gives up on its rollout, so a run keeps at most `max_concurrent_rollouts` (64) rollouts in flight, admitting whole tasks as they fit. Hub also limits how many rollouts an organization runs at once, across all of its runs, so a large step runs in waves.

A task's agent timeout is usually set for a fast API model. A policy sharing its sampling GPUs with a full step of rollouts can run past it, and Hub then scores the rollout 0, whatever its answer would have been; `agent_timeout_multiplier` scales it.
