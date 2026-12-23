---
name: harbor-hub-training
description: Run reinforcement-learning experiments on Harbor Hub datasets with Cortex Training through recipes/rl/harbor_hub, end to end - setup, dataset checks, base-model screening, launching, monitoring, reading held-out results, and stopping cleanly. Use when asked to RL-train or evaluate a model on Harbor or Harbor Hub tasks, run a Harbor Hub experiment on Cortex, or move a Tinker harbor_rl run to Cortex.
---

# Harbor Hub Training on Cortex

The recipe is `recipes/rl/harbor_hub/train.py`; its [README](../../../recipes/rl/harbor_hub/README.md) documents every setting and what a run writes. This skill is how to run research with it. Settings are passed as `name=value`; `python -m recipes.rl.harbor_hub.train --help` lists them with their defaults.

## Rules

- **A run holds GPUs until it exits.** Stop it with Ctrl-C or `kill <pid>` (SIGTERM); either cancels its Hub and Cortex jobs. Never `kill -9`: its Cortex job keeps billing until someone cancels it (step 6).
- **Cortex schemas are shared.** Set `ARCTIC_CORTEX_JOB_COMMENT` (the recipe sends it as the job's comment) to the user's name and the experiment on every run. Never cancel a job whose comment isn't the user's.
- **Never print credentials** (`HARBOR_API_KEY`, `ARCTIC_CORTEX_PAT`, a `cortex_config` file).
- **Never invent a Hub secret.** When a dataset needs one, give the user the `harbor hub secrets add` command the run printed.
- If the workspace has its own rules for runs (an AGENTS.md, say), they come first.

## Workflow

```
- [ ] 1. Setup works
- [ ] 2. Dry run passes on the dataset
- [ ] 3. Base model screened: pass@1 between ~0.1 and ~0.85
- [ ] 4. Training run launched, detached, with a job comment and log_path
- [ ] 5. Monitored to the end
- [ ] 6. Results reported (interim while running); Cortex job ended once the run has
```

### 1. Setup

Follow the README's Setup section, then confirm without printing values:

```bash
python -c "import recipes.rl.harbor_hub.train" && echo installed || echo NOT INSTALLED
test -n "$HARBOR_API_KEY" && echo "Hub key set" || echo "HARBOR_API_KEY MISSING"
test -n "$ARCTIC_CORTEX_PAT" && echo "Cortex variables set" || echo "no ARCTIC_CORTEX_* variables"
```

The Cortex connection comes from the `ARCTIC_CORTEX_*` variables or from a JSON file. If it's a file, add `cortex_config=<file>` to every `train` and `cancel` command below.

Job comments and the ownership check need the user's name; ask if it isn't known.

### 2. Dry run

Datasets are browsed at https://hub.harborframework.com/datasets; the name to pass is `org/name`, optionally `@version`.

```bash
python -m recipes.rl.harbor_hub.train dataset=ORG/NAME dry_run=true
```

About 15 seconds, no GPUs, no Cortex job. It checks the Hub key, organization, agent, every task, and the secrets tasks need, then the Cortex connection, and logs how many tasks the dataset has and where rollouts will bill (an organization, or "your personal workspace"). Anything wrong ends in one `Not starting: ...` line; a secret a task needs and Hub doesn't have stops it with the command that adds it. Add `harbor_organization=ORG` if that isn't where the user wants rollouts billed.

Then choose the held-out size from the task count and dry-run again with it:

- 300 or more tasks: `num_eval_tasks=96`. With `eval_group_size=2` that is 192 attempts, about ±0.035 on pass@1.
- 100 to 299: a third of the tasks.
- Under 100: a quarter, with `eval_group_size=4`. That's about ±0.05 on pass@1, so changes under ~0.15 are noise.
- If the user names a separate eval dataset: `eval_dataset=ORG/OTHER`, leaving `num_eval_tasks` at 0, trains on every task.

### 3. Screen the base model

Keep the held-out settings from step 2 (`num_eval_tasks`, `eval_group_size`, or `eval_dataset`) in this and every later command, so every eval measures the same tasks.

```bash
ARCTIC_CORTEX_JOB_COMMENT="<user> harbor hub <dataset> base screen" \
python -m recipes.rl.harbor_hub.train dataset=ORG/NAME num_eval_tasks=N max_steps=0 log_path=~/harbor-hub-runs/<name>-base
python -m recipes.rl.harbor_hub.report ~/harbor-hub-runs/<name>-base
```

About 15 minutes, a third of it waiting for Cortex to place the job. Decide from the report:

| Base pass@1 | Meaning | Next |
| :--- | :--- | :--- |
| below ~0.1 | Most groups score all 0; nothing to learn from | Larger model, more `max_turns`, longer timeout, or an easier dataset |
| ~0.1 to ~0.85 | Learnable | Train |
| above ~0.85 | Nearly saturated; most groups score all 1 | Harder dataset |

Before blaming the model, read the failures: `AgentTimeoutError` in the report means raise `agent_timeout_multiplier`; read a few `trajectories/step_0/eval/*.json` with reward 0 to see what the agent did. See [reference.md](reference.md) for symptoms and fixes.

### 4. Train

Launch detached so the run outlives the shell. Keep `run.log` and `pid` in `log_path`, where the report looks for them:

```bash
LOG=~/harbor-hub-runs/<name>; mkdir -p $LOG
ARCTIC_CORTEX_JOB_COMMENT="<user> harbor hub <dataset> <what is being tested>" \
setsid nohup python -m recipes.rl.harbor_hub.train dataset=ORG/NAME num_eval_tasks=N max_steps=20 \
  log_path=$LOG > $LOG/run.log 2>&1 < /dev/null &
echo $! > $LOG/pid
```

Start from the defaults; they are validated on `Qwen/Qwen3.5-4B` with LoRA. Change one thing at a time against a run you already have, and say what is being tested in the job comment.

### 5. Monitor

Every few minutes, run `python -m recipes.rl.harbor_hub.report $LOG`, which says whether the process is running, which step it is on, and its Cortex job, and read `tail -n 5 $LOG/run.log`. The first step takes 5 to 10 minutes including placement; then `run.log` has one `step N: ...` line per step.

Healthy: `graded` near 1, `minutes` per step steady, `train/solved` noisy but not falling to 0. Act on:

- `every group's rewards were equal` on most steps: the tasks are too easy or too hard for the model now.
- `Running arctic-stepN again in 60 seconds`: Hub graded nothing, usually an outage; the run retries twice, then stops.
- `train/solved` dropping to 0 with every rollout at `max_turns`: the policy collapsed. Stop the run; lower `learning_rate`.
- The report says the process has exited before the last step: read the end of `run.log`. A traceback means the run stopped; it cancels its Cortex job on the way out unless it was killed with `kill -9` (step 6).

### 6. Report results

The run ends itself after `max_steps` with a final eval and cancels its Cortex job. For a run still going, report the same things as an interim result. Tell the user:

- Dataset, model, and the changed settings (the report's first line).
- pass@1 at each eval with its ±, and the change from step 0 with its ±. **A change smaller than twice its ± is noise.** The ± treats the two evals as independent, which overstates it a little since they share tasks. Compare evals within a run: base pass@1 on the same tasks has differed by 0.1 between runs.
- pass@k, where k is `eval_group_size`: pass@1 rising with pass@k flat means the model got consistent on tasks it could already solve, not that it learned new ones.
- Failure causes, the Cortex job id, and `log_path`.

A live run's job should be left alone. Only if the run died without unwinding (`kill -9`, lost machine) may its Cortex job, the one the report names, still hold GPUs:

```bash
python -m recipes.rl.harbor_hub.cancel <job id>         # read-only: status and comment
python -m recipes.rl.harbor_hub.cancel <job id> --yes   # only if the comment is this run's
```

## Coming from Tinker

A `tinker_cookbook.recipes.harbor_rl.train ... harbor_hub=true` command runs here without `harbor_hub=true`. The README section "Coming from Tinker's Harbor Recipe" lists what else differs.
