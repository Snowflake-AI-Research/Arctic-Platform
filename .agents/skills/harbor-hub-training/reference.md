# Tuning and Diagnosis

What was measured with `recipes/rl/harbor_hub` and its SkyRL predecessor on `Qwen/Qwen3.5-4B`, LoRA rank 32, on Harbor Hub tasks. Treat anything else as untested and check it on a short run.

## Symptoms

| Symptom | Likely cause | Change |
| :--- | :--- | :--- |
| `AgentTimeoutError` in the report's failures | The task's agent timeout was set for a fast API model, and the policy shares its GPUs with a full step of rollouts | Raise `agent_timeout_multiplier` (2 was enough with thinking off on reasoning-gym) |
| Reward 0 after one short reply | The agent answered in chat instead of writing the answer where the verifier reads it | Usually learnable; RL fixed it in a few steps on reasoning-gym |
| Every rollout runs to `max_turns`, groups all 0 | Policy collapse (learning rate too high) or `max_turns` too low for the task | Lower `learning_rate`; for tasks that need it, raise `max_turns` |
| Many `every group's rewards were equal` warnings | Tasks too easy or too hard for the model now | Screen another dataset; more `group_size` helps only near the edges |
| Model calls refused, rollouts ending early under load | Hub's relay refuses calls once about 130 wait | Keep `max_concurrent_rollouts` at 64 or below |
| `Not starting: ... 128 MiB response cap` | A step's batch would exceed what Cortex returns in one response | Lower `groups_per_batch`, `group_size`, or `max_seq_len` |
| Steps slow, long tail of rollouts | Thinking on, or a few long tasks | `enable_thinking=false`; lower `max_tokens` |

## Learning Rate

LoRA rank 32 on `Qwen/Qwen3.5-4B`:

- `5e-5` (default), reasoning-gym-easy: held-out pass@1 rose from 0.37 to 0.61 in five steps and held 0.66 through step 20.
- On longer terminal tasks: `1e-5` to `4e-5` left reward flat for 20 steps; `3.4e-4` fell within two steps, as the policy learned to end its turns early; `1e-4` rose for ten steps on a fixed set of 8 tasks, then collapsed in one step: every rollout ran to the turn limit and all groups scored 0, leaving no advantage to recover with.

Full fine-tuning (`lora_rank=0`) needs a much lower rate; it hasn't been bracketed here.

## Speed

- Thinking mode: median rollout 169 s, p90 500 s. Thinking off: median 93 s, about 45 s of which is Hub starting the sandbox and installing the agent.
- A step waits for its slowest rollout. `groups_per_batch × group_size` up to `max_concurrent_rollouts` runs in one wave; more runs in waves.
- Cortex placement takes about 5 minutes per run before the first step.

## Measuring

- Standard error of pass@1 is `sqrt(p(1-p)/n)` over attempts: 96 tasks × 2 attempts gives about ±0.035; resolving a 0.05 change takes about 800 attempts per eval.
- Base pass@1 on the same held-out tasks was 0.487 in one run and 0.372 in another, so compare gains within a run, not absolute numbers across runs.
- The held-out split depends only on the dataset and `num_eval_tasks`, never on `seed`, so runs with the same two are evaluated on the same tasks.

## Reading Rollouts

`trajectories/step_<n>/{train,eval}/<task>_<i>_<repetition>.json` holds the last model request and reply (`messages`), `reward_dict`, `total_reward`, `exhausted` (the rollout ran out of turns or context), and a `hub_url` to the Hub job, which has the sandbox logs. A `.error` file in its place has the reason Hub couldn't grade it. Read a few rewarded and unrewarded rollouts of the same task before deciding what the model is learning.

## Datasets That Won't Run

- Not published on Hub (local folders, registry names): no equivalent here.
- An agent that doesn't call the OpenAI Chat Completions API (`claude-code`).
- A verifier reporting several rewards, none named `reward`: rollouts are ungraded, and the error names the keys.
