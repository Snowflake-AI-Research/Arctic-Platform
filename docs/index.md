# Arctic Platform documentation

Reference docs for the post-training stack. High-level overview and install
live in the [project README](../README.md).

## Architecture

```
┌──────────────────────────────────────────────┐
│  Framework / script (CPU or GPU driver)      │
│  SFT client  ·  RL client (verl / SkyRL)     │
└──────────────────────┬───────────────────────┘
                       │ HTTP or Ray
                       ▼
┌──────────────────────────────────────────────┐
│  arctic_platform.common                      │
│  DeepSpeed workers · vLLM/ArcticInference    │
│  HTTP / Ray servers                          │
└──────────────────────────────────────────────┘
```

## Docs

| Doc | Contents |
|-----|----------|
| [**SFT**](sft.md) | Supervised fine-tuning — CPU client, wire batch, `sft` vs `sft_ce`, config |
| [**RL**](rl.md) | Reinforcement learning — engines, client API, ZoRRo, prompt-deduplicated packets, integrations |
| [**Common**](common.md) | Shared server infra — HTTP CLI, jobs/endpoints, DeepSpeed worker, metrics, env |
| [**Long-sequence tuning**](long-seqlen-tuning-guide.md) | Memory controls, tuning order, measured ceilings, and allocator diagnostics across `arctic-platform` and `dss-platform` |
| [**Model plugins**](model-plugins/spec.md) | Draft contract for bringing a new architecture as a plugin: manifest, hooks, SP/EP, weight sync, conformance |
| [**1P model onboarding**](model-plugins/first-party-onboarding.md) | Adapting the shared contract for first-party Day-0/Day-1 model onboarding (validated on Muse-Glimmer-30B) |
| [**Model contract feature coverage**](model-plugins/feature-coverage.md) | Code-backed production readiness scorecard, streaming export/LoRA/MoE proofs, 18-tier matrix, and honest gaps |

## Quick paths

- **SFT smoke (colocated):** see [sft.md § Quick start](sft.md#quick-start)
- **RL starter recipe:** [`recipes/rl/verl/simple/`](../recipes/rl/verl/)
- **SkyRL recipes:** [`recipes/rl/skyrl/`](../recipes/rl/skyrl/)
- **TRL recipes:** [`recipes/rl/trl/`](../recipes/rl/trl/) — on-prem GSM8K and [GSM8K on Cortex](../recipes/rl/trl/gsm8k_cortex/README.md)
- **verl plugin:** [`arctic_platform/integrations/verl/`](../arctic_platform/integrations/verl/)
- **ZoRRo Train design:** [`arctic_platform/rl/zorro_train/README.md`](../arctic_platform/rl/zorro_train/README.md)

## Install

The base install carries config models only; pick the extra for your backend:

```bash
pip install "arctic-platform[cortex]"   # drive Cortex training
pip install "arctic-platform[sft]"      # local training-only server
pip install "arctic-platform[rl]"       # ...plus the sampling stack
# or from a checkout:
pip install -e ".[rl]"
```

Details: [README § Installation](../README.md#installation).
