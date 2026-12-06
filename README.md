[![License Apache 2.0](https://badgen.net/badge/license/apache2.0/blue)](https://github.com/Snowflake-AI-Research/Arctic-Platform/blob/main/LICENSE)
[![PyPI version](https://badge.fury.io/py/arctic-platform.svg)](https://pypi.org/project/arctic-platform/)

<h3 align="center">
  <img src="docs/images/arctic_platform_logo.svg" width=500px><br>
</h3>

# Arctic Platform

**Open-source engine and client for post-training LLMs: SFT and RL on your own
GPUs or on Snowflake Cortex Training.**

Arctic Platform (AP) is the engine that powers
[Cortex Training](https://github.com/snowflakedb/cortex-training), Snowflake's
serverless service for customizing open-weight models. You can also run it on
your own GPUs. It gives you:

- **One client API, two runtimes.** The same client and config target either
  the managed Cortex Training service, from a CPU-only driver, or your own GPUs
  over Ray. Batch formats and some features still differ between the two; see
  [Status and roadmap](#status-and-roadmap).
- **A GPU engine built for post-training.** DeepSpeed training, vLLM + Arctic
  Inference sampling, and NCCL / CUDA-IPC weight sync between them.
- **Less redundant work in RL.** ZoRRo reuses shared prompts in training and
  shared KV prefixes in decoding, on supported models.
- **Framework adapters.** Your RL framework keeps its training loop. AP supplies
  training, sampling and weight sync.
- **Large-model support.** Native implementations of large MoE and
  hybrid-attention models, plus a generic Hugging Face path.

> **Status:** Beta. APIs are still converging, so pin a release. See
> [Status and roadmap](#status-and-roadmap) for what works today and where we
> are heading.

## Arctic Platform and Cortex Training

Cortex Training is the managed product: an SDK, the `cortex-training` CLI, a
model catalog and recipes. Its service runs the AP engine. AP is the open
engine plus a client that can reach either that service or your own GPUs.

```
 Cortex Training SDK & CLI          Your framework or loop
 (cortex-training repo)             (SkyRL, verl, TRL, Tinker, ...)
            │                                   │
            │                       ┌───────────▼───────────┐
            │                       │ Arctic Platform client│
            │                       └─────┬───────────┬─────┘
            │                    Cortex   │           │  On-prem
┌───────────▼─────────────────────────────▼───┐ ┌─────▼──────────────┐
│ Cortex Training service (managed)           │ │ Your GPU cluster   │
└───────────────────────┬─────────────────────┘ └─────┬──────────────┘
                        └──────────────┬──────────────┘
                   ┌───────────────────▼───────────────────┐
                   │ Arctic Platform engine                │
                   │ DeepSpeed training · vLLM + Arctic    │
                   │ Inference sampling · ZoRRo · models   │
                   └───────────────────────────────────────┘
```

Today the Cortex Training SDK calls the service directly. Its framework recipes,
such as Tinker, Harbor and SkyRL, are implemented here in AP and run through the
AP client. Only the managed service is hosted by Snowflake. Arctic Platform is
Apache-2.0; vendored third-party code keeps its own license.

## Quickstart

Pick the path that matches where you want to run.

| You want to... | Install | Start here |
|---|---|---|
| Fine-tune or run RL on Snowflake without managing GPUs | `pip install cortex-training` | [Cortex Training getting started](https://github.com/snowflakedb/cortex-training#getting-started) |
| Drive Cortex Training from your own loop or framework | `pip install "arctic-platform[cortex]"` | Standalone [RL](recipes/rl/standalone/README.md) and [SFT](recipes/sft/standalone/README.md) loops · [SkyRL GSM8K on Cortex](recipes/rl/skyrl/simple_gsm8k_cortex/README.md) · [Cortex backend guide](docs/cortex-integration.md) |
| Run RL on your own GPUs | The recipe's own environment setup | Single-GPU GSM8K with [SkyRL](recipes/rl/skyrl/simple_gsm8k/README.md) or [verl](recipes/rl/verl/simple/README.md) |
| Run SFT on your own GPUs | `pip install "arctic-platform[sft]"` | [2-GPU SFT demo](docs/sft.md#quick-start) |

Both Cortex paths need a Snowflake account with Cortex Training enabled. The
on-prem RL recipes need a framework checkout and pinned dependencies, which each
recipe README spells out.

### The client

A sketch of the API shape. The recipes above contain complete, runnable loops.

```python
from arctic_platform.client import ArcticClientConfig, ArcticRLClient, OnPremConfig, TrainingConfig

ds_config = {  # a minimal DeepSpeed config; docs/sft.md#quick-start has a fuller one
    "train_batch_size": 8,
    "zero_optimization": {"stage": 2},
    "bf16": {"enabled": True},
}

config = ArcticClientConfig(
    model_name="Qwen/Qwen3-4B",
    training_gpus=4,
    sampling_gpus=4,
    training=TrainingConfig(checkpoint_path="/data/my-run/ckpt", ds_config=ds_config),
    backend=OnPremConfig(),
)

with ArcticRLClient(config) as client:
    rollouts = client.generate(prompts=["Hello"], sampling_params={"max_tokens": 64})
    # Your loop scores the rollouts and builds a batch, then:
    # client.fwd_bwd(batch, processing=processing); client.step(); client.sync_weights()
```

On-prem, the driver needs `[rl]` installed and access to the GPUs through Ray.
To target Cortex instead, pass `backend=CortexConfig()`, which reads
`ARCTIC_CORTEX_HOST`, `_PAT`, `_DATABASE` and `_SCHEMA` from the environment; the
[Cortex backend guide](docs/cortex-integration.md) covers its batch format.

Your framework owns rollouts, rewards and advantages. AP runs the training,
sampling and optional log-prob engines and keeps the sampler's weights in sync
with the trainer. For SFT, use `ArcticSFTClient`; see [docs/sft.md](docs/sft.md).

## Framework integrations

| Framework | On-prem | Cortex | Where |
|---|---|---|---|
| [SkyRL](https://github.com/skyrl-project/SkyRL) | Yes. Recipes pin a Snowflake SkyRL fork. | Yes, on upstream `skyrl-v0.3.0` | [integrations/skyrl](arctic_platform/integrations/skyrl/) · [recipes/rl/skyrl](recipes/rl/skyrl/) |
| [verl](https://github.com/verl-project/verl) | Yes, as a plugin. The hooks it needs are merged upstream ([verl#6422](https://github.com/verl-project/verl/pull/6422)); the validated recipes still pin the Snowflake verl fork. | No | [integrations/verl](arctic_platform/integrations/verl/) · [recipes/rl/verl](recipes/rl/verl/) |
| [TRL](https://github.com/huggingface/trl) | Yes, through the in-tree adapter | Yes, through a recipe-local adapter | [integrations/trl](arctic_platform/integrations/trl/) · [recipes/rl/trl](recipes/rl/trl/) |
| [Tinker cookbook](https://github.com/thinking-machines-lab/tinker-cookbook) | No | Yes | [integrations/tinker](arctic_platform/integrations/tinker/README.md) |
| [prime-rl](https://github.com/PrimeIntellect-ai/prime-rl) | No | Yes, as a launcher with no fork | [integrations/prime_rl](arctic_platform/integrations/prime_rl/README.md) |
| Harbor tasks, OpenHands agents | No | Yes | [recipes/rl/harbor](recipes/rl/harbor/README.md) · [recipes/rl/openhands](recipes/rl/openhands/code_localization/README.md) |

Standalone [SFT](recipes/sft/standalone/README.md) and
[RL](recipes/rl/standalone/README.md) loops use the client directly with no
framework. Both currently target Cortex.

Want another framework? Open an issue describing the integration points you need.

## Core technology

- **ZoRRo Train.** In RL each prompt is sampled many times, so for long-context
  tasks 80-95% of the tokens in a batch can be repeated prompt tokens. ZoRRo
  Train processes each unique prompt once and matches the baseline within
  numerical precision. It runs on Qwen3 dense, MoE and hybrid models through the
  Hugging Face loader, not on the native loaders.
  [Design and supported models](arctic_platform/rl/zorro_train/README.md)
- **ZoRRo Inference.** Forest Cascade Attention reads a shared KV prefix once per
  group of requests instead of once per request during decode.
  [Design](arctic_platform/inference/vllm/attention/README.md)
- **Arctic Inference.** The sampling engine is a vendored copy of
  [Arctic Inference](https://github.com/snowflakedb/ArcticInference), a vLLM plugin,
  pinned to the same vLLM version as the training stack. It adds router replay
  for MoE RL and [Semi-Persistence](arctic_platform/inference/semi_persistence/README.md)
  model swapping.
- **Models.** Native implementations for Qwen3-MoE, Qwen3.5-MoE,
  Qwen3.8-Flash-Next, GLM-4 MoE, GLM-5.x, DeepSeek V4 / V4.1, MiniMax M2 and
  Nemotron-H. Compatible Hugging Face causal LMs use the generic loader, which
  also supports LoRA, Liger kernels and `torch.compile`. The
  [model options matrix](docs/models/matrix.md) lists which options each loader
  supports. For the models available on Cortex Training, see its
  [model catalog](https://github.com/snowflakedb/cortex-training/blob/main/model-catalog/README.md).

## Installation

Requires Python 3.12 or later. On-prem training and sampling need Linux and
NVIDIA GPUs with CUDA. On `main`, `[sft]` requires `torch>=2.9` and `[rl]` pins
`vllm==0.34.0`; check `pyproject.toml` for the pins in a given release.

| Extra | You get |
|---|---|
| `[cortex]` | The client only, for driving Cortex Training. Installs PyTorch but not DeepSpeed, Ray or vLLM. |
| `[sft]` | The training engine and server, including the optional SonicMoE kernels for BF16 MoE experts |
| `[rl]` | `[sft]` plus the Arctic Inference sampler and vLLM |
| `[verl]`, `[trl]` | `[rl]` plus the adapter's dependencies. The framework itself is installed separately. |
| `[tinker]`, `[prime-rl]` | `[cortex]` plus the adapter's dependencies |
| `[harbor]` | Harbor and the Snowflake Cortex Sandboxes environment. Combine with `[cortex]`. |
| `[gdn]` | Faster kernels for models with GatedDeltaNet layers, such as Qwen3.5 |

Importing code that needs an extra you have not installed raises an error naming
the one to install. `main` moves faster than PyPI releases, so install from
source for the latest:

```shell
git clone https://github.com/Snowflake-AI-Research/Arctic-Platform.git
cd Arctic-Platform
pip install -e ".[rl]"
```

## Repository map

| Area | Code | Docs |
|---|---|---|
| Client: `ArcticSFTClient`, `ArcticRLClient`, `AsyncArcticRLClient`, with Cortex and on-prem transports | [`arctic_platform/client/`](arctic_platform/client/) | [Cortex backend](docs/cortex-integration.md) |
| Training engine: DeepSpeed workers, optimizer, LoRA, packing, loss registry | [`arctic_platform/common/`](arctic_platform/common/) | [Common](docs/common.md) · [Packing](docs/packing.md) |
| Models and loaders | [`arctic_platform/model/`](arctic_platform/model/) | [Model options matrix](docs/models/matrix.md) |
| SFT | [`arctic_platform/sft/`](arctic_platform/sft/) | [SFT](docs/sft.md) |
| RL: GRPO and custom losses, weight sync, ZoRRo Train | [`arctic_platform/rl/`](arctic_platform/rl/) | [RL](docs/rl.md) |
| Inference: Arctic Inference, router replay, Semi-Persistence | [`arctic_platform/inference/`](arctic_platform/inference/) | |
| Framework adapters | [`arctic_platform/integrations/`](arctic_platform/integrations/) | Per-adapter READMEs |
| Correctness harness for qualifying new models and configs | [`arctic_platform/correctness/`](arctic_platform/correctness/) | |
| Recipes | [`recipes/`](recipes/) | Per-recipe READMEs |

## Status and roadmap

AP is in Beta. This section says what works today, where the rough edges are, and
where we are heading. The roadmap is a direction, not a set of dated commitments.

### Where things are

| Area | Today |
|---|---|
| **RL** | Works on both backends. GRPO losses (`grpo`, `ap_grpo` and variants) plus a registry for custom losses. SkyRL, verl and TRL run on-prem, and SkyRL, TRL, Tinker, prime-rl and Harbor run on Cortex. |
| **SFT** | Works on both backends. The standalone SFT loop runs on Cortex; the on-prem path is the 2-GPU demo. |
| **Other training paradigms** | Distillation recipes run on Cortex Training. Preference optimization such as DPO is not in AP yet. |
| **Models** | Native loaders for large MoE and hybrid-attention models, plus the generic Hugging Face path. The [options matrix](docs/models/matrix.md) shows what each loader supports. |
| **Efficiency** | ZoRRo Train covers Qwen3 on the Hugging Face loader. ZoRRo Inference is in the sampler. |
| **Correctness** | A harness checks gradients, optimizer steps, checkpoint resume, weight sync and router replay. It is used to qualify new models and configs. |
| **Client** | `arctic_platform.client` is the target API. The older `arctic_platform.rl` client remains for a few ops. |

### Known differences and limits

- **Backends share core ops, not batches.** Cortex and on-prem share the core
  training and sampling operations but take different `fwd_bwd` batches, and
  some features exist on only one side (streaming generation, for example, is
  Cortex-only). The standalone loops therefore run on Cortex only.
- **Cortex RL regime.** The Cortex backend has no KL-to-reference and no
  colocation; sleep/wake calls do nothing. Details and limits are in
  [docs/cortex-integration.md](docs/cortex-integration.md).
- **Two client stacks.** New code should use `arctic_platform.client`. The legacy
  `arctic_platform.rl` client still carries a few ops the unified client lacks
  (`weight_norm`, log-prob sleep/wake, `empty_training_cache`), and SkyRL's
  on-prem entrypoint still uses it.

### Where we are heading

- **One client, one batch format.** Converge the Cortex and on-prem batch
  formats so a recipe runs on either backend. Move the remaining legacy ops onto
  `arctic_platform.client`, retire the legacy RL client and the temporary wire
  adapters, and bring the standalone SFT and RL loops to on-prem.
- **More training paradigms.** Go beyond SFT and GRPO to distillation and
  preference optimization, with losses you can contribute through the registry.
- **Faster model onboarding.** Make adding a model repeatable: a DeepSpeed-compatible
  implementation, standard per-model training configurations, and
  correctness and performance checks. Broaden ZoRRo Train beyond Qwen3.
- **More integrations and recipes.** Add frameworks such as Axolotl and unsloth,
  move the verl and SkyRL recipes off their forked pins, and grow the set of
  tested recipes across paradigms, model sizes and scales.
- **Customization.** Keep the engine open so you can change a loss, a model
  or an optimization and run your own branch.

Want to shape the roadmap? Open an issue or send a PR.

## Contributing

Contributions are welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md) and the
[style guide](STYLE_GUIDE.md), or pick up a
[good first issue](https://github.com/Snowflake-AI-Research/Arctic-Platform/issues?q=state%3Aopen%20label%3A%22good%20first%20issue%22).
Report bugs and ask questions in
[Issues](https://github.com/Snowflake-AI-Research/Arctic-Platform/issues).

## Citation

If you use Arctic Platform in your research, please consider citing:

```bibtex
@misc{arctic_platform_2025,
  title={Arctic Platform: Simplifying and Accelerating Post-Training for LLMs},
  author={Snowflake AI Research},
  year={2025},
  howpublished={\url{https://github.com/Snowflake-AI-Research/Arctic-Platform}}
}
```

## License

Apache License 2.0. See [LICENSE](https://github.com/Snowflake-AI-Research/Arctic-Platform/blob/main/LICENSE).
Vendored third-party code keeps its original license; see the `NOTICE` and
`LICENSE` files next to it.
