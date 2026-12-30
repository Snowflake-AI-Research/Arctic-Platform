[![License Apache 2.0](https://badgen.net/badge/license/apache2.0/blue)](https://github.com/Snowflake-AI-Research/Arctic-Platform/blob/main/LICENSE)
[![PyPI version](https://badge.fury.io/py/arctic-platform.svg)](https://pypi.org/project/arctic-platform/)

<h3 align="center">
  <img src="docs/images/arctic_platform_logo.svg" width=500px><br>
</h3>

# Arctic Platform

**Open-source software for post-training LLMs with SFT and RL, on your own GPUs
or on Snowflake Cortex Training.**

Arctic Platform (AP) fine-tunes large language models, with
supervised fine-tuning (SFT) and reinforcement learning (RL). You can run it on
your own GPUs. It is also the engine behind
[Cortex Training](https://github.com/snowflakedb/cortex-training), Snowflake's
serverless service for customizing open-weight models.

What AP provides:

- **One API for both places it runs.** You write your training code against
  the AP client. On Cortex Training, that code can run on a CPU-only machine; on
  your own GPUs, AP uses Ray. Batch formats and a few features still differ
  between the two; see [Ongoing work](#ongoing-work).
- **Training and sampling in one engine.** AP trains with DeepSpeed, generates
  with vLLM and Arctic Inference, and moves updated weights from training to
  sampling over NCCL or CUDA-IPC.
- **Less repeated work in RL.** In RL, many responses share the same prompt.
  On supported models, ZoRRo processes that prompt once during training and
  shares its KV cache during generation.
- **Works with RL frameworks.** Frameworks such as SkyRL, verl and TRL keep
  their own training loops and call AP for training, sampling and weight sync.
- **Large models.** AP has its own implementations of large mixture-of-experts
  (MoE) and hybrid-attention models, and loads other models through Hugging
  Face.

> **Status:** Beta. APIs are still converging, so pin a release. See
> [Ongoing work](#ongoing-work) for known limits and where we are heading.

## Arctic Platform and Cortex Training

Arctic Platform has two parts: an engine that trains and samples from models on
GPUs, and a client that sends work to the engine. The engine trains with
DeepSpeed, samples with vLLM and Arctic Inference, and syncs updated weights
from training to sampling.

The engine runs in two places. Snowflake runs it as the Cortex Training
service, which is managed for you. You can also run it on your own GPU cluster
with Ray. The client reaches either one with the same operations: `fwd_bwd`,
`step`, `generate`, `sync_weights` and `save_checkpoint`.

You use Cortex Training through the open-source `cortex-training` repo, which
has the Python SDK, the `cortex-training` CLI and terminal UI, a model catalog
and recipes. The SDK, CLI and quickstart recipes call the Cortex Training
service directly. Framework recipes such as Tinker, Harbor and SkyRL are in
this repo and go through the AP client, as does any training loop you write
yourself.

<p align="center">
  <img src="docs/images/arctic_platform_architecture.svg" alt="Arctic Platform architecture: the open-source Cortex Training SDK, CLI and quickstart recipes call the managed Cortex Training service directly; its framework recipes and your own framework or loop use the open-source Arctic Platform client, which reaches the Cortex Training service or your own GPU cluster; both run the open-source Arctic Platform engine for training, sampling, and models and losses." width="900">
</p>

Only the Cortex Training service is hosted by Snowflake. AP and the
`cortex-training` repo are Apache-2.0; vendored third-party code keeps its own
license.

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
`vllm==0.35.0` and `vllm-omni==0.35.0rc1`; check `pyproject.toml` for the pins in a given release. For pip
installs of `[inference]` or `[rl]`, install PyTorch first and use
`--no-build-isolation` to build kvcached. pip installs kvcached from PyPI, which
does not yet support vLLM 0.35; uv installs the pinned adapter commit from
`[tool.uv.sources]`.

| Extra | You get |
|---|---|
| `[cortex]` | The client only, for driving Cortex Training. Installs PyTorch but not DeepSpeed, Ray or vLLM. |
| `[sft]` | The training engine and server, including the optional SonicMoE kernels for BF16 MoE experts |
| `[rl]` | `[sft]` plus the Arctic Inference sampler, vLLM and vLLM-Omni |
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

## Ongoing work

AP is in Beta: interfaces may change between releases, so pin a release. We are
working on:

- **One client, one batch format.** Cortex and on-prem share core ops but take
  different `fwd_bwd` batches, so the standalone SFT and RL loops run on Cortex
  only. We are converging the formats, moving the remaining ops off the legacy
  `arctic_platform.rl` client, and bringing the standalone loops on-prem.
- **Closing backend gaps.** The Cortex backend has no KL-to-reference or
  colocation, and on-prem LoRA cannot yet sync adapters to a sampler. See
  [docs/cortex-integration.md](docs/cortex-integration.md) for the Cortex
  limits.
- **More training paradigms.** GRPO and SFT are supported today, and
  on-policy distillation runs on Cortex. Next are a distillation recipe in AP
  and preference optimization such as DPO, with losses you can contribute
  through the registry.
- **Faster model onboarding.** Making a new model repeatable, with standard
  configurations and correctness checks, and broadening ZoRRo Train beyond the
  Qwen3 family.
- **More recipes and integrations.** Moving the verl and SkyRL recipes off
  pinned forks, growing the set of tested recipes, and exploring more
  frameworks. Adapter PRs are welcome.

This is a direction, not a set of dated commitments. The engine is open, so you
can change a loss, a model or an optimization and run your own branch on
self-hosted AP. Want to shape the work? Open an issue or send a PR.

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
