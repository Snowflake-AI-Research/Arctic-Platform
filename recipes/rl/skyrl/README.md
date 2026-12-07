# Arctic RL × SkyRL Recipes

End-to-end recipes for training models with [Arctic RL](../../../arctic_platform/rl/)
on top of [SkyRL](https://github.com/NovaSky-AI/SkyRL).

Available recipes:
  * [Simple (GSM8K)](simple_gsm8k) — smallest end-to-end loop, one GPU, no Ray/hostfile
  * [Simple (GSM8K) on Cortex](simple_gsm8k_cortex) — the same loop with training and sampling dispatched to Cortex Training sub-jobs; the driver needs no GPU
  * [Txt2SQL (BIRD)](txt2sql) — single-node 8B **+** 4-node 32B ARL, with an FSDP A/B baseline (the blog ~2.38× speedup run)
  * [Long-context QA (LoongRL)](long_context_qa) — single-node 8B **+** 4-node 32B ARL, with an FSDP A/B baseline (locally measured 2.17× speedup)

These recipes drive SkyRL's GRPO trainer with the Arctic RL backend (ZoRRo train + Forest
Cascade Attention + Arctic-Inference speculative decoding).

## Install

Each recipe is a standalone folder with its own `requirements.txt`, `overrides.txt`,
`download_data.py`, launchers, and README. Same env across all three — build it
once, `conda activate skyrl_arl`, and any recipe launches from bare `python`.

[Simple (GSM8K) on Cortex](simple_gsm8k_cortex) is the exception: none of this
section applies to it. Its launcher resolves dependencies itself through
`uv run --isolated`, and it runs on the Snowflake SkyRL fork at its own pin (see its README), so it needs neither
the conda env nor the pin below. Follow
[its own README](simple_gsm8k_cortex/README.md) instead.

1. **Clone SkyRL at the pinned commit** on the ``arctic-rl-public`` branch. The
   launchers dispatch from `$SKYRL_HOME/integrations/arctic_rl/`, which is not
   shipped in the pip-installed `skyrl` package — a checkout is required.

   ```bash
   git clone https://github.com/Snowflake-AI-Research/SkyRL
   cd SkyRL && git checkout 7636101a71f1849b6127ee10232fb277d2f31174 && cd ..
   export SKYRL_HOME=$PWD/SkyRL
   ```

   ``arctic-rl-public`` ships the verified BIRD Arctic-RL + FSDP recipes; later
   commits on ``main`` / ``novasky-main`` call
   ``nn.Module.named_non_persistent_buffers`` (not in any released PyTorch as
   of 2026-06) and break the FSDP path.

   Still true as of 2026-09. ``integrations/arctic_rl/`` has since landed
   upstream in ``NovaSky-AI/SkyRL``, which makes the fork look redundant. Keep
   the pin anyway: the commit is **not reachable from any upstream ref**
   (diverged from ``main``: 41 ahead, 325 behind), so a plain clone of upstream
   cannot check it out — the GitHub API resolves the sha only because forks
   share object storage — and it is the checkout these recipes were validated
   against.

   The ``skyrl-v0.3.0`` breakage is narrower than the paragraph above suggests,
   checked at the tag. The ``named_non_persistent_buffers`` call sits in the
   ``meta_init`` branch of
   ``skyrl/backends/skyrl_train/workers/model_wrapper.py``, which only an FSDP
   worker's model construction reaches, so it breaks the ``fsdp_*_entry.py``
   A/B baselines and nothing else here. ``ArcticRLExp._setup_trainer`` replaces
   trainer setup outright — ``ArcticPPOTrainer`` against an inference-engine
   stub, GPU work delegated to the server — so neither the ARL nor the
   Cortex-dispatched path constructs a local FSDP worker. See
   [`simple_gsm8k_cortex/`](./simple_gsm8k_cortex/README.md).

2. **Install pinned Python deps** into a fresh conda env:

   ```bash
   conda create -y -n skyrl_arl python=3.12.13
   conda activate skyrl_arl
   pip install -q uv
   uv pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128 -U
   uv pip install -r <recipe>/requirements.txt --override <recipe>/overrides.txt
   ```

   > **CUDA toolkit for CPU-offload.** The 8B/32B launchers set
   > `offload_optimizer=true`, so DeepSpeed JIT-builds its `CPUAdam` op and
   > asserts the system CUDA toolkit matches torch's (`cu128`). If your default
   > `nvcc` is a *different major* (e.g. a box where `/usr/local/cuda` → 13.x),
   > point `CUDA_HOME` at a 12.x toolkit before launching — 12.8/12.9 are in
   > DeepSpeed's same-major allow-list:
   >
   > ```bash
   > export CUDA_HOME=/usr/local/cuda-12.9   # any 12.x matching torch's cu128
   > export PATH="$CUDA_HOME/bin:$PATH"
   > ```
   >
   > The 0.6B `simple_gsm8k` recipe doesn't offload, so it needs none of this.

3. **(Hopper only) Install FlashAttention-3.** Both 4-node 32B launchers
   default to `ATTN_IMPL=flash_attention_3` for the 2× speedup vs FSDP. Grab
   PyTorch's [official FA3 wheel](https://dev-discuss.pytorch.org/t/flash-attention-3-wheels/3322)
   matching your CUDA build:

   ```bash
   uv pip install flash-attn-3 --index-url https://download.pytorch.org/whl/cu128
   ```

   (`cu126`, `cu130` indices also available.) Skip this on A100/L40S and
   launch with `ATTN_IMPL=flash_attention_2` — the 8B iteration launchers
   already default to FA2.

4. **Run** — `cd <recipe>/`, follow its README for data prep, then `bash run_*.sh`.

## Anatomy of a recipe

Every recipe is a standalone folder that depends only on `$SKYRL_HOME` for the
actual Arctic RL × SkyRL library (config/trainer/generator/envs). How much
recipe-local Python it vendors on top of that depends on whether it needs to
register a custom env and whether it ships an FSDP A/B baseline:

- **`arctic_rl/`** shim — recipe-local package whose `entrypoint.py` is what
  the ARL launchers dispatch to (`trainer.override_entrypoint=arctic_rl.entrypoint`).
  Wraps upstream's `ArcticRLExp` but re-defines the `@ray.remote skyrl_entrypoint`
  task so workers import *this* package on deserialization, triggering env
  registration in the worker's address space.
- **`fsdp_<name>_entry.py`** — FSDP-native sibling of `arctic_rl/entrypoint.py`.
  What the FSDP A/B launcher dispatches to. Same three-interpreter registration
  dance through `BasePPOExp` instead of `ArcticRLExp`.
- **`sitecustomize.py`** — auto-import hook picked up by Python's `site.py`.
  Registers envs in the `ProcessPoolExecutor` spawn children that the
  reward-scorer spins up.

`txt2sql/` carries all three (`arctic_rl/` + `fsdp_bird_entry.py` +
`sitecustomize.py`); `long_context_qa/` carries all three **and** additionally
vendors its own env package under `arctic_rl/envs/` because `long_context_qa`
isn't registered upstream (`txt2sql/` reuses upstream's
`integrations.arctic_rl.envs` for `bird`/`bird_sql`).

`simple_gsm8k/` is the exception: it ships **zero recipe-local Python**. GSM8K
is registered by upstream `skyrl_gym`, so its launcher points
`trainer.override_entrypoint` straight at upstream's
`integrations.arctic_rl.entrypoint` and needs no `arctic_rl/` shim. Being
single-GPU it has no FSDP A/B baseline (`fsdp_<name>_entry.py`), and its
built-in reward runs in-process so it needs no `sitecustomize.py` either.

The actual Arctic RL × SkyRL machinery (config/trainer/generator) is *not*
vendored — it lives in `$SKYRL_HOME/integrations/arctic_rl/`. Launchers put
`$SKYRL_HOME` and the recipe dir on `PYTHONPATH` so both are importable
side-by-side.
