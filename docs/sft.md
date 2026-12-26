# Arctic Platform SFT

Supervised fine-tuning (SFT) on Arctic Platform: a **CPU-only client** drives
a remote DeepSpeed training server over HTTP (default) or Ray. The client owns
the data loop; the server owns model weights, forward/backward, and the
optimizer.

Docs index: [index.md](index.md) · Shared server: [common.md](common.md) · RL: [rl.md](rl.md)

```
┌──────────────────────────────────────────────┐
│  Client process (CUDA_VISIBLE_DEVICES= ok)   │
│  tokenize / collate → ArcticSFTClient        │
│                     fwd_bwd / step / save    │
└──────────────────────┬───────────────────────┘
                       │ HTTP or Ray
                       ▼
┌──────────────────────────────────────────────┐
│  Arctic Platform server (GPUs)               │
│  plan calls → DeepSpeed workers              │
│    → execute_calls → run_sft_pipeline        │
│    → sft / sft_ce loss                       │
└──────────────────────────────────────────────┘
```

SFT is training-only (no sampling / log-prob / vLLM). Shared server
infrastructure lives under `arctic_platform.common`; SFT-specific code under
`arctic_platform.sft`.

## Quick start

In-process Ray server:

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m arctic_platform.sft.examples.run_sft_demo --training-gpus 2
```

Or drive the client yourself:

```python
from arctic_platform.client import TrainingConfig
from arctic_platform.sft import ArcticSFTClient, ArcticSFTClientConfig

config = ArcticSFTClientConfig(
    model_name="NousResearch/Llama-3.2-1B",
    training_gpus=2,
    training=TrainingConfig(
        checkpoint_path="/data-fast/my-run/ckpt",  # required for new jobs
        ds_config={
            "train_micro_batch_size_per_gpu": 1,
            "train_batch_size": 2,
            "gradient_accumulation_steps": 1,
            "zero_optimization": {"stage": 2},
            "bf16": {"enabled": True},
            "optimizer": {
                "type": "AdamW",
                "params": {"lr": 1e-5, "betas": [0.9, 0.999], "weight_decay": 0.0},
            },
        },
    ),
)

client = ArcticSFTClient(config)
try:
    for _ in range(steps):
        out = client.train_step(wire_batch)  # fwd_bwd + step; metrics is the union
        print(out["metrics"]["loss"], out["metrics"].get("grad_norm"))
    client.save_checkpoint()
finally:
    client.shutdown()
```

## Package layout

| Path | Role |
|------|------|
| `arctic_platform/client/requests.py` | Every op -> `Request` builder (the op vocabulary) |
| `arctic_platform/client/base.py` | `_ArcticClientCore` + the `ArcticClient` / `AsyncArcticClient` op surfaces |
| `arctic_platform/client/sft.py` | `ArcticSFTClient`, `ArcticSFTClientConfig`, `train_step` / `merge_sft_step_metrics` |
| `arctic_platform/client/config.py` | `ArcticClientConfig` (shared by SFT and RL) |
| `arctic_platform/sft/processor.py` | `run_sft_pipeline`, `sft` / `sft_ce` losses |
| `arctic_platform/sft/examples/` | HTTP/Ray demos |
| `arctic_platform/common/` | DeepSpeed worker, HTTP/Ray servers, utils, loss registry |

## Client API

`ArcticSFTClient` subclasses `ArcticClient`, so it carries the full shared (blocking) op surface. The SFT-specific part is the default loss contract on the two forward ops, plus `train_step` which returns one merged `metrics` dict.

Use `ArcticSFTClientConfig` rather than the shared `ArcticClientConfig`: it adds
no fields, only validators requiring `training_gpus > 0` and a
`training.checkpoint_path` (both waived when reconnecting via `training_job_id`),
so a bad config fails before any job or GPU is claimed. The shared config stays
permissive because RL needs both exemptions.

| Method | Meaning |
|--------|---------|
| `fwd_bwd(batch, processing=None)` | Forward + loss + backward. Defaults `processing` to `{"loss_fn": "sft"}`. Returns `metrics` from the loss pipeline (at least token-mean `loss`). |
| `fwd_no_grad(batch, processing=None)` | Forward + loss, no backward (eval). Same `metrics` shape as `fwd_bwd`. Narrower than the base, which also takes `reference_model` for the log-prob engine an SFT run never allocates. |
| `step(learning_rate=None)` | One optimizer update. LR is normally server-authoritative (set at engine init from `ds_config` + scheduler); an unset value is omitted from the wire. Returns optimizer `metrics` (at least `grad_norm`). |
| `train_step(batch, processing=None)` | `fwd_bwd` + `step` with one merged `metrics` dict (same contract as RL `update_actor`: step first, then fwd_bwd keys win). |
| `save_checkpoint(path=..., step=..., export_hf=...)` | Save (inherited unchanged from `ArcticClient`, so pass these by keyword). `path` overrides the job's `checkpoint_path` when given. |
| `load_checkpoint(path=None, step=None, universal_checkpoint_resize=False)` | Restore weights/optimizer/LR/step. `universal_checkpoint_resize=True` also loads a ZeRO-1/2 checkpoint saved at another DP size, through a DeepSpeed universal checkpoint. |
| `generate(prompts, ...)` / `sync_weights()` | Sampling ops; require `sampling_gpus > 0`. |
| `reconnect_config()` | Config that reattaches to these jobs (job ids set). |
| `shutdown()` | Tear down transport / local server. |

`training.checkpoint_path` is **required** to start a new training job (the
server asserts on it at init and at save). Reconnects via `training_job_id`
inherit the existing job's path.

## Wire batch

Every `fwd_bwd` / `fwd_no_grad` sends this shape. Tensors stay on **CPU** —
the client must not touch CUDA.

```python
{
    "batch": [                              # microbatches (list), or one dict
        {
            "input_ids": LongTensor[B, S_i],
            "attention_mask": LongTensor[B, S_i],  # optional; segment ids mark packed documents
            "labels": LongTensor[B, S_i],          # -100 = ignore (prompt / pad)
            "position_ids": LongTensor[B, S_i],    # optional; restarts mark packed documents
        },
        # ...
    ],
    "meta": {
        "pad_token_id": int,
        "sample_packing": bool,             # optional, accepted and ignored
    },
    "processing": {"loss_fn": "sft"},       # or "sft_ce"
}
```

SFT requests run like RL requests: the server cuts the request into DP shards
and plans each shard's packed model calls (token-balanced, or within the job's
token budget; see [Model calls and prefix sharing](rl.md#model-calls-and-prefix-sharing)),
and the worker runs them with `execute_calls`. Before that, the
server's SFT batching callback makes the request one `[B, S]` row per document:

- A list of microbatches is concatenated; its split does not set the model
  calls, so `len(batch)` need not equal `gradient_accumulation_steps`. Every
  microbatch must carry the same tensors besides `attention_mask` and
  `position_ids`, which each microbatch may omit.
- Every row's first label is masked. The model never predicts a row's first
  token; in a packed call it would be predicted from the previous row.
- A document without targets (`labels == -100` everywhere) adds nothing to
  the loss and is dropped, except that a row without targets keeps its first
  document. Every row with tokens so keeps at least one document; an all-pad
  row is dropped. The request needs at least as many rows left as DP workers.
- `meta["global_num_tokens"]` becomes the request's target count. A request
  without targets trains nothing: every call's loss is scaled to 0.

Missing `labels` raises a clear `ValueError`, and so does a request without
the `batch` or `kwargs` envelope, `meta["labels_are_shifted"]` (labels must
follow the HuggingFace convention, `labels[s]` the token at `s`), a batch value that is neither a tensor nor
`None` (which is skipped), a tensor
that is neither `[B, S, ...]` nor `[B]`, a label other than -100 on a padding
cell, and a document whose `position_ids` do not count 0, 1, ... from its first
token (so a left-padded row must start its `position_ids` at 0 on its first
real token, not count the padding). So does a loss-weight key (any key
ending in `_mask` other than `attention_mask`, or one of `LOSS_WEIGHT_KEYS`
such as `logprob_weights_shifted`) or `prompts`, with which the planner shares
prompt prefixes across rows. All-masked labels contribute
`(loss.sum=0, loss.tokens=0)` so they cancel cleanly in the global
token-mean. Training with `sft` needs a model whose loss honors
`num_items_in_batch`: a call without targets passes `num_items_in_batch=1` to
keep the model's zero loss on the graph, and a non-finite loss there is
refused when training (a forward-only call reports it as 0).

The worker refuses an SFT request that bypasses the planned calls: a
microbatch list that skipped the batching callback, or `zorro_train_enable`,
which the batching callback already refuses before dispatch.
A model call also needs the stamped `global_num_tokens` and `dp_size`.

### Sample packing

When Axolotl `sample_packing: true`, each dataloader row is a concatenated
multi-document sequence with **`position_ids` that reset to 0 at each document
boundary** (or a segment-id `attention_mask`). The Arctic trainer forwards
those `position_ids` and sets `meta["sample_packing"]=True`; the server cuts
rows on the restarts (or segment-id changes) whether or not the flag is set. A
row with neither trains as one document.

The batching callback cuts each such row into one row per document, and the
server packs them into model calls itself, keeping documents apart. The model
calls pack only real tokens, but the documents travel to the workers as rows
padded to the request's longest document, so a packed request grows by about
its documents per row on the server, through Ray and into each rank's
host-to-device copy. The callback refuses a request that would grow past both
`MAX_PADDED_GROWTH` (8) times the cells it arrived as and `PADDED_CELLS_FLOOR`
(2^26) cells; send fewer documents per request, or keep long documents in their
own requests. The target
from one document's last token to the next document's first is dropped, as it
is for any two rows.

## Loss functions: `sft` vs `sft_ce`

Both compute the same causal-LM cross-entropy over unmasked tokens
(`labels != -100`). The difference is **who computes it** and **how the mean
is normalized**.

### `sft` — trust HuggingFace's loss (default)

1. Forwards `labels` into the HF causal LM.
2. Reads `outputs.loss` (HF's internal shift + CE with `ignore_index=-100`),
   a token-mean over one model call.
3. Its packed reduction scales each call's mean by the call's share of the
   request's targets (`× dp_size`, which DeepSpeed's averaging undoes), so the
   gradient is the request's **global token-mean** however the calls are cut.
4. Metrics reconstruct `loss.sum = loss × n_valid` for the reported
   token-mean.

**Behaviour change.** The worker's earlier per-microbatch loop backpropagated
each microbatch's token mean unscaled and DeepSpeed averaged the ranks, so the
`sft` gradient was the ranks' mean of the sum of their microbatches' means:
about `gradient_accumulation_steps` × the token mean, and weighted per rank
rather than per token. It is now the request's token mean. Adam and AdamW
normalize the gradient's scale away, so their update barely changes, but
`grad_norm` is about that factor smaller under `gradient_accumulation_steps > 1`:
a gradient clipping threshold tuned for the earlier `sft` clips less, and SGD's
update shrinks by that factor. `sft_ce` already divided by the request's
target count; it changes only where the callback masks a document's first
label: the target between sample-packed documents, and a left-padded row's
first real token, which that loop predicted from a pad cell. A left-padded row
sent without `position_ids` also now takes positions 0, 1, ... from its first
real token rather than from its first column; rotary embeddings ignore that
shift, absolute position embeddings do not.

Both losses also now keep sample-packed documents apart under any setup. The
earlier loop kept them apart only with `flash_attention_2` and one row per
DeepSpeed microbatch; a run outside that (more rows per microbatch, another
attention implementation, or a forwarded mask) let a packed document attend to
the documents before it, and its gradient changes accordingly.

A direct caller of `sft_ce_loss`, or of `run_sft_pipeline` with `sft_ce`, that
sets `meta["global_num_tokens"]` must also set `meta["dp_size"]`; a count below
the call's own targets is refused, and a count of 0 scales the loss to 0 rather
than to the per-shard mean.

### `sft_ce` — recompute CE from logits

1. Does **not** pass `labels` to the model (skips HF's CE).
2. Takes raw `logits`, shifts them, and sums the targets' negative
   log-probabilities in fp32 (the shared logprob core, the same as the
   `compute` / `memory` modes below).
3. Divides the sum by `meta["global_num_tokens"]` (× `dp_size`), a true
   **global token-mean** across DP ranks and model calls, scaled so
   DeepSpeed's gradient all-reduce (which *averages*) still yields the right
   grads. Each call's loss is its share, so the calls' losses add up
   (`NORMALIZES_BY_REQUEST_TOKENS`).

The server's batching callback stamps `global_num_tokens`.

### Comparison

| | `sft` | `sft_ce` |
|---|---|---|
| Source of loss | HF `outputs.loss` | Explicit CE on logits |
| Normalization | Global token-mean (packed reduction) | Global token-mean (in the loss) |
| Extra cost | None | Softmax / CE over vocab |
| Select via | `processing={"loss_fn": "sft"}` | `processing={"loss_fn": "sft_ce"}` |

Both give the same gradient up to fp details (HF's CE kernel vs the shared
fp32 logprob core), and both work with a token budget.

Both emit paired `loss.sum` / `loss.tokens` metrics; the HTTP/Ray servers collapse those into a single global token-mean `metrics["loss"]` for the client. `step()` adds optimizer metrics (`grad_norm`); `train_step` / `merge_sft_step_metrics` combine both into one dict (RL `update_actor` does the same).

### `sft_ce` memory strategy (`logits_optimization`)

`sft_ce` normally materializes the full `[B, S, V]` logits and runs an fp32 CE
over them. For large vocab / long sequences that tensor dominates activation
memory. The `logits_optimization` knob (forwarded on the wire as
`processing.config.logits_optimization`, default `none`) trades it off using the
shared primitives in `arctic_platform/common/utils/tiled_logits.py` — the same
code the RL/ZoRRO logprob path uses:

| Mode | Full `[B,S,V]` logits? | How |
|------|------------------------|-----|
| `none` | Yes | Classic `sft_ce_loss` on `outputs.logits` |
| `compute` | Once | Full logits, but the softmax follow-up runs in token chunks bounded by `logits_optimization_peak_mem_size_in_gib` |
| `memory` | Never | Hidden states are tiled through the LM head under `no_grad` and replayed in backward (`TiledLogProbEntropy`) |

For `compute` / `memory` the server forwards with `output_hidden_states=True`
and `logits_to_keep=1` (HF projects only the last token), then computes the CE
straight from `hidden_states[-1]` (post-final-norm). The next-token shift and
`-100` masking happen in `sft_ce_sum_from_hidden`, and the same
`global_num_tokens` / `dp_size` scaling as `none` is applied, so the loss and
gradients match the full-logits path. `memory` requires the DeepSpeed engine
(tied lm-head / embedding grad bookkeeping) — always true on the server.

Only relevant to `sft_ce`; the default `sft` loss uses HF's own fused CE and
ignores this knob.

## Config reference (`ArcticClientConfig`)

SFT and RL share one config. Engine knobs are nested rather than flattened:
connection settings live on `backend`, DeepSpeed settings on `training`, and
vLLM settings on `sampling`.

| Field | Default | Notes |
|-------|---------|-------|
| `model_name` | **required** | HF model id |
| `training_gpus` | `0` | Server training GPUs (or set `training_job_id` to reconnect) |
| `max_seq_len` | `8192` | Max sequence length (training + sampling) |
| `backend.colocate` | `false` | Share GPUs between training and sampling |
| `training.checkpoint_path` | **required** for new jobs | Server-side checkpoint dir |
| `training.ds_config` | `null` | DeepSpeed config (optimizer, scheduler, micro-batch, ZeRO, bf16, …) |
| `training.ds_worker_config` | `null` | e.g. `attn_implementation`, `enable_gradient_checkpointing` |
| `training.peft` | `null` | PEFT adapter config; `null` selects dense training, `{}` is invalid. On-prem supports training; Cortex also supports adapter sampling/sync |
| `training.cuda_ipc` / `training.low_memory` | `false` / `false` | Colocated weight-sync strategy (only with `sampling_gpus > 0`), set on the training job at init; `sync_weights(cuda_ipc=…, low_memory=…)` overrides one call |
| `sampling_gpus` / `sampling.vllm` | `0` / `{}` | Optional vLLM sampling job for `generate` / `sync_weights` |
| `training_job_id` / `sampling_job_id` | `null` | Reattach to existing jobs |
| `backend.request_timeout` / `backend.poll_timeout` / `backend.job_ready_timeout` | 1800 / 1800 / 1800 | Cortex-only HTTP, operation polling, and job readiness limits in seconds |
| `backend.idle_timeout_seconds` / `backend.pending_timeout_seconds` | server default (1800 / 86400) | Cortex-only: the server reclaims an idle job, and fails one still waiting for capacity |

The LR scheduler's total optimizer-step count is DeepSpeed's `total_num_steps`
inside `ds_config`. Set it to the real step budget, not epoch count.

Because the config is shared, `ArcticSFTClient` also accepts a `CortexConfig`
backend and a log-prob job; neither is used by a plain SFT run.

For on-prem LoRA training, set `training.peft` in the typed config:

```python
from arctic_platform.client import TrainingConfig

training = TrainingConfig(
    checkpoint_path="/data-fast/checkpoints/qwen-lora",
    ds_worker_config={"attn_implementation": "flash_attention_3"},
    peft={
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": 8,
        "lora_alpha": 16,
        "target_modules": ["q_proj", "v_proj"],
    },
)
```

Pass this `training` to `ArcticSFTClientConfig` with an `OnPremConfig` backend,
`training_gpus=1` and `sampling_gpus=0`. The client forwards the adapter config
to the model's PEFT patch, which runs before DeepSpeed and optimizer creation.
Canonical PEFT type names such as `LORA` and legacy names such as `Lora` are
accepted. An omitted config or `None` disables PEFT; a supplied config must
include `peft_type`.

On-prem adapter sync to a sampler is not implemented yet, so combining PEFT
with a sampling allocation or sampling job ID is rejected. A separate log-prob
job uses the unadapted base model. The custom Qwen3.5 MoE loader also rejects
this PEFT patch pending its expert-adapter integration.

## GPU visibility

On-prem runs the Ray server in the client process, so the client must see the
training GPUs (`CUDA_VISIBLE_DEVICES`). With a `CortexConfig` backend the client
is CPU-only.

## Framework integrations

- **Axolotl** — plugin under `axolotl.integrations.arctic_platform.sft`. See the
  workspace-level [USAGE.md](../../USAGE.md) (how to enable) and
  [INTEGRATION.md](../../INTEGRATION.md) (how it is wired).

## Examples

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m arctic_platform.sft.examples.run_sft_demo --training-gpus 2
CUDA_VISIBLE_DEVICES=0,1 python -m arctic_platform.sft.examples.sft_example --training-gpus 2
```
