#!/usr/bin/env python3

# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""GPU check of ``numerics.vllm_aligned``: the trainer's logprob of every sampled token equals the sampler's.

    python scripts/check_vllm_aligned.py MODEL [MODEL ...] [--samples 4] [--max-tokens 512] [--tensor-parallel 1]

For each model, one process samples with the matching vLLM engine (the settings of
``arctic_platform.common.vllm_aligned_sampler``, with Arctic Platform's vLLM patches), then another loads the Hugging
Face model with the matching forward, as the loader's ``vllm_aligned`` option does, scores the same tokens and compares
them bitwise. The two run one after the other on the same GPUs. The exit status is 1 if any token differs.

Run it after changing the vLLM or Arctic Platform version, on one model of each covered family: a dense Qwen, a Qwen3.5
(GatedDeltaNet), a Qwen MoE and a Nemotron-H (Mamba-2). The unit tests replace the vLLM kernels with exact formulas,
so only a run on GPUs shows a kernel whose numbers changed or started to depend on the batch.

Half the prompts are longer than the step's token budget, so their prefills are cut, and the requests outnumber the
engine's sequence slots, so some prompts are prefilled in a step where others are mid-decode and some in a step that
only prefills.

With ``--lora-rank R`` both sides also serve a random LoRA adapter of rank ``R`` on every projection but a MoE
router, a MoE model's routed experts included (``target_parameters``, which the engine serves in vLLM's mixed MoE LoRA
format as a sampling job does), the engine through its LoRA kernels with ``max_lora_rank`` ``--max-lora-rank``, the
trainer as the PEFT model a LoRA training job holds.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile

QUESTIONS = [
    "Find all real x such that x^3 - 6x^2 + 11x - 6 = 0.",
    "What is the sum of the first 100 positive odd integers?",
    "A rectangle has perimeter 30 and area 56. What are its side lengths?",
    "How many positive divisors does 360 have?",
    "Compute the remainder when 7^100 is divided by 13.",
    "If log_2(x) + log_2(x - 2) = 3, what is x?",
]
# Repeated into prompts longer than the step's token budget, so the engine cuts their prefills.
PASSAGE = (
    "A sequence is defined by a_1 = 3 and a_(n+1) = 2 a_n - 1 for every n of at least 1. A student lists the first "
    "terms, notices that each is one more than a power of two, and proves it by induction on n. "
)
PASSAGE_REPEATS = 60


def _sampler_settings(tensor_parallel: int) -> tuple[dict[str, str], dict]:
    """The matching engine's environment and vLLM keyword arguments, as a sampling sub-job expands the option."""
    from arctic_platform.common.vllm_aligned_sampler import apply_vllm_aligned_sampler

    config = apply_vllm_aligned_sampler({"tensor_parallel_size": tensor_parallel})
    env = {key: str(value) for key, value in config.pop("extra_env").items()}
    extra = config.pop("extra_engine_kwargs")
    return env, {**config, **extra}


def make_adapter(model: str, out: str, args: argparse.Namespace) -> None:
    """A random PEFT LoRA adapter on every projection the matching forward covers: ``A`` as PEFT starts it, ``B``
    small but nonzero."""
    import torch
    from peft import LoraConfig
    from peft import get_peft_model
    from transformers import AutoConfig
    from transformers import AutoModelForCausalLM

    from arctic_platform.model.implementations.vllm_aligned import lora

    torch.manual_seed(0)
    config = AutoConfig.from_pretrained(model)
    model_type = getattr(config.get_text_config(), "model_type", None)
    families = {"qwen3_moe": lora.QWEN3_MOE_TARGETS, "qwen3_5_text": lora.QWEN3_5_TARGETS,
                "qwen3_5_moe_text": lora.QWEN3_5_TARGETS, "nemotron_h": lora.NEMOTRON_H_TARGETS}  # fmt: skip
    targets = sorted(families.get(model_type, lora.DENSE_TARGETS))
    experts = {"qwen3_moe": lora.QWEN_MOE_EXPERT_PARAMETERS, "qwen3_5_moe_text": lora.QWEN_MOE_EXPERT_PARAMETERS,
               "nemotron_h": lora.NEMOTRON_H_EXPERT_PARAMETERS}.get(model_type, frozenset())  # fmt: skip
    # PEFT nests the wrappers in this order; vLLM reads the outermost one as the down projection.
    parameters = sorted(experts - {"experts.down_proj"}) + sorted(experts & {"experts.down_proj"})
    base = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16)
    adapter = LoraConfig(r=args.lora_rank, lora_alpha=2 * args.lora_rank, target_modules=targets, lora_dropout=0.0,
                         **({"target_parameters": parameters} if parameters else {}))  # fmt: skip
    peft_model = get_peft_model(base, adapter)
    with torch.no_grad():
        for name, parameter in peft_model.named_parameters():
            if "lora_B" in name:
                parameter.normal_(std=0.01)
    peft_model.save_pretrained(out)


def _adapter_config(adapter: str) -> dict:
    with open(os.path.join(adapter, "adapter_config.json")) as f:
        return json.load(f)


def sample(model: str, out: str, args: argparse.Namespace) -> None:
    env, engine = _sampler_settings(args.tensor_parallel)
    os.environ.update(env)
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    from arctic_platform.inference.vllm.plugin import arctic_inference_plugin

    arctic_inference_plugin()  # what vLLM's plugin hook runs in every engine process; harmless twice

    from vllm import LLM
    from vllm import SamplingParams

    lora = dict(enable_lora=True, max_lora_rank=args.max_lora_rank, max_loras=1) if args.adapter else {}
    # A sampling job serves a routed-expert (target_parameters) adapter in vLLM's mixed MoE LoRA format.
    experts = bool(args.adapter and _adapter_config(args.adapter).get("target_parameters"))
    if experts:
        lora["enable_mixed_moe_lora_format"] = True
    llm = LLM(
        model=model,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_batched_tokens,
        gpu_memory_utilization=0.85,
        seed=0,
        **engine,
        **lora,
    )
    tokenizer = llm.get_tokenizer()
    texts = QUESTIONS + [PASSAGE * PASSAGE_REPEATS + question for question in QUESTIONS]

    def encode(text: str) -> list[int]:
        if getattr(tokenizer, "chat_template", None) is None:  # Qwen4's encodes chats natively, without a template
            return tokenizer.encode(text)
        chat = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                             add_generation_prompt=True)  # fmt: skip
        return tokenizer.encode(chat, add_special_tokens=False)

    prompts = [encode(text) for text in texts]
    params = SamplingParams(temperature=1.0, max_tokens=args.max_tokens, logprobs=0, n=args.samples, seed=0)
    lora_request = None
    if args.adapter:
        from vllm.lora.request import LoRARequest

        lora_request = LoRARequest("check", 1, args.adapter, is_3d_lora_weight=experts)
    rows = []
    results = llm.generate(
        [{"prompt_token_ids": p} for p in prompts], params, use_tqdm=False, lora_request=lora_request
    )
    for prompt, result in zip(prompts, results):
        for output in result.outputs:
            rows.append(
                {
                    "prompt": list(prompt),
                    "completion": list(output.token_ids),
                    "logprobs": [step[token].logprob for step, token in zip(output.logprobs, output.token_ids)],
                }
            )
    with open(out, "w") as f:
        json.dump(rows, f)


def _load_ple_shards(loaded, model: str) -> None:
    """Fill each per-layer embedding's n-gram table from the checkpoint's numbered shards, which transformers' Qwen4
    loading skips; one shard at a time, the table being tens of GiB."""
    import re

    import torch
    from safetensors import safe_open

    with open(os.path.join(model, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    pattern = re.compile(r"^(.*\.ple\.ple_embedding\.ngram_embedding)\.shard_(\d+)\.weight$")
    shards: dict[str, list] = {}
    for key, file in weight_map.items():
        match = pattern.match(key)
        if match:
            shards.setdefault(match.group(1), []).append((int(match.group(2)), key, file))
    parameters = dict(loaded.named_parameters())
    for prefix, pieces in shards.items():
        table, row = parameters[f"{prefix}.weight"], 0
        with torch.no_grad():
            for _, key, file in sorted(pieces):
                with safe_open(os.path.join(model, file), "pt", device=str(table.device)) as f:
                    piece = f.get_tensor(key)
                table[row : row + piece.shape[0]].copy_(piece)
                row += piece.shape[0]
        if row != table.shape[0]:
            raise ValueError(f"{prefix}: the shards hold {row} of {table.shape[0]} rows")


def _load_matching_model(model: str, tensor_parallel: int):
    """The Hugging Face model with the matching forward, dispatched as the loader's ``vllm_aligned`` option does."""
    import torch
    from transformers import AutoConfig
    from transformers import AutoModelForCausalLM

    from arctic_platform.model.implementations.vllm_aligned import nemotron_h
    from arctic_platform.model.implementations.vllm_aligned import qwen3
    from arctic_platform.model.implementations.vllm_aligned import qwen3_5
    from arctic_platform.model.implementations.vllm_aligned import qwen4_exp

    config = AutoConfig.from_pretrained(model)
    model_type = getattr(config.get_text_config(), "model_type", None)
    if model_type in qwen4_exp.SUPPORTED_MODEL_TYPES:
        # The Auto classes do not map Arctic Platform's registered qwen4_moe config (a Qwen4ExpConfig).
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForConditionalGeneration

        if tensor_parallel != 1:
            raise ValueError("the vLLM-aligned Qwen4 forward covers tensor parallelism 1")
        loaded = Qwen4ExpForConditionalGeneration.from_pretrained(model, config=config, dtype=torch.bfloat16,
                                                                  device_map="cuda:0")  # fmt: skip
        _load_ple_shards(loaded, model)
        qwen4_exp.apply_vllm_aligned_qwen4(loaded, token_chunk_size=1024)
        return loaded.eval()
    loaded = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16, device_map="cuda:0")
    if model_type in qwen3_5.SUPPORTED_MODEL_TYPES:
        qwen3_5.apply_vllm_aligned_qwen3_5(loaded, token_chunk_size=1024, tensor_parallel=tensor_parallel)
    elif model_type in nemotron_h.SUPPORTED_MODEL_TYPES:
        nemotron_h.apply_vllm_aligned_nemotron_h(loaded, token_chunk_size=1024, tensor_parallel=tensor_parallel)
    else:
        qwen3.apply_vllm_aligned(loaded, token_chunk_size=1024, tensor_parallel=tensor_parallel)
    return loaded.eval()


def score(model: str, rows_path: str, out: str, args: argparse.Namespace) -> None:
    # As a training sub-job's worker starts with numerics.vllm_aligned: its linears run on cuBLASLt without split-K.
    os.environ["CUBLASLT_WORKSPACE_SIZE"] = "1"
    os.environ.setdefault("ARCTIC_VLLM_ALIGNED_CUBLASLT", "1")
    import torch

    with open(rows_path) as f:
        rows = json.load(f)
    loaded = _load_matching_model(model, args.tensor_parallel)
    if args.adapter:
        from peft import PeftModel

        loaded = PeftModel.from_pretrained(loaded, args.adapter).get_base_model()
    takes_loss_mask = getattr(loaded, "_vllm_aligned_takes_loss_mask", False)

    def forward(batch: list[dict]) -> torch.Tensor:
        ids, positions, labels = [], [], []
        for row in batch:
            tokens = row["prompt"] + row["completion"]
            ids += tokens
            positions += range(len(tokens))
            labels += [-100] * (len(row["prompt"]) - 1) + row["completion"] + [-100]
        device = "cuda:0"
        labels_t = torch.tensor(labels, device=device)[None]
        kwargs = {"vllm_aligned_loss_mask": labels_t != -100} if takes_loss_mask else {}
        out = loaded(
            torch.tensor(ids, device=device)[None],
            position_ids=torch.tensor(positions, device=device)[None],
            labels=labels_t,
            dss_compute_logprobs=True,
            **kwargs,
        )
        return out["logprobs"][0].float().cpu()

    # Packed as a training job packs rows into model calls of at most args.call_tokens tokens.
    calls: list[list[dict]] = [[]]
    for row in rows:
        size = len(row["prompt"]) + len(row["completion"])
        if calls[-1] and sum(len(r["prompt"]) + len(r["completion"]) for r in calls[-1]) + size > args.call_tokens:
            calls.append([])
        calls[-1].append(row)
    exact = total = exact_rows = index = 0
    worst = 0.0
    first_miss = None
    with torch.no_grad():
        for batch in calls:
            logprobs, cursor = forward(batch), 0
            for row in batch:
                start = cursor + len(row["prompt"]) - 1
                mine = logprobs[start : start + len(row["completion"])]
                ref = torch.tensor(row["logprobs"], dtype=torch.float32)
                same = mine == ref
                exact += int(same.sum())
                total += ref.numel()
                exact_rows += bool(same.all())
                if not same.all():
                    worst = max(worst, float((mine - ref).abs().max()))
                    if first_miss is None:
                        first_miss = {"row": index, "token": int((~same).nonzero()[0])}
                cursor += len(row["prompt"]) + len(row["completion"])
                index += 1
    with open(out, "w") as f:
        json.dump(
            {"exact": exact, "total": total, "exact_rows": exact_rows, "rows": len(rows), "max_abs_diff": worst,
             "first_mismatch": first_miss, "longest_prompt": max(len(r["prompt"]) for r in rows)},
            f,
        )  # fmt: skip


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("models", nargs="+", help="Hugging Face model names or local checkpoint directories")
    parser.add_argument("--samples", type=int, default=4, help="completions per prompt")
    parser.add_argument("--max-tokens", type=int, default=512, help="tokens per completion")
    parser.add_argument("--max-num-seqs", type=int, default=16, help="the engine's sequence slots")
    parser.add_argument("--max-batched-tokens", type=int, default=2048, help="the engine's step token budget")
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--call-tokens", type=int, default=32768, help="tokens per trainer model call")
    parser.add_argument("--tensor-parallel", type=int, default=1,
                        help="the sampler's tensor-parallel size, which the trainer emulates (dense models)")  # fmt: skip
    parser.add_argument("--lora-rank", type=int, default=0, help="serve a random LoRA adapter of this rank")
    parser.add_argument("--max-lora-rank", type=int, default=64, help="the engine's max_lora_rank")
    parser.add_argument("--stage", choices=["adapter", "sample", "score"], help=argparse.SUPPRESS)
    parser.add_argument("--adapter", help=argparse.SUPPRESS)
    parser.add_argument("--rows", help=argparse.SUPPRESS)
    parser.add_argument("--out", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.stage == "adapter":
        make_adapter(args.models[0], args.out, args)
        return 0
    if args.stage == "sample":
        sample(args.models[0], args.out, args)
        return 0
    if args.stage == "score":
        score(args.models[0], args.rows, args.out, args)
        return 0

    passthrough = [f"--{name.replace('_', '-')}={getattr(args, name)}" for name in (
        "samples", "max_tokens", "max_num_seqs", "max_batched_tokens", "max_model_len", "call_tokens", "tensor_parallel",
        "lora_rank", "max_lora_rank")]  # fmt: skip
    failed = []
    with tempfile.TemporaryDirectory() as scratch:
        for index, model in enumerate(args.models):
            rows, result = os.path.join(scratch, f"{index}.rows.json"), os.path.join(scratch, f"{index}.json")
            stages = [("sample", ["--out", rows]), ("score", ["--rows", rows, "--out", result])]
            if args.lora_rank:
                adapter = os.path.join(scratch, f"{index}.adapter")
                stages = [("adapter", ["--out", adapter])] + [
                    (stage, extra + ["--adapter", adapter]) for stage, extra in stages
                ]
            for stage, extra in stages:
                command = [sys.executable, os.path.abspath(__file__), model, f"--stage={stage}", *extra, *passthrough]
                if subprocess.run(command).returncode != 0:
                    print(f"FAIL {model}: the {stage} process failed", flush=True)
                    failed.append(model)
                    break
            else:
                with open(result) as f:
                    r = json.load(f)
                ok = r["exact"] == r["total"]
                print(
                    f"{'PASS' if ok else 'FAIL'} {model}: {r['exact']}/{r['total']} tokens and"
                    f" {r['exact_rows']}/{r['rows']} rows equal (prompts up to {r['longest_prompt']} tokens)"
                    + ("" if ok else f", max |diff| {r['max_abs_diff']:.3g}, first mismatch {r['first_mismatch']}"),
                    flush=True,
                )
                if not ok:
                    failed.append(model)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
