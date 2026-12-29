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

"""Check Inkling-2's ``numerics.vllm_aligned`` on GPUs: the trainer's logprobs against the sampler's, bitwise.

1. ``sample``: the aligned sampler (tensor parallelism 8, ``arctic_platform.common.vllm_aligned_sampler``) samples a
   few prompts, one longer than the sliding window, and saves their raw logprobs; with ``--adapter``, through a LoRA
   adapter on the attention projections.
2. ``score`` (under ``torchrun``, one process per GPU): AP's inkling2 loader with sequence and expert parallelism over
   all ranks, the aligned forward, and AP's PEFT holding the same adapter, scores those samples through
   ``dss_compute_logprobs`` and takes one backward step.

``make-tiny`` writes a small random checkpoint in the official layout (MXFP8 experts) from a real one's tokenizer and
config, which one node can load for training; ``make-adapter`` a random adapter for ``sample`` and ``score``.
``make-trained`` moves a checkpoint's experts off the MXFP8 grid as a training step would and writes what the MXFP8
weight sync serves (the export's encoding), plus the bf16 experts for ``score --experts`` to train with.

    python scripts/check_vllm_aligned_inkling2.py make-tiny REAL_MODEL TINY
    python scripts/check_vllm_aligned_inkling2.py make-adapter TINY ADAPTER
    python scripts/check_vllm_aligned_inkling2.py make-trained TINY TRAINED   # optional: full-weight expert updates
    python scripts/check_vllm_aligned_inkling2.py sample TINY SAMPLES.pt --adapter ADAPTER --text-only
    torchrun --nproc-per-node 8 scripts/check_vllm_aligned_inkling2.py score TINY SAMPLES.pt --adapter ADAPTER
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

TARGETS = ("wq_du", "wr_du", "gate_attn", "attn_sink_proj", "wk_dv", "wv_dv", "wo_ud")


def make_tiny(real: str, out: str) -> None:
    import torch
    from safetensors.torch import save_file

    os.makedirs(out, exist_ok=True)
    skip = ("config.json", "model.safetensors.index.json")
    for name in os.listdir(real):
        source = os.path.join(real, name)
        if os.path.isfile(source) and not name.endswith(".safetensors") and name not in skip:
            shutil.copy(source, os.path.join(out, name))
    with open(os.path.join(real, "config.json")) as f:
        config = json.load(f)
    text = config["text_config"]
    layers, hidden, heads, head_dim, d_rel, experts, inter = 12, 1024, 8, 128, 16, 16, 256
    text.update(hidden_size=hidden, num_hidden_layers=layers, num_attention_heads=heads, num_key_value_heads=heads,
                swa_num_attention_heads=heads, swa_num_key_value_heads=heads, head_dim=head_dim, swa_head_dim=head_dim,
                local_layer_ids=[i for i in range(layers) if i % 6 != 5], n_routed_experts=experts,
                num_experts_per_tok=4, intermediate_size=inter)  # fmt: skip
    config["vision_config"] = config["mtp_config"] = None
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    torch.manual_seed(0)
    vocab, width, local = text["vocab_size"], text["sconv_kernel_size"], set(text["local_layer_ids"])

    def normal(*shape, std=0.02, dtype=torch.bfloat16):
        return (torch.randn(*shape) * std).to(dtype)

    def near_one(*shape):
        return (1 + torch.randn(*shape) * 0.1).to(torch.bfloat16)

    def mxfp8(rows, cols):
        values = (torch.randn(experts, rows, cols) * 64).clamp(-448, 448).to(torch.float8_e4m3fn)
        return values, torch.randint(113, 116, (experts, rows, cols // 32), dtype=torch.uint8)  # weights ~0.02

    tensors = {"model.llm.embed.weight": normal(vocab, hidden), "model.llm.unembed.weight": normal(vocab, hidden),
               "model.llm.embed_norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
               "model.llm.norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
               "model.llm.attn_res.output_query": normal(hidden, dtype=torch.float32)}  # fmt: skip
    for i in range(layers):
        pre, a = f"model.llm.layers.{i}.", f"model.llm.layers.{i}.attn."
        tensors.update({
            a + "wq_du.weight": normal(heads * head_dim, hidden), a + "wr_du.weight": normal(heads * d_rel, hidden),
            a + "gate_attn.weight": normal(heads * head_dim, hidden), a + "attn_sink_proj.weight": normal(heads, hidden),
            a + "wk_dv.weight": normal(heads * head_dim, hidden), a + "wv_dv.weight": normal(heads * head_dim, hidden),
            a + "wo_ud.weight": normal(hidden, heads * head_dim), a + "q_l2_clip.scale": near_one(heads, head_dim),
            a + "rel_l2_clip.scale": near_one(heads, d_rel), a + "rel_logits_proj.proj": normal(d_rel, 1024, std=0.1),
            pre + "attn_sconv.weight": normal(hidden, 1, width, std=0.1),
            pre + "mlp_sconv.weight": normal(hidden, 1, width, std=0.1), pre + "mlp_norm.weight": near_one(hidden),
            pre + "mlp.gate.weight": normal(experts, hidden),
            pre + "mlp.gate.bias": normal(experts, std=0.1, dtype=torch.float32),
            f"model.llm.attn_res.mlp_queries.{i}": normal(hidden, dtype=torch.float32),
        })  # fmt: skip
        for name in ("k", "v"):
            if i in local:
                tensors[f"{a}{name}_sconv.weight"] = normal(heads * head_dim, 1, width, std=0.1)
            else:
                tensors[f"{a}{name}_sconv.static_w"] = normal(width, heads * head_dim, std=0.1)
                tensors[f"{a}{name}_sconv.weight_proj"] = normal(heads * width, hidden)
        norms = ["attn_norm"] if i in local else ["q_input_norm", "k_input_norm", "v_input_norm"]
        tensors.update({f"{pre}{norm}.weight": near_one(hidden) for norm in norms})
        for name, (rows, cols) in (("w13", (2 * inter, hidden)), ("w2", (hidden, inter))):
            values, scales = mxfp8(rows, cols)
            tensors[f"{pre}mlp.experts.{name}_weight"], tensors[f"{pre}mlp.experts.{name}_weight_scale"] = (
                values,
                scales,
            )
        if i > 0:
            query = normal(1 if i in local else 3, hidden, dtype=torch.float32)
            tensors[f"model.llm.attn_res.attn_queries.{i - 1}"] = query[0] if i in local else query
    save_file(tensors, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(out, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": {name: "model.safetensors" for name in tensors}}, f)
    print(f"wrote {len(tensors)} tensors to {out}")


def make_adapter(model: str, out: str, rank: int) -> None:
    """Every layer's attention projections: ``A`` as PEFT starts it, ``B`` small but nonzero, fp32 as trained."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    with open(os.path.join(model, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    with open(os.path.join(model, "config.json")) as f:
        layers = json.load(f)["text_config"]["num_hidden_layers"]
    torch.manual_seed(0)
    tensors = {}
    for layer in range(layers):
        for name in TARGETS:
            key = f"model.llm.layers.{layer}.attn.{name}.weight"
            with safe_open(os.path.join(model, weight_map[key]), "pt") as f:
                out_features, in_features = f.get_slice(key).get_shape()
            prefix = f"base_model.model.model.llm.layers.{layer}.attn.{name}"
            bound = in_features**-0.5
            tensors[f"{prefix}.lora_A.weight"] = torch.empty(rank, in_features).uniform_(-bound, bound)
            tensors[f"{prefix}.lora_B.weight"] = torch.randn(out_features, rank) * 0.01
    os.makedirs(out, exist_ok=True)
    save_file(tensors, os.path.join(out, "adapter_model.safetensors"))
    with open(os.path.join(out, "adapter_config.json"), "w") as f:
        json.dump({"peft_type": "LORA", "task_type": "CAUSAL_LM", "r": rank, "lora_alpha": 2 * rank,
                   "lora_dropout": 0.0, "target_modules": list(TARGETS), "bias": "none",
                   "base_model_name_or_path": model}, f, indent=2)  # fmt: skip
    print(f"wrote {len(tensors)} adapter tensors to {out}")


def make_trained(model: str, out: str) -> None:
    import torch
    from safetensors.torch import load_file
    from safetensors.torch import save_file

    from arctic_platform.common.mxfp8 import decode_mxfp8
    from arctic_platform.common.mxfp8 import encode_mxfp8

    shutil.copytree(model, out, dirs_exist_ok=True)
    tensors = load_file(os.path.join(model, "model.safetensors"))
    trained, generator = {}, torch.Generator().manual_seed(0)
    for name in sorted(tensors):
        if name.endswith(("w13_weight", "w2_weight")) and ".mlp.experts." in name:
            weight = decode_mxfp8(tensors[name], tensors[name + "_scale"]).to(torch.bfloat16)
            step = torch.randn(weight.shape, generator=generator) * weight.float().abs().mean() * 0.05
            weight = (weight.float() + step).to(torch.bfloat16)
            tensors[name], tensors[name + "_scale"] = encode_mxfp8(weight)
            trained[name] = weight
    save_file(tensors, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    save_file(trained, os.path.join(out, "trained_experts.safetensors"))
    print(f"moved {len(trained)} expert weights off the MXFP8 grid; {out} serves their MXFP8 export")


def sample(args: argparse.Namespace) -> None:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import check_vllm_aligned as check

    env, engine = check._sampler_settings(8)
    os.environ.update(env)
    from arctic_platform.inference.vllm.plugin import arctic_inference_plugin

    arctic_inference_plugin()
    import torch
    from vllm import LLM
    from vllm import SamplingParams

    extra = dict(enable_lora=True, max_lora_rank=64, max_loras=1) if args.adapter else {}
    if args.text_only:
        extra["limit_mm_per_prompt"] = {"image": 0}
    llm = LLM(model=args.model, max_model_len=8192, max_num_seqs=16, max_num_batched_tokens=8192,
              gpu_memory_utilization=0.85, seed=0, trust_remote_code=True, tokenizer_mode="inkling",
              dtype="bfloat16", **engine, **extra)  # fmt: skip
    request = None
    if args.adapter:
        from vllm.lora.request import LoRARequest

        request = LoRARequest("check", 1, args.adapter)
    tokenizer = llm.get_tokenizer()
    texts = check.QUESTIONS[:3] + [check.PASSAGE * check.PASSAGE_REPEATS + check.QUESTIONS[0]]
    prompts = [{"prompt_token_ids": tokenizer.encode(text)} for text in texts]
    params = SamplingParams(temperature=1.0, max_tokens=args.max_tokens, logprobs=0, seed=1234)
    samples = []
    for prompt, result in zip(prompts, llm.generate(prompts, params, use_tqdm=False, lora_request=request)):
        out = result.outputs[0]
        ids = list(out.token_ids)
        samples.append({"prompt": prompt["prompt_token_ids"], "completion": ids,
                        "logprobs": [out.logprobs[t][ids[t]].logprob for t in range(len(ids))]})  # fmt: skip
    torch.save(samples, args.out)
    print(f"saved {len(samples)} samples ({[len(s['prompt']) for s in samples]}-token prompts) to {args.out}")


def score(args: argparse.Namespace) -> None:
    os.environ.setdefault("CUBLASLT_WORKSPACE_SIZE", "1")
    import torch
    import torch.distributed as dist

    from arctic_platform.model.implementations.inkling2.deepspeed_integration import load_inkling2_model
    from arctic_platform.model.implementations.vllm_aligned import inkling2
    from arctic_platform.model.loaders.inkling2 import Inkling2Options
    from arctic_platform.model.patches.peft import apply_peft

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    device = torch.device("cuda", torch.cuda.current_device())
    group = dist.new_group(list(range(world)))
    options = Inkling2Options(vllm_aligned=True, fused_lm_head_token_chunk_size=1024, ep_comm_backend=args.ep_backend)
    model = load_inkling2_model(model_name=args.model, optimization_dtype="bfloat16",
                                attn_implementation="flex_attention", ep_size=world, sp_size=world, sp_group=group,
                                ep_group=group, options=options).to(device)  # fmt: skip
    inkling2.apply_vllm_aligned_inkling2(model, token_chunk_size=1024, ep_group=group)
    if args.experts:
        _load_trained_experts(model, args.experts, rank, world)
    if args.adapter:
        from safetensors.torch import load_file

        with open(os.path.join(args.adapter, "adapter_config.json")) as f:
            config = json.load(f)
        model = apply_peft(model, dict(peft_type="LORA", task_type="CAUSAL_LM", r=config["r"],
                                       lora_alpha=config["lora_alpha"], target_modules=config["target_modules"]))  # fmt: skip
        params = dict(model.named_parameters())
        with torch.no_grad():
            for key, value in load_file(os.path.join(args.adapter, "adapter_model.safetensors")).items():
                name = key.replace("model.llm.", "model.").replace(".weight", ".default.weight")
                params[name].copy_(value)
    samples = torch.load(args.samples)
    ids, positions, labels = [], [], []
    for s in samples:
        tokens = s["prompt"] + s["completion"]
        ids += tokens
        positions += range(len(tokens))
        labels += [-100] * (len(s["prompt"]) - 1) + s["completion"] + [-100]
    pad = -len(ids) % (8 * world)  # one untrained filler sequence
    ids, positions, labels = ids + [0] * pad, positions + list(range(pad)), labels + [-100] * pad
    shard = len(ids) // world
    rows = slice(rank * shard, (rank + 1) * shard)
    batch = {name: torch.tensor(values[rows], device=device)[None]
             for name, values in (("input_ids", ids), ("position_ids", positions), ("labels", labels))}  # fmt: skip
    batch[inkling2.LOSS_MASK_KWARG] = batch["labels"] != -100
    model.eval()
    with torch.no_grad():
        logprobs = model(**batch, dss_compute_logprobs=True)["logprobs"][0].float()
    gathered = torch.empty(world * shard, dtype=torch.float32, device=device)
    dist.all_gather_into_tensor(gathered, logprobs.contiguous())
    model.train()
    loss = -(model(**batch, dss_compute_logprobs=True)["logprobs"] * batch[inkling2.LOSS_MASK_KWARG]).sum()
    loss.backward()
    finite = torch.tensor([all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters())],
                          device=device)  # fmt: skip
    dist.all_reduce(finite, op=dist.ReduceOp.MIN)
    if rank == 0:
        have = gathered.cpu()[torch.tensor(labels) != -100]
        want = torch.tensor([lp for s in samples for lp in s["logprobs"]], dtype=torch.float32)
        print(f"sequence parallel {world}, expert parallel {world}{', LoRA' if args.adapter else ''}: "
              f"{int((have == want).sum())}/{want.numel()} logprobs bitwise equal to the sampler's, "
              f"max |diff| {float((have - want).abs().max()):.3g}; backward loss {float(loss):.4f}, "
              f"finite gradients {bool(finite.item())}")  # fmt: skip
    dist.destroy_process_group()


def _load_trained_experts(model, path: str, rank: int, world: int) -> None:
    """This rank's contiguous block of the bf16 experts ``make-trained`` wrote, into the model's w1 / w3 / w2."""
    import torch
    from safetensors.torch import load_file

    from arctic_platform.model.implementations.moe.layers.moe import _maybe_to_local

    trained = load_file(path)
    with torch.no_grad():
        for index, layer in enumerate(model.model.layers):
            experts = layer.mlp.experts
            w1, w2, w3 = (_maybe_to_local(experts.w1), _maybe_to_local(experts.w2), _maybe_to_local(experts.w3))
            rows = slice(rank * w1.shape[0], (rank + 1) * w1.shape[0])
            w13 = trained[f"model.llm.layers.{index}.mlp.experts.w13_weight"][rows]
            w1.copy_(w13[:, 0::2])
            w3.copy_(w13[:, 1::2])
            w2.copy_(trained[f"model.llm.layers.{index}.mlp.experts.w2_weight"][rows])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    tiny = commands.add_parser("make-tiny")
    tiny.add_argument("real_model")
    tiny.add_argument("out")
    adapter = commands.add_parser("make-adapter")
    adapter.add_argument("model")
    adapter.add_argument("out")
    adapter.add_argument("--rank", type=int, default=16)
    trained = commands.add_parser("make-trained")
    trained.add_argument("model")
    trained.add_argument("out")
    sampler = commands.add_parser("sample")
    sampler.add_argument("model")
    sampler.add_argument("out")
    sampler.add_argument("--adapter")
    sampler.add_argument("--max-tokens", type=int, default=12)
    sampler.add_argument("--text-only", action="store_true", help="a checkpoint without the vision tower")
    scorer = commands.add_parser("score")
    scorer.add_argument("model")
    scorer.add_argument("samples")
    scorer.add_argument("--adapter")
    scorer.add_argument("--ep-backend", default="deepep", help="nccl where DeepEP is not installed")
    scorer.add_argument("--experts", help="make-trained's trained_experts.safetensors: train with those experts")
    args = parser.parse_args()
    if args.command == "make-tiny":
        make_tiny(args.real_model, args.out)
    elif args.command == "make-adapter":
        make_adapter(args.model, args.out, args.rank)
    elif args.command == "make-trained":
        make_trained(args.model, args.out)
    elif args.command == "sample":
        sample(args)
    else:
        score(args)


if __name__ == "__main__":
    main()
