#!/usr/bin/env python3
"""GPU check: a weight sync must leave a MoE sampler's routed experts in the kernel layout vLLM loaded.

Loads one single-GPU vLLM engine with the weight-sync worker extension, then drives the receiver's TP=1 load path
(``WeightSyncExtension._load_direct``, which hands fused vLLM-format expert tensors to ``_load_batched``) with the
checkpoint-layout ``experts.w13_weight`` / ``experts.w2_weight`` a trainer broadcasts. The wire tensors are built
in the worker by running vLLM's own ``load_weights`` on the checkpoint's expert tensors into scratch storage, so no
checkpoint naming is assumed here.

Steps, each scored with teacher-forced prompt log-probs and a short greedy generation (prefix caching off):
  1. baseline, scored twice;
  2. identity sync (the loaded weights, resent): every MoE layer's expert bytes must be unchanged and the scores
     must match the baseline;
  3. perturbed sync (every expert weight scaled by 1 +/- ``--eps``): scores move; compare across backends;
  4. identity sync back, twice: bytes and scores must return to the baseline (no double conversion).

Scores must match per token when the two baseline scorings agree exactly. A MoE kernel that is not run-to-run
deterministic (FlashInfer CUTLASS moves single tokens by up to ~1 nat with the same weights) is judged instead by
the expert bytes, which the perturbed sync must change in every layer, and by the mean prompt log-prob, which a
scrambled layout moves by several nats; ``judged_by`` in the report says which. Every sync must also redo the
kernel layout of every routed-expert layer on a backend that re-lays experts out, and of none on Triton or with
``--no-relayout``; ``<step>_sync.relaid_out`` records the count.

Run once per backend on the same GPU type and compare the JSON outputs::

    python tests/inference/weight_sync/test_expert_layout_after_sync.py --moe-backend triton --out triton.json
    python tests/inference/weight_sync/test_expert_layout_after_sync.py --moe-backend flashinfer_trtllm --out trtllm.json
    python tests/inference/weight_sync/test_expert_layout_after_sync.py --moe-backend flashinfer_trtllm \
        --no-relayout --out trtllm-unfixed.json
    python tests/inference/weight_sync/test_expert_layout_after_sync.py --compare triton.json trtllm.json

``--no-relayout`` disables the receiver's expert re-layout to reproduce the bug: on a backend that re-lays out
experts, step 2 then changes the bytes and drops the mean log-prob by several nats. The exit status is non-zero
when an expectation fails.
"""

import argparse
import json
import os
import sys
import time

os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")  # collective_rpc sends the callables below

PROMPTS = [
    "The quick brown fox jumps over the lazy dog. A journey of a thousand miles begins with a single step, and "
    "every expert in a mixture of experts layer sees only the tokens the router sends it.",
    "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n\n"
    "print([fibonacci(i) for i in range(10)])\n",
    "Photosynthesis converts light energy into chemical energy. In plants, it takes place in the chloroplasts, "
    "where chlorophyll absorbs mostly blue and red light.",
    "Question: What is 17 multiplied by 23? Answer: 17 times 23 is 391, because 17 times 20 is 340 and 17 times 3 "
    "is 51.",
]
RECEIVER = "arctic_platform.inference.server.weight_sync.receiver"
KEPT_LAYOUT = ("TRITON", "BATCHED_TRITON")
CHECKSUM_BYTES = 1 << 24


def _expert_layers(model):
    return [
        (name, module)
        for name, module in model.named_modules()
        if hasattr(module, "w13_weight") and hasattr(module, "_map_global_expert_id_to_local_expert_id")
    ]


def _worker_backend(self) -> str:
    _, module = _expert_layers(self.model_runner.model)[0]
    method = getattr(module.quant_method, "old_quant_method", module.quant_method)
    backend = getattr(method, "unquantized_backend", None)
    return backend.name if backend is not None else type(method).__name__


def _worker_build_wire(self) -> int:
    """Checkpoint-layout fused expert tensors, named as a trainer sends them, kept on the worker."""
    import glob

    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    model = self.model_runner.model
    path = self.model_config.model
    if not os.path.isdir(path):
        path = snapshot_download(path, allow_patterns=["*.safetensors", "*.json"], local_files_only=True)

    def experts():
        for file in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
            with safe_open(file, "pt", device="cpu") as f:
                for key in f.keys():
                    if ".mlp.experts." in key:
                        yield key, f.get_tensor(key)

    names = {id(p): n for n, p in model.named_parameters()}
    kept = []
    for _, module in _expert_layers(model):
        for key in ("w13_weight", "w2_weight"):
            param = getattr(module, key)
            kept.append((param, param.data))
            param.data = torch.zeros_like(param.data)
    try:
        with torch.no_grad():
            model.load_weights(experts())
        self._layout_test_wire = {names[id(p)].replace(".routed_experts.", "."): p.data for p, _ in kept}
    finally:
        for param, data in kept:
            param.data = data
    torch.cuda.synchronize()
    return len(self._layout_test_wire)


def _worker_disable_relayout(self) -> bool:
    layouts = getattr(sys.modules[RECEIVER], "_ExpertKernelLayouts", None)
    if layouts is not None:
        layouts._finish = lambda layouts_self: None
    return layouts is not None


def _worker_checksums(self) -> dict:
    """Every routed-expert weight's bytes, weighted by their offsets and summed per ``CHECKSUM_BYTES``, on the GPU.

    Equal bytes give equal sums and moved rows change them, so every layer is checked without a second copy of the
    experts next to the wire tensors.
    """
    import torch

    checksums = {}
    for name, module in _expert_layers(self.model_runner.model):
        for key in ("w13_weight", "w2_weight"):
            data = getattr(module, key).detach().reshape(-1).view(torch.uint8)
            offsets = torch.arange(1, min(CHECKSUM_BYTES, data.numel()) + 1, device=data.device)
            sums = [(chunk.to(torch.int64) * offsets[: len(chunk)]).sum() for chunk in data.split(CHECKSUM_BYTES)]
            checksums[f"{name}.{key}"] = torch.stack(sums).tolist()
    return checksums


def _changed(before: dict, after: dict) -> dict:
    """How many layers' ``w13_weight`` and ``w2_weight`` bytes differ between two ``_worker_checksums``."""
    changed = {"w13_weight": 0, "w2_weight": 0}
    for name, sums in after.items():
        if sums != before[name]:
            changed[name.rsplit(".", 1)[-1]] += 1
    return changed


def _worker_sync(self, eps: float, seed: int) -> dict:
    """Send the wire tensors (scaled by 1 +/- eps when eps > 0) through the receiver's TP=1 load path.

    ``relaid_out`` counts the routed-expert layers whose kernel layout the receiver redid.
    """
    import torch

    def scaled(tensor):
        if eps == 0:
            return tensor
        generator = torch.Generator(device=tensor.device).manual_seed(seed)
        sign = torch.randint(0, 2, tensor.shape, generator=generator, device=tensor.device, dtype=torch.int8)
        return (tensor.float() * (1 + eps * (2 * sign.float() - 1))).to(tensor.dtype)

    class Engine:
        def receive_weights(self, in_row_blocks=None):
            for name, tensor in self_wire.items():
                tensor = scaled(tensor)
                if in_row_blocks is not None and in_row_blocks(name) and tensor.shape[0] > 1:
                    half = tensor.shape[0] // 2
                    yield name, tensor[:half]
                    yield name, tensor[half:]
                else:
                    yield name, tensor

    layouts = getattr(sys.modules[RECEIVER], "_ExpertKernelLayouts", None)
    exit_layouts = getattr(layouts, "__exit__", None)
    relaid_out = []

    def exit_and_count(layouts_self, *exc_info):
        suppress = exit_layouts(layouts_self, *exc_info)
        relaid_out.append(layouts_self.relaid_out)
        return suppress

    self_wire = self._layout_test_wire
    model = self.model_runner.model
    torch.cuda.synchronize()
    start = time.time()
    if layouts is not None:
        layouts.__exit__ = exit_and_count
    try:
        loaded, *_ = self._load_direct(model, Engine())
    finally:
        if layouts is not None:
            layouts.__exit__ = exit_layouts
    torch.cuda.synchronize()
    return {"loaded": loaded, "elapsed_s": time.time() - start, "relaid_out": sum(relaid_out)}


def _score(llm) -> dict:
    from vllm import SamplingParams

    forced = llm.generate(PROMPTS, SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0), use_tqdm=False)
    prompt_logprobs = []
    for output in forced:
        tokens = output.prompt_token_ids
        prompt_logprobs.append(
            [entry[tokens[i]].logprob for i, entry in enumerate(output.prompt_logprobs) if entry is not None]
        )
    greedy = llm.generate(PROMPTS, SamplingParams(max_tokens=32, temperature=0.0, logprobs=0), use_tqdm=False)
    sampled = [
        next(iter(step.values())).logprob for output in greedy for step in (output.outputs[0].logprobs or [])
    ]
    flat = [value for values in prompt_logprobs for value in values]
    return {
        "prompt_logprobs": prompt_logprobs,
        "mean_prompt_logprob": sum(flat) / len(flat),
        "mean_sampled_logprob": sum(sampled) / max(1, len(sampled)),
        "texts": [output.outputs[0].text for output in greedy],
    }


def _max_abs_diff(a: dict, b: dict) -> float:
    return max(
        abs(x - y) for xs, ys in zip(a["prompt_logprobs"], b["prompt_logprobs"]) for x, y in zip(xs, ys)
    )


def _judge(report: dict, tolerance: float) -> tuple[str, list[str]]:
    """What a run's steps are judged by, and the expectations they fail.

    A backend that scores the same weights identically twice must reproduce the baseline per token. On one that does
    not, per-token noise is as large as the perturbation's effect, so the expert bytes decide, with the mean prompt
    log-prob as a backstop for the steps that must return to the baseline.
    """
    deterministic = report["baseline_repeat_max_abs_diff_vs_baseline"] == 0.0
    failures = []
    for step in ("identity", "restored", "restored_again"):
        if any(report[f"{step}_changed"].values()):
            failures.append(f"{step} sync changed expert bytes: {report[f'{step}_changed']}")
        if deterministic and report[f"{step}_max_abs_diff_vs_baseline"] > tolerance:
            failures.append(f"{step} prompt log-probs moved {report[f'{step}_max_abs_diff_vs_baseline']:.4f}")
        mean_moved = abs(report[step]["mean_prompt_logprob"] - report["baseline"]["mean_prompt_logprob"])
        if not deterministic and mean_moved > tolerance:
            failures.append(f"{step} mean prompt log-prob moved {mean_moved:.4f}")
    if deterministic and report["perturbed_max_abs_diff_vs_baseline"] <= tolerance:
        failures.append("perturbed sync did not change the outputs")
    if not deterministic and min(report["perturbed_changed"].values()) < report["expert_layers"]:
        failures.append(f"perturbed sync did not change every expert weight: {report['perturbed_changed']}")
    expected = report["expert_layers"] if report["relayout"] and report["backend"] not in KEPT_LAYOUT else 0
    for step in ("identity", "perturbed", "restored", "restored_again"):
        relaid_out = report[f"{step}_sync"]["relaid_out"]
        if relaid_out != expected:
            failures.append(f"{step} sync re-laid out {relaid_out} routed-expert layer(s), expected {expected}")
    return ("per-token prompt log-probs" if deterministic else "expert bytes and mean prompt log-prob"), failures


def run(args) -> int:
    from vllm import LLM

    llm = LLM(
        model=args.model,
        tensor_parallel_size=1,
        moe_backend=args.moe_backend,
        worker_extension_cls="arctic_platform.inference.server.weight_sync.WeightSyncExtension",
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_prefix_caching=False,
        enforce_eager=args.enforce_eager,
        seed=0,
    )
    rpc = llm.collective_rpc
    report = {"model": args.model, "moe_backend_arg": args.moe_backend, "relayout": not args.no_relayout}
    report["backend"] = rpc(_worker_backend)[0]
    if args.no_relayout:
        report["relayout_disabled"] = rpc(_worker_disable_relayout)[0]
    report["wire_tensors"] = rpc(_worker_build_wire)[0]
    checksums = rpc(_worker_checksums)[0]
    report["expert_layers"] = len(checksums) // 2

    report["baseline"] = _score(llm)
    report["baseline_repeat"] = _score(llm)
    report["baseline_repeat_max_abs_diff_vs_baseline"] = _max_abs_diff(report["baseline_repeat"], report["baseline"])
    steps = [("identity", 0.0), ("perturbed", args.eps), ("restored", 0.0), ("restored_again", 0.0)]
    for step, eps in steps:
        report[f"{step}_sync"] = rpc(_worker_sync, args=(eps, args.seed))[0]
        report[f"{step}_changed"] = _changed(checksums, rpc(_worker_checksums)[0])
        report[step] = _score(llm)
        report[f"{step}_max_abs_diff_vs_baseline"] = _max_abs_diff(report[step], report["baseline"])

    report["judged_by"], failures = _judge(report, args.tolerance)
    report["failures"] = failures
    print(json.dumps({k: v for k, v in report.items() if not isinstance(v, dict) or "texts" not in v}, indent=1))
    for step in ("baseline", "baseline_repeat", "identity", "perturbed", "restored"):
        print(f"{step}: mean prompt logprob {report[step]['mean_prompt_logprob']:.4f}, "
              f"mean sampled logprob {report[step]['mean_sampled_logprob']:.4f}")
    print(f"Judged by {report['judged_by']}: the baseline scored twice differs by up to "
          f"{report['baseline_repeat_max_abs_diff_vs_baseline']:.4f} per token")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f)
    if args.no_relayout and report["backend"] not in KEPT_LAYOUT:
        print("Re-layout disabled, expected failures (the bug):", failures or "none -- NOT REPRODUCED")
        return 0 if failures else 1
    print("FAILURES:", failures or "none")
    return 1 if failures else 0


def compare(paths, tolerance: float) -> int:
    reports = [json.load(open(path)) for path in paths]
    a, b = reports
    status = 0
    for step in ("baseline", "perturbed", "restored"):
        diff = _max_abs_diff(a[step], b[step])
        mean = abs(a[step]["mean_prompt_logprob"] - b[step]["mean_prompt_logprob"])
        ok = mean <= tolerance
        status |= not ok
        print(f"{step}: {a['backend']} vs {b['backend']}: max |dlogprob| {diff:.4f}, |dmean| {mean:.4f} "
              f"{'ok' if ok else 'MISMATCH'}")
    return int(status)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen3.6-35B-A3B")
    parser.add_argument("--moe-backend", default="auto")
    parser.add_argument("--no-relayout", action="store_true")
    parser.add_argument("--eps", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tolerance", type=float, default=0.05)
    parser.add_argument("--max-model-len", type=int, default=4096)  # also the batched-token budget
    # vLLM 0.35's defaults (1024 sequences, 16384 batched tokens) do not start Qwen3.6-35B-A3B at
    # --gpu-memory-utilization 0.5: a B200 has fewer Mamba cache blocks than sequences, and an H200 has no KV cache
    # left. The check scores 4 prompts at a time.
    parser.add_argument("--max-num-seqs", type=int, default=32)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--out")
    parser.add_argument("--compare", nargs=2, metavar="REPORT")
    args = parser.parse_args()
    if args.compare:
        return compare(args.compare, args.tolerance)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
