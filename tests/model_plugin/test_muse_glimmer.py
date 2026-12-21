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

"""End-to-end tests for first-party Muse Glimmer on the shared model contract (CPU, SFT, RL, SP GRPO, DeepSpeed, vLLM)."""

from __future__ import annotations

import copy
import os
import tempfile
from functools import partial
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

from arctic_platform.common.packing import cu_seqlens_from_position_ids
from arctic_platform.model.config import ModelSpec
from arctic_platform.model.config import ParallelismConfig
from arctic_platform.model.dense_spec import ds_worker_dense_model_spec
from arctic_platform.model.factory import build_model
from arctic_platform.model.implementations.muse_glimmer import PLUGIN
from arctic_platform.model.implementations.muse_glimmer.weights import convert_layer_to_hf
from arctic_platform.model.loader import resolve_loader_name
from arctic_platform.model.loaders.contract import ContractModelAdapter
from arctic_platform.model.weight_export import supports_weight_format
from arctic_platform.model.weight_export import weight_export_contract
from arctic_platform.model_plugin import conformance
from arctic_platform.model_plugin.admission import JobRequest
from arctic_platform.model_plugin.attention import varlen_causal_attention
from arctic_platform.model_plugin.host import forward
from arctic_platform.model_plugin.host import next_token_labels
from arctic_platform.model_plugin.host import pack_sequences
from arctic_platform.model_plugin.host import prepare_model
from arctic_platform.model_plugin.host import token_logprobs
from arctic_platform.model_plugin.launch import spawn_ranks
from arctic_platform.model_plugin.sampler import sampler_launch
from arctic_platform.model_plugin.weights import iter_hf_weights
from arctic_platform.model_plugin.weights import save_hf_checkpoint
from arctic_platform.testing_utils import require_deepspeed
from arctic_platform.testing_utils import require_torch_gpu
from arctic_platform.testing_utils import require_torch_multi_gpu

from .test_toy_plugin import _save_tokenizer

TARGET = "arctic_platform.model.implementations.muse_glimmer:PLUGIN"
SPEC_PATH = (
    Path(__file__).resolve().parents[2]
    / "arctic_platform"
    / "model"
    / "implementations"
    / "muse_glimmer"
    / "conformance.toml"
)


def _save_fixture_with_vision(tmp_path: Path):
    from safetensors import safe_open
    from safetensors.torch import save_file

    spec = conformance.load_conformance_spec(SPEC_PATH)
    config, model = conformance.build_fixture(PLUGIN, spec)
    ckpt = tmp_path / "muse_glimmer_ckpt"
    save_hf_checkpoint(model, PLUGIN, config, ckpt)

    vision_key = "model.vision_tower.ln_pre.weight"
    vision_tensor = torch.arange(16, dtype=torch.float32)
    with safe_open(str(ckpt / "model.safetensors"), framework="pt") as f:
        existing = {k: f.get_tensor(k) for k in f.keys()}
    existing[vision_key] = vision_tensor
    save_file(existing, str(ckpt / "model.safetensors"))
    return spec, config, model, ckpt, vision_key, vision_tensor


def test_muse_glimmer_passes_conformance_including_sp4_kv_replication():
    """All CPU conformance tiers pass, including SP=4 over 2 KV heads (KV-head replication)."""
    assert conformance.main(["--plugin", TARGET, "--spec", str(SPEC_PATH)]) == 0


def test_muse_glimmer_production_sft_pipeline_and_weight_export(tmp_path):
    """Production ``ds_worker_dense_model_spec`` -> ``build_model`` -> ``run_sft_pipeline`` (``sft`` + ``sft_ce``)
    matches Hugging Face ``MuseGlimmerForConditionalGeneration`` exactly and preserves pass-through vision weights.
    """
    from safetensors import safe_open
    from transformers import MuseGlimmerForConditionalGeneration as HFMuse

    from arctic_platform.sft.processor import run_sft_pipeline

    spec, config, raw_model, ckpt, vision_key, vision_tensor = _save_fixture_with_vision(tmp_path)

    # ds_worker_dense_model_spec auto-detects the builtin contract checkpoint without manual loader overrides.
    model_spec = ds_worker_dense_model_spec(
        str(ckpt),
        {
            "attn_implementation": "sdpa",
            "enable_gradient_checkpointing": True,
            "fused_lm_head_token_chunk_size": 4,
        },
        dtype="float32",
        sequence_parallel=1,
    )
    assert model_spec.loader == "model_contract"
    assert resolve_loader_name(model_spec) == "model_contract"

    loaded = build_model(model_spec)
    adapter = loaded.model
    assert isinstance(adapter, ContractModelAdapter)
    assert "gradient_checkpointing" in loaded.applied_patches
    assert supports_weight_format(adapter, "hf")
    assert supports_weight_format(adapter, "vllm")
    export_contract = weight_export_contract(adapter)
    assert export_contract is not None and export_contract.hf is not None and export_contract.vllm is not None
    vllm_names = {k for k, _ in export_contract.vllm(adapter)()}
    assert "model.language_model.embed_tokens.weight" in vllm_names
    assert "lm_head.weight" in vllm_names
    assert vision_key not in vllm_names

    # Build HF reference with identical weights (eager attention).
    hf_cfg = copy.deepcopy(config)
    hf_cfg._attn_implementation = "eager"
    hf_cfg.text_config._attn_implementation = "eager"
    hf_ref = HFMuse(hf_cfg).float().eval()
    hf_ref.load_state_dict(convert_layer_to_hf(raw_model.state_dict(), -1, config), strict=False)

    # Compare run_sft_pipeline (loss_fn="sft" AND loss_fn="sft_ce" compute mode) against stock HF forward loss.
    seq = conformance.fixture_sequences(config, spec)[0].unsqueeze(0)
    pos = torch.arange(seq.shape[1]).unsqueeze(0)
    labels = seq.clone()
    with torch.no_grad():
        hf_loss = hf_ref(input_ids=seq, labels=labels, use_cache=False).loss.item()

    sft_out = run_sft_pipeline(
        adapter,
        {"input_ids": seq, "position_ids": pos, "labels": labels},
        {},
        {"loss_fn": "sft", "config": {}},
        device="cpu",
        backward=False,
    )
    assert abs(sft_out["avg_loss"] - hf_loss) < 1e-5, f"sft={sft_out['avg_loss']} vs hf={hf_loss}"

    sft_ce_out = run_sft_pipeline(
        adapter,
        {"input_ids": seq, "position_ids": pos, "labels": labels},
        {},
        {"loss_fn": "sft_ce", "config": {"logits_optimization": "compute"}},
        device="cpu",
        backward=False,
    )
    assert abs(sft_ce_out["avg_loss"] - hf_loss) < 1e-5, f"sft_ce={sft_ce_out['avg_loss']} vs hf={hf_loss}"

    # save_pretrained exports a valid stamped HF checkpoint preserving pass-through vision tensors verbatim.
    exported = tmp_path / "exported"
    adapter.save_pretrained(exported)
    with safe_open(str(exported / "model.safetensors"), framework="pt") as f:
        assert vision_key in f.keys()
        torch.testing.assert_close(f.get_tensor(vision_key), vision_tensor, rtol=0, atol=0)


def test_muse_glimmer_production_rl_pipeline_parity(tmp_path):
    """Production ``run_pipeline`` (``compute_logprobs`` + ``grpo``) on ``ContractModelAdapter`` matches unsharded."""
    from arctic_platform.rl.processors import run_pipeline

    spec, config, raw_model, ckpt, _, _ = _save_fixture_with_vision(tmp_path)
    loaded = build_model(
        ModelSpec(
            model_path_or_name=str(ckpt),
            dtype="float32",
            loader="model_contract",
            loader_options={"fused_lm_head_token_chunk_size": 4},
        )
    )
    adapter = loaded.model
    seqs = conformance.fixture_sequences(config, spec)
    input_ids, position_ids = pack_sequences(seqs)
    labels = next_token_labels(input_ids, position_ids)
    mask = (labels != -100).float()

    with torch.no_grad():
        expected_lp = token_logprobs(raw_model, forward(raw_model, input_ids, position_ids), labels, chunk_size=4)

    cu = cu_seqlens_from_position_ids(position_ids)
    adv = torch.linspace(-1.0, 1.0, labels.shape[1]).unsqueeze(0)
    old_lp = expected_lp.detach() + 0.01
    processing = {
        "post": ["compute_logprobs"],
        "loss_fn": "grpo",
        "config": {"loss_agg_mode": "token-mean"},
    }

    # Mode A: chunked dss_compute_logprobs=True (never materializes full [1, T, V] logits).
    batch_chunked = {
        "input_ids": input_ids,
        "position_ids": position_ids,
        "labels": labels,
        "dss_compute_logprobs": True,
        "loss_mask": mask,
        "advantages": adv,
        "old_log_probs_shifted": old_lp,
    }
    res_chunked = run_pipeline(
        adapter,
        (),
        batch_chunked,
        {"cu_seqlens": cu, "dp_size": 1, "batch_num_tokens": int(mask.sum().item())},
        processing,
        "cpu",
        backward=False,
        pack=False,
        return_tensors=True,
    )
    torch.testing.assert_close(res_chunked["batch"]["logprobs"], expected_lp, rtol=0, atol=1e-5)

    # Mode B: standard logits path (labels on meta, compute_logprobs_post computes from logits).
    batch_logits = {
        "input_ids": input_ids,
        "position_ids": position_ids,
        "loss_mask": mask,
        "advantages": adv,
        "old_log_probs_shifted": old_lp,
    }
    res_logits = run_pipeline(
        adapter,
        (),
        batch_logits,
        {
            "cu_seqlens": cu,
            "labels": labels,
            "dp_size": 1,
            "batch_num_tokens": int(mask.sum().item()),
        },
        processing,
        "cpu",
        backward=False,
        pack=False,
        return_tensors=True,
    )
    torch.testing.assert_close(res_logits["batch"]["logprobs"], expected_lp, rtol=0, atol=1e-5)


def _sp_grpo_worker(rank: int, world: int, rendezvous: str, ckpt: str, sp_size: int, odd: bool):
    import deepspeed
    from deepspeed.utils import safe_get_full_grad

    from arctic_platform.model.implementations.gpu.sp import utils as sp_utils
    from arctic_platform.model.parallel.groups import setup_parallel_groups
    from arctic_platform.rl.processors import run_pipeline

    torch.cuda.set_device(rank)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    deepspeed.init_distributed(
        dist_backend="nccl",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world,
    )
    try:
        mpu, sp_group, _, sp_rank = setup_parallel_groups(sp_size, ep_size=1, world_size=world, gpus_per_node=world)
        sp_ranks = list(dist.get_process_group_ranks(sp_group))
        sp_info = {
            "rank": rank,
            "world_size": world,
            "sp_size": sp_size,
            "sp_rank": sp_rank,
            "sp_ranks": sp_ranks,
        }

        # Build unsharded reference on rank 0 (same weights, fp32) and production SP adapter on all ranks.
        ref_model = build_model(
            ModelSpec(
                model_path_or_name=ckpt,
                dtype="float32",
                loader="model_contract",
                loader_options={
                    "activation_checkpointing": True,
                    "fused_lm_head_token_chunk_size": 4,
                },
            ),
            parallel_groups={"device": torch.device(f"cuda:{rank}")},
        ).model

        sp_model = build_model(
            ModelSpec(
                model_path_or_name=ckpt,
                dtype="float32",
                loader="model_contract",
                parallelism=ParallelismConfig(sequence_parallel=sp_size),
                loader_options={
                    "activation_checkpointing": True,
                    "fused_lm_head_token_chunk_size": 4,
                },
            ),
            parallel_groups={
                "sp_group": sp_group,
                "device": torch.device(f"cuda:{rank}"),
            },
        ).model

        ds_config = {
            "train_micro_batch_size_per_gpu": 1,
            "gradient_accumulation_steps": 1,
            "gradient_clipping": 0,
            "sequence_parallel_size": sp_size,
            "zero_allow_untested_optimizer": True,
            "zero_optimization": {"stage": 2, "reduce_scatter": True},
        }
        engine, *_ = deepspeed.initialize(
            model=sp_model,
            optimizer=torch.optim.AdamW(sp_model.parameters(), lr=1e-3),
            mpu=mpu,
            config=ds_config,
        )
        sp_utils.verify_sequence_parallel_reduction(engine, sp_info=sp_info, sp_group=sp_group)
        engine.set_gradient_accumulation_boundary(True)

        full = {
            "input_ids": torch.tensor(
                [
                    [3, 7, 11, 15, 19, 23],
                    [4, 8, 12, 16, 20, 24],
                    [5, 9, 13, 17, 21, 25],
                    [6, 10, 14, 18, 22, 26],
                ],
                device=f"cuda:{rank}",
            ),
            "attention_mask": torch.ones(4, 6, dtype=torch.long, device=f"cuda:{rank}"),
            "loss_mask": torch.tensor([[1, 1, 1, 1, 1, 0]] * 4, dtype=torch.float32, device=f"cuda:{rank}"),
            "advantages": torch.tensor(
                [[0.5] * 6, [-1.0] * 6, [1.5] * 6, [-0.5] * 6],
                dtype=torch.float32,
                device=f"cuda:{rank}",
            ),
            "old_log_probs_shifted": torch.full((4, 6), -4.0, dtype=torch.float32, device=f"cuda:{rank}"),
        }
        if odd:
            # Make packed length unaligned to sp_size=4 (24 - 3 = 21 tokens -> alignment padding tail on last SP rank).
            full["attention_mask"][0, 5] = 0
            full["attention_mask"][2, 4:] = 0
            full["loss_mask"][0, 4:] = 0
            full["loss_mask"][2, 3:] = 0

        active_tokens = int(full["loss_mask"].sum().item())
        singleton = {
            "rank": 0,
            "world_size": 1,
            "sp_size": 1,
            "sp_rank": 0,
            "sp_ranks": [0],
        }
        _, packed, _, cu, _ = sp_utils.prepare_token_partition(full, sp_info=singleton)
        processing = {
            "post": ["compute_logprobs"],
            "loss_fn": "grpo",
            "config": {"loss_agg_mode": "token-mean"},
        }

        class _RefEngine:
            def __init__(self, m):
                self.module = m

            def train(self):
                return self.module.train()

            def eval(self):
                return self.module.eval()

            def __call__(self, *a, **kw):
                return self.module(*a, **kw)

            def backward(self, loss, *, scale_wrt_gas):
                assert scale_wrt_gas is False
                loss.backward()

        # Unsharded baseline (chunked dss_compute_logprobs on the packed full batch).
        baseline_batch = {**packed, "dss_compute_logprobs": True}
        baseline = run_pipeline(
            _RefEngine(ref_model),
            (),
            baseline_batch,
            {"cu_seqlens": cu, "dp_size": 1, "batch_num_tokens": active_tokens},
            processing,
            f"cuda:{rank}",
            pack=False,
            backward=True,
        )

        # Production SP GRPO via run_sequence_parallel_grpo!
        dp_size = world // sp_size
        replica = sp_ranks[0] // sp_size
        rows = 4 // dp_size
        shard_batch = {k: v[replica * rows : (replica + 1) * rows] for k, v in full.items()}
        candidate = sp_utils.run_sequence_parallel_grpo(
            engine,
            shard_batch,
            {"dp_size": dp_size, "batch_num_tokens": active_tokens},
            processing,
            f"cuda:{rank}",
            sp_info=sp_info,
            sp_group=sp_group,
        )

        avg_loss = torch.tensor(candidate["avg_loss"] / world, device=f"cuda:{rank}")
        dist.all_reduce(avg_loss)
        torch.testing.assert_close(
            avg_loss,
            torch.tensor(baseline["avg_loss"], device=f"cuda:{rank}"),
            rtol=0,
            atol=1e-5,
        )

        for (name, param), (_, expected) in zip(sp_model.named_parameters(), ref_model.named_parameters()):
            full_grad = safe_get_full_grad(param)
            torch.testing.assert_close(
                full_grad,
                expected.grad,
                rtol=0,
                atol=1e-4,
                msg=lambda m, n=name: f"{n}: {m}",
            )

        expected_norm = torch.linalg.vector_norm(torch.cat([p.grad.flatten() for p in ref_model.parameters()]))
        engine.step()
        torch.testing.assert_close(
            torch.as_tensor(
                engine.optimizer._global_grad_norm,
                device=f"cuda:{rank}",
                dtype=expected_norm.dtype,
            ),
            expected_norm,
            rtol=0,
            atol=1e-4,
        )
        dist.barrier()
    finally:
        dist.destroy_process_group()


@require_deepspeed
@require_torch_multi_gpu
@pytest.mark.integration
@pytest.mark.usefixtures("without_session_process_group")
@pytest.mark.parametrize("sp_size,odd", [(2, False), (4, False), (4, True)])
def test_muse_glimmer_production_sp_grpo_parity_gpu(tmp_path, sp_size, odd):
    """Production ``run_sequence_parallel_grpo`` + DeepSpeed ZeRO-2 ``mpu`` + ``verify_sequence_parallel_reduction``
    matches unsharded loss, every parameter gradient, and global grad norm at SP=2 and SP=4 (even & odd tokens).
    """
    _, _, _, ckpt, _, _ = _save_fixture_with_vision(tmp_path)
    with tempfile.TemporaryDirectory() as directory:
        spawn_ranks(
            _sp_grpo_worker,
            args=(4, str(Path(directory) / "rendezvous"), str(ckpt), sp_size, odd),
            nprocs=4,
            timeout=180,
        )


@require_torch_gpu
@pytest.mark.integration
def test_flash_varlen_matches_sdpa_reference_bf16():
    """Platform AttentionModule FA3/FA2 varlen fast path matches SDPA reference for full & sliding windows."""
    torch.manual_seed(0)
    q = torch.randn(1, 32, 8, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 32, 2, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, 32, 2, 128, device="cuda", dtype=torch.bfloat16)
    cu = torch.tensor([0, 9, 21, 32], device="cuda", dtype=torch.int32)

    for sw in (None, 8):
        os.environ["AP_PLUGIN_EAGER_ATTENTION"] = "1"
        try:
            ref = varlen_causal_attention(q, k, v, cu, scale=128**-0.5, sliding_window=sw)
        finally:
            os.environ.pop("AP_PLUGIN_EAGER_ATTENTION", None)
        fast = varlen_causal_attention(q, k, v, cu, scale=128**-0.5, sliding_window=sw)
        torch.testing.assert_close(fast, ref, rtol=0, atol=1e-2)


@require_deepspeed
@require_torch_multi_gpu
@pytest.mark.integration
@pytest.mark.usefixtures("without_session_process_group")
@pytest.mark.parametrize("sp", [2, 4])
def test_muse_glimmer_deepspeed_sp_and_zero3_gpu(sp):
    """Multi-GPU DeepSpeed ZeRO-1 and ZeRO-3 GRPO training matches unsharded at SP=2 and SP=4 (KV replication)."""
    spec = conformance.load_conformance_spec(SPEC_PATH)
    conformance.check_rl_training(TARGET, spec, sp=sp, ep=1, timeout=300)
    conformance.check_rl_training(TARGET, spec, sp=sp, ep=1, stage=3, timeout=300)


@require_torch_gpu
@pytest.mark.vllm
@pytest.mark.integration
def test_muse_glimmer_rl_loop_with_vllm_sampler(tmp_path):
    """3-step RL loop with vLLM's built-in MuseGlimmerForConditionalGeneration: sample, parity, GRPO, live sync."""
    pytest.importorskip("vllm")
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import MuseGlimmerForConditionalGeneration as HFMuse
    from vllm import LLM
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    from arctic_platform.rl.processors.grpo import grpo_loss

    torch.manual_seed(0)
    config = PLUGIN.config_class(
        image_token_id=508,
        video_token_id=509,
        out_hidden_size=256,
        projector_hidden_size=128,
        projector_hidden_act="gelu",
        text_config=dict(
            vocab_size=512,
            bos_token_id=1,
            eos_token_id=2,
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=4,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=32,
            sliding_window=16,
            max_position_embeddings=512,
            hidden_activation="silu",
            attention_bias=False,
            attention_dropout=0.0,
            rms_norm_eps=1e-5,
            post_norm_eps=1e-8,
            qk_scale_factor=3.87,
            output_multiplier=0.25,
            final_logit_softcapping=20.0,
            tie_word_embeddings=False,
            layer_types=[
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ],
            layer_rope_theta=[500000.0, 500000.0, 500000.0, 0],
            rope_parameters=dict(rope_type="default", rope_theta=500000.0),
        ),
        vision_config=dict(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=4,
            patch_size=14,
            patch_temporal=2,
            merge_size=2,
            pos_emb_height=4,
            pos_emb_width=4,
            layer_types=["full_attention"],
            rope_parameters=dict(rope_type="axial", rope_theta=10000.0),
        ),
    )

    model = PLUGIN.build_model(config, None).to(dtype=torch.bfloat16, device="cuda")
    prepare_model(model, PLUGIN, config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    ckpt = tmp_path / "muse_glimmer_vllm"
    save_hf_checkpoint(model, PLUGIN, config, ckpt)
    _save_tokenizer(ckpt, config.text_config.vocab_size)
    hf_vision = HFMuse(config).to(dtype=torch.bfloat16).state_dict()
    with safe_open(str(ckpt / "model.safetensors"), framework="pt") as f:
        merged = {k: f.get_tensor(k) for k in f.keys()}
    for k, v in hf_vision.items():
        if k.startswith(("model.vision_tower.", "model.vision_adapter.", "model.vision_projection.")):
            merged[k] = v.cpu()
    save_file(merged, str(ckpt / "model.safetensors"))

    launch = sampler_launch(
        PLUGIN,
        JobRequest(
            job_type="sampling",
            inference=dict(max_model_len=256, gpu_memory_utilization=0.25),
        ),
    )
    prompts = [[(7 * i + 3 * j) % 500 + 3 for j in range(length)] for i, length in enumerate([9, 17, 5, 12])]
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    llm = LLM(
        model=str(ckpt),
        dtype="bfloat16",
        disable_log_stats=True,
        language_model_only=True,
        **launch.engine_args,
    )
    sampler_params = {name for name in llm.apply_model(_parameter_names)[0] if name.startswith(("model.", "lm_head."))}
    try:
        for step in range(4):
            params = SamplingParams(
                temperature=1.0,
                max_tokens=12,
                min_tokens=12,
                logprobs=0,
                seed=step,
                n=2,
            )
            outputs = llm.generate(
                [TokensPrompt(prompt_token_ids=p) for p in prompts],
                params,
                use_tqdm=False,
            )
            sequences, sampler_lps, prompt_lens = [], [], []
            for p, out in zip(prompts, outputs):
                for comp in out.outputs:
                    toks = list(comp.token_ids)
                    sequences.append(p + toks)
                    prompt_lens.append(len(p))
                    sampler_lps.append(torch.tensor([lp[t].logprob for t, lp in zip(toks, comp.logprobs)]))

            rows = [torch.tensor(s, device="cuda") for s in sequences]
            input_ids, position_ids = pack_sequences(rows)
            labels = next_token_labels(input_ids, position_ids)
            mask = torch.zeros_like(labels, dtype=torch.bool)
            old = torch.zeros(labels.shape, device="cuda")
            advantages = torch.zeros(labels.shape, device="cuda")
            start = 0
            for idx, (row, plen, slp) in enumerate(zip(rows, prompt_lens, sampler_lps)):
                clen = len(row) - plen
                span = slice(start + plen - 1, start + plen - 1 + clen)
                mask[0, span] = True
                old[0, span] = slp.to("cuda")
                advantages[0, span] = 1.0 if idx % 2 == 0 else -1.0
                start += len(row)

            model.eval()
            with torch.no_grad():
                trainer_lp = token_logprobs(model, forward(model, input_ids, position_ids), labels)
            max_diff = (trainer_lp[mask] - old[mask]).abs().max().item()
            assert max_diff < 0.03, f"step {step}: trainer vs vLLM log-prob max diff {max_diff:.4f}"

            if step == 3:
                break

            model.train()
            optimizer.zero_grad()
            lp = token_logprobs(model, forward(model, input_ids, position_ids), labels)
            loss, _ = grpo_loss(
                dict(logprobs=lp),
                dict(old_log_probs_shifted=old, advantages=advantages, loss_mask=mask),
                dict(num_tokens=int(mask.sum().item())),
                {},
                "cuda",
            )
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                moved = (
                    (token_logprobs(model, forward(model, input_ids, position_ids), labels)[mask] - old[mask])
                    .abs()
                    .max()
                    .item()
                )
            assert moved > 0.15, f"step {step}: step barely moved log-probs ({moved:.4f})"

            weights = [(k, v.detach().cpu()) for k, v in iter_hf_weights(model, PLUGIN, for_sampler=True)]
            loaded = llm.apply_model(partial(_load_weights, weights=weights))[0]
            assert loaded == sampler_params, f"missing synced params: {sorted(sampler_params - loaded)}"
            llm.reset_prefix_cache()
    finally:
        del llm
        torch.cuda.empty_cache()


def _parameter_names(model) -> set[str]:
    return {name for name, _ in model.named_parameters()}


def _load_weights(model, *, weights):
    return set(model.load_weights(weights))


def test_muse_glimmer_lora_end_to_end_via_dense_model_spec_and_export(tmp_path):
    """LoRA training through ``dense_model_spec(..., peft_config=...)`` + ``run_sft_pipeline``
    + non-destructive merged ``WeightExportContract`` + ``save_lora_adapter``."""
    from arctic_platform.model.dense_spec import dense_model_spec
    from arctic_platform.model.factory import build_model
    from arctic_platform.model.weight_export import weight_export_contract
    from arctic_platform.model_plugin.peft import save_lora_adapter
    from arctic_platform.model_plugin.weights import save_hf_checkpoint
    from arctic_platform.sft.processor import run_sft_pipeline

    torch.manual_seed(0)
    config, base = conformance.build_fixture(PLUGIN, conformance.load_conformance_spec(SPEC_PATH))
    ckpt = tmp_path / "base"
    save_hf_checkpoint(base, PLUGIN, config, ckpt)

    spec = dense_model_spec(
        model_path=str(ckpt),
        dtype="float32",
        attn_implementation="sdpa",
        liger=False,
        sequence_parallel=1,
        training_options={
            "activation_checkpointing": False,
            "peft_config": {"r": 4, "lora_alpha": 8, "lora_dropout": 0.0},
        },
    )
    assert spec.loader == "model_contract"
    adapter = build_model(spec, parallel_groups={"device": torch.device("cpu")}).model

    trainable = [n for n, p in adapter.named_parameters() if p.requires_grad]
    frozen = [n for n, p in adapter.named_parameters() if not p.requires_grad]
    assert len(trainable) > 0 and all("lora_" in n for n in trainable)
    assert len(frozen) > 0

    ids = torch.randint(0, 64, (1, 12))
    pos = torch.arange(12).unsqueeze(0)
    opt = torch.optim.AdamW([p for p in adapter.parameters() if p.requires_grad], lr=1e-2)
    opt.zero_grad()

    class _Engine:
        def __init__(self, m):
            self.module = m

        def train(self):
            return self.module.train()

        def eval(self):
            return self.module.eval()

        def __call__(self, *a, **kw):
            return self.module(*a, **kw)

        def backward(self, loss, *, scale_wrt_gas=False):
            loss.backward()

    out = run_sft_pipeline(
        _Engine(adapter),
        {"input_ids": ids, "position_ids": pos, "labels": ids.clone()},
        {},
        {"loss_fn": "sft", "config": {}},
        device="cpu",
        backward=True,
    )
    assert out["avg_loss"] > 0
    opt.step()

    contract = weight_export_contract(adapter)
    assert contract is not None and contract.vllm is not None
    exported = dict(contract.vllm(adapter)())
    assert not any("lora_" in k or ".base_layer." in k for k in exported)

    adapter_dir = save_lora_adapter(adapter.inner, tmp_path / "lora_adapter")
    assert (adapter_dir / "adapter_config.json").is_file()

    # Streaming full merged HF checkpoint export through adapter.save_pretrained(...) must also strip LoRA keys
    # and reload cleanly into a plain non-PEFT contract model matching the live PEFT logits.
    merged_dir = tmp_path / "merged_hf"
    adapter.save_pretrained(merged_dir, max_shard_bytes=16384)
    reloaded = build_model(
        ModelSpec(model_path_or_name=str(merged_dir), dtype="float32", loader="model_contract"),
        parallel_groups={"device": torch.device("cpu")},
    ).model
    with torch.no_grad():
        torch.testing.assert_close(
            reloaded(input_ids=ids, position_ids=pos).logits,
            adapter(input_ids=ids, position_ids=pos).logits,
            atol=1e-4,
            rtol=1e-4,
        )


def test_muse_glimmer_multimodal_inputs_embeds_and_vision_encoder(tmp_path):
    """ContractModelAdapter and MuseGlimmer accept ``inputs_embeds`` and scatter ``VisionEncoder.encode_media``
    features into ``image_token_id`` positions."""
    from arctic_platform.model.config import ModelSpec
    from arctic_platform.model.factory import build_model
    from arctic_platform.model_plugin.interfaces import VisionEncoder
    from arctic_platform.model_plugin.weights import save_hf_checkpoint

    torch.manual_seed(0)
    config, base = conformance.build_fixture(PLUGIN, conformance.load_conformance_spec(SPEC_PATH))
    ckpt = tmp_path / "mm_base"
    save_hf_checkpoint(base, PLUGIN, config, ckpt)

    adapter = build_model(
        ModelSpec(model_path_or_name=str(ckpt), dtype="float32", loader="model_contract"),
        parallel_groups={"device": torch.device("cpu")},
    ).model

    ids = torch.randint(0, 60, (1, 10))
    pos = torch.arange(10).unsqueeze(0)
    with torch.no_grad():
        ref_out = adapter(input_ids=ids, position_ids=pos).logits
        embeds = adapter.get_input_embeddings()(ids)
        emb_out = adapter(input_ids=ids, position_ids=pos, inputs_embeds=embeds).logits
    torch.testing.assert_close(emb_out, ref_out, atol=1e-5, rtol=1e-5)

    img_tok = 61

    class _StubVisionEncoder(torch.nn.Module):
        image_token_id = img_tok
        video_token_id = None

        def __init__(self, hidden_size: int):
            super().__init__()
            self.proj = torch.nn.Linear(4, hidden_size, bias=False)

        def encode_media(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
            return self.proj(pixel_values)

    encoder = _StubVisionEncoder(config.text_config.hidden_size)
    assert isinstance(encoder, VisionEncoder)
    adapter.inner.vision_encoder = encoder
    adapter.inner.config.image_token_id = img_tok

    mm_ids = ids.clone()
    mm_ids[0, 2] = img_tok
    mm_ids[0, 5] = img_tok
    pixels = torch.randn(2, 4)
    grid = torch.tensor([[1, 1, 2]])
    with torch.no_grad():
        mm_logits = adapter(input_ids=mm_ids, position_ids=pos, pixel_values=pixels, image_grid_thw=grid).logits
        manual_embeds = adapter.get_input_embeddings()(mm_ids)
        manual_embeds[mm_ids == img_tok] = encoder.encode_media(pixels, grid)
        manual_logits = adapter(input_ids=mm_ids, position_ids=pos, inputs_embeds=manual_embeds).logits
    torch.testing.assert_close(mm_logits, manual_logits, atol=1e-5, rtol=1e-5)
