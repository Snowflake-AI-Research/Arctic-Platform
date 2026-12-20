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

"""End-to-end tests for first-party Muse Glimmer on the shared model contract (CPU, GPU, DeepSpeed, vLLM)."""

from __future__ import annotations

import os
from functools import partial
from pathlib import Path

import pytest
import torch

from arctic_platform.model.config import ModelSpec
from arctic_platform.model.factory import build_model
from arctic_platform.model.implementations.muse_glimmer import PLUGIN
from arctic_platform.model.loader import resolve_loader_name
from arctic_platform.model_plugin import conformance
from arctic_platform.model_plugin.admission import JobRequest
from arctic_platform.model_plugin.attention import varlen_causal_attention
from arctic_platform.model_plugin.host import forward
from arctic_platform.model_plugin.host import next_token_labels
from arctic_platform.model_plugin.host import pack_sequences
from arctic_platform.model_plugin.host import prepare_model
from arctic_platform.model_plugin.host import token_logprobs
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


def test_muse_glimmer_passes_conformance_including_sp4_kv_replication():
    """All CPU conformance tiers pass, including SP=4 over 2 KV heads (KV-head replication)."""
    assert conformance.main(["--plugin", TARGET, "--spec", str(SPEC_PATH)]) == 0


def test_muse_glimmer_loads_via_model_contract_loader(tmp_path):
    """Production ``build_model(ModelSpec)`` auto-selects ``model_contract`` and preserves pass-through vision weights."""
    from safetensors.torch import save_file

    spec = conformance.load_conformance_spec(SPEC_PATH)
    config, model = conformance.build_fixture(PLUGIN, spec)
    ckpt = tmp_path / "muse_glimmer_ckpt"
    save_hf_checkpoint(model, PLUGIN, config, ckpt)

    # Inject a pass-through vision tensor into the checkpoint and verify it round-trips untouched.
    vision_key = "model.vision_tower.ln_pre.weight"
    vision_tensor = torch.arange(16, dtype=torch.float32)
    from safetensors import safe_open

    existing = {}
    with safe_open(str(ckpt / "model.safetensors"), framework="pt") as f:
        for k in f.keys():
            existing[k] = f.get_tensor(k)
    existing[vision_key] = vision_tensor
    save_file(existing, str(ckpt / "model.safetensors"))

    model_spec = ModelSpec(
        model_path_or_name=str(ckpt),
        dtype="float32",
        loader_options={"activation_checkpointing": True},
    )
    assert resolve_loader_name(model_spec) == "model_contract"
    loaded = build_model(model_spec)
    assert "gradient_checkpointing" in loaded.applied_patches
    assert getattr(loaded.model, "_ap_plugin") is PLUGIN

    # Verify loaded model reproduces identical logits and exports the pass-through vision tensor verbatim.
    seqs = conformance.fixture_sequences(config, spec)
    input_ids, position_ids = pack_sequences(seqs)
    with torch.no_grad():
        h_orig = forward(model, input_ids, position_ids)
        h_load = forward(loaded.model, input_ids, position_ids)
    torch.testing.assert_close(h_load, h_orig, rtol=0, atol=1e-6)

    exported = tmp_path / "exported"
    save_hf_checkpoint(loaded.model, PLUGIN, config, exported)
    with safe_open(str(exported / "model.safetensors"), framework="pt") as f:
        assert vision_key in f.keys()
        torch.testing.assert_close(f.get_tensor(vision_key), vision_tensor, rtol=0, atol=0)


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
            layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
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
    # Include the tiny vision tower weights (as in a real VLM checkpoint) so vLLM initializes the full VLM.
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import MuseGlimmerForConditionalGeneration as HFMuse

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
            params = SamplingParams(temperature=1.0, max_tokens=12, min_tokens=12, logprobs=0, seed=step, n=2)
            outputs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], params, use_tqdm=False)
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

            # Verify training actually moved the policy before syncing to vLLM.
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
