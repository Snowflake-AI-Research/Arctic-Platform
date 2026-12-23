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

"""Required vLLM compatibility patches independent of Arctic optimizations."""

import importlib.metadata
import json
import logging

logger = logging.getLogger(__name__)
_ran_patch_helpers = "(batch not invoked)"


def _package_identity() -> str:
    # PEP 610: only a VCS install records its commit; an import from PYTHONPATH has no distribution metadata.
    try:
        dist = importlib.metadata.distribution("arctic_platform")
        version = dist.version
        commit = json.loads(dist.read_text("direct_url.json") or "{}").get("vcs_info", {}).get("commit_id", "unknown")
    except importlib.metadata.PackageNotFoundError:
        return "Arctic-Platform (not installed)"
    except Exception:  # Package metadata is optional startup telemetry.
        return "Arctic-Platform (unreadable metadata)"
    return f"Arctic-Platform {version} (commit {commit})"


def apply_required_vllm_patches() -> None:
    global _ran_patch_helpers
    from arctic_platform.inference.vllm.aligned_prefill_chunks import ensure_aligned_prefill_chunks
    from arctic_platform.inference.vllm.config import ensure_dflash_max_position_patch
    from arctic_platform.inference.vllm.cublaslt_linear import ensure_cublaslt_linear
    from arctic_platform.inference.vllm.qwen_vl_video_wrapper import ensure_qwen_vl_video_wrapper_fix
    from arctic_platform.inference.vllm.decoded_tail_prefix_hit import ensure_decoded_tail_prefix_hit
    from arctic_platform.inference.vllm.dense_prompt_logprobs import ensure_dense_prompt_logprobs_patch
    from arctic_platform.inference.vllm.deepseek_v41_lora import ensure_deepseek_v41_lora
    from arctic_platform.inference.vllm.flashinfer_sparse_mla_plan import ensure_flashinfer_sparse_mla_plan
    from arctic_platform.inference.vllm.gdn_batch_invariance import ensure_gdn_batch_invariance
    from arctic_platform.inference.vllm.glm5_batch_invariance import ensure_glm5_batch_invariance
    from arctic_platform.inference.vllm.hybrid_state_fixes import apply_hybrid_state_fixes
    from arctic_platform.inference.vllm.kda_spec_single_state import ensure_kda_spec_single_state_patch
    from arctic_platform.inference.vllm.kv_group_size import ensure_kv_group_size_patch
    from arctic_platform.inference.vllm.layer_digest import ensure_layer_digest
    from arctic_platform.inference.vllm.mamba_batch_invariance import ensure_mamba_batch_invariance
    from arctic_platform.inference.vllm.inkling2_batch_invariance import ensure_inkling2_batch_invariance
    from arctic_platform.inference.vllm.deepseek_v41_batch_invariance import ensure_deepseek_v41_batch_invariance
    from arctic_platform.inference.vllm.qwen4_batch_invariance import ensure_qwen4_batch_invariance
    from arctic_platform.inference.vllm.mamba_completion_refresh import ensure_mamba_completion_refresh
    from arctic_platform.inference.vllm.moe_tile_configs import ensure_moe_stock_tile_configs
    from arctic_platform.inference.vllm.mrope_yarn import ensure_mrope_yarn_fix
    from arctic_platform.inference.vllm.non_gated_moe_lora import ensure_non_gated_moe_lora
    from arctic_platform.inference.vllm.packed_kv_pages import ensure_packed_kv_pages_patch
    from arctic_platform.inference.vllm.prefill_chunk_report import ensure_prefill_chunk_report
    from arctic_platform.inference.vllm.resume_prefill_checkpoint import ensure_resume_prefill_checkpoint
    from arctic_platform.inference.vllm.router_replay import ensure_router_replay_vllm_patches
    from arctic_platform.inference.vllm.sparse_mla_verify_rows import ensure_sparse_mla_verify_rows_skip_mha
    from arctic_platform.inference.vllm.sparse_topk_order import apply_sparse_topk_order_fix
    from arctic_platform.inference.vllm.spec_decode_grammar import ensure_spec_decode_grammar_fix
    from arctic_platform.inference.vllm.tp_spec_decode_sync import ensure_tp_spec_decode_sync
    from arctic_platform.inference.vllm.window_prefix_hits import ensure_window_prefix_hits_patch
    from arctic_platform.inference.vllm.xgrammar_stop_mask import ensure_xgrammar_stop_mask_fix

    patches = (
        ensure_router_replay_vllm_patches,
        ensure_decoded_tail_prefix_hit,
        ensure_xgrammar_stop_mask_fix,
        ensure_spec_decode_grammar_fix,
        ensure_deepseek_v41_lora,
        ensure_non_gated_moe_lora,
        ensure_dense_prompt_logprobs_patch,
        ensure_flashinfer_sparse_mla_plan,
        apply_hybrid_state_fixes,
        ensure_tp_spec_decode_sync,
        ensure_sparse_mla_verify_rows_skip_mha,
        apply_sparse_topk_order_fix,
        ensure_kv_group_size_patch,
        ensure_packed_kv_pages_patch,
        ensure_window_prefix_hits_patch,
        ensure_dflash_max_position_patch,
        ensure_mrope_yarn_fix,
        ensure_mamba_completion_refresh,
        ensure_resume_prefill_checkpoint,
        ensure_kda_spec_single_state_patch,
        ensure_qwen_vl_video_wrapper_fix,
        ensure_glm5_batch_invariance,
        ensure_gdn_batch_invariance,
        ensure_mamba_batch_invariance,
        ensure_qwen4_batch_invariance,
        ensure_inkling2_batch_invariance,
        ensure_deepseek_v41_batch_invariance,
        ensure_moe_stock_tile_configs,
        ensure_cublaslt_linear,
        ensure_aligned_prefill_chunks,
        ensure_prefill_chunk_report,
        ensure_layer_digest,
    )
    for patch in patches:
        patch()
    _ran_patch_helpers = ", ".join(p.__name__ for p in patches)


def log_required_vllm_patches() -> None:
    logger.info("%s ran required vLLM patches: %s", _package_identity(), _ran_patch_helpers)
