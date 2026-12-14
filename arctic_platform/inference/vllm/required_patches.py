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


def apply_required_vllm_patches() -> None:
    from arctic_platform.inference.vllm.aligned_prefill_chunks import ensure_aligned_prefill_chunks
    from arctic_platform.inference.vllm.prefill_chunk_report import ensure_prefill_chunk_report
    from arctic_platform.inference.vllm.config import ensure_dflash_max_position_patch
    from arctic_platform.inference.vllm.cublaslt_linear import ensure_cublaslt_linear
    from arctic_platform.inference.vllm.deepseek_v41_lora import ensure_deepseek_v41_lora
    from arctic_platform.inference.vllm.dense_prompt_logprobs import ensure_dense_prompt_logprobs_patch
    from arctic_platform.inference.vllm.gdn_batch_invariance import ensure_gdn_batch_invariance
    from arctic_platform.inference.vllm.glm5_batch_invariance import ensure_glm5_batch_invariance
    from arctic_platform.inference.vllm.glm5next_lora import ensure_glm5next_lora
    from arctic_platform.inference.vllm.hybrid_state_fixes import apply_hybrid_state_fixes
    from arctic_platform.inference.vllm.kv_group_size import ensure_kv_group_size_patch
    from arctic_platform.inference.vllm.layer_digest import ensure_layer_digest
    from arctic_platform.inference.vllm.mamba_batch_invariance import ensure_mamba_batch_invariance
    from arctic_platform.inference.vllm.mamba_completion_refresh import ensure_mamba_completion_refresh
    from arctic_platform.inference.vllm.moe_tile_configs import ensure_moe_stock_tile_configs
    from arctic_platform.inference.vllm.mrope_yarn import ensure_mrope_yarn_fix
    from arctic_platform.inference.vllm.router_replay import ensure_router_replay_vllm_patches
    from arctic_platform.inference.vllm.spec_decode_grammar import ensure_spec_decode_grammar_fix
    from arctic_platform.inference.vllm.tp_spec_decode_sync import ensure_tp_spec_decode_sync
    from arctic_platform.inference.vllm.xgrammar_stop_mask import ensure_xgrammar_stop_mask_fix

    ensure_router_replay_vllm_patches()
    ensure_xgrammar_stop_mask_fix()
    ensure_dense_prompt_logprobs_patch()
    ensure_spec_decode_grammar_fix()
    apply_hybrid_state_fixes()
    ensure_tp_spec_decode_sync()
    ensure_glm5next_lora()
    ensure_kv_group_size_patch()
    ensure_dflash_max_position_patch()
    ensure_mrope_yarn_fix()
    ensure_mamba_completion_refresh()
    ensure_deepseek_v41_lora()
    ensure_glm5_batch_invariance()
    ensure_gdn_batch_invariance()
    ensure_mamba_batch_invariance()
    ensure_moe_stock_tile_configs()
    ensure_cublaslt_linear()
    ensure_aligned_prefill_chunks()
    ensure_prefill_chunk_report()
    ensure_layer_digest()
