# Copyright 2026 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Record physical Mamba allocations for zeroing on the Qwen4 vLLM build."""

from vllm.v1.core.single_type_kv_cache_manager import MambaManager

from arctic_platform.inference.patching import ArcticPatch


class MambaManagerPatch035(ArcticPatch[MambaManager]):
    zeroes_new_blocks = True

    _orig_allocate_new_blocks_035 = MambaManager.allocate_new_blocks
    _orig_prepare_prefill_checkpoint_035 = MambaManager.prepare_prefill_checkpoint

    def allocate_new_blocks(self, request_id, num_tokens, num_tokens_main_model):
        if not self.prefix_caching or not self._record_new_block_ids:
            return self._orig_allocate_new_blocks_035(request_id, num_tokens, num_tokens_main_model)

        pool = self.block_pool
        had_override = "get_new_blocks" in vars(pool)
        previous = vars(pool).get("get_new_blocks")
        original = pool.get_new_blocks
        allocated = []

        def tracked(count):
            blocks = original(count)
            allocated.extend(blocks)
            return blocks

        pool.get_new_blocks = tracked
        try:
            result = self._orig_allocate_new_blocks_035(request_id, num_tokens, num_tokens_main_model)
        finally:
            if had_override:
                pool.get_new_blocks = previous
            else:
                del pool.get_new_blocks
        self.new_block_ids.extend(block.block_id for block in allocated)
        return result

    def prepare_prefill_checkpoint(self, *args, **kwargs):
        checkpoint = self._orig_prepare_prefill_checkpoint_035(*args, **kwargs)
        if checkpoint is not None and self._record_new_block_ids:
            self.new_block_ids.append(checkpoint[1].block_id)
        return checkpoint
