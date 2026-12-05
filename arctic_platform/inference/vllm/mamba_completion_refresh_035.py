# Copyright 2026 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Retain the latest reusable hybrid boundary on the Qwen4 vLLM build."""

from collections import defaultdict

from vllm.v1.core.single_type_kv_cache_manager import MambaManager, SlidingWindowManager

from arctic_platform.inference.patching import ArcticPatch


class MambaResumePatch035(ArcticPatch[MambaManager]):
    _orig_resume_init_035 = MambaManager.__init__
    _orig_resume_capacity_035 = MambaManager.max_allocated_blocks_per_request.__func__

    def __init__(self, *args, **kwargs):
        self._orig_resume_init_035(*args, **kwargs)
        # Upstream pins the latest common decode boundary only for sparse retention.
        self.keep_decode_resume_state = self.enable_caching

    @classmethod
    def max_allocated_blocks_per_request(cls, config, block_size, dcp_sharded, vllm_config):
        count = cls._orig_resume_capacity_035(cls, config, block_size, dcp_sharded, vllm_config)
        cache = vllm_config.cache_config
        dcp = vllm_config.parallel_config.decode_context_parallel_size
        if (config.params.enable_prefix_caching and cache.prefix_cache_retention_interval is None
                and (cache.block_size or block_size) * dcp > block_size):
            count += 1
        return count


class SlidingWindowResumePatch035(ArcticPatch[SlidingWindowManager]):
    _orig_window_init_035 = SlidingWindowManager.__init__
    _orig_window_skip_035 = SlidingWindowManager.remove_skipped_blocks
    _orig_window_remove_035 = SlidingWindowManager._remove_blocks_in_range
    _orig_window_pop_035 = SlidingWindowManager.pop_blocks_for_free
    _orig_window_mask_035 = SlidingWindowManager.reachable_block_mask.__func__
    _orig_window_admission_035 = SlidingWindowManager.max_admission_blocks.__func__

    def __init__(self, *args, **kwargs):
        self._orig_window_init_035(*args, **kwargs)
        self._resume_window_holds = defaultdict(dict)
        self._resume_window_ranges = {}

    def remove_skipped_blocks(self, request_id, processed_computed_tokens, num_prompt_tokens=None):
        if self.enable_caching:
            end = processed_computed_tokens // self.scheduler_block_size * self.scheduler_block_size // self.block_size
            need = (self.manager_config.params.sliding_window - 1 + self.block_size - 1) // self.block_size
            start = max(0, end - need)
            self._resume_window_ranges[request_id] = (start, end)
            held = self._resume_window_holds[request_id]
            stale = sorted((index for index in held if index < start or index >= end), reverse=True)
            if stale:
                self.block_pool.free_blocks([held.pop(index) for index in stale])
        return self._orig_window_skip_035(request_id, processed_computed_tokens, num_prompt_tokens)

    def _remove_blocks_in_range(self, request_id, first_block, last_block):
        blocks = self.req_to_blocks.get(request_id, [])
        start, end = self._resume_window_ranges.get(request_id, (0, 0))
        held = self._resume_window_holds[request_id]
        for index in range(min(last_block, len(blocks)) - 1, first_block - 1, -1):
            block = blocks[index]
            if block.is_null:
                break
            if start <= index < end and block.block_hash is not None and index not in held:
                block.ref_cnt += 1
                held[index] = block
        return self._orig_window_remove_035(request_id, first_block, last_block)

    def pop_blocks_for_free(self, request_id):
        blocks = self.req_to_blocks.get(request_id, [])
        extra = []
        for index, block in self._resume_window_holds.pop(request_id, {}).items():
            if index < len(blocks) and blocks[index].is_null:
                blocks[index] = block
            else:
                extra.append(block)
        self._resume_window_ranges.pop(request_id, None)
        return self._orig_window_pop_035(request_id) + extra

    @classmethod
    def reachable_block_mask(
        cls, start_block, end_block, alignment_tokens, block_size, manager_config,
        retention_interval=None, reachable_boundaries=(), dcp_world_size=1, final_segment_end_block=None,
    ):
        # Cache each aligned window tail so the latest decoded boundary can be reused.
        return cls._orig_window_mask_035(
            cls, start_block, end_block, alignment_tokens, block_size, manager_config,
            retention_interval=None, reachable_boundaries=reachable_boundaries,
            dcp_world_size=dcp_world_size, final_segment_end_block=final_segment_end_block,
        )

    @classmethod
    def max_admission_blocks(cls, config, block_size, max_in_flight_tokens, max_model_len):
        cap = cls._orig_window_admission_035(cls, config, block_size, max_in_flight_tokens, max_model_len)
        if cap is None:
            return None
        need = (config.params.sliding_window - 1 + block_size - 1) // block_size
        return cap + need


def apply_completion_refresh_035():
    MambaResumePatch035.apply_patch()
    SlidingWindowResumePatch035.apply_patch()
