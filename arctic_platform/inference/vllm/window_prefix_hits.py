# Copyright 2026 Snowflake Inc.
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

"""Sliding-window prefix-cache hits at the hash grain, and window blocks that fill their slab.

Native sliding-window groups with blocks larger than the hash grain disable sub-block hits
engine-wide. A hit at ``h`` requires every page covering ``[h - num_retained_tokens, h)``.
A partial final page must carry the hash at ``h``. Every other page must carry its full hash.
The manager publishes interior hashes at scheduling and restores them on full-page promotion.
This requires FCFS, which never withdraws a selected writer before dispatch. The group's block
can grow into unused slab space while preserving the scheduler and hash blocks and the worker's
page constraints. KV transfer and EAGLE's trailing-block drop are unsupported.

Enable with ``--additional-config '{"arctic_window_prefix_hits": true}'`` or pass
``additional_config`` in the Arctic inference server's ``ModelConfig.extra_engine_kwargs``.
"""

from __future__ import annotations

from dataclasses import fields, replace
from functools import wraps
from typing import Any

from vllm.multimodal.utils import get_mm_features_in_window
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id, maybe_convert_block_hash
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import SlidingWindowSpec, UniformTypeKVCacheSpecs, iter_layer_specs

WINDOW_PREFIX_HITS_KEY = "arctic_window_prefix_hits"


def window_prefix_hits_enabled(vllm_config: Any) -> bool:
    additional_config = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional_config, dict):
        return False
    value = additional_config.get(WINDOW_PREFIX_HITS_KEY, False)
    if not isinstance(value, bool):
        raise ValueError(f"additional_config[{WINDOW_PREFIX_HITS_KEY!r}] must be a boolean, got {value!r}")
    return value


class HashGrainSlidingWindowSpec(SlidingWindowSpec):
    """A sliding-window layer whose group takes prefix hits at the hash grain."""


def _cache_window_prefix(pool, request, block, num_tokens, group_id):
    """Add one hash without discarding the block's existing prefix keys."""
    block_hash = pool._get_partial_block_hash(request, num_tokens)
    key = make_block_hash_with_group_id(block_hash, group_id)
    if block.block_hash == key or pool.cached_block_hash_to_block.contain(key, block.block_id):
        return

    previous_hash, previous_tokens = block.block_hash, block.block_hash_num_tokens
    pool._insert_block_hash(key, block, num_tokens=num_tokens)
    if previous_hash is not None and previous_tokens is not None and num_tokens > previous_tokens:
        # Keep the longest key primary for vLLM's cache accounting.
        aliases = pool.cached_block_hashes_by_block[block.block_id]
        aliases.remove(key)
        aliases.add(previous_hash)
        block.block_hash, block.block_hash_num_tokens = key, num_tokens

    if pool.enable_kv_cache_events:
        parent_hash, start = pool._get_partial_block_parent_hash_and_start(request, num_tokens)
        mm_idx = 0
        features = request.mm_features
        if start > 0 and features:
            last_pos = features[-1].mm_position
            if last_pos.offset + last_pos.length > start:
                mm_idx, _ = get_mm_features_in_window(features, start, num_tokens)
        extra_keys, _ = pool.generate_event_extra_keys(request, start, num_tokens, mm_idx)
        pool.kv_event_queue.append(
            pool._build_block_stored_event(
                request,
                block_hashes=[maybe_convert_block_hash(block_hash)],
                parent_block_hash=maybe_convert_block_hash(parent_hash) if parent_hash is not None else None,
                start_token_idx=start,
                end_token_idx=num_tokens,
                block_size=num_tokens - start,
                kv_cache_group_id=group_id,
                extra_keys_list=[extra_keys],
                lookahead_token_ids=[pool.get_lookahead_token_ids(request, num_tokens)]
                if pool.num_hash_lookahead_tokens else None,
            )
        )


class HashGrainSlidingWindowManager(SlidingWindowManager):
    supports_fine_grained_hash_lookup = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Block id -> its rows written by earlier steps, for blocks keyed this step.
        self._rows_written: dict[int, int] = {}

    def new_step_starts(self) -> None:
        self._rows_written.clear()

    def get_num_blocks_to_allocate(
        self, request_id, num_tokens, new_computed_blocks, total_computed_tokens, num_local_computed_tokens, *args, **kw
    ):
        offset = num_local_computed_tokens % self.block_size
        if new_computed_blocks and offset > self._rows_written.get(new_computed_blocks[-1].block_id, offset):
            # The copy for a hit inside a block runs before this step's forward; defer it as Mamba does its states.
            return self.block_pool.num_gpu_blocks + 1
        return super().get_num_blocks_to_allocate(
            request_id, num_tokens, new_computed_blocks, total_computed_tokens, num_local_computed_tokens, *args, **kw
        )

    @classmethod
    def _contiguous_blocks_for_hit(cls, window_size: int, block_size: int, use_eagle: bool) -> int:
        # A window ending inside a block spans one block more than one ending on a block boundary.
        return cdiv(window_size - 1, block_size) + 1

    @classmethod
    def find_longest_cache_hit(
        cls,
        block_hashes,
        max_length,
        kv_cache_group_ids,
        block_pool,
        kv_cache_spec,
        drop_eagle_block,
        alignment_tokens,
        dcp_world_size=1,
        pcp_world_size=1,
    ):
        unit = block_pool.hash_block_size
        block_size = kv_cache_spec.block_size
        num_hashed = len(block_hashes) * unit
        full_blocks = {}

        def cached(num_tokens):
            return block_pool.get_cached_block(block_hashes[num_tokens // unit - 1], kv_cache_group_ids)

        def full_block(idx):
            if idx not in full_blocks:
                full_blocks[idx] = cached((idx + 1) * block_size)
            return full_blocks[idx]

        top = min(max_length, num_hashed) // alignment_tokens * alignment_tokens
        for hit in range(top, 0, -alignment_tokens):
            last = (hit - 1) // block_size
            tail = cached(hit) if hit % block_size else full_block(last)
            if tail is None:
                continue
            # Even a self-only window must return its tail at the correct logical index.
            first = min(last, max(hit - kv_cache_spec.num_retained_tokens, 0) // block_size)
            window = [full_block(idx) for idx in range(first, last)]
            if any(blocks is None for blocks in window):
                continue
            window.append(tail)
            null = [block_pool.null_block] * first
            return tuple(null + [blocks[i] for blocks in window] for i in range(len(kv_cache_group_ids))), hit
        return tuple([] for _ in kv_cache_group_ids), 0

    def cache_blocks(self, request, num_tokens, retention_interval=None, *, replay_boundaries):
        first = self.num_cached_block.get(request.request_id, 0)
        super().cache_blocks(
            request, num_tokens, retention_interval=retention_interval, replay_boundaries=replay_boundaries
        )
        if self.cache_hit_alignment_tokens >= self.block_size:
            return
        unit = self.block_pool.hash_block_size
        boundary = min(num_tokens // unit, len(request.block_hashes)) * unit
        blocks = self.req_to_blocks[request.request_id]
        for idx in range(first, cdiv(boundary, self.block_size)):
            block = blocks[idx]
            start = idx * self.block_size
            last = min(boundary, start + self.block_size - unit)
            if block.is_null:
                continue
            previous = block.block_hash_num_tokens
            # Full-block promotion removes the aliases; restore them once.
            next_boundary = (
                start + unit if previous is None or previous >= start + self.block_size else previous + unit
            )
            if next_boundary > last:
                continue
            self._rows_written.setdefault(block.block_id, max(request.num_computed_tokens - start, 0))
            for end in range(next_boundary, last + unit, unit):
                _cache_window_prefix(self.block_pool, request, block, end, self.kv_cache_group_id)


def _hash_grain_group(group, block_size):
    def convert(spec):
        values = {f.name: getattr(spec, f.name) for f in fields(spec)}
        return HashGrainSlidingWindowSpec(**values | {"block_size": block_size})

    spec = group.kv_cache_spec
    if isinstance(spec, UniformTypeKVCacheSpecs):
        spec = UniformTypeKVCacheSpecs(
            block_size=block_size, kv_cache_specs={name: convert(s) for name, s in spec.kv_cache_specs.items()}
        )
    else:
        spec = convert(spec)
    return replace(group, kv_cache_spec=spec)


def _hash_grain_groups(vllm_config, groups, window_indices):
    """Sliding-window groups take hash-grain hits and the largest block that keeps the pool's block bytes."""
    from vllm import envs
    from vllm.platforms import current_platform
    from vllm.v1.attention.backend import MultipleOf
    from vllm.v1.core import kv_cache_planning
    from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
    from vllm.v1.kv_cache_interface import KVCacheConfig

    groups = list(groups)
    plan = KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=groups)
    native_sizes = resolve_kv_cache_block_sizes(plan, vllm_config)
    bytes_per_block = kv_cache_planning._pool_bytes_per_block(vllm_config, groups)
    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    # Mixed pages need contiguous per-layer pages; a global slab can hide a smaller pipeline stage's stride.
    can_grow = (
        layout.is_block_compact
        and layout.is_block_outermost
        and vllm_config.parallel_config.pipeline_parallel_size == 1
    )
    use_td = envs.VLLM_TRITON_USE_TD
    if use_td is None:
        use_td = current_platform.is_xpu()
    for i in window_indices:
        group = groups[i]
        specs = iter_layer_specs(group.kv_cache_spec)
        block_size = group.kv_cache_spec.block_size
        groups[i] = _hash_grain_group(group, block_size)
        # A token cache cannot split packed pages for a fixed-size backend. TD clamps reduction tiles to the page.
        if (
            not can_grow
            or (use_td and block_size < 128)
            or any(s.page_size_padded is not None or isinstance(s.block_stride_alignment, MultipleOf) for s in specs)
        ):
            continue
        steps = native_sizes[0] // block_size
        for factor in (f for f in range(steps, 0, -1) if steps % f == 0):
            groups[i] = _hash_grain_group(group, block_size * factor)
            if (
                kv_cache_planning._pool_bytes_per_block(vllm_config, groups) == bytes_per_block
                and resolve_kv_cache_block_sizes(plan, vllm_config) == native_sizes
            ):
                break
    return groups


def ensure_window_prefix_hits_patch() -> None:
    """Group sliding-window layers for hash-grain prefix hits when ``additional_config`` asks for it."""
    from arctic_platform.inference.utils import require_supported_vllm_version

    require_supported_vllm_version("sliding-window prefix hits")

    from vllm.config import VllmConfig
    from vllm.v1.core import kv_cache_planning
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry

    post_init = VllmConfig.__post_init__
    if not getattr(post_init, "_arctic_window_prefix_hits", False):
        @wraps(post_init)
        def validate_config(self, *args, **kwargs):
            window_prefix_hits_enabled(self)
            return post_init(self, *args, **kwargs)

        validate_config._arctic_window_prefix_hits = True
        VllmConfig.__post_init__ = validate_config

    initialize_cache = EngineCore._initialize_kv_caches
    if not getattr(initialize_cache, "_arctic_window_prefix_hits", False):
        @wraps(initialize_cache)
        def validate_before_cache(self, vllm_config):
            window_prefix_hits_enabled(vllm_config)
            return initialize_cache(self, vllm_config)

        validate_before_cache._arctic_window_prefix_hits = True
        EngineCore._initialize_kv_caches = validate_before_cache

    if getattr(kv_cache_planning.get_kv_cache_groups, "_arctic_window_prefix_hits", False):
        return

    original = kv_cache_planning.get_kv_cache_groups

    def get_kv_cache_groups(vllm_config, kv_cache_spec):
        groups = original(vllm_config, kv_cache_spec)
        if not window_prefix_hits_enabled(vllm_config):
            return groups
        window_indices = [
            i
            for i, group in enumerate(groups)
            if all(type(s) is SlidingWindowSpec for s in iter_layer_specs(group.kv_cache_spec))
        ]
        if not window_indices:
            return groups
        if vllm_config.scheduler_config.policy != "fcfs":
            raise NotImplementedError(f"{WINDOW_PREFIX_HITS_KEY} requires FCFS; unset it for priority scheduling.")
        spec_config = vllm_config.speculative_config
        if vllm_config.kv_transfer_config is not None or (
            spec_config is not None and spec_config.use_eagle_block_drop() and not vllm_config.num_hash_lookahead_tokens
        ):
            raise NotImplementedError(
                f"additional_config[{WINDOW_PREFIX_HITS_KEY!r}] supports neither KV transfer nor EAGLE's "
                "trailing-block drop; unset it for this engine."
            )
        # Registering into an empty registry would keep vLLM from registering its own specs.
        KVCacheSpecRegistry._ensure_registered(vllm_config)
        KVCacheSpecRegistry.register(
            HashGrainSlidingWindowSpec, HashGrainSlidingWindowManager, uniform_type_base_spec=SlidingWindowSpec
        )
        return _hash_grain_groups(vllm_config, groups, window_indices)

    get_kv_cache_groups._arctic_window_prefix_hits = True
    get_kv_cache_groups._orig = original
    kv_cache_planning.get_kv_cache_groups = get_kv_cache_groups
