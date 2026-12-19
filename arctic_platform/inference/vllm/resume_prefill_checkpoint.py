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

"""Write a recomputed request's reusable Mamba state where a never-preempted request has one.

A preempted request replays its prompt and output as one prefill. In Mamba "align" mode a state exists only where a
chunk ends or a chunk exports its internal checkpoint, and for a replay neither is guaranteed to land on the prompt's
checkpoint or on the last scheduler boundary the decode had crossed. Under sparse retention the next turn then hits
an older retained state, or misses.

With ``additional_config={"arctic_resume_prefill_checkpoint": true}`` (for the Arctic inference server, in
``ModelConfig.extra_engine_kwargs``) a replay also ends a chunk at the later of those two positions. Fresh prompts and
decode steps keep vLLM's split; so do speculative decoding, dense retention and Mamba state blocks wider than the hit
grain, which this does not cover. Without the key the scheduler is vLLM's own.
"""

from __future__ import annotations

from typing import Any

from arctic_platform.inference.patching import ArcticPatch

RESUME_PREFILL_CHECKPOINT_KEY = "arctic_resume_prefill_checkpoint"
_APPLIED = False


def bind_resume_prefill_checkpoint(scheduler: Any) -> None:
    value = (scheduler.vllm_config.additional_config or {}).get(RESUME_PREFILL_CHECKPOINT_KEY, False)
    if not isinstance(value, bool):
        raise ValueError(f"additional_config[{RESUME_PREFILL_CHECKPOINT_KEY!r}] must be a boolean, got {value!r}")
    if not value or scheduler.vllm_config.speculative_config is not None:
        return
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager
    from vllm.v1.kv_cache_interface import get_reusable_prefix_length

    coordinator = scheduler.kv_cache_manager.coordinator
    grain = scheduler.hash_block_size if scheduler.mamba_partial_cache_hit else scheduler.block_size
    # A sub-block stop can displace the internal checkpoint that exports the prompt tail.
    mamba_managers = [manager for manager in coordinator.single_type_managers if isinstance(manager, MambaManager)]
    if not mamba_managers or any(grain < manager.block_size for manager in mamba_managers):
        return
    if coordinator.retention_interval is None:
        return
    native = scheduler._mamba_block_aligned_split

    def split(request, num_new_tokens, num_new_local_computed_tokens=0, num_external_computed_tokens=0):
        num_new_tokens = native(request, num_new_tokens, num_new_local_computed_tokens, num_external_computed_tokens)
        start = request.num_computed_tokens + num_new_local_computed_tokens + num_external_computed_tokens
        last = request.num_tokens - 1
        if request.num_tokens > request.num_prompt_tokens and start < last:
            prompt = get_reusable_prefix_length(
                request.num_prompt_tokens,
                num_hash_lookahead_tokens=scheduler.num_hash_lookahead_tokens,
                alignment_tokens=grain,
            )
            # The completion patch retains the latest scheduler-aligned decode state.
            decoded = last // scheduler.block_size * scheduler.block_size
            stop = max(prompt, decoded) - start
            if 0 < stop < num_new_tokens:
                return stop
        return num_new_tokens

    scheduler._mamba_block_aligned_split = split


def ensure_resume_prefill_checkpoint() -> None:
    global _APPLIED
    if _APPLIED:
        return

    from arctic_platform.inference.utils import require_supported_vllm_version

    require_supported_vllm_version("resumed-request prefill checkpoint")

    from vllm.v1.core.sched.scheduler import Scheduler

    original_init = Scheduler.__init__

    class ResumePrefillCheckpointPatch(ArcticPatch[Scheduler]):
        def __init__(self, *args, **kwargs) -> None:
            original_init(self, *args, **kwargs)
            bind_resume_prefill_checkpoint(self)

    ResumePrefillCheckpointPatch.apply_patch()
    _APPLIED = True
