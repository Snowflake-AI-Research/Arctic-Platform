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

"""Bounded DeepSpeed collectives for expert-parallel training."""

from __future__ import annotations

import logging
import os

_ZERO_ALLGATHER_PATCHED = False


def patch_deepspeed_zero_allgather_for_ep(
    logger: logging.Logger, *, bucket_size_env: str = "ARCTIC_ZERO_ALLGATHER_BUCKET_SIZE"
) -> None:
    """Install bounded ZeRO-1/2 all-gathers once per process.

    The selected environment variable overrides DeepSpeed's bucket size in elements.
    """
    global _ZERO_ALLGATHER_PATCHED
    if _ZERO_ALLGATHER_PATCHED:
        return

    import deepspeed.runtime.zero.stage_1_and_2 as zero_stage_1_and_2
    import torch.distributed as dist

    default_bucket_size = int(os.environ.get(bucket_size_env, "67108864"))
    logged_groups: set[int] = set()

    def _chunked_all_gather_dp_groups(
        groups_flat,
        partitioned_param_groups,
        dp_process_group,
        start_alignment_factor,
        allgather_bucket_size,
    ):
        env_bucket_size = os.environ.get(bucket_size_env, "").strip()
        if env_bucket_size:
            effective_bucket_size = int(env_bucket_size)
        elif allgather_bucket_size:
            effective_bucket_size = min(int(allgather_bucket_size), default_bucket_size)
        else:
            effective_bucket_size = default_bucket_size

        for group_id, partitioned_params in enumerate(partitioned_param_groups):
            process_group = dp_process_group[group_id]
            partition_id = dist.get_rank(group=process_group)
            dp_world_size = dist.get_world_size(group=process_group)
            if dp_world_size == 1:
                continue

            local_partition = partitioned_params[partition_id]
            local_numel = int(local_partition.numel())
            target_output_numel = max(effective_bucket_size, dp_world_size)
            chunk_numel = max(1, target_output_numel // dp_world_size)
            if start_alignment_factor:
                alignment = int(start_alignment_factor)
                chunk_numel -= chunk_numel % alignment
                chunk_numel = max(alignment, chunk_numel)
            chunk_numel = min(local_numel, chunk_numel)

            if partition_id == 0 and group_id not in logged_groups:
                logged_groups.add(group_id)
                logger.info(
                    "DeepSpeed ZeRO bucketed allgather: group_id=%d bucket_numel=%d "
                    "requested_bucket_numel=%s dp_world_size=%d local_numel=%d chunk_numel=%d",
                    group_id,
                    effective_bucket_size,
                    allgather_bucket_size,
                    dp_world_size,
                    local_numel,
                    chunk_numel,
                )

            offset = 0
            while offset < local_numel:
                num_elements = min(chunk_numel, local_numel - offset)
                shard_list = [
                    partitioned_params[dp_id].narrow(0, offset, num_elements).detach()
                    for dp_id in range(dp_world_size)
                ]
                local_shard = shard_list[partition_id]
                dist.all_gather(shard_list, local_shard, group=process_group)
                offset += num_elements

    zero_stage_1_and_2.all_gather_dp_groups = _chunked_all_gather_dp_groups
    _ZERO_ALLGATHER_PATCHED = True
    logger.info(
        "Patched DeepSpeed ZeRO all_gather_dp_groups to bucketed path (%s=%d numel)",
        bucket_size_env,
        default_bucket_size,
    )
