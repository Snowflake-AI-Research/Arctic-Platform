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

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from arctic_platform.testing_utils import get_unique_port_number
from arctic_platform.testing_utils import reserve_free_port


def _check_media_admission(rank, port):
    from arctic_platform.common.deepspeed_worker import DeepSpeedWorker

    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        worker = object.__new__(DeepSpeedWorker.__ray_metadata__.modified_class)
        worker.world_size = 2
        worker._device = torch.device("cpu")
        worker._text_only_media_guard = True
        worker._validate_text_only_media({"batch": {"input_ids": torch.tensor([[1]])}})
        batch = {"batch": {"pixel_values_videos": torch.ones(1)} if rank == 1 else {}}
        with pytest.raises(ValueError, match="initialized without media.*media_job=True"):
            worker.forward_backward(batch)
    finally:
        dist.destroy_process_group()


def test_text_only_worker_rejects_media_on_all_ranks():
    pytest.importorskip("ray")
    pytest.importorskip("deepspeed")
    port = reserve_free_port(get_unique_port_number() + 1, span=7)
    mp.spawn(_check_media_admission, args=(port,), nprocs=2, join=True)
