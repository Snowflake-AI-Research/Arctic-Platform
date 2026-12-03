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

"""Installing tiled remat fails at install, not at the first forward, when DeepSpeed lacks what it needs."""

import pytest

from arctic_platform.model.patches import packed_seq_tiled_remat as patch


def test_require_compute_params_accepts_the_fork_signature():
    def compute(fn, hidden, cu_seqlens, *, pass_cu_seqlens_cpu=False, tile_kwargs_fn=None):
        return hidden

    patch._require_compute_params(compute)


def test_require_compute_params_names_every_missing_parameter():
    def compute(fn, hidden, cu_seqlens):
        return hidden

    with pytest.raises(RuntimeError, match="pass_cu_seqlens_cpu, tile_kwargs_fn"):
        patch._require_compute_params(compute)


def test_host_metadata_kwargs_always_passes_host_boundaries():
    class Mixer:
        pass

    kw = patch._host_metadata_kwargs(Mixer())
    assert kw["pass_cu_seqlens_cpu"] is True
