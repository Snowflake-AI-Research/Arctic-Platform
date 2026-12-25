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
"""Importing the GLM-5.3 norms pins FLA's two forward norm kernels to one configuration before either launches.

fla autotunes the two kernels and the gated norm uses row-count buckets (``NB``). Under Triton's CPU interpreter,
with benchmarking disabled, both wrappers must run BT 16 with 4 warps at NB 1 and NB 2.
"""

import os
import subprocess
import sys

import pytest

from arctic_platform.testing_utils import require_torch_gpu

pytest.importorskip("fla")
pytest.importorskip("triton")

_SCRIPT = """
import sys

import torch
from triton.runtime.autotuner import Autotuner

def refuse(self, *args, config, **kwargs):
    raise AssertionError(f"timed {self.base_fn.__name__} with {config}")

Autotuner._bench = refuse
import arctic_platform.model.implementations.glm53.fused_norms  # noqa: F401
from fla.modules.norm.fused_norm_gate import layer_norm_gated_fwd_kernel
from fla.modules.norm.fused_norm_gate import rms_norm_gated
from fla.modules.norm.l2norm import l2norm_fwd
from fla.modules.norm.l2norm import l2norm_fwd_kernel

torch.manual_seed(0)
for rows in map(int, sys.argv[1:]):
    x, gate = torch.randn(rows, 128, dtype=torch.bfloat16), torch.randn(rows, 128, dtype=torch.bfloat16)
    rms_norm_gated(x, gate, torch.ones(128, dtype=torch.bfloat16), None, activation="sigmoid", eps=1e-5)
    l2norm_fwd(x)
    for tuner in (layer_norm_gated_fwd_kernel.fn, l2norm_fwd_kernel):
        used = tuner.best_config
        assert (used.kwargs, used.num_warps) == ({"BT": 16}, 4), (tuner.base_fn.__name__, rows, used)
print("ok")
"""


def test_fla_forward_norms_run_one_configuration():
    env = dict(os.environ, TRITON_INTERPRET="1", FLA_CACHE_MODE="disabled", PYTHONPATH=os.pathsep.join(sys.path))
    command = [sys.executable, "-c", _SCRIPT, "192", "65537"]  # NB 1 and NB 2
    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0 and result.stdout.split()[-1:] == ["ok"], result.stderr[-3000:]


_GPU_SCRIPT = """
import torch
import fla.ops.utils.cache as cache
import arctic_platform.model.implementations.glm53.fused_norms  # noqa: F401
from fla.modules.norm.fused_norm_gate import layer_norm_gated_fwd, layer_norm_gated_fwd_kernel
from fla.modules.norm.l2norm import l2norm_fwd, l2norm_fwd_kernel

cache.FLA_CACHE_MODE = cache.FlaCacheMode.DEFAULT
cache_hits = []
def cached_config(*args):
    cache_hits.append(args)
    return {"kwargs": {"BT": 8}, "num_warps": 8, "num_stages": 3, "num_ctas": 1}
cache.load_cached_config = cached_config

torch.manual_seed(0)
x = torch.randn(65537, 128, device="cuda", dtype=torch.bfloat16)
gate = torch.randn_like(x)
weight = torch.ones(128, device="cuda", dtype=torch.bfloat16)
results = []
for rows in (4096, 65537):
    out, _, rstd, _ = layer_norm_gated_fwd(
        x[:rows], gate[:rows], weight, None, activation="sigmoid", eps=1e-5, is_rms_norm=True,
    )
    l2, l2_rstd = l2norm_fwd(x[:rows])
    results.append((out[:4096], rstd[:4096], l2[:4096], l2_rstd[:4096]))
    for tuner in (layer_norm_gated_fwd_kernel.fn, l2norm_fwd_kernel):
        used = tuner.best_config
        assert (used.kwargs, used.num_warps) == ({"BT": 16}, 4)
assert cache_hits
assert all(torch.equal(a, b) for a, b in zip(*results))
print("ok")
"""


@require_torch_gpu
def test_fla_forward_norms_are_row_invariant_on_gpu():
    env = dict(os.environ, FLA_CACHE_MODE="default", PYTHONPATH=os.pathsep.join(sys.path))
    result = subprocess.run([sys.executable, "-c", _GPU_SCRIPT], env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0 and result.stdout.split()[-1:] == ["ok"], result.stderr[-3000:]
