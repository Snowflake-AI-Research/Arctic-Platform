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
"""GLM-5.3-Flash's flash-linear-attention kernels run one configuration, fixed before their first call."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

# A fresh interpreter, as on a trainer rank, because narrowing an autotuner is process-wide state. The census counts
# every live autotuner rather than walking modules the way the hook does, so a kernel the hook misses fails here.
_CENSUS = """
import gc
import json

from triton.runtime.autotuner import Autotuner

from arctic_platform.model.implementations.glm53.deepspeed_integration import _adapter

_adapter().configure_family_backend(None)
import fla.modules.fused_norm_gate  # the KDA output norm's import at first use
import fla.ops.kda  # the KDA layers' import at first use

tuners = [obj for obj in gc.get_objects() if isinstance(obj, Autotuner) and obj.base_fn.__module__.startswith("fla.")]
print(json.dumps({"found": len(tuners), "unpinned": sorted({t.base_fn.__name__ for t in tuners if len(t.configs) != 1})}))
"""


def test_glm53_build_hook_leaves_every_fla_autotuner_one_configuration():
    pytest.importorskip("fla")
    completed = subprocess.run(
        [sys.executable, "-c", _CENSUS], capture_output=True, text=True, timeout=300, check=False
    )
    assert completed.returncode == 0, f"the census child failed:\n{completed.stdout}\n{completed.stderr}"
    census = json.loads(completed.stdout.strip().splitlines()[-1])
    assert census["found"], "no FLA autotuner exists in the child, so the census would pass without checking anything"
    assert census["unpinned"] == [], (
        f"{len(census['unpinned'])} FLA kernels would still time their candidates at first use: {census['unpinned']}"
    )


def _first_use_worker(rank: int, first_tokens: list[int], output_dir: str) -> None:
    """Make one first call at this rank's shape, then run the same row through KDA and the gated norm.

    Both workers stay on the first visible GPU: the gated norm's backward splits its weight reduction by SM count.
    """
    import torch
    import torch.nn.functional as F
    from fla.modules.fused_norm_gate import rms_norm_gated
    from fla.ops.kda import chunk_kda

    from arctic_platform.model.implementations.glm53.deepspeed_integration import _adapter

    _adapter().configure_family_backend(None)

    def forward_backward(tokens: int, seed: int) -> list:
        generator = torch.Generator(device="cuda").manual_seed(seed)

        def draw(*shape, dtype=torch.bfloat16):
            return torch.randn(*shape, generator=generator, device="cuda", dtype=dtype)

        heads, dim = 4, 128
        q, k, v, gate = (draw(1, tokens, heads, dim).requires_grad_() for _ in range(4))
        g = F.logsigmoid(draw(1, tokens, heads, dim, dtype=torch.float32)).detach().requires_grad_()
        beta = draw(1, tokens, heads, dtype=torch.float32).sigmoid().detach().requires_grad_()
        weight = draw(dim).requires_grad_()
        cu_seqlens = torch.tensor([0, tokens // 3, tokens], device="cuda", dtype=torch.int32)
        output, _ = chunk_kda(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True, cu_seqlens=cu_seqlens)
        normed = rms_norm_gated(output, gate, weight, None, activation="sigmoid", eps=1e-6)
        (normed.float() * draw(*normed.shape, dtype=torch.float32)).sum().backward()
        return [normed, q.grad, k.grad, v.grad, g.grad, beta.grad, gate.grad, weight.grad]

    forward_backward(first_tokens[rank], seed=1)
    torch.save([t.detach().cpu() for t in forward_backward(1536, seed=2)], os.path.join(output_dir, f"{rank}.pt"))


@pytest.mark.skipif(
    os.environ.get("CUDA_VISIBLE_DEVICES") == "",
    reason="CUDA is explicitly disabled",
)
def test_glm53_fla_results_do_not_depend_on_the_first_call_shape(tmp_path):
    """Two processes whose first calls differ in size compute one row bit for bit alike, forward and backward.

    Unpinned, each process keeps whichever candidate its first call timed fastest, and the candidates differ in
    reduction tile width, so a small first call can leave the processes summing the same row in a different
    order. Pinned, the first call has nothing to decide.
    """
    pytest.importorskip("fla")
    import torch
    import torch.multiprocessing as mp

    if not torch.cuda.is_available():
        pytest.skip("the FLA kernels need a GPU")
    mp.spawn(_first_use_worker, args=([32, 8192], str(tmp_path)), nprocs=2, join=True)
    small_first, large_first = (torch.load(tmp_path / f"{rank}.pt") for rank in (0, 1))
    names = ["output", "dq", "dk", "dv", "dg", "dbeta", "dgate", "dweight"]
    for name, a, b in zip(names, small_first, large_first):
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)), (
            f"{name} differs in its bits, by up to {(a.float() - b.float()).abs().max().item():.3e} in value"
        )
