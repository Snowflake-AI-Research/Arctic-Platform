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

import os
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    ARCTIC_INFERENCE_SKIP_SPEC_MODEL_CHECK: bool = False
    ARCTIC_FP32_LM_HEAD: bool = False


def arctic_inference_effective_enabled(
    extra_env: dict[str, str] | None = None,
) -> bool:
    """True if the Arctic vLLM plugin should load for this process or worker env.

    When ``extra_env`` is passed (e.g. ``ModelConfig.extra_env``), it is checked
    in addition to ``os.environ`` so the driver can omit Arctic-only engine
    kwargs when workers will not enable the plugin.
    """
    if os.getenv("ARCTIC_INFERENCE_ENABLED", "0") == "1":
        return True
    if extra_env and str(extra_env.get("ARCTIC_INFERENCE_ENABLED", "0")) == "1":
        return True
    return False


environment_variables: dict[str, Callable[[], Any]] = {
    "ARCTIC_INFERENCE_ENABLED":
    lambda: os.getenv("ARCTIC_INFERENCE_ENABLED", "0") == "1",
    "ARCTIC_INFERENCE_SKIP_PLATFORM_CHECK":
    lambda: os.getenv("ARCTIC_INFERENCE_SKIP_PLATFORM_CHECK", "0") == "1",
    "ARCTIC_INFERENCE_SKIP_SPEC_MODEL_CHECK":
    lambda: os.getenv("ARCTIC_INFERENCE_SKIP_SPEC_MODEL_CHECK", "0") == "1",
    "ARCTIC_INFERENCE_SKIP_VERSION_CHECK":
    lambda: os.getenv("ARCTIC_INFERENCE_SKIP_VERSION_CHECK", "0") == "1",
    # Run the lm_head matmul in fp32 (weights stay in their native
    # dtype; we upcast on the fly). vLLM's V1 sampler already does
    # softmax in fp32, so the full final stage is fp32. Needed for
    # RL workloads that require precise log-probs / token
    # probabilities for off-policy correction. Equivalent to the
    # ``--fp32-lm-head`` CLI flag.
    "ARCTIC_FP32_LM_HEAD":
    lambda: os.getenv("ARCTIC_FP32_LM_HEAD", "0") == "1",
    # Weight-sync correctness diagnostic (default off). When "1", each sampler
    # TP rank records full-model post-load L2 values in ``param_l2``, values for
    # only populated destinations in ``loaded_param_l2``, and source mappings.
    # The pool actor gathers the maps as ``all_rank_param_l2`` and
    # ``all_rank_loaded_param_l2``, respectively.
    # Must be set in the launch environment of BOTH the pool actor and the vLLM
    # worker processes (they inherit it from the node/image), so the aggregator
    # (worker.py) and the collector (receiver.py) agree.
    "ARCTIC_INFERENCE_DUMP_PARAM_L2":
    lambda: os.getenv("ARCTIC_INFERENCE_DUMP_PARAM_L2", "0") == "1",
    # "1": every request's prefix-cache key is salted with the worker's count of base-weight syncs, so no request reads
    # KV computed under other weights. The pause's cache clear cannot drop blocks a request still holds, and once that
    # request ends they are cached again under the old weights' KV. "trajectory": also with the request's router-replay
    # sample id, so trajectories share no blocks either: under router replay a re-prefilled position takes its own
    # trajectory's captured routes, which differ between trajectories once they were captured at different weights.
    # "0" or unset: off.
    "ARCTIC_INFERENCE_SALT_PREFIX_BY_WEIGHTS":
    lambda: os.getenv("ARCTIC_INFERENCE_SALT_PREFIX_BY_WEIGHTS", "0"),
}

# temporary workaround for gpt-oss model
ARCTIC_INFERENCE_SKIP_SPEC_MODEL_CHECK = 1

def __getattr__(name: str) -> Any:
    if name in environment_variables:
        return environment_variables[name]()
    raise AttributeError(f"Environment variable '{name}' not found.")
