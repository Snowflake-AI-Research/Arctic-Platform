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

import sys

from vllm.platforms import current_platform

import arctic_platform.inference.envs as envs
from arctic_platform.inference.utils import VLLM_VERSION_QWEN4, get_runtime_vllm_version, require_supported_vllm_version
from arctic_platform.inference.vllm.startup_error import install_startup_error_handler


def arctic_inference_plugin():
    # First, and regardless of ARCTIC_INFERENCE_ENABLED, so that an engine process
    # failing to start after this point, inside this plugin too, records why.
    install_startup_error_handler()

    if not envs.ARCTIC_INFERENCE_SKIP_VERSION_CHECK:
        require_supported_vllm_version("Arctic Inference plugin")

    from arctic_platform.inference.vllm.required_patches import (
        apply_required_vllm_patches,
    )

    apply_required_vllm_patches()

    if not envs.ARCTIC_INFERENCE_ENABLED:
        from arctic_platform.inference.vllm.fp32_lm_head import (
            ensure_fp32_lm_head_vllm_patches,
        )

        ensure_fp32_lm_head_vllm_patches()
        return

    if get_runtime_vllm_version() == VLLM_VERSION_QWEN4:
        raise RuntimeError(
            "Arctic optimization patches are not yet compatible with the Qwen4 vLLM build. "
            "Set ARCTIC_INFERENCE_ENABLED=0 for Qwen4 sampling."
        )

    if not envs.ARCTIC_INFERENCE_SKIP_PLATFORM_CHECK:
        if not current_platform.is_cuda():
            raise RuntimeError(
                "Arctic Inference plugin requires the cuda platform!")

    print("\x1b[36;1mArctic Inference plugin is enabled!\x1b[0m",
          file=sys.stderr)

    # Lazy import to avoid potential errors when the plugin is disabled.
    from .patches import apply_arctic_patches
    apply_arctic_patches()
