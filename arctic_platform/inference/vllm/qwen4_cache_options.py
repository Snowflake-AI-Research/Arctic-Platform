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

from functools import wraps


def ensure_qwen4_cache_options_guard() -> None:
    from vllm.config import VllmConfig

    post_init = VllmConfig.__post_init__
    if getattr(post_init, "_arctic_qwen4_cache_options_guard", False):
        return

    @wraps(post_init)
    def validate_config(self, *args, **kwargs):
        config = getattr(self, "additional_config", None)
        if not isinstance(config, dict):
            return post_init(self, *args, **kwargs)
        for key in ("arctic_packed_kv_pages", "arctic_window_prefix_hits"):
            value = config.get(key, False)
            if not isinstance(value, bool):
                raise ValueError(f"additional_config[{key!r}] must be a boolean, got {value!r}")
            if value:
                raise ValueError(f"additional_config[{key!r}] is not supported by the Qwen4 vLLM build")
        return post_init(self, *args, **kwargs)

    validate_config._arctic_qwen4_cache_options_guard = True
    VllmConfig.__post_init__ = validate_config
