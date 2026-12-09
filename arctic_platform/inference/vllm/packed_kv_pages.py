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

"""Pack Mamba states at their real size in block-outermost KV layouts.

The platform pads Mamba state pages to the attention page for the uniform-page
layout. A local KV pool that already packs mixed pages does not need that
padding, and without it vLLM fits more Mamba layers in each group. This applies
to Mamba layers with one common padded and unpadded page size. Models with mixed state sizes,
such as Qwen4 configurations with GDN and PLE states, keep native grouping.
KV transfer also keeps native grouping because some connectors use a Mamba
page length as the block stride.

Enable through vLLM's ``additional_config``:

    vllm serve ... --additional-config '{"arctic_packed_kv_pages": true}'

For the Arctic inference server, put ``additional_config`` in
``ModelConfig.extra_engine_kwargs``.
"""

from __future__ import annotations

from dataclasses import replace
from functools import wraps
from typing import Any

PACKED_KV_PAGES_KEY = "arctic_packed_kv_pages"


def packed_kv_pages_enabled(vllm_config: Any) -> bool:
    additional_config = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional_config, dict):
        return False
    value = additional_config.get(PACKED_KV_PAGES_KEY, False)
    if not isinstance(value, bool):
        raise ValueError(f"additional_config[{PACKED_KV_PAGES_KEY!r}] must be a boolean, got {value!r}")
    return value


def ensure_packed_kv_pages_patch() -> None:
    """Use real Mamba page sizes in vLLM's packed grouping for local KV pools."""
    from arctic_platform.inference.utils import require_supported_vllm_version

    require_supported_vllm_version("packed Mamba KV pages")

    from vllm.config import VllmConfig
    from vllm.v1.core import kv_cache_planning
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.kv_cache_interface import MambaSpec

    post_init = VllmConfig.__post_init__
    if not getattr(post_init, "_arctic_packed_kv_pages", False):
        @wraps(post_init)
        def validate_config(self, *args, **kwargs):
            packed_kv_pages_enabled(self)
            return post_init(self, *args, **kwargs)

        validate_config._arctic_packed_kv_pages = True
        VllmConfig.__post_init__ = validate_config

    initialize_cache = EngineCore._initialize_kv_caches
    if not getattr(initialize_cache, "_arctic_packed_kv_pages", False):
        @wraps(initialize_cache)
        def validate_before_cache(self, vllm_config):
            packed_kv_pages_enabled(vllm_config)
            return initialize_cache(self, vllm_config)

        validate_before_cache._arctic_packed_kv_pages = True
        EngineCore._initialize_kv_caches = validate_before_cache

    if getattr(kv_cache_planning._get_packed_kv_cache_groups, "_arctic_packed_kv_pages", False):
        return

    original = kv_cache_planning._get_packed_kv_cache_groups

    # vLLM 0.35 plans from per-layer KVCacheLayerConfigs (spec plus manager policy), not bare specs.
    def _get_packed_kv_cache_groups(vllm_config, layer_configs):
        enabled = packed_kv_pages_enabled(vllm_config)
        groups = original(vllm_config, layer_configs)
        if not enabled or groups is None or vllm_config.kv_transfer_config is not None:
            return groups
        states = {name: config for name, config in layer_configs.items() if isinstance(config.spec, MambaSpec)}
        # Splitting a mixed-size state bucket can change the repeat count of unrelated groups.
        page_sizes = {(config.spec.page_size_bytes, config.spec.real_page_size_bytes) for config in states.values()}
        if len(page_sizes) != 1:
            return groups
        padded, real = page_sizes.pop()
        if padded == real:
            return groups
        unpadded = {
            name: replace(config, spec=replace(config.spec, page_size_padded=None)) for name, config in states.items()
        }
        candidate = original(vllm_config, layer_configs | unpadded)
        if candidate is None:
            return groups

        def non_mamba_groups(cache_groups):
            return [
                (group.layer_names, group.kv_cache_specs, group.manager_config, group.block_size)
                for group in cache_groups
                if any(not isinstance(spec, MambaSpec) for spec in group.kv_cache_specs.values())
            ]

        if (
            non_mamba_groups(candidate) != non_mamba_groups(groups)
            or kv_cache_planning._pool_bytes_per_block(vllm_config, candidate)
            != kv_cache_planning._pool_bytes_per_block(vllm_config, groups)
        ):
            return groups
        return candidate

    _get_packed_kv_cache_groups._arctic_packed_kv_pages = True
    _get_packed_kv_cache_groups._orig = original
    kv_cache_planning._get_packed_kv_cache_groups = _get_packed_kv_cache_groups
