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
padding, and without it vLLM fits more Mamba layers in each group. This applies to Mamba layers
with one common padded and unpadded page size. The planner chooses group sizes
and the slab width from the resulting pages. KV transfer keeps native grouping
because some connectors use a Mamba page length as the block stride.

Enable through vLLM's ``additional_config``:

    vllm serve ... --additional-config '{"arctic_packed_kv_pages": true}'

For the Arctic inference server, put ``additional_config`` in
``ModelConfig.extra_engine_kwargs``.
"""

from __future__ import annotations

from dataclasses import replace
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

    from vllm.v1.core import kv_cache_planning
    from vllm.v1.kv_cache_interface import MambaSpec

    if getattr(kv_cache_planning._get_packed_kv_cache_groups, "_arctic_packed_kv_pages", False):
        return

    original = kv_cache_planning._get_packed_kv_cache_groups

    def _get_packed_kv_cache_groups(vllm_config, kv_cache_spec):
        enabled = packed_kv_pages_enabled(vllm_config)
        groups = original(vllm_config, kv_cache_spec)
        if not enabled or groups is None or vllm_config.kv_transfer_config is not None:
            return groups
        states = {name: spec for name, spec in kv_cache_spec.items() if isinstance(spec, MambaSpec)}
        # Splitting a mixed-size state bucket can change the repeat count of unrelated groups.
        page_sizes = {(spec.page_size_bytes, spec.real_page_size_bytes) for spec in states.values()}
        if len(page_sizes) != 1:
            return groups
        padded, real = page_sizes.pop()
        if padded == real:
            return groups
        unpadded = {name: replace(spec, page_size_padded=None) for name, spec in states.items()}
        return original(vllm_config, kv_cache_spec | unpadded) or groups

    _get_packed_kv_cache_groups._arctic_packed_kv_pages = True
    _get_packed_kv_cache_groups._orig = original
    kv_cache_planning._get_packed_kv_cache_groups = _get_packed_kv_cache_groups
