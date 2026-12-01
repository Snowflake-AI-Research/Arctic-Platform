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

The platform pads every Mamba state page to the attention page so that the
uniform-page layout can give all layers one page size. A block-outermost
layout (e.g. BLHNC) packs mixed page sizes side by side in one slab per block
id instead, and caps each Mamba group at the states that fit the slab. There
the padding only takes slab width: unpadded, more states share a slab, the
Mamba layers need fewer groups, and a request holds fewer state blocks. Block
sizes, the slab width and prefix-cache alignment are unchanged.

Enable through vLLM's ``additional_config``:

    vllm serve ... --additional-config '{"arctic_packed_kv_pages": true}'

For the Arctic inference server, put ``additional_config`` in
``ModelConfig.extra_engine_kwargs``.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable

PACKED_KV_PAGES_KEY = "arctic_packed_kv_pages"


def packed_kv_pages_enabled(vllm_config: Any) -> bool:
    additional_config = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional_config, dict):
        return False
    value = additional_config.get(PACKED_KV_PAGES_KEY, False)
    if not isinstance(value, bool):
        raise ValueError(f"additional_config[{PACKED_KV_PAGES_KEY!r}] must be a boolean, got {value!r}")
    return value


def packed_kv_cache_groups(
    vllm_config: Any,
    kv_cache_spec: dict[str, Any],
    original: Callable[[Any, dict[str, Any]], list[Any] | None],
) -> list[Any] | None:
    """Replacement body for vLLM's ``_get_packed_kv_cache_groups``."""
    if not packed_kv_pages_enabled(vllm_config):
        return original(vllm_config, kv_cache_spec)

    from vllm.v1.kv_cache_interface import MambaSpec

    # Returning None (not packed) sends the caller to the uniform-page path,
    # which keeps its own padded specs.
    return original(
        vllm_config,
        {
            name: replace(spec, page_size_padded=None) if isinstance(spec, MambaSpec) else spec
            for name, spec in kv_cache_spec.items()
        },
    )


def ensure_packed_kv_pages_patch() -> None:
    """Route vLLM's packed hybrid KV grouping through ``packed_kv_cache_groups``."""
    from arctic_platform.inference.utils import require_supported_vllm_version

    require_supported_vllm_version("packed Mamba KV pages")

    from vllm.v1.core import kv_cache_planning

    if getattr(kv_cache_planning._get_packed_kv_cache_groups, "_arctic_packed_kv_pages", False):
        return

    original = kv_cache_planning._get_packed_kv_cache_groups

    def _get_packed_kv_cache_groups(vllm_config, kv_cache_spec):
        return packed_kv_cache_groups(vllm_config, kv_cache_spec, original)

    _get_packed_kv_cache_groups._arctic_packed_kv_pages = True
    _get_packed_kv_cache_groups._orig = original
    kv_cache_planning._get_packed_kv_cache_groups = _get_packed_kv_cache_groups
