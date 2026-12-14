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

"""GLM-5.3 (glm5next) sparse-attention selections ride the routed-experts capture, for the trainer to replay.

With ``additional_config={"arctic_router_replay_indexer": True}`` (for the Arctic inference server, in
``extra_engine_kwargs``) each sparse-attention layer's selected pools follow the decoder layers' routing rows, in the
layout of ``arctic_platform.common.glm5next_indexer_replay``.
"""

import sys
from copy import copy
from functools import partial

import torch

from arctic_platform.common.glm5next_indexer_replay import code_planes
from arctic_platform.common.glm5next_indexer_replay import pool_codes
from arctic_platform.common.glm5next_indexer_replay import pool_entries
from arctic_platform.common.glm5next_indexer_replay import pool_rows
from arctic_platform.common.glm5next_indexer_replay import sparse_layers

INDEXER_REPLAY_KEY = "arctic_router_replay_indexer"
FORCE_INDEXER_KEY = "arctic_router_replay_force_indexer"
UINT16_MAX = 65535
_CAPTURED_KPOOL_PREFIXES: set[str] = set()


def forces_pools(vllm_config) -> bool:
    """With both keys, a position the engine recomputes under forced routes attends to the pools its stored row
    records. Cost: a continuation sends every capture row of its parent, not the routing rows alone, and the engine
    stages max_num_batched_tokens x capture rows x top-k int32."""
    keys = vllm_config.additional_config or {}
    return bool(keys.get(FORCE_INDEXER_KEY) and keys.get(INDEXER_REPLAY_KEY))


def _layout(vllm_config) -> tuple[int, int, int] | None:
    if not (vllm_config.additional_config or {}).get(INDEXER_REPLAY_KEY):
        return None
    config = vllm_config.model_config.hf_text_config
    kpool = getattr(config, "index_kpool", None)
    # The final token has no returned capture.
    max_pool_code = (vllm_config.model_config.max_model_len - 1) // kpool if kpool else 0
    # Each code bit past 16 adds a plane; shorter windows keep the narrow record.
    planes = code_planes(max_pool_code)
    rows = pool_rows(config, planes) if kpool else None
    if rows is None:
        raise ValueError(f"{INDEXER_REPLAY_KEY} requires a glm5next indexer whose pools fill whole routed-expert rows")
    return rows, planes, max_pool_code


def ensure_glm5next_indexer_replay() -> None:
    from vllm.model_executor.layers.fused_moe import routed_experts_capturer
    from vllm.model_executor.models.utils import extract_layer_index
    from vllm.platforms import current_platform

    if current_platform.is_cuda():
        from vllm.models.glm5next.nvidia.specialized_decode.kpool import KpoolStage

        if not getattr(KpoolStage.defers, "_arctic_indexer_replay", False):
            original_defers = KpoolStage.defers

            def defers(self, layer, *args, **kwargs):
                return str(layer) not in _CAPTURED_KPOOL_PREFIXES and original_defers(self, layer, *args, **kwargs)

            defers._arctic_indexer_replay = True
            KpoolStage.defers = defers

    if getattr(routed_experts_capturer.bind_routed_experts_capturer, "_arctic_indexer_replay", False):
        return
    shape, bind = (
        routed_experts_capturer._get_routed_experts_shape,
        routed_experts_capturer.bind_routed_experts_capturer,
    )

    def widened_shape(vllm_config):
        num_layers, num_experts, top_k = shape(vllm_config)
        layout = _layout(vllm_config)
        if layout is None:
            return num_layers, num_experts, top_k
        sparse = len(sparse_layers(vllm_config.model_config.hf_text_config))
        rows, _, max_pool_code = layout
        return num_layers + sparse * rows, max(num_experts, min(max_pool_code, UINT16_MAX) + 1), top_k

    def capture_pools(op, module, capture, planes, capturer, rows, hidden_states, *args, **kwargs):
        topk_indices = op(hidden_states, *args, **kwargs)
        k, n = module.index_kpool, hidden_states.shape[0]
        # The last token distinguishes complete pools from a short prefill's partial tail.
        last = topk_indices[:n, k - 1 : module.topk_tokens : k]
        if (forced := getattr(capturer, "forced_routes", None)) is not None:
            slots = topk_indices[:n, : last.shape[1] * k].unflatten(1, (last.shape[1], k))
            stored = pool_codes(forced.ids[:n, rows].flatten(1), last.shape[1])[..., None]
            offsets = torch.arange(k, dtype=slots.dtype, device=slots.device)
            use = forced.mask[:n, None, None] & (stored != 0)
            slots.copy_(torch.where(use, (stored - 1) * k + offsets, slots))
        codes = torch.div(last, k, rounding_mode="floor") + 1
        capture(0, pool_entries(codes, planes))
        return topk_indices

    def bind_with_indexers(model, capturer):
        bind(model, capturer)
        for module in model.modules():
            vllm_config = getattr(module, "vllm_config", None)
            if getattr(module, "indexer_op", None) is None or vllm_config is None:
                continue
            layout = _layout(vllm_config)
            if layout is None:
                continue
            layer = extract_layer_index(module.prefix)
            num_layers = vllm_config.model_config.get_total_num_hidden_layers()
            if layer >= num_layers:  # MTP layers sit past the capture
                continue
            op = module.indexer_op
            prefix = getattr(getattr(op, "k_cache", None), "prefix", None)
            if prefix is not None:
                _CAPTURED_KPOOL_PREFIXES.add(str(prefix))
            rows, planes, _ = layout
            first_row = num_layers + sparse_layers(module.config).index(layer) * rows

            # The same vLLM capture operation restores DP/TP rows and offsets microbatches for the whole pool list.
            pool_capture = copy(capturer)
            width = rows * module.config.num_experts_per_tok
            pool_capture.shape_per_token = (1, width)
            pool_capture.device_buffer = capturer.device_buffer[:, first_row : first_row + rows].view(-1, 1, width)

            # CustomOp dispatches through the method it bound at construction.
            op._forward_method = partial(capture_pools, op._forward_method, module, pool_capture.capture, planes,
                                          capturer, slice(first_row, first_row + rows))

    bind_with_indexers._arctic_indexer_replay = True  # type: ignore[attr-defined]
    routed_experts_capturer._get_routed_experts_shape = widened_shape
    routed_experts_capturer.bind_routed_experts_capturer = bind_with_indexers
    # The aux-output worker imports the binder by name; patch its copy only if it is already loaded.
    aux_worker = sys.modules.get("vllm.distributed.aux_output_connector.worker")
    if aux_worker is not None:
        setattr(aux_worker, "bind_routed_experts_capturer", bind_with_indexers)
