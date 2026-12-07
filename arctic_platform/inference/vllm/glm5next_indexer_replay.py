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

import torch

from arctic_platform.common.glm5next_indexer_replay import pool_codes
from arctic_platform.common.glm5next_indexer_replay import pool_entries
from arctic_platform.common.glm5next_indexer_replay import pool_rows
from arctic_platform.common.glm5next_indexer_replay import sparse_layers

INDEXER_REPLAY_KEY = "arctic_router_replay_indexer"
FORCE_INDEXER_KEY = "arctic_router_replay_force_indexer"
UINT16_MAX = 65535
MAX_POOL_CODE = 2**17 - 1  # the bit-16 plane


def forces_pools(vllm_config) -> bool:
    """With ``FORCE_INDEXER_KEY`` (and the pools in the capture), a position the engine recomputes under forced routes
    attends to the pools its stored row records, as its MoE layers take the stored experts. Cost: each continuation
    sends every capture row of its parent (capture rows x top-k x record bytes per parent position, not the routing
    rows alone), and the engine stages max_num_batched_tokens x capture rows x top-k x 4 B."""
    return bool((vllm_config.additional_config or {}).get(FORCE_INDEXER_KEY))


def _layout(vllm_config) -> tuple[int, int] | None:
    if not (vllm_config.additional_config or {}).get(INDEXER_REPLAY_KEY):
        return None
    config = vllm_config.model_config.hf_text_config
    kpool = getattr(config, "index_kpool", None)
    # The final token has no returned capture.
    max_pool_code = (vllm_config.model_config.max_model_len - 1) // kpool if kpool else 0
    if max_pool_code > MAX_POOL_CODE:
        raise ValueError(f"{INDEXER_REPLAY_KEY} requires (max_model_len - 1) // index_kpool <= {MAX_POOL_CODE}")
    # Codes past 16 bits add the bit-16 plane; shorter windows keep the narrow record.
    rows = pool_rows(config, wide=max_pool_code > UINT16_MAX) if kpool else None
    if rows is None:
        raise ValueError(f"{INDEXER_REPLAY_KEY} requires a glm5next indexer whose pools fill whole routed-expert rows")
    return rows, max_pool_code


def ensure_glm5next_indexer_replay() -> None:
    from vllm.model_executor.layers.fused_moe import routed_experts_capturer
    from vllm.model_executor.models.utils import extract_layer_index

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
        rows, max_pool_code = layout
        return num_layers + sparse * rows, max(num_experts, min(max_pool_code, UINT16_MAX) + 1), top_k

    def bind_with_indexers(model, capturer):
        bind(model, capturer)
        capturer.forced_routes = None  # forced_routes.install sets it on an engine that forces_pools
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
            rows, _ = layout
            first_row = num_layers + sparse_layers(module.config).index(layer) * rows

            # The same vLLM capture operation restores DP/TP rows and offsets microbatches for the whole pool list.
            pool_capture = copy(capturer)
            width = rows * module.config.num_experts_per_tok
            pool_capture.shape_per_token = (1, width)
            pool_capture.device_buffer = capturer.device_buffer[:, first_row : first_row + rows].view(-1, 1, width)

            def forward(hidden_states, *args, _op=op._forward_method, _capture=pool_capture, _module=module,
                        _rows=slice(first_row, first_row + rows), **kwargs):
                topk_indices = _op(hidden_states, *args, **kwargs)
                k, n = _module.index_kpool, hidden_states.shape[0]
                # Attention reads this buffer in place: k columns per pool slot, then the unfinished pool's tail.
                slots = topk_indices[:n, : _module.topk_tokens].unflatten(1, (-1, k))
                forced = capturer.forced_routes
                if forced is not None:  # recomputed positions take their recorded pools; a 0 code keeps the slot
                    stored = pool_codes(forced.ids[:n, _rows].flatten(1), slots.shape[1])[..., None]
                    keep = ~forced.mask[:n, None, None] | (stored == 0)
                    slots.copy_(torch.where(keep, slots, (stored - 1) * k + torch.arange(k, device=slots.device)))
                # The last token distinguishes complete pools from a short prefill's partial tail.
                codes = torch.div(slots[..., -1], k, rounding_mode="floor") + 1
                _capture.capture(0, pool_entries(codes, _capture.shape_per_token[1]))
                return topk_indices

            op._forward_method = forward  # CustomOp dispatches through the method it bound at construction

    bind_with_indexers._arctic_indexer_replay = True  # type: ignore[attr-defined]
    routed_experts_capturer._get_routed_experts_shape = widened_shape
    routed_experts_capturer.bind_routed_experts_capturer = bind_with_indexers
    # The aux-output worker imports the binder by name; patch its copy only if it is already loaded.
    aux_worker = sys.modules.get("vllm.distributed.aux_output_connector.worker")
    if aux_worker is not None:
        setattr(aux_worker, "bind_routed_experts_capturer", bind_with_indexers)
