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

"""Speculative decoding for GLM5Next KDA layers with one recurrent-state block per request.

Verify buffers the speculative rows' q, k, v, raw gate and beta in projection layout.
After sampling, the native kernel replays from the same initial state and stores the accepted
state and any interior align-mode checkpoint. Matching convolution windows and an accepted count
of one let vLLM use those blocks on its normal pre/postprocess and prefix-cache paths.

Refused with the key: resumable (streaming-input) requests, which vLLM re-adds with resident
pages and resumes from the state after the verify's first token rather than the accepted one;
and KV transfer connectors, whose transfers are not ordered after the post-sampling writes.

Enable through vLLM's ``additional_config`` (V2 model runner, align or none Mamba cache mode):

    vllm serve ... --additional-config '{"arctic_kda_spec_single_state": true}'

For the Arctic inference server, put ``additional_config`` in
``ModelConfig.extra_engine_kwargs``.
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, replace
from types import MethodType
from typing import Any

import torch

KDA_SPEC_SINGLE_STATE_KEY = "arctic_kda_spec_single_state"

# The KDA layer whose forward is running, for the module-level recurrent-kernel wrapper.
_ACTIVE_LAYER: ContextVar[Any] = ContextVar("arctic_kda_spec_layer", default=None)
_APPLIED = False


def kda_spec_single_state_enabled(vllm_config: Any) -> bool:
    additional_config = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional_config, dict):
        return False
    value = additional_config.get(KDA_SPEC_SINGLE_STATE_KEY, False)
    if not isinstance(value, bool):
        raise ValueError(f"additional_config[{KDA_SPEC_SINGLE_STATE_KEY!r}] must be a boolean, got {value!r}")
    return value


def _refuse_unsupported(vllm_config: Any) -> None:
    cache_config = vllm_config.cache_config
    reasons = []
    if not vllm_config.use_v2_model_runner:
        reasons.append("the V2 model runner (the commit runs in its MambaHybridModelState)")
    if vllm_config.parallel_config.pipeline_parallel_size != 1:
        reasons.append("pipeline parallel size 1")
    if cache_config.use_replayssm or cache_config.use_kda_recoverssm:
        reasons.append("ReplaySSM / RecoverSSM disabled")
    if vllm_config.kv_transfer_config is not None:
        reasons.append("no KV transfer connector (its transfers are not ordered after the post-sampling writes)")
    if reasons:
        raise NotImplementedError(f"{KDA_SPEC_SINGLE_STATE_KEY} requires " + "; ".join(reasons))


@dataclass(frozen=True)
class _GroupStep:
    """One KDA KV cache group's metadata of the step, and its layers."""

    group_id: int
    metadata: Any
    layers: tuple[Any, ...]


def record_step(model_state: Any, attn_metadata: dict[str, Any]) -> tuple[_GroupStep, ...]:
    """The KDA groups' metadata of a step, for the commit after its sampling."""
    return tuple(
        _GroupStep(group_id, attn_metadata[layers[0].prefix], layers)
        for group_id, layers in model_state._arctic_kda_groups.items()
        if layers[0].prefix in attn_metadata  # profiling can omit all Mamba attention groups
    )


def _single_state_indices(builder: Any, metadata: Any) -> Any:
    """Keep the speculative rows' state indices ``num_spec + 1`` wide: the verify sizes its
    convolution window from that width. Only column 0 (the state block) is read."""
    indices = metadata.spec_state_indices_tensor
    width = builder.num_spec + 1
    if indices is None or indices.shape[1] == width:  # FULL-graph staging already broadcast it
        return metadata
    # Contiguous, as the staged buffer: kernels index a row by its stride and assume unit column stride.
    return replace(metadata, spec_state_indices_tensor=indices[:, :1].expand(-1, width).contiguous())


def _spec_inputs(layer, num_tokens, *, compact_qkv=False, compact_beta=False):
    """Recreate the native projection views, including the token strides Triton specializes on."""
    projection, gate = layer._arctic_spec_inputs
    heads, dim = layer.local_num_heads, layer.head_dim
    qkv, beta, _ = projection[:num_tokens].split((3 * heads * dim, heads, 2 * dim), dim=-1)
    if compact_qkv:
        qkv = qkv.clone(memory_format=torch.contiguous_format)
    if compact_beta:
        beta = beta.clone(memory_format=torch.contiguous_format)
    q, k, v = (x.reshape(1, num_tokens, heads, dim) for x in qkv.chunk(3, dim=-1))
    return q, k, v, gate[:, :num_tokens], beta.unsqueeze(0)


def _verify_without_state_stores(original, layer, *, ssm_state_indices, num_accepted_tokens, **kwargs):
    """Run the native verify reading the row's block, storing no state; keep its inputs."""
    rows, width = ssm_state_indices.shape
    # The kernel reads column num_accepted - 1 and stores the state after token t to column t;
    # an extra trailing column is read and never stored.
    read_only = ssm_state_indices.new_zeros(rows, width + 1)
    read_only[:, width] = ssm_state_indices[:, 0]
    out = original(
        ssm_state_indices=read_only, num_accepted_tokens=torch.full_like(num_accepted_tokens, width + 1), **kwargs
    )
    num_tokens = kwargs["k"].shape[1]
    for buffer, name in zip(_spec_inputs(layer, num_tokens), ("q", "k", "v", "g", "beta"), strict=True):
        value = kwargs[name]
        assert buffer.dtype == value.dtype
        buffer.copy_(value)
    return out


def _replay_accepted(
    recurrent, model_state: Any, step: tuple[_GroupStep, ...], idx_mapping, num_sampled, num_computed_tokens
) -> None:
    """Store each speculative row's accepted state (and align-mode boundary state) after sampling."""
    from vllm.utils.torch_utils import async_tensor_h2d

    align = model_state.cache_config.enable_prefix_caching
    for group in step:
        metadata = group.metadata
        num_rows = metadata.num_spec_decodes
        if num_rows == 0 or metadata.spec_state_indices_tensor is None:
            continue
        device = idx_mapping.device
        batch_rows = async_tensor_h2d(metadata.spec_sequence_masks_cpu.nonzero().flatten()[:num_rows], device=device)
        accepted = num_sampled[batch_rows].clamp(min=1).to(torch.int32)  # the count vLLM stores
        block = metadata.spec_state_indices_tensor[:num_rows, 0]
        live = block > 0
        token = torch.arange(model_state.vllm_config.num_speculative_tokens + 1, device=device)
        route = torch.where(token[None, :] == (accepted - 1)[:, None], block[:, None], 0)
        boundary = torch.zeros_like(live)
        shift = torch.zeros_like(accepted)
        target = block
        if align:
            block_size = model_state.cache_config.mamba_block_size
            request = idx_mapping[batch_rows].long()
            computed = num_computed_tokens[request]
            first = computed - accepted + 1  # tokens covered by the state after verify token 0
            aligned = computed // block_size * block_size
            # Boundaries at the last accepted token are vLLM's postprocess copy, after this.
            boundary = live & (aligned >= first) & (aligned < computed)
            shift = (aligned - first).to(torch.int32)
            column = (aligned // block_size - 1).clamp(min=0)
            dest = model_state._arctic_kda_block_tables[group.group_id][request, column]
            route = route + torch.where(boundary[:, None] & (token[None, :] == shift[:, None]), dest[:, None], 0)
            target = torch.where(boundary, dest, block)
        route = route.to(torch.int32)
        cu_seqlens = metadata.spec_query_start_loc[: num_rows + 1]
        mixed = metadata.num_prefills > 0
        num_tokens = metadata.num_spec_decode_tokens if mixed else metadata.num_actual_tokens
        for layer in group.layers:
            conv_state, recurrent_state = layer.kv_cache
            # index_select compacts mixed rows; a conv dtype conversion also compacts qkv.
            q, k, v, g, beta = _spec_inputs(
                layer,
                num_tokens,
                compact_qkv=mixed or conv_state.dtype != layer._arctic_spec_inputs[0].dtype,
                compact_beta=mixed,
            )
            recurrent(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=recurrent_state,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=cu_seqlens,
                ssm_state_indices=route,
                num_accepted_tokens=accepted,
                sigmoid_beta=True,
                a_log=layer.A_log,
                g_bias=layer.dt_bias,
                compute_gate=True,
                lower_bound=layer.kda_lower_bound,
            )
            if not layer._conv_state_dim_first:
                conv_state = conv_state.transpose(-1, -2)
            _shift_conv_windows(conv_state, block, target, live, boundary, shift, accepted - 1)


def _shift_conv_windows(conv_state, block, target, live, boundary, boundary_shift, accepted_shift) -> None:
    """vLLM's conv copy ``state[src, s:] -> state[dst, :width - s]``, to the boundary then in place."""
    width = conv_state.shape[-1]
    position = torch.arange(width, device=conv_state.device)
    window = conv_state[block.long()]

    def shifted(shift, apply, base):
        keep = apply[:, None] & (position[None, :] < width - shift[:, None])
        source = (position[None, :] + shift[:, None]).clamp(0, width - 1)
        moved = window.gather(2, source[:, None, :].expand_as(window))
        return torch.where(keep[:, None, :], moved, base)

    conv_state[target.long()] = shifted(boundary_shift, boundary, conv_state[target.long()])
    conv_state[block.long()] = shifted(accepted_shift, live, window)


def ensure_kda_spec_single_state_patch() -> None:
    """Install the opt-in hooks; layers, builders and model states without the key stay native."""
    global _APPLIED
    if _APPLIED:
        return

    from arctic_platform.inference.utils import require_supported_vllm_version
    from vllm.platforms import current_platform

    if current_platform.is_xpu():  # The GLM5Next package itself rejects XPU at import.
        return
    require_supported_vllm_version("KDA speculative decoding with one state block")

    from vllm.compilation.breakable_cudagraph import eager_break_during_capture
    from vllm.config import get_layers_from_vllm_config
    from vllm.models.glm5next.common import kda
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

    layer_cls = kda.Glm5NextLinearAttention
    original_layer_init = layer_cls.__init__
    original_recurrent = kda.fused_recurrent_kda

    def recurrent(**kwargs):
        layer = _ACTIVE_LAYER.get()
        if layer is None or kwargs.get("num_accepted_tokens") is None:
            return original_recurrent(**kwargs)
        return _verify_without_state_stores(original_recurrent, layer, **kwargs)

    def get_kv_cache_config(self, vllm_config):
        config = type(self).get_kv_cache_config(self, vllm_config)
        if config is None:
            return None
        return replace(config, manager_config=config.manager_config.replace_params(num_speculative_blocks=0))

    def forward_core(self, *args, **kwargs):
        token = _ACTIVE_LAYER.set(self)
        try:
            return type(self)._forward.__wrapped__(self, *args, **kwargs)
        finally:
            _ACTIVE_LAYER.reset(token)

    patched_forward = eager_break_during_capture(forward_core)

    def layer_init(self, config, vllm_config, prefix=""):
        original_layer_init(self, config, vllm_config, prefix)
        if not (kda_spec_single_state_enabled(vllm_config) and self.num_spec > 0):
            return
        _refuse_unsupported(vllm_config)
        kda.fused_recurrent_kda = recurrent
        # Upper bound of the verify's token count: every request verifying, or a FULL-graph pad.
        capture = vllm_config.compilation_config.max_cudagraph_capture_size or 0
        tokens = max(vllm_config.scheduler_config.max_num_seqs * (self.num_spec + 1), capture)
        # Allocated with the weights, so the memory profile that sizes the KV pool counts it.
        empty = dict(dtype=vllm_config.model_config.dtype, device=self.dt_bias.device)
        heads, dim = self.local_num_heads, self.head_dim
        self._arctic_spec_inputs = (
            torch.empty(tokens, 3 * heads * dim + heads + 2 * dim, **empty),
            torch.empty(1, tokens, heads, dim, **empty),
        )
        self.get_kv_cache_config = MethodType(get_kv_cache_config, self)
        self._forward = MethodType(patched_forward, self)

    original_builder_init = GDNAttentionMetadataBuilder.__init__

    def build(self, *args, **kwargs):
        return _single_state_indices(self, type(self).build(self, *args, **kwargs))

    def update_block_table(self, *args, **kwargs):
        return _single_state_indices(self, type(self).update_block_table(self, *args, **kwargs))

    def builder_init(self, kv_cache_spec, layer_names, vllm_config, device):
        original_builder_init(self, kv_cache_spec, layer_names, vllm_config, device)
        if (
            kda_spec_single_state_enabled(vllm_config)
            and self.num_spec > 0
            and get_layers_from_vllm_config(vllm_config, layer_cls, layer_names)
        ):
            self.build = MethodType(build, self)
            self.update_block_table = MethodType(update_block_table, self)

    from vllm.exceptions import VLLMValidationError
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.core import EngineCore

    original_validate_resumable = AsyncLLM._validate_resumable_request
    original_preprocess_add = EngineCore.preprocess_add_request

    def refuse_resumable(config):
        if kda_spec_single_state_enabled(config) and config.num_speculative_tokens > 0:
            raise VLLMValidationError(f"{KDA_SPEC_SINGLE_STATE_KEY} requires non-resumable requests")

    def validate_resumable_request(self):
        refuse_resumable(self.vllm_config)
        original_validate_resumable(self)

    def preprocess_add_request(self, request):
        if request.resumable:  # A prebuilt EngineCoreRequest can bypass streaming-input validation.
            refuse_resumable(self.vllm_config)
        return original_preprocess_add(self, request)

    original_state_init = MambaHybridModelState.__init__
    original_initialize = MambaHybridModelState.initialize_kv_cache
    original_prepare = MambaHybridModelState.prepare_attn
    original_postprocess = MambaHybridModelState.postprocess_state

    def initialize_kv_cache(self, kv_cache_config, block_tables):
        original_initialize(self, kv_cache_config, block_tables)
        self._arctic_kda_groups = {}
        self._arctic_kda_block_tables = {}
        for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
            group_layers = tuple(get_layers_from_vllm_config(self.vllm_config, layer_cls, group.layer_names).values())
            if group_layers:
                self._arctic_kda_groups[group_id] = group_layers
                self._arctic_kda_block_tables[group_id] = block_tables.block_tables[group_id].gpu

    def prepare_attn(
        self,
        input_batch,
        cudagraph_mode,
        block_tables,
        slot_mappings,
        attn_groups,
        kv_cache_config,
        for_capture=False,
        ubatch_idx=0,
        model_specific_attn_metadata=None,
    ):
        attn_metadata = original_prepare(
            self,
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attn_groups,
            kv_cache_config,
            for_capture,
            ubatch_idx,
            model_specific_attn_metadata,
        )
        self._arctic_kda_step = None if for_capture else record_step(self, attn_metadata)
        return attn_metadata

    def postprocess_state(self, idx_mapping, num_sampled, num_computed_tokens=None):
        step, self._arctic_kda_step = self._arctic_kda_step, None
        if step and not isinstance(num_sampled, int):
            _replay_accepted(original_recurrent, self, step, idx_mapping, num_sampled, num_computed_tokens)
            # The running blocks now hold the accepted states: vLLM proceeds as for one token.
            num_sampled = torch.ones_like(num_sampled)
        return original_postprocess(self, idx_mapping, num_sampled, num_computed_tokens)

    def state_init(self, vllm_config, model, encoder_cache, device):
        original_state_init(self, vllm_config, model, encoder_cache, device)
        if not (kda_spec_single_state_enabled(vllm_config) and vllm_config.num_speculative_tokens > 0):
            return
        self._arctic_kda_step = None
        self._arctic_kda_groups = {}
        self.initialize_kv_cache = MethodType(initialize_kv_cache, self)
        self.prepare_attn = MethodType(prepare_attn, self)
        self.postprocess_state = MethodType(postprocess_state, self)

    layer_cls.__init__ = layer_init
    GDNAttentionMetadataBuilder.__init__ = builder_init
    AsyncLLM._validate_resumable_request = validate_resumable_request
    EngineCore.preprocess_add_request = preprocess_add_request
    MambaHybridModelState.__init__ = state_init
    _APPLIED = True
