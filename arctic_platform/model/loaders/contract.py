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

"""Unified production loader for first-party in-tree contract models and admitted third-party model plugins.

Wraps every loaded contract model in :class:`ContractModelAdapter` so it integrates natively with all production
Arctic Platform paths:

- ``run_sft_pipeline`` (``loss_fn="sft"`` and ``loss_fn="sft_ce"``, packed or padded, with chunked ``compute_logits``)
- ``run_pipeline`` (non-SP RL with ``compute_logprobs`` / ``grpo`` / ``dss_compute_logprobs``)
- ``run_sequence_parallel_grpo`` (native SP GRPO with ``_TokenLocalEngine``, ZeRO-2 ``mpu``, odd-token padding,
  and KV-head replication up to ``sp_size = num_attention_heads``)
- ``DeepSpeedWorker`` (``get_weights``, ``send_weights``, ``export_hf_checkpoint`` via ``WeightExportContract`` and
  ``save_pretrained`` preserving pass-through towers and plugin stamps)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from typing import Literal

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from transformers.modeling_outputs import CausalLMOutputWithPast

from arctic_platform.common.packing import IGNORE_INDEX
from arctic_platform.common.packing import cu_seqlens_from_position_ids
from arctic_platform.model.config import ModelSpec
from arctic_platform.model.loader import LoadedModel
from arctic_platform.model.loader import LoaderContext
from arctic_platform.model.loader import register_loader
from arctic_platform.model.weight_export import WeightExportContract
from arctic_platform.model.weight_export import register_weight_export
from arctic_platform.model_plugin.admission import JobRequest
from arctic_platform.model_plugin.admission import check_job_request
from arctic_platform.model_plugin.host import DEFAULT_LOGPROB_CHUNK
from arctic_platform.model_plugin.host import LayerBinding
from arctic_platform.model_plugin.host import compute_logits as _contract_compute_logits
from arctic_platform.model_plugin.host import prepare_model
from arctic_platform.model_plugin.host import token_logprobs
from arctic_platform.model_plugin.interfaces import ComputesLogits
from arctic_platform.model_plugin.marks import cast_model
from arctic_platform.model_plugin.parallel import group_rank
from arctic_platform.model_plugin.parallel import group_size
from arctic_platform.model_plugin.peft import apply_lora
from arctic_platform.model_plugin.peft import iter_merged_hf_weights
from arctic_platform.model_plugin.peft import unwrap_contract_model
from arctic_platform.model_plugin.plugin import ModelPlugin
from arctic_platform.model_plugin.plugin import load_plugin
from arctic_platform.model_plugin.plugin import resolve_plugin
from arctic_platform.model_plugin.recompute import apply_activation_checkpointing
from arctic_platform.model_plugin.routing import ROUTING_TAPE_ATTR
from arctic_platform.model_plugin.weights import load_hf_checkpoint
from arctic_platform.model_plugin.weights import load_sharded_hf_checkpoint
from arctic_platform.model_plugin.weights import save_hf_checkpoint


class ModelContractOptions(BaseModel):
    """Validated ``loader_options`` for the ``model_contract`` loader."""

    model_config = ConfigDict(extra="forbid", validate_default=True)

    activation_checkpointing: bool = Field(
        False,
        description="Checkpoint every decoder layer during backward (full-layer recompute with routing replay).",
    )
    fp32_lm_head: bool = Field(
        False,
        description="Promote the LM-head matmul itself to fp32 (log-softmax/softcap always accumulate in fp32).",
    )
    fused_lm_head_token_chunk_size: int = Field(
        DEFAULT_LOGPROB_CHUNK,
        gt=0,
        description="Token chunk size used by token_logprobs / compute_logits.",
    )
    ep_comm_backend: Literal["all_gather", "nccl", "deepep", "uccl"] | None = Field(
        None,
        description="Expert-parallel token dispatch backend override ('all_gather', 'nccl', 'deepep', or 'uccl').",
    )
    peft: dict[str, Any] | None = Field(
        None,
        description="Optional LoRA / PEFT configuration applied to modules marked mark(..., lora_target=True).",
    )
    plugin_options: dict[str, Any] = Field(
        default_factory=dict,
        description="Job-time options forwarded to the contract model's own options schema.",
    )
    plugin_target: str | None = Field(
        None,
        description="Optional explicit 'module:attribute' plugin target override (default resolves via model_type).",
    )


def _gather_sp_positions(position_ids: torch.Tensor, sp_group) -> torch.Tensor:
    size = group_size(sp_group)
    if size <= 1:
        return position_ids
    parts = [torch.empty_like(position_ids) for _ in range(size)]
    dist.all_gather(parts, position_ids.contiguous(), group=sp_group)
    return torch.cat(parts, dim=1)


def _to_routing_dict(routed_experts: Any, moe_layers: tuple[int, ...]) -> dict[int, torch.Tensor]:
    if routed_experts is None:
        return {}
    if isinstance(routed_experts, dict):
        return routed_experts
    if torch.is_tensor(routed_experts):
        # Accept [1, T, L, K] or [T, L, K] routed-expert tensors from pipeline/SP callers.
        tensor = (
            routed_experts.squeeze(0) if routed_experts.ndim == 4 and routed_experts.shape[0] == 1 else routed_experts
        )
        if tensor.ndim == 3 and tensor.shape[1] == len(moe_layers):
            return {layer: tensor[:, idx] for idx, layer in enumerate(moe_layers)}
    raise ValueError(f"unsupported routed_experts format for model_contract: {type(routed_experts).__name__}")


class ContractModelAdapter(nn.Module, ComputesLogits):
    """Production adapter bridging a shared-contract ``CausalLM`` to SFT, RL, SP GRPO, and DeepSpeedWorker."""

    def __init__(
        self,
        inner: nn.Module,
        *,
        plugin: ModelPlugin,
        binding: LayerBinding,
        options: ModelContractOptions,
        sp_group=None,
        ep_group=None,
    ):
        super().__init__()
        self.inner = inner
        self.config = inner.config
        self._ap_plugin = plugin
        self._ap_binding = binding
        self._ap_options = options
        self._ap_sp_group = sp_group
        self._ap_ep_group = ep_group

    @property
    def lm_head(self) -> nn.Module:
        return getattr(unwrap_contract_model(self.inner), "lm_head")

    def get_input_embeddings(self) -> nn.Module:
        return unwrap_contract_model(self.inner).model.embed_tokens  # type: ignore[union-attr,return-value]

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    @property
    def ap_logit_scale(self) -> float:
        base = unwrap_contract_model(self.inner)
        return float(getattr(base, "ap_logit_scale", 1.0))

    @property
    def ap_logit_softcap(self) -> float | None:
        base = unwrap_contract_model(self.inner)
        return getattr(base, "ap_logit_softcap", None)

    def compute_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return _contract_compute_logits(unwrap_contract_model(self.inner), hidden)

    def _run_inner_packed(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        routed_experts: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
    ) -> torch.Tensor:
        base = unwrap_contract_model(self.inner)
        tape = getattr(base, ROUTING_TAPE_ATTR, None)
        if tape is not None and routed_experts is not None:
            tape.replay = _to_routing_dict(routed_experts, self._ap_binding.info.moe_layers)
            tape.readout = {}
        extra: dict[str, Any] = {}
        if inputs_embeds is not None:
            extra["inputs_embeds"] = inputs_embeds
        if pixel_values is not None:
            extra["pixel_values"] = pixel_values
        if image_grid_thw is not None:
            extra["image_grid_thw"] = image_grid_thw
        try:
            return self.inner(input_ids, position_ids, cu_seqlens=cu_seqlens, **extra)
        finally:
            if tape is not None:
                tape.replay, tape.readout = {}, None

    def _forward_hidden(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        routed_experts: Any,
        inputs_embeds: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
    ) -> torch.Tensor:
        sp_size = group_size(self._ap_sp_group)
        if sp_size > 1:
            # _TokenLocalEngine supplies pre-sharded [1, T_local] tensors; recover global cu_seqlens across sp_group.
            if input_ids.ndim != 2 or input_ids.shape[0] != 1:
                raise ValueError(
                    f"SP model_contract requires packed [1, T_local] input_ids, got {tuple(input_ids.shape)}"
                )
            if position_ids is None:
                width = input_ids.shape[1]
                start = group_rank(self._ap_sp_group) * width
                position_ids = torch.arange(start, start + width, device=input_ids.device).unsqueeze(0)
            full_positions = _gather_sp_positions(position_ids, self._ap_sp_group)
            cu_seqlens = cu_seqlens_from_position_ids(full_positions)
            return self._run_inner_packed(
                input_ids,
                position_ids,
                cu_seqlens,
                routed_experts,
                inputs_embeds=inputs_embeds,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
            )

        batch_size, seq_len = input_ids.shape
        if batch_size == 1 and (attention_mask is None or bool((attention_mask != 0).all().item())):
            if position_ids is None:
                position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
            cu_seqlens = cu_seqlens_from_position_ids(position_ids)
            return self._run_inner_packed(
                input_ids,
                position_ids,
                cu_seqlens,
                routed_experts,
                inputs_embeds=inputs_embeds,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
            )

        # Unpacked / padded [B, S] batch: pack valid tokens to [1, T_valid], run contract model, scatter back.
        if attention_mask is None:
            mask = torch.ones((batch_size, seq_len), dtype=torch.bool, device=input_ids.device)
        else:
            mask = attention_mask.bool()
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, seq_len)
        packed_ids = input_ids[mask].unsqueeze(0)
        packed_pos = position_ids[mask].unsqueeze(0)
        lengths = mask.sum(dim=1, dtype=torch.int32)
        cu_seqlens = F.pad(torch.cumsum(lengths, dim=0, dtype=torch.int32), (1, 0))
        packed_hidden = self._run_inner_packed(packed_ids, packed_pos, cu_seqlens, routed_experts)
        hidden = packed_hidden.new_zeros((batch_size, seq_len, packed_hidden.shape[-1]))
        hidden[mask] = packed_hidden.squeeze(0)
        return hidden

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        output_hidden_states: bool = False,
        dss_compute_logprobs: bool = False,
        temperature: float | torch.Tensor | None = None,
        routed_experts: Any = None,
        shift_labels: torch.Tensor | None = None,
        num_items_in_batch: int | torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        **kwargs: Any,
    ):
        if use_cache:
            raise ValueError("model_contract training does not support use_cache=True")
        # Ignore benign HF / RL wrapper kwargs (e.g. cu_seq_lens_q, max_length_q, return_dict).
        del kwargs

        hidden = self._forward_hidden(
            input_ids,
            position_ids,
            attention_mask,
            routed_experts,
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
        )
        chunk_size = self._ap_options.fused_lm_head_token_chunk_size
        sp_active = group_size(self._ap_sp_group) > 1

        # 1. Production SP GRPO (_TokenLocalEngine) and explicit RL chunked log-prob path.
        if dss_compute_logprobs or (
            sp_active and labels is not None and shift_labels is None and not output_hidden_states
        ):
            if labels is None:
                raise ValueError("model_contract logprob computation requires prediction-aligned labels")
            if isinstance(logits_to_keep, int) and logits_to_keep > 0:
                hidden = hidden[:, -logits_to_keep:]
                labels = labels[:, -logits_to_keep:]
            elif torch.is_tensor(logits_to_keep):
                hidden = hidden[:, logits_to_keep]
                labels = labels[:, logits_to_keep]
            logprobs = token_logprobs(
                self.inner,
                hidden,
                labels,
                chunk_size=chunk_size,
                temperature=temperature,
            )
            return {"logprobs": logprobs}

        # 2. Production SFT (loss_fn="sft") with chunked CE preserving compute_logits (softcap / multiplier).
        if (labels is not None or shift_labels is not None) and not output_hidden_states:
            if shift_labels is not None:
                target = shift_labels
            else:
                assert labels is not None
                target = F.pad(labels, (0, 1), value=IGNORE_INDEX)[:, 1:]
                # Never predict across packed document boundaries when position_ids resets to 0.
                if position_ids is not None and target.shape[0] == 1 and target.shape[1] > 1:
                    doc_end = position_ids[:, 1:] == 0
                    target = target.clone()
                    target[:, :-1] = target[:, :-1].masked_fill(doc_end, IGNORE_INDEX)
            logprobs = token_logprobs(
                self.inner,
                hidden,
                target,
                chunk_size=chunk_size,
                fp32_lm_head=self._ap_options.fp32_lm_head,
            )
            valid = target != IGNORE_INDEX
            denom = valid.sum() if num_items_in_batch is None else num_items_in_batch
            denom_t = (
                denom.to(device=logprobs.device, dtype=torch.float32)
                if isinstance(denom, torch.Tensor)
                else torch.tensor(float(denom), device=logprobs.device)
            )
            loss = -logprobs.masked_fill(~valid, 0).sum() / denom_t.clamp(min=1.0)
            return CausalLMOutputWithPast(loss=loss, logits=None)

        # 3. Logits / hidden-state output path (sft_ce, compute_log_probs, non-SP RL without dss_compute_logprobs).
        if isinstance(logits_to_keep, int) and logits_to_keep > 0:
            logit_hidden = hidden[:, -logits_to_keep:]
        elif torch.is_tensor(logits_to_keep):
            logit_hidden = hidden[:, logits_to_keep]
        else:
            logit_hidden = hidden
        logits = self.compute_logits(logit_hidden)
        return CausalLMOutputWithPast(
            logits=logits,
            hidden_states=(hidden,) if output_hidden_states else None,
        )

    def save_pretrained(
        self,
        save_directory: str | Path,
        *,
        max_shard_bytes: int | None = 10 * 1024**3,
        **kwargs: Any,
    ) -> None:
        """Export a stamped HF checkpoint preserving pass-through tensors (supports ZeRO-0/1/2/3 and EP)."""
        del kwargs
        save_hf_checkpoint(
            self.inner,
            self._ap_plugin,
            self.config,
            save_directory,
            ep_group=self._ap_ep_group,
            max_shard_bytes=max_shard_bytes,
        )


def _register_contract_weight_export(adapter: ContractModelAdapter) -> None:
    def _build_hf(model: nn.Module):
        target = model if isinstance(model, ContractModelAdapter) else adapter

        def _iter(*, include_skipped: bool = False):
            del include_skipped
            yield from iter_merged_hf_weights(
                target.inner,
                target._ap_plugin,
                for_sampler=False,
                ep_group=target._ap_ep_group,
            )

        return _iter

    def _build_vllm(model: nn.Module):
        target = model if isinstance(model, ContractModelAdapter) else adapter

        def _iter():
            yield from iter_merged_hf_weights(
                target.inner,
                target._ap_plugin,
                for_sampler=True,
                ep_group=target._ap_ep_group,
            )

        return _iter

    register_weight_export(adapter, WeightExportContract(hf=_build_hf, vllm=_build_vllm))


def _resolve_for_context(ctx: LoaderContext) -> ModelPlugin | None:
    target = (ctx.spec.loader_options or {}).get("plugin_target")
    if target:
        return load_plugin(str(target))
    return resolve_plugin(ctx.hf_model_type) or resolve_plugin(ctx.hf_text_model_type)


def _matches(ctx: LoaderContext) -> bool:
    return _resolve_for_context(ctx) is not None


def _validate_spec(spec: ModelSpec) -> None:
    if spec.dtype not in ("bfloat16", "float16", "float32"):
        raise ValueError(f"model_contract dtype must be bfloat16, float16, or float32; got {spec.dtype!r}")
    if (
        spec.patches.liger
        or spec.patches.activation_offload
        or spec.patches.compile
        or spec.patches.tiled_mlp
        or spec.patches.lm_head
        or spec.patches.zorro_train
    ):
        raise ValueError(
            "model_contract models own their math through the shared contract and do not support legacy HF patches"
        )


@register_loader(
    "model_contract",
    matches=_matches,
    options=ModelContractOptions,
    validate_spec=_validate_spec,
)
def load_model_contract(ctx: LoaderContext) -> LoadedModel:
    """Build, admit, prepare (SP/EP), load, and wrap any 1P builtin or 3P plugin model on the shared contract."""
    plugin = _resolve_for_context(ctx)
    if plugin is None:
        raise ValueError(
            f"no registered contract model serves model_type={ctx.hf_model_type!r} / "
            f"text_model_type={ctx.hf_text_model_type!r}"
        )

    options = ModelContractOptions.model_validate(ctx.spec.loader_options)
    parallelism = ctx.spec.parallelism
    groups = ctx.parallel_groups or {}
    sp_group = groups.get("sp_group")
    ep_group = groups.get("ep_group")
    ep_group_name = groups.get("ep_group_name")
    zero3_config = groups.get("zero3_config")
    device = groups.get("device", "cpu")

    if parallelism.sequence_parallel > 1 and sp_group is None:
        raise ValueError("model_contract sequence parallelism requires parallel_groups['sp_group']")
    if parallelism.expert_parallel > 1 and ep_group is None:
        raise ValueError("model_contract expert parallelism requires parallel_groups['ep_group']")

    path = Path(ctx.spec.model_path_or_name)
    config = plugin.config_class.from_pretrained(path)
    peft_cfg = options.peft or ctx.spec.patches.peft
    check_job_request(
        plugin,
        config,
        JobRequest(
            job_type="training",
            sp_size=parallelism.sequence_parallel,
            ep_size=parallelism.expert_parallel,
            peft=peft_cfg is not None,
            options=options.plugin_options,
        ),
    )

    if zero3_config is not None or ep_group is not None or sp_group is not None:
        _, model, binding = load_sharded_hf_checkpoint(
            plugin,
            path,
            sp_group=sp_group,
            ep_group=ep_group,
            ep_group_name=ep_group_name,
            ep_comm_backend=options.ep_comm_backend,
            zero3_config=zero3_config,
            options=options.plugin_options,
            device=device,
        )
    else:
        _, model = load_hf_checkpoint(plugin, path, options=options.plugin_options, device=device)
        binding = prepare_model(model, plugin, config)

    target_dtype = getattr(torch, ctx.spec.dtype)
    if zero3_config is None:
        cast_model(model, target_dtype)

    applied: set[str] = set()
    if options.activation_checkpointing or ctx.spec.patches.gradient_checkpointing:
        apply_activation_checkpointing(model)
        applied.add("gradient_checkpointing")
    if peft_cfg is not None:
        model = apply_lora(model, plugin, peft_cfg)
        applied.add("peft")

    adapter = ContractModelAdapter(
        model,
        plugin=plugin,
        binding=binding,
        options=options,
        sp_group=sp_group,
        ep_group=ep_group,
    )
    _register_contract_weight_export(adapter)
    return LoadedModel(model=adapter, applied_patches=frozenset(applied))
