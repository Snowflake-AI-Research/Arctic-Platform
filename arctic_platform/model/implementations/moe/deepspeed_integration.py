"""Shared DeepSpeed lifecycle for Prime-style MoE models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from typing import Callable
from typing import Mapping

import torch
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor
from torch.distributed.tensor.parallel import parallelize_module

from arctic_platform.model.implementations.debug.token_combine import maybe_use_fixed_order_row_sum
from arctic_platform.model.implementations.fp8 import carry_keep_fp32
from arctic_platform.model.implementations.gpu.tiled_mlp import enable_tiled_mlp

from .config import DISPATCH_EP_BACKENDS
from .distributed.ep_backend import uses_dispatch_ep
from .distributed.expert_parallel import DeepEPExpertParallel
from .distributed.expert_parallel import DeepEPShardParallel
from .expert_placement import apply_expert_placement
from .expert_placement import expert_export_rows
from .expert_placement import tag_expert_adapter
from .layers.moe import LatentMoE
from .layers.moe import MoE
from .logging_utils import get_logger
from .parallel_dims import ParallelDims
from .vlm import get_language_model


_EXPORT_GATHER_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True)
class MoEDeepSpeedAdapter:
    dtype_map: Mapping[str, torch.dtype]
    get_model: Callable[..., nn.Module]
    configure_moe_ep_backend: Callable[[nn.Module, Any], None]
    configure_family_backend: Callable[[Any], None]
    inject_lm_head: Callable[..., None]
    apply_sequence_parallelism: Callable[[nn.Module, int, Any], None]
    apply_ac: Callable[[nn.Module, Any], None]
    load_dcp_from_hf: Callable[[nn.Module, Any, ParallelDims], None]
    reset_runtime_moe_buffers: Callable[[nn.Module], None]
    shared_expert_type: type[nn.Module]
    shared_expert_forward: Callable[[nn.Module, torch.Tensor], torch.Tensor]
    build_model_config: Callable[[str, int, int, str, str, Any], Any]
    vllm_weight_export: Callable[[nn.Module], Callable] | None = None
    hf_weight_export: Callable[[nn.Module], Callable] | None = None


# Largest EP-group gather assembled on the master GPU in one piece during weight export.


def patch_deepspeed_moe_detection() -> None:
    import deepspeed.runtime.engine as ds_engine

    if getattr(ds_engine.DeepSpeedEngine, "_ap_moe_patched", False):
        return
    original = ds_engine.DeepSpeedEngine._configure_distributed_model

    def patched(self, model):
        original(self, model)
        if self.has_moe_layers:
            return
        for module in self.module.modules():
            if not isinstance(module, (MoE, LatentMoE)):
                continue
            experts = getattr(module, "experts", None)
            if experts is not None and not any(parameter.requires_grad for parameter in experts.parameters()):
                continue
            self.has_moe_layers = True
            num_experts = getattr(module, "num_experts", None)
            if num_experts is None and experts is not None:
                num_experts = getattr(experts, "num_experts", None)
            if num_experts is not None:
                self.num_experts.append(num_experts)
        from .dense_shard import is_dense_shard

        # Node shards of replicated weights (dense_shard.py) are reduced over their expert-data-parallel group, which
        # ZeRO does only for a model it knows to have MoE layers.
        if not self.has_moe_layers and any(is_dense_shard(parameter) for parameter in self.module.parameters()):
            self.has_moe_layers = True

    ds_engine.DeepSpeedEngine._configure_distributed_model = patched
    ds_engine.DeepSpeedEngine._ap_moe_patched = True


def apply_ep_with_mesh(model: nn.Module, config: Any, ep_mesh: DeviceMesh) -> None:
    if not uses_dispatch_ep(config.ep_comm_backend):
        raise NotImplementedError(
            f"EP comm backend must be one of {DISPATCH_EP_BACKENDS}, got {config.ep_comm_backend!r}."
        )
    for transformer_block in get_language_model(model).layers:
        block_mlp = getattr(transformer_block, "mlp", None)
        if isinstance(block_mlp, (MoE, LatentMoE)):
            parallelize_module(
                block_mlp.experts,
                device_mesh=ep_mesh,
                parallelize_plan=DeepEPExpertParallel(),
            )
    for module in model.modules():
        if getattr(module, "_dss_shard_on_ep", False):
            parallelize_module(
                module,
                device_mesh=ep_mesh,
                parallelize_plan=DeepEPShardParallel(),
            )


def convert_dtensors_to_local(model: nn.Module) -> int:
    count = 0
    for module in model.modules():
        for name, parameter in list(module.named_parameters(recurse=False)):
            if not isinstance(parameter.data, DTensor) and not hasattr(parameter, "to_local"):
                continue
            local = parameter.to_local().detach()
            replacement = carry_keep_fp32(
                parameter,
                nn.Parameter(local, requires_grad=parameter.requires_grad),
            )
            if getattr(parameter, "_dss_skip_weight_sync", False):
                replacement._dss_skip_weight_sync = True
            module.register_parameter(name, replacement)
            count += 1
    return count


def tag_expert_params_for_deepspeed(model: nn.Module, ep_group_name: str) -> int:
    count = 0
    for module in model.modules():
        if not isinstance(module, (MoE, LatentMoE)):
            continue
        for parameter in module.experts.parameters(recurse=False):
            parameter.allreduce = False
            parameter.group_name = ep_group_name
            count += 1
    for module in model.modules():
        if not getattr(module, "_dss_ep_sharded", False):
            continue
        for parameter in module.parameters(recurse=False):
            if parameter.numel() == 0:
                continue
            parameter.allreduce = False
            parameter.group_name = ep_group_name
            count += 1
    return count


def tag_expert_lora_adapters_for_deepspeed(model: nn.Module, ep_group_name: str) -> int:
    count = 0
    for module in model.modules():
        if not isinstance(module, (MoE, LatentMoE)):
            continue
        experts = getattr(module, "experts", None)
        if experts is None:
            continue
        for parameter in experts.parameters(recurse=True):
            if parameter.requires_grad and getattr(parameter, "group_name", None) is None:
                parameter.allreduce = False
                parameter.group_name = ep_group_name
                tag_expert_adapter(parameter, module)
                count += 1
    return count


def build_iter_full_hf_weights(model: nn.Module):
    model_type = type(model)
    if getattr(model_type, "convert_layer_to_hf", None) is None:
        raise RuntimeError(f"build_iter_full_hf_weights requires {model_type.__name__}.convert_layer_to_hf")
    # Bound from the instance so a family whose layer mapping depends on its config can read it.
    convert_layer_to_hf = model.convert_layer_to_hf

    import deepspeed.utils.groups as ds_groups
    import torch.distributed as dist

    from arctic_platform.model.implementations.moe.weights import hf_export_param_name
    from arctic_platform.model.weight_export import materialized_parameters
    from arctic_platform.model.weight_export import wait_for_export_collective

    def layer_index(name: str) -> int:
        parts = name.split(".")
        if len(parts) >= 4 and parts[:3] == ["model", "language_model", "layers"]:
            index = parts[3]
        elif len(parts) >= 3 and parts[:2] == ["model", "layers"]:
            index = parts[2]
        else:
            return -1
        return int(index) if index.isdigit() else -1

    def _shard_rows(local: torch.Tensor, world: int, ep_group, device: torch.device) -> list[int]:
        """Rows of every EP rank's shard of ``local``. DTensor's ``Shard(0)`` uses ceil chunks, so a table whose rows
        the group does not divide (DeepSeek-V4.1's Engram tables) has a short last shard."""
        mine = torch.tensor([local.shape[0]], dtype=torch.long, device=device)
        counts = [torch.empty_like(mine) for _ in range(world)]
        dist.all_gather(counts, mine, group=ep_group)
        return [int(count) for count in counts]

    def _gather_to_master(local: torch.Tensor, world: int, ep_group, is_master: bool):
        """Gather checkpoint-only shards into host memory without an all-gather copy on every rank.

        Shards shorter than the longest (``_shard_rows``) are padded for the collectives and the padding is dropped
        on the master. A shard in pinned host memory is gathered through this rank's GPU, a slice at a time; any other
        shard is gathered where it lives (the CPU tests' gloo groups).
        """
        # Gathered as bytes: NCCL has no type for some export dtypes (e8m0 block scales, packed fp4).
        if local.dtype != torch.uint8:
            full = _gather_to_master(local.view(torch.uint8), world, ep_group, is_master)
            return None if full is None else full.view(local.dtype)
        device = torch.device("cuda", torch.cuda.current_device()) if local.is_pinned() else local.device
        counts = _shard_rows(local, world, ep_group, device)
        rows, total = max(counts), sum(counts)
        offsets = [sum(counts[:rank]) for rank in range(world)]
        if local.shape[0] < rows:
            local = torch.cat([local, local.new_zeros((rows - local.shape[0], *local.shape[1:]))])
        row_bytes = (local.numel() // max(rows, 1)) * local.element_size()
        step = max(1, _EXPORT_GATHER_BYTES // max(row_bytes * world, 1))
        step = min(step, max(rows, 1))
        full = torch.empty((total, *local.shape[1:]), dtype=local.dtype, device="cpu") if is_master else None
        # Host shards of equal length are gathered straight into the output; others go through a bounded buffer.
        buffer = (
            torch.empty((world, step, *local.shape[1:]), dtype=local.dtype, device=device)
            if is_master and (device.type != "cpu" or total != world * rows)
            else None
        )
        for start in range(0, rows, step):
            count = min(step, rows - start)
            if buffer is not None:
                outputs = [buffer[rank, :count] for rank in range(world)]
            elif full is not None:
                outputs = [
                    full[rank * rows + start : rank * rows + start + count] for rank in range(world)
                ]
            else:
                outputs = None
            chunk = local[start : start + count].to(device).contiguous()
            dist.gather(chunk, outputs, dst=0, group=ep_group)
            if not is_master:
                wait_for_export_collective(chunk)
            if full is not None and buffer is not None:
                for rank in range(world):
                    valid = min(count, counts[rank] - start)
                    if valid > 0:
                        full[offsets[rank] + start : offsets[rank] + start + valid].copy_(buffer[rank, :valid])
        return full

    def selected_layers(include_skipped: bool):
        from arctic_platform.model.implementations.moe.vllm_weights import named_weight_sync_tensors
        from arctic_platform.model.implementations.moe.vllm_weights import weight_sync_skip_rule

        skipped = weight_sync_skip_rule(model)
        by_layer: dict[int, list[tuple[str, torch.Tensor]]] = {}
        for name, tensor in named_weight_sync_tensors(model, include_export_buffers=include_skipped):
            if not include_skipped and skipped(tensor):
                continue
            hf_name = hf_export_param_name(name)
            if hf_name is not None:
                by_layer.setdefault(layer_index(hf_name), []).append((hf_name, tensor))
        return by_layer, skipped

    def weight_names(*, include_skipped: bool = False):
        """Run the real layer mapping on metadata only, before export collectives or payload reads."""
        names: set[str] = set()
        by_layer, _ = selected_layers(include_skipped)
        for index, tensors in by_layer.items():
            layer_state = {}
            for name, tensor in tensors:
                shape = list(tensor.shape)
                if getattr(tensor, "allreduce", True) is False and hasattr(tensor, "group_name"):
                    shape[0] *= ds_groups._get_expert_parallel_world_size(tensor.group_name)
                name = name.replace("._checkpoint_wrapped_module", "")
                layer_state[name] = torch.empty(shape, dtype=tensor.dtype, device="meta")
            convert_layer_to_hf(layer_state, index)
            names.update(layer_state)
        return frozenset(names)

    def iterator(*, include_skipped: bool = False):
        # Ordinary exports keep requiring a process group; only a checkpoint export may run without one.
        is_master = (include_skipped and not dist.is_initialized()) or dist.get_rank() == 0
        by_layer, skipped = selected_layers(include_skipped)

        def export_layer(index: int, tensors: list[tuple[str, torch.Tensor]]):
            layer_state: dict[str, torch.Tensor] = {}
            for name, tensor in tensors:
                if hasattr(tensor, "group_name") and getattr(tensor, "allreduce", True) is False:
                    ep_group = ds_groups._get_expert_parallel_group(tensor.group_name)
                    # Only the master's EP replica participates; gather its shards into bounded CPU output.
                    if 0 not in dist.get_process_group_ranks(ep_group):
                        continue
                    if skipped(tensor):
                        local = tensor.data.contiguous()
                        world = dist.get_world_size(group=ep_group)
                        full = _gather_to_master(local, world, ep_group, is_master)
                    else:
                        full = _gather_ep_weight_to_cpu(
                            tensor, ep_group, is_master=is_master, max_gather_bytes=_EXPORT_GATHER_BYTES
                        )
                    if is_master:
                        # A static expert placement holds the experts in slot order; export them in logical order.
                        dest = expert_export_rows(tensor, full.shape[0])
                        if dest is not None:
                            full = torch.empty_like(full).index_copy_(0, dest.to(full.device), full)
                        layer_state[name] = full
                elif is_master:
                    layer_state[name] = tensor.data

            if not is_master:
                return
            layer_state = {
                name.replace("._checkpoint_wrapped_module", ""): tensor for name, tensor in layer_state.items()
            }
            convert_layer_to_hf(layer_state, index)
            yield from layer_state.items()

        ordered_layers = ([-1] if -1 in by_layer else []) + sorted(index for index in by_layer if index >= 0)
        for index in ordered_layers:
            # Parameters the model holds elsewhere (moe/dense_shard.py's node shards) are whole only for this layer;
            # its tensors live in export_layer's frame, which ends before the next layer is materialized.
            with materialized_parameters(model, [tensor for _, tensor in by_layer[index]]):
                yield from export_layer(index, by_layer[index])

    setattr(iterator, "weight_names", weight_names)
    return iterator


def setup_model_local_no_train(
    adapter: MoEDeepSpeedAdapter,
    config: Any,
    parallel_dims: ParallelDims,
    ep_mesh: DeviceMesh,
    *,
    fused_cross_entropy: bool | str = False,
    tiled_mlp_token_chunk_size: int | None = None,
    sp_size: int = 1,
    sp_group=None,
) -> nn.Module:
    logger = get_logger()
    model = adapter.get_model(
        config,
        device=torch.device("meta"),
        dtype=adapter.dtype_map[config.optimization_dtype],
    )
    adapter.configure_moe_ep_backend(model, config)
    adapter.configure_family_backend(config)

    chunk_size = (
        config.fused_lm_head_token_chunk_size if isinstance(config.fused_lm_head_token_chunk_size, int) else None
    )
    adapter.inject_lm_head(
        model,
        chunk_size=chunk_size,
        fused_cross_entropy=fused_cross_entropy,
        fp32_lm_head=config.fp32_lm_head,
    )
    if parallel_dims.ep_enabled:
        apply_ep_with_mesh(model, config, ep_mesh)
    adapter.apply_sequence_parallelism(model, sp_size, sp_group)
    if config.ac is not None:
        adapter.apply_ac(model, config.ac)

    adapter.load_dcp_from_hf(model, config, parallel_dims)
    adapter.reset_runtime_moe_buffers(model)
    count = convert_dtensors_to_local(model)
    logger.info(f"Unwrapped {count} DTensor parameters into local tensors")
    # Before DeepSpeed partitions the experts: their rows, gradients and optimizer state are in placement slot order.
    apply_expert_placement(model, logger)
    enable_tiled_mlp(
        model,
        is_target=lambda module: isinstance(module, adapter.shared_expert_type),
        mlp_forward=adapter.shared_expert_forward,
        token_chunk_size=tiled_mlp_token_chunk_size,
        logger=logger,
    )
    return model


def load_moe_model_for_deepspeed(
    adapter: MoEDeepSpeedAdapter,
    model_config: Any,
    parallel_dims: ParallelDims,
    ep_mesh: DeviceMesh,
    ep_group_name: str,
    *,
    fused_cross_entropy: bool | str = False,
    tiled_mlp_token_chunk_size: int | None = None,
    sp_size: int = 1,
    sp_group=None,
) -> nn.Module:
    model = setup_model_local_no_train(
        adapter,
        model_config,
        parallel_dims,
        ep_mesh,
        fused_cross_entropy=fused_cross_entropy,
        tiled_mlp_token_chunk_size=tiled_mlp_token_chunk_size,
        sp_size=sp_size,
        sp_group=sp_group,
    )
    count = tag_expert_params_for_deepspeed(model, ep_group_name)
    get_logger().info(f"Tagged {count} expert parameters with group_name='{ep_group_name}', allreduce=False")
    from arctic_platform.model.weight_export import WeightExportContract
    from arctic_platform.model.weight_export import register_weight_export

    register_weight_export(
        model,
        WeightExportContract(
            hf=adapter.hf_weight_export or build_iter_full_hf_weights,
            vllm=adapter.vllm_weight_export,
        ),
    )
    return model


def load_moe_model(
    adapter: MoEDeepSpeedAdapter,
    family_loader: Callable,
    *,
    model_name: str,
    optimization_dtype: str,
    attn_implementation: str,
    ep_size: int,
    sp_size: int = 1,
    sp_group=None,
    ep_group=None,
    options: Any,
    patch_moe_detection: Callable[[], None] = patch_deepspeed_moe_detection,
    device_mesh_type=DeviceMesh,
) -> nn.Module:
    import deepspeed.utils.groups as ds_groups
    import torch.distributed as dist

    from .runtime_options import apply_moe_runtime_options

    # Before the model is built: offload, sharding, W4A8, UltraEP, the online replicas and the expert placement read
    # these settings while it is built and run, so every module reads this load's settings.
    apply_moe_runtime_options(options)
    world_size = dist.get_world_size()
    if world_size % ep_size:
        raise ValueError(f"world_size={world_size} must be divisible by ep_size={ep_size}")
    patch_moe_detection()

    ep_group_name = f"ep_size_{ep_size}"
    if ep_group is None:
        ep_group = ds_groups._get_expert_parallel_group(ep_group_name)
    if dist.get_world_size(ep_group) != ep_size:
        raise ValueError("ep_group size must match ep_size")
    if sp_size > 1 and (sp_group is None or dist.get_world_size(sp_group) != sp_size):
        raise ValueError("sp_group size must match sp_size")
    ep_mesh = device_mesh_type.from_group(
        group=ep_group,
        device_type="cuda",
        mesh_dim_names=("ep",),
    )
    ep_backend = options.ep_comm_backend
    if not uses_dispatch_ep(ep_backend):
        raise NotImplementedError(f"EP comm backend must be one of {DISPATCH_EP_BACKENDS}, got {ep_backend!r}.")

    dp_replicate = world_size // ep_size
    model_config = adapter.build_model_config(
        model_name,
        ep_size,
        dp_replicate,
        optimization_dtype,
        attn_implementation,
        options,
    )
    parallel_dims = ParallelDims(
        dp_replicate=dp_replicate,
        dp_shard=-1,
        cp=1,
        pp=1,
        ep=ep_size,
        world_size=world_size,
    )
    model = family_loader(
        model_config,
        parallel_dims,
        ep_mesh,
        ep_group_name,
        fused_cross_entropy=options.fused_cross_entropy,
        tiled_mlp_token_chunk_size=options.tiled_mlp_token_chunk_size,
        sp_size=sp_size,
        sp_group=sp_group,
    )
    maybe_use_fixed_order_row_sum(model, options.model_dump())
    return model


def _gather_ep_weight_to_cpu(
    tensor: torch.Tensor,
    ep_group,
    *,
    is_master: bool,
    max_gather_bytes: int = 64 * 1024 * 1024,
) -> torch.Tensor | None:
    import torch.distributed as dist

    from arctic_platform.model.weight_export import wait_for_export_collective

    local = tensor.detach().contiguous()
    ep_size = dist.get_world_size(group=ep_group)
    if local.ndim == 0:
        raise ValueError("expert-parallel export requires a tensor sharded along dimension zero")
    if max_gather_bytes < ep_size * local.element_size():
        raise ValueError("max_gather_bytes must hold at least one expert-parallel element per rank")

    full = None
    if is_master:
        full = torch.empty(
            (ep_size * local.shape[0], *local.shape[1:]),
            dtype=local.dtype,
            device="cpu",
        )
    if local.numel() == 0:
        return full
    if ep_size == 1:
        if full is not None:
            full.view(torch.uint8).copy_(local.view(torch.uint8))
        return full

    # Stage bounded, group-ordered chunks on CPU instead of retaining full GPU shards.
    flat = local.view(torch.uint8).view(-1)
    chunk_elements = min(flat.numel(), max_gather_bytes // ep_size)
    gathered = torch.empty(ep_size * chunk_elements, dtype=torch.uint8, device=local.device)
    full_shards = full.view(torch.uint8).view(ep_size, flat.numel()) if full is not None else None
    use_direct_buffer = local.is_cuda and dist.get_backend(group=ep_group) == "nccl"
    for offset in range(0, flat.numel(), chunk_elements):
        count = min(chunk_elements, flat.numel() - offset)
        outputs = gathered[: ep_size * count]
        inputs = flat[offset : offset + count]
        if use_direct_buffer:
            # NCCL's list gather allocates another packed output; write into the bounded buffer directly.
            dist.all_gather_into_tensor(outputs, inputs, group=ep_group)
        else:
            dist.all_gather(list(outputs.view(ep_size, count).unbind(0)), inputs, group=ep_group)
        if full_shards is not None:
            for rank, shard in enumerate(outputs.view(ep_size, count)):
                full_shards[rank, offset : offset + count].copy_(shard)
        else:
            wait_for_export_collective(inputs)
    return full
