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
"""Put each RL step's generation-tower LoRA policy into a running vLLM-Omni Cosmos3 sampler as a runtime LoRA.

vLLM-Omni 0.34.0 takes no text-engine LoRA arguments on a diffusion stage. What it does take is a runtime diffusion
LoRA: ``AsyncOmni.add_lora(LoRARequest)`` / ``remove_lora(id)`` (``entrypoints/async_omni.py:1656-1672``, reaching
``DiffusionWorker.add_lora``, ``diffusion/worker/diffusion_worker.py:1360-1370``), with the adapter applied per request
through ``OmniDiffusionSamplingParams.lora_request`` / ``lora_scale`` (``inputs/data.py:349-350``). Its LoRA manager
wraps the pipeline's own linears, named as ``Cosmos3Pipeline.named_modules()`` names them
(``transformer.gen_layers.<i>.cross_attention.to_q``, ...; ``lora/manager.py:960-1076``), and finds an adapter's
weights by that full module name (``lora/manager.py:1191-1215``). An adapter in the trainer's names (the
``*_moe_gen`` PEFT names of the ``cosmos3_generator`` model) would match none of them, so it is renamed here.

So the trainer's LoRA broadcast (``weight_format='lora'``, the stream ``iter_lora_weights`` sends) is received by
:class:`Cosmos3PolicySyncExtension` inside the diffusion worker (``worker_extension_cls``, an ``OmniDiffusionConfig``
field, ``diffusion/data.py:1094``) and written as a PEFT adapter directory keyed by the pipeline's module names, which
the Arctic Omni worker then loads with ``add_lora`` under a fresh adapter id and attaches to its generate calls.

vLLM-Omni's Wan and Qwen-Image pipelines take the same stream from a ``diffusers_generator`` job
(:data:`DIFFUSERS_PIPELINES`; the worker picks by the pipeline it runs). Those trainer names are the Diffusers
transformer's, and the served modules differ from them only in a few container names (``to_out.0`` is ``to_out``, Wan's
``ffn.net.0`` is ``ffn.net_0``). The served transformer fuses self-attention's ``to_q``, ``to_k`` and ``to_v`` into
``to_qkv`` (and Qwen-Image's ``add_*_proj`` into ``add_kv_proj``); its LoRA manager binds the separate factors onto
the fused layer by its ``packed_modules_mapping``, so they keep their names.

A ``diffusers_generator`` job that trains every weight has no adapter to send: it streams its whole transformer
(``weight_format='vllm'``), and :meth:`Cosmos3PolicySyncExtension.sync_diffusers_weights_broadcast` loads the stream in
place with the served transformer's own ``load_weights``, the function that loaded the checkpoint, which renames and
fuses as above. That function skips a name it does not know, so :func:`load_diffusers_weights` checks that the stream
filled every parameter and that nothing in it was dropped.

Refused, rather than loaded wrong: a tensor that is not a LoRA factor of a generation-tower linear, a module with only
one factor or factors of the wrong shape, an adapter option vLLM's LoRA layers do not implement, a module name the
served pipeline does not have, and a stage with more than one worker (each would write the same directory).
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Iterable
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from arctic_platform.generation.export import check_lora_config
from arctic_platform.generation.export import module_to_checkpoint_weight
from arctic_platform.generation.names import is_generation_checkpoint_name

# The ``worker_extension_cls`` a sampler that takes policy syncs is started with, and the method it adds.
EXTENSION_QUALNAME = "arctic_platform.generation.sampler_sync.Cosmos3PolicySyncExtension"
SYNC_METHOD = "sync_cosmos3_lora_broadcast"
FULL_SYNC_METHOD = "sync_diffusers_weights_broadcast"

PEFT_KEY_PREFIX = "base_model.model."
ADAPTER_CONFIG = "adapter_config.json"
ADAPTER_WEIGHTS = "adapter_model.safetensors"
_FACTOR_SUFFIXES = ((".lora_A.weight", "A"), (".lora_B.weight", "B"))

# Diffusers checkpoint module (under ``layers.<i>.``) -> vLLM-Omni Cosmos3 pipeline module (under
# ``transformer.gen_layers.<i>.``): the generation-tower rows of ``Cosmos3Pipeline._remap_ckpt_key``
# (vllm_omni 0.34.0 ``diffusion/models/cosmos3/pipeline_cosmos3.py:1272-1366``, GEN rows 1347-1366). Every one is a vLLM linear
# (``ColumnParallelLinear`` / ``RowParallelLinear``, ``transformer_cosmos3.py:537-562, 709-736``), which is what the
# LoRA manager can wrap.
OMNI_GEN_MODULES = {
    "self_attn.add_q_proj": "cross_attention.to_q",
    "self_attn.add_k_proj": "cross_attention.to_k",
    "self_attn.add_v_proj": "cross_attention.to_v",
    "self_attn.to_add_out": "cross_attention.to_out",
    "mlp_moe_gen.gate_proj": "mlp.gate_proj",
    "mlp_moe_gen.up_proj": "mlp.up_proj",
    "mlp_moe_gen.down_proj": "mlp.down_proj",
}
OMNI_TOWER_PREFIX = "transformer.gen_layers"

# The vLLM-Omni pipeline classes that serve a diffusers_generator model -> how its Diffusers module names are spelled
# there: the renames of each transformer's own ``load_weights`` (vllm_omni 0.34.0
# ``diffusion/models/wan2_2/wan2_2_transformer.py:1343-1350``, ``qwen_image/qwen_image_transformer.py:194-195``).
DIFFUSERS_PIPELINES: dict[str, tuple[tuple[str, str], ...]] = {
    "Wan22Pipeline": ((".ffn.net.0.", ".ffn.net_0."), (".ffn.net.2.", ".ffn.net_2."), (".to_out.0.", ".to_out.")),
    "QwenImagePipeline": ((".to_out.0.", ".to_out."),),
}
OMNI_TRANSFORMER_PREFIX = "transformer"

logger = logging.getLogger(__name__)


def _fail(message: str) -> None:
    raise ValueError(f"Cannot sync the Cosmos3 LoRA policy into the sampler: {message}")


def lora_tensor_target(name: str) -> tuple[str, str]:
    """The Diffusers checkpoint weight a trainer LoRA tensor belongs to, and which factor it is (``"A"``/``"B"``).

    ``name`` is a name of the ``weight_format='lora'`` stream, e.g.
    ``base_model.model.model.language_model.layers.3.self_attn.q_proj_moe_gen.lora_A.weight`` ->
    ``("layers.3.self_attn.add_q_proj.weight", "A")``. The ``base_model.model.`` prefix is optional. A module named
    as the Diffusers transformer names it (``layers.3.self_attn.add_q_proj``) is taken as is; a module of the training
    model is translated as ``export_diffusers`` translates it
    (:func:`arctic_platform.generation.export.module_to_checkpoint_weight`)."""
    checkpoint, half, _ = _lora_tensor_target(name)
    return checkpoint, half


def _lora_tensor_target(name: str) -> tuple[str, str, str]:
    """:func:`lora_tensor_target`, plus how the stream spells the module: ``"training"`` (the training model's
    names) or ``"diffusers"`` (the Diffusers transformer's)."""
    key = name[len(PEFT_KEY_PREFIX) :] if name.startswith(PEFT_KEY_PREFIX) else name
    for suffix, half in _FACTOR_SUFFIXES:
        if key.endswith(suffix):
            module = key[: -len(suffix)]
            break
    else:
        _fail(f"{name!r} is not a lora_A or lora_B weight")
    checkpoint = module_to_checkpoint_weight(module)
    if checkpoint is not None:
        return checkpoint, half, "training"
    if is_generation_checkpoint_name(module + ".weight"):
        return module + ".weight", half, "diffusers"
    _fail(f"{name!r} is not a LoRA factor of a Cosmos3 generation-tower module")


def omni_module_name(checkpoint_weight: str) -> str:
    """The vLLM-Omni pipeline module of a Diffusers checkpoint weight of the generation tower, e.g.
    ``layers.3.self_attn.add_q_proj.weight`` -> ``transformer.gen_layers.3.cross_attention.to_q``."""
    parts = checkpoint_weight.split(".", 2)
    if len(parts) != 3 or parts[0] != "layers" or not parts[1].isdigit() or not parts[2].endswith(".weight"):
        _fail(f"{checkpoint_weight!r} is not a weight of a generation-tower layer")
    module = parts[2][: -len(".weight")]
    if module not in OMNI_GEN_MODULES:
        _fail(f"{checkpoint_weight!r} is not a weight of a generation-tower linear the sampler can wrap")
    return f"{OMNI_TOWER_PREFIX}.{parts[1]}.{OMNI_GEN_MODULES[module]}"


def omni_diffusers_module_name(module: str, pipeline: str) -> str:
    """The module of vLLM-Omni's ``pipeline`` (a :data:`DIFFUSERS_PIPELINES` class name) that a Diffusers transformer
    module is served as, e.g. ``blocks.3.ffn.net.0.proj`` -> ``transformer.blocks.3.ffn.net_0.proj``."""
    name = f"{module}."
    for source, served in DIFFUSERS_PIPELINES[pipeline]:
        name = name.replace(source, served)
    return f"{OMNI_TRANSFORMER_PREFIX}.{name[:-1]}"


def _diffusers_lora_target(name: str) -> tuple[str, str, str]:
    """A ``diffusers_generator`` job's LoRA tensor: its transformer module's weight and which factor it is."""
    key = name[len(PEFT_KEY_PREFIX) :] if name.startswith(PEFT_KEY_PREFIX) else name
    for suffix, half in _FACTOR_SUFFIXES:
        if key.endswith(suffix):
            return key[: -len(suffix)] + ".weight", half, "diffusers"
    _fail(f"{name!r} is not a lora_A or lora_B weight")


def lora_rank(lora_config: Mapping[str, Any]) -> int:
    """The rank of the adapter ``lora_config`` (the sampling job's ``peft_config``), refusing what the sampler's LoRA
    layers cannot apply as ``x @ A.T @ B.T * scale``."""
    if not isinstance(lora_config, Mapping):
        _fail(f"lora_config must be a mapping, got {type(lora_config).__name__}")
    config = dict(lora_config)
    peft_type = config.get("peft_type", "LORA")
    if not isinstance(peft_type, str) or peft_type.upper() != "LORA":
        _fail(f"peft_type is {peft_type!r}; only LoRA adapters can be served")
    config["peft_type"] = "LORA"
    rank, _, _ = check_lora_config(config)
    return rank


def pair_lora_factors(
    tensors: Mapping[str, torch.Tensor], rank: int, *, target_of=_lora_tensor_target
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """The received tensors as ``{checkpoint weight name: (lora_A, lora_B)}``, each pair complete and of rank ``rank``.
    A stream names its modules in one spelling, as an exported adapter does: one that mixes the training model's
    names and the Diffusers transformer's is refused."""
    halves: dict[str, dict[str, torch.Tensor]] = {}
    spellings: dict[str, str] = {}
    for name, tensor in tensors.items():
        target, half, spelling = target_of(name)
        spellings.setdefault(spelling, name)
        if len(spellings) > 1:
            _fail(
                f"the stream names some modules as the training model does ({spellings['training']!r}) and others "
                f"as the Diffusers transformer does ({spellings['diffusers']!r}); a stream uses one of the two"
            )
        if half in halves.setdefault(target, {}):
            _fail(f"two lora_{half} tensors for {target!r}")
        halves[target][half] = tensor
    if not halves:
        _fail("the trainer sent no LoRA tensors")
    factors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for target, pair in sorted(halves.items()):
        if set(pair) != {"A", "B"}:
            _fail(f"{target!r} has only lora_{''.join(sorted(pair))}")
        lora_a, lora_b = pair["A"], pair["B"]
        if lora_a.dim() != 2 or lora_b.dim() != 2 or lora_a.shape[0] != rank or lora_b.shape[1] != rank:
            _fail(
                f"{target!r} has lora_A {tuple(lora_a.shape)} and lora_B {tuple(lora_b.shape)}, "
                f"which are not [r, in] and [out, r] for r={rank}"
            )
        factors[target] = (lora_a, lora_b)
    return factors


def omni_adapter(
    tensors: Mapping[str, torch.Tensor], lora_config: Mapping[str, Any], *, pipeline: str | None = None
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """The trainer's LoRA stream as a PEFT adapter of the vLLM-Omni pipeline: ``(tensors, adapter_config)``.
    ``pipeline`` is the served class when it is one of :data:`DIFFUSERS_PIPELINES`, else the pipeline is Cosmos3's.

    Tensor keys are ``base_model.model.<pipeline module>.lora_{A,B}.weight``; ``target_modules`` matches exactly those
    modules by full name, so the manager wraps the generation-tower linears the adapter trained and no reasoner linear
    of the same suffix. It is one regex, not a list: the manager compiles a pattern per list entry per module, which
    overflows the regex cache and takes minutes for the 840 linears of Qwen-Image."""
    rank = lora_rank(lora_config)
    if pipeline in DIFFUSERS_PIPELINES:
        factors = pair_lora_factors(tensors, rank, target_of=_diffusers_lora_target)
    else:
        factors = pair_lora_factors(tensors, rank)
    adapter: dict[str, torch.Tensor] = {}
    modules: list[str] = []
    for target, (lora_a, lora_b) in factors.items():
        if pipeline in DIFFUSERS_PIPELINES:
            module = omni_diffusers_module_name(target[: -len(".weight")], pipeline)
        else:
            module = omni_module_name(target)
        modules.append(module)
        adapter[f"{PEFT_KEY_PREFIX}{module}.lora_A.weight"] = lora_a.contiguous()
        adapter[f"{PEFT_KEY_PREFIX}{module}.lora_B.weight"] = lora_b.contiguous()
    config = {
        "peft_type": "LORA",
        "r": rank,
        "lora_alpha": lora_config["lora_alpha"],
        "use_rslora": lora_config.get("use_rslora") is True,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": f"^(?:{'|'.join(re.escape(module) for module in sorted(modules))})$",
    }
    return adapter, config


def write_omni_adapter(
    directory: str | Path, tensors: Mapping[str, torch.Tensor], adapter_config: Mapping[str, Any]
) -> Path:
    """Write ``adapter_model.safetensors`` and ``adapter_config.json`` into ``directory`` (a PEFT adapter directory,
    what ``LoRARequest.lora_path`` names)."""
    from safetensors.torch import save_file

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    save_file(
        {name: tensor.detach().to("cpu").contiguous() for name, tensor in tensors.items()},
        str(directory / ADAPTER_WEIGHTS),
    )
    (directory / ADAPTER_CONFIG).write_text(json.dumps(dict(adapter_config), indent=2, sort_keys=True))
    return directory


def check_pipeline_modules(pipeline: Any, modules: Iterable[str]) -> None:
    """Refuse an adapter naming a module the served pipeline does not have (the LoRA would apply to nothing)."""
    named = getattr(pipeline, "named_modules", None)
    if not callable(named):
        return
    present = set()
    packed: dict[str, list[str]] = {}
    for name, module in named():
        present.add(name)
        packed.update(getattr(module, "packed_modules_mapping", None) or {})
    # A fused projection stands for the separate ones its LoRA layer takes.
    for name in list(present):
        parent, _, leaf = name.rpartition(".")
        present.update(f"{parent}.{part}" for part in packed.get(leaf, ()))
    missing = sorted(set(modules) - present)
    if missing:
        _fail(f"the served pipeline has no module {missing[:5]}")


def _fail_full(message: str) -> None:
    raise ValueError(f"Cannot sync the trained transformer into the sampler: {message}")


def load_diffusers_weights(pipeline: Any, weights: Iterable[tuple[str, torch.Tensor]]) -> dict[str, Any]:
    """Load a ``diffusers_generator`` trainer's whole transformer into the one ``pipeline`` serves, in place.

    ``weights`` yields every parameter by its Diffusers name; a yielded tensor is read before the next is asked for.
    Raises when a parameter of the served transformer was not filled or a tensor was dropped. The weights are then
    partly replaced, so the caller must not serve them."""
    served = type(pipeline).__name__
    if served not in DIFFUSERS_PIPELINES:
        _fail_full(f"{served} takes LoRA syncs only (weight_format='lora')")
    transformer = pipeline.transformer
    names: set[str] = set()
    elements = 0
    l2_sq = 0.0

    def received():
        nonlocal elements, l2_sq
        for name, tensor in weights:
            if name in names:
                _fail_full(f"{name!r} came twice")
            names.add(name)
            elements += tensor.numel()
            l2_sq += float(tensor.detach().double().pow(2).sum().item())
            yield name, tensor

    with torch.no_grad():
        loaded = transformer.load_weights(received())
    parameters = dict(transformer.named_parameters())
    missing = sorted(set(parameters) - set(loaded))
    if missing:
        _fail_full(f"the trainer sent no weights for {len(missing)} served parameters, e.g. {missing[:3]}")
    # A tensor the transformer skipped, or a fused projection filled only in part, leaves the counts apart.
    expected = sum(parameter.numel() for parameter in parameters.values())
    if elements != expected:
        _fail_full(f"the trainer sent {elements} values and the served transformer holds {expected}")
    return {"num_tensors": len(names), "recv_l2_sq": l2_sq}


def _stage_world_size(od_config: Any) -> int:
    parallel = getattr(od_config, "parallel_config", None)
    return int(getattr(parallel, "world_size", 1) or 1)


class Cosmos3PolicySyncExtension:
    """vLLM-Omni diffusion worker extension (``worker_extension_cls``): receive the trainer's LoRA broadcast and write
    it as a runtime adapter of this worker's Cosmos3 pipeline. Its methods run in the diffusion worker, where ``self``
    is the ``DiffusionWorker`` (``od_config``, ``rank``, ``device``, ``model_runner``, ``lora_manager``)."""

    def _cosmos3_broadcast_engine(
        self, master_addr: str, master_port: int, rank: int, world_size: int, bucket_size: int
    ):
        from arctic_platform.inference.server.weight_sync.broadcast import BroadcastNCCLEngine

        key = (master_addr, master_port, rank, world_size)
        engine = getattr(self, "_cosmos3_sync_engine", None)
        if engine is None or getattr(self, "_cosmos3_sync_engine_key", None) != key:
            if engine is not None:
                engine.destroy()
            engine = BroadcastNCCLEngine(
                master_addr=master_addr,
                master_port=master_port,
                rank=rank,
                world_size=world_size,
                device=self.device,
                bucket_size=bucket_size,
            )
            self._cosmos3_sync_engine = engine
            self._cosmos3_sync_engine_key = key
        return engine

    def sync_cosmos3_lora_broadcast(
        self,
        master_addr: str,
        master_port: int,
        rank_offset: int,
        world_size: int,
        lora_config: Mapping[str, Any],
        bucket_size: int = 256 * 1024 * 1024,
        engine_only: bool = False,
        adapter_dir: str | None = None,
    ) -> dict[str, Any]:
        stage_world = _stage_world_size(self.od_config)
        if stage_world != 1:
            _fail(f"the diffusion stage has {stage_world} workers; a policy sync needs one (tensor_parallel_size 1)")
        lora_rank(lora_config)
        if not engine_only:
            if not adapter_dir:
                _fail("no adapter_dir to write the received adapter into")
            if getattr(self, "lora_manager", None) is None:
                _fail("the diffusion worker has no LoRA manager, so add_lora could not load the adapter")
        rank = int(rank_offset) + int(getattr(self, "rank", 0) or 0)
        engine = self._cosmos3_broadcast_engine(master_addr, master_port, rank, world_size, bucket_size)
        if engine_only:
            return {"status": "engine_ready", "rank": rank, "world_size": world_size, "weight_format": "lora"}
        start = time.time()
        tensors: dict[str, torch.Tensor] = {}
        recv_l2_sq = 0.0
        for name, tensor in engine.receive_weights():
            # The yielded tensors are views of reusable receive buffers: copy each before the next bucket.
            recv_l2_sq += float(tensor.detach().double().pow(2).sum().item())
            tensors[name] = tensor.detach().to("cpu", copy=True)
        engine.release_staging_buffers()
        served = type(self.model_runner.pipeline).__name__
        adapter, adapter_config = omni_adapter(tensors, lora_config, pipeline=served)
        modules = {name[len(PEFT_KEY_PREFIX) :].rpartition(".lora_")[0] for name in adapter}
        check_pipeline_modules(self.model_runner.pipeline, modules)
        write_omni_adapter(adapter_dir, adapter, adapter_config)
        logger.info(
            "Cosmos3 policy sync: %d LoRA tensors received, adapter of %d modules written to %s",
            len(tensors),
            len(modules),
            adapter_dir,
        )
        return {
            "status": "ok",
            "rank": rank,
            "world_size": world_size,
            "weight_format": "lora",
            "num_tensors": len(tensors),
            "num_modules": len(modules),
            "adapter_path": str(adapter_dir),
            "recv_l2_sq": recv_l2_sq,
            "elapsed_s": time.time() - start,
        }

    def sync_diffusers_weights_broadcast(
        self,
        master_addr: str,
        master_port: int,
        rank_offset: int,
        world_size: int,
        bucket_size: int = 256 * 1024 * 1024,
        engine_only: bool = False,
    ) -> dict[str, Any]:
        """Receive the trainer's whole transformer and load it into this worker's pipeline
        (:func:`load_diffusers_weights`)."""
        # Everything checkable is refused before joining the broadcast.
        stage_world = _stage_world_size(self.od_config)
        if stage_world != 1:
            _fail_full(f"the diffusion stage has {stage_world} workers; a sync needs one (tensor_parallel_size 1)")
        served = type(self.model_runner.pipeline).__name__
        if served not in DIFFUSERS_PIPELINES:
            _fail_full(f"{served} takes LoRA syncs only (weight_format='lora')")
        if getattr(self.od_config, "quantization_config", None) is not None:
            _fail_full("the sampler quantizes its transformer, and the trainer sends unquantized weights")
        if getattr(self, "lora_manager", None) is not None and self.list_loras():
            _fail_full("the sampler serves a LoRA adapter, which would apply on top of the synced weights")
        rank = int(rank_offset) + int(getattr(self, "rank", 0) or 0)
        engine = self._cosmos3_broadcast_engine(master_addr, master_port, rank, world_size, bucket_size)
        if engine_only:
            return {"status": "engine_ready", "rank": rank, "world_size": world_size, "weight_format": "vllm"}
        start = time.time()
        result = load_diffusers_weights(self.model_runner.pipeline, engine.receive_weights())
        engine.release_staging_buffers()
        logger.info("Policy sync: %d transformer tensors loaded into %s", result["num_tensors"], served)
        return {
            "status": "ok",
            "rank": rank,
            "world_size": world_size,
            "weight_format": "vllm",
            **result,
            # The service's sync contract: no per-parameter trace is kept here.
            "loaded_destination_validation_applicable": False,
            "loaded_destination_trace_collected": False,
            "elapsed_s": time.time() - start,
        }
