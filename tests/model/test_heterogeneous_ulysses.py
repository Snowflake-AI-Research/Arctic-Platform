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

"""Parity checks for heterogeneous Ulysses attention."""

from __future__ import annotations

import os

import pytest
import torch
from torch import nn

from arctic_platform.testing_utils import get_unique_port_number
from arctic_platform.testing_utils import require_deepspeed
from arctic_platform.testing_utils import require_torch_gpu
from arctic_platform.testing_utils import require_torch_multi_gpu
from arctic_platform.testing_utils import reserve_free_port
from arctic_platform.testing_utils import set_seed
from arctic_platform.testing_utils import torch_assert_close


@require_deepspeed
def test_layer_geometry_switches_between_sliding_and_full_shapes():
    from arctic_platform.model.implementations.gpu.sp.heterogeneous_ulysses import HeterogeneousUlyssesSPAttentionHF

    layer = HeterogeneousUlyssesSPAttentionHF.__new__(HeterogeneousUlyssesSPAttentionHF)
    layer.world_size = 8

    sliding_q = torch.empty(1, 32, 4, 256)
    sliding_k = torch.empty(1, 16, 4, 256)
    layer._apply_layer_geometry(sliding_q, sliding_k)
    assert layer.attn_head_size == 256
    assert layer.global_kv_head_count == 16
    assert layer.kv_replication_factor == 0
    assert layer.local_kv_head_count == 2
    assert layer.local_q_head_count == 4
    assert tuple(layer.required_context_shape) == (32, 1, 1024)

    full_q = torch.empty(1, 32, 4, 512)
    full_k = torch.empty(1, 4, 4, 512)
    layer._apply_layer_geometry(full_q, full_k)
    assert layer.attn_head_size == 512
    assert layer.global_kv_head_count == 4
    assert layer.kv_replication_factor == 2
    assert layer.local_kv_head_count == 1
    assert tuple(layer.required_key_value_shape) == (4, 1, 4, 512)
    assert tuple(layer.required_context_shape) == (32, 1, 2048)


def _echo_attention(module, query, key, value, attention_mask, *args, **kwargs):
    return query.transpose(1, 2).contiguous(), None


def _roundtrip_worker(rank: int, world: int, port: int, queue):
    from arctic_platform.model.implementations.gpu.sp.heterogeneous_ulysses import HeterogeneousUlyssesSPAttentionHF

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    os.environ["LOCAL_RANK"] = str(rank)
    import deepspeed
    import deepspeed.comm as dist

    deepspeed.init_distributed(
        dist_backend="gloo",
        auto_mpi_discovery=False,
        distributed_port=port,
        rank=rank,
        world_size=world,
    )
    module = nn.Identity()
    module.train()
    attention = HeterogeneousUlyssesSPAttentionHF(
        attn=_echo_attention,
        batch_size=1,
        attn_head_count=4,
        attn_head_size=8,
        kv_head_count=2,
        num_hidden_layers=2,
        process_group=dist.get_world_group(),
        seq_length_is_variable=True,
    )
    failures = []
    for kv_heads, head_dim in ((2, 8), (1, 16)):
        query = torch.arange(4 * 3 * head_dim, dtype=torch.float32).reshape(1, 4, 3, head_dim) + rank
        query.requires_grad_(True)
        key = torch.ones(1, kv_heads, 3, head_dim)
        value = torch.ones(1, kv_heads, 3, head_dim)
        position_ids = torch.arange(3).view(1, 3) + rank * 3
        output, _ = attention(
            module,
            query,
            key,
            value,
            None,
            position_ids=position_ids,
        )
        expected = query.detach().transpose(1, 2).reshape(1, 3, -1)
        if not torch.equal(output, expected):
            failures.append(f"kv={kv_heads} dim={head_dim} output mismatch")
        output.sum().backward()
        if query.grad is None or not torch.equal(query.grad, torch.ones_like(query)):
            failures.append(f"kv={kv_heads} dim={head_dim} grad mismatch")
    queue.put((rank, failures))


def _gemma_sp_worker(rank: int, world: int, port: int, queue):
    from arctic_platform.model.implementations.gpu.sp.heterogeneous_ulysses import HeterogeneousUlyssesSPAttentionHF

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    os.environ["LOCAL_RANK"] = str(rank)
    import deepspeed
    import deepspeed.comm as dist
    from transformers import Gemma4Config
    from transformers import Gemma4ForCausalLM
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    deepspeed.init_distributed(
        dist_backend="gloo",
        auto_mpi_discovery=False,
        distributed_port=port,
        rank=rank,
        world_size=world,
    )
    set_seed(0)
    config = Gemma4Config(
        text_config={
            "hidden_size": 128,
            "num_hidden_layers": 6,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "head_dim": 32,
            "num_global_key_value_heads": 1,
            "global_head_dim": 64,
            "intermediate_size": 256,
            "sliding_window": 16,
            "max_position_embeddings": 32,
            "vocab_size": 32,
            "hidden_size_per_layer_input": 0,
            "attention_k_eq_v": True,
            "attn_implementation": "sdpa",
        }
    )
    text = config.get_text_config()
    text._attn_implementation = "sdpa"
    text.allow_global_per_layer_attribute_access = True
    model = Gemma4ForCausalLM(text).eval()
    full_ids = torch.arange(8).view(1, 8) % 32
    full_positions = torch.arange(8).view(1, 8)
    with torch.no_grad():
        reference = model(input_ids=full_ids, position_ids=full_positions, use_cache=False).logits

    original = ALL_ATTENTION_FUNCTIONS["sdpa"]
    attention = HeterogeneousUlyssesSPAttentionHF(
        attn=original,
        batch_size=1,
        attn_head_count=text.num_attention_heads,
        attn_head_size=text.head_dim,
        kv_head_count=text.num_key_value_heads,
        num_hidden_layers=text.num_hidden_layers,
        process_group=dist.get_world_group(),
        seq_length_is_variable=True,
    )

    def wrapped(module, query, key, value, attention_mask, *args, **kwargs):
        # Match DeepSpeed's Ulysses wrapper: the mask was built for the local shard.
        return attention(module, query, key, value, None, *args, **kwargs)

    ALL_ATTENTION_FUNCTIONS["sdpa"] = wrapped
    try:
        local = full_ids[:, rank * 4 : (rank + 1) * 4]
        positions = full_positions[:, rank * 4 : (rank + 1) * 4]
        with torch.no_grad():
            local_logits = model(input_ids=local, position_ids=positions, use_cache=False).logits
        gathered = [torch.empty_like(local_logits) for _ in range(world)]
        dist.all_gather(gathered, local_logits)
        sharded = torch.cat(gathered, dim=1)
        queue.put((rank, torch.max(torch.abs(sharded - reference)).item()))
    finally:
        ALL_ATTENTION_FUNCTIONS["sdpa"] = original


@require_deepspeed
def test_gemma4_sequence_parallel_matches_unsharded_logits():
    port = reserve_free_port(get_unique_port_number() + 1, span=7)
    context = torch.multiprocessing.get_context("spawn")
    queue = context.Queue()
    processes = [context.Process(target=_gemma_sp_worker, args=(rank, 2, port, queue)) for rank in range(2)]
    for process in processes:
        process.start()
    results = [queue.get(timeout=180) for _ in processes]
    for process in processes:
        process.join(timeout=30)
        assert process.exitcode == 0
    for rank, max_abs in sorted(results):
        assert max_abs < 1e-4, f"rank {rank} max abs logit error {max_abs}"


@pytest.fixture
def full_float_precision():
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(previous)


@require_deepspeed
@require_torch_gpu
@pytest.mark.parametrize("seq_len", [16, 64])
def test_head512_attention_matches_causal_sdpa_forward_and_backward(seq_len, full_float_precision):
    from arctic_platform.model.implementations.gpu.sp.heterogeneous_ulysses import _flex_attention_forward

    set_seed(0)
    tensors = [
        torch.randn(1, heads, seq_len, 512, device="cuda", dtype=torch.float32, requires_grad=True)
        for heads in (4, 1, 1)
    ]
    reference_tensors = [tensor.detach().clone().requires_grad_(True) for tensor in tensors]
    scaling = 512**-0.5
    output, weights = _flex_attention_forward(*tensors, scaling=scaling)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        reference = torch.nn.functional.scaled_dot_product_attention(
            *reference_tensors,
            dropout_p=0.0,
            is_causal=True,
            scale=scaling,
            enable_gqa=True,
        ).transpose(1, 2)
    output_weight = torch.randn_like(reference)
    gradients = torch.autograd.grad((output * output_weight).sum(), tensors)
    reference_gradients = torch.autograd.grad((reference * output_weight).sum(), reference_tensors)
    assert weights is None
    # Compiled flex and math SDPA use different floating-point reduction orders.
    tolerance = 2e-5 if seq_len == 64 else 0
    torch_assert_close(output, reference, rtol=0, atol=tolerance)
    for gradient, reference_gradient in zip(gradients, reference_gradients):
        torch_assert_close(gradient, reference_gradient, rtol=0, atol=tolerance)


def _heterogeneous_ulysses():
    from arctic_platform.model.implementations.gpu.sp import heterogeneous_ulysses

    return heterogeneous_ulysses


# (BLOCK_M, BLOCK_N, num_stages, num_warps) and
# (BLOCK_M1, BLOCK_N1, BLOCK_M2, BLOCK_N2, num_stages, num_warps).
_SM10X_FORWARD_TILE = (32, 32, 2, 4)
_SM10X_BACKWARD_TILE = (16, 16, 16, 16, 1, 4)
_FORWARD_TILE_KEYS = ("BLOCK_M", "BLOCK_N", "num_stages", "num_warps")
_BACKWARD_TILE_KEYS = ("BLOCK_M1", "BLOCK_N1", "BLOCK_M2", "BLOCK_N2", "num_stages", "num_warps")


@require_deepspeed
@pytest.mark.parametrize(
    ("capability", "pins_tiles"),
    [((10, 0), True), ((10, 3), True), ((9, 0), False), ((12, 0), False)],
)
def test_flex_kernel_options_pin_forward_and_backward_tiles_on_sm10x(monkeypatch, capability, pins_tiles):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    options = _heterogeneous_ulysses()._flex_kernel_options(torch.device("cuda", 0))
    expected = {"BACKEND": "TRITON"}
    if pins_tiles:
        expected.update({f"fwd_{key}": value for key, value in zip(_FORWARD_TILE_KEYS, _SM10X_FORWARD_TILE)})
        expected.update({f"bwd_{key}": value for key, value in zip(_BACKWARD_TILE_KEYS, _SM10X_BACKWARD_TILE)})
    assert options == expected


def _tile_after_kernel_options(config, options: dict, prefix: str, keys: tuple[str, ...]) -> tuple[int, ...]:
    """The tile torch's flex lowering builds from one autotune candidate.

    It strips ``prefix`` from the matching kernel_options and fills in the
    candidate's value only for a key those options leave unset.
    """
    pinned = {key[len(prefix) :]: value for key, value in options.items() if key.startswith(prefix)}
    return tuple(pinned.get(key, getattr(config, key.lower())) for key in keys)


@require_deepspeed
@pytest.mark.parametrize("search_space", ["DEFAULT", "EXHAUSTIVE"])
def test_sm10x_kernel_options_leave_max_autotune_only_safe_tiles(monkeypatch, search_space):
    from torch._inductor import config as inductor_config
    from torch._inductor.choices import InductorChoices

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))
    choices = InductorChoices()
    with inductor_config.patch(max_autotune=True, max_autotune_flex_search_space=search_space):
        forward_configs = choices.get_flex_attention_fwd_configs(512, 4096, torch.bfloat16, "cuda")
        backward_configs = choices.get_flex_attention_bwd_configs(512, torch.bfloat16, "cuda")
    assert forward_configs and backward_configs
    if search_space == "EXHAUSTIVE":
        assert len(forward_configs) > 1 and len(backward_configs) > 1

    options = _heterogeneous_ulysses()._flex_kernel_options(torch.device("cuda", 0))
    forward_tiles = {_tile_after_kernel_options(c, options, "fwd_", _FORWARD_TILE_KEYS) for c in forward_configs}
    backward_tiles = {_tile_after_kernel_options(c, options, "bwd_", _BACKWARD_TILE_KEYS) for c in backward_configs}
    assert forward_tiles == {_SM10X_FORWARD_TILE}
    assert backward_tiles == {_SM10X_BACKWARD_TILE}


@require_deepspeed
def test_flex_kernel_options_leave_cpu_on_defaults(monkeypatch):
    def fail(device=None):
        raise AssertionError("a CPU tensor must not query a CUDA capability")

    monkeypatch.setattr(torch.cuda, "get_device_capability", fail)
    assert _heterogeneous_ulysses()._flex_kernel_options(torch.device("cpu")) == {"BACKEND": "TRITON"}


@require_deepspeed
def test_flex_forward_passes_kernel_options(monkeypatch):
    heterogeneous_ulysses = _heterogeneous_ulysses()
    seen = {}

    def fake_flex_attention(query, key, value, **kwargs):
        seen.update(kwargs)
        return torch.zeros_like(query)

    monkeypatch.setattr(heterogeneous_ulysses, "_compiled_flex_attention", fake_flex_attention)
    monkeypatch.setattr(heterogeneous_ulysses, "_causal_block_mask", lambda batch, seq_len, device: "mask")
    monkeypatch.setattr(heterogeneous_ulysses, "_flex_block_masks", {})
    monkeypatch.setattr(
        heterogeneous_ulysses, "_flex_kernel_options", lambda device: {"BACKEND": "TRITON", "fwd_BLOCK_M": 32}
    )
    query = torch.zeros(1, 4, 64, 512)
    key = torch.zeros(1, 1, 64, 512)
    output, _ = heterogeneous_ulysses._flex_attention_forward(query, key, key, scaling=1.0)

    assert output.shape == (1, 64, 4, 512)
    assert seen["block_mask"] == "mask"
    assert seen["enable_gqa"] is True
    assert seen["kernel_options"] == {"BACKEND": "TRITON", "fwd_BLOCK_M": 32}


def _attention_and_grads(attention, query, key, value, grad_output) -> dict[str, torch.Tensor]:
    query, key, value = (t.detach().clone().requires_grad_() for t in (query, key, value))
    output = attention(query, key, value)
    output.backward(grad_output.to(output.dtype))
    return {"output": output.detach(), "query": query.grad, "key": key.grad, "value": value.grad}


def _flex_attention(query, key, value):
    return _heterogeneous_ulysses()._flex_attention_forward(query, key, value, scaling=512**-0.5)[0]


def _math_sdpa_attention(query, key, value):
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        return torch.nn.functional.scaled_dot_product_attention(
            query, key, value, is_causal=True, scale=512**-0.5, enable_gqa=True
        ).transpose(1, 2)


def _head512_flex_errors() -> dict[str, float]:
    """Flex's output and Q/K/V gradient errors against float32 math SDPA.

    Each error is the largest absolute difference divided by the largest
    reference magnitude. Two 128-token causal blocks cover the diagonal and the
    full-block paths; GQA sums each K/V gradient over four query heads.
    """
    torch.manual_seed(0)
    query = torch.randn(1, 4, 256, 512, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(1, 1, 256, 512, device="cuda", dtype=torch.bfloat16)
    value = torch.randn(1, 1, 256, 512, device="cuda", dtype=torch.bfloat16)
    grad_output = torch.randn(1, 256, 4, 512, device="cuda", dtype=torch.bfloat16)
    flex = _attention_and_grads(_flex_attention, query, key, value, grad_output)
    reference = _attention_and_grads(
        _math_sdpa_attention, query.float(), key.float(), value.float(), grad_output.float()
    )
    torch.cuda.synchronize()
    errors = {}
    for name, expected in reference.items():
        difference = torch.max(torch.abs(flex[name].float() - expected))
        errors[name] = (difference / torch.max(torch.abs(expected))).item()
    return errors


@require_deepspeed
@require_torch_gpu
def test_head512_bf16_flex_attention_matches_math_sdpa_values_and_gradients():
    errors = _head512_flex_errors()
    assert max(errors.values()) < 2e-2, errors


@require_deepspeed
@require_torch_gpu
def test_head512_flex_max_autotune_only_compiles_safe_tiles_on_sm10x(monkeypatch):
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("the sm_10x flex tiles need a B200 or B300")
    from torch._inductor import config as inductor_config
    from torch._inductor.kernel.flex import flex_attention as flex_lowering
    from torch._inductor.utils import fresh_cache

    tiles = {"forward": set(), "backward": set()}

    def record(template, direction: str, keys: tuple[str, ...]) -> None:
        append_choice = template.maybe_append_choice

        def recording_append_choice(*args, **kwargs):
            tiles[direction].add(tuple(kwargs[key] for key in keys))
            return append_choice(*args, **kwargs)

        monkeypatch.setattr(template, "maybe_append_choice", recording_append_choice)

    record(flex_lowering.flex_attention_template, "forward", _FORWARD_TILE_KEYS)
    record(flex_lowering.flex_attention_backward_template, "backward", _BACKWARD_TILE_KEYS)
    monkeypatch.setattr(_heterogeneous_ulysses(), "_compiled_flex_attention", None)
    torch._dynamo.reset()
    try:
        with fresh_cache(), inductor_config.patch(max_autotune=True):
            errors = _head512_flex_errors()
    finally:
        torch._dynamo.reset()

    assert tiles == {"forward": {_SM10X_FORWARD_TILE}, "backward": {_SM10X_BACKWARD_TILE}}
    assert max(errors.values()) < 2e-2, errors


@require_deepspeed
def test_heterogeneous_ulysses_roundtrips_both_head_layouts():
    port = reserve_free_port(get_unique_port_number() + 1, span=7)
    context = torch.multiprocessing.get_context("spawn")
    queue = context.Queue()
    processes = [context.Process(target=_roundtrip_worker, args=(rank, 2, port, queue)) for rank in range(2)]
    for process in processes:
        process.start()
    results = [queue.get(timeout=120) for _ in processes]
    for process in processes:
        process.join(timeout=30)
        assert process.exitcode == 0
    for rank, failures in sorted(results):
        assert failures == [], f"rank {rank}: {failures}"


def _gemma_gpu_training_worker(rank: int, world: int, port: int, queue, use_deepspeed: bool):
    import copy
    import traceback

    try:
        os.environ.update(
            MASTER_ADDR="127.0.0.1",
            MASTER_PORT=str(port),
            RANK=str(rank),
            WORLD_SIZE=str(world),
            LOCAL_RANK=str(rank),
        )
        torch.cuda.set_device(rank)
        import deepspeed
        import deepspeed.comm as dist
        from transformers import Gemma4Config
        from transformers import Gemma4ForCausalLM
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        from arctic_platform.model.implementations.gpu.sp.heterogeneous_ulysses import (
            HeterogeneousUlyssesSPAttentionHF,
        )

        deepspeed.init_distributed(
            dist_backend="nccl", auto_mpi_discovery=False, distributed_port=port, rank=rank, world_size=world
        )
        torch.set_float32_matmul_precision("highest")
        # Use the same math SDPA backend at both head counts.
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        set_seed(0)
        text = Gemma4Config(
            text_config={
                "hidden_size": 128,
                "num_hidden_layers": 6,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "head_dim": 32,
                "num_global_key_value_heads": 1,
                "global_head_dim": 64,
                "intermediate_size": 256,
                "sliding_window": 16,
                "max_position_embeddings": 32,
                "vocab_size": 32,
                "hidden_size_per_layer_input": 0,
                "attention_k_eq_v": True,
                "attn_implementation": "sdpa",
            }
        ).get_text_config()
        text._attn_implementation = "sdpa"
        text.allow_global_per_layer_attribute_access = True
        reference = Gemma4ForCausalLM(text).cuda(rank).train()
        model = copy.deepcopy(reference)
        # Token 0 is the model's padding ID; every position here is a real token.
        ids = torch.arange(1, 9, device=rank).view(1, 8)
        positions = torch.arange(8, device=rank).view(1, 8)
        targets = torch.roll(ids, shifts=-1, dims=-1)

        # Match each rank's linear input shape while leaving reference attention unsharded.
        def chunk_linear(module, inputs, output):
            value = inputs[0]
            if value.ndim != 3 or value.shape[1] != 8:
                return output
            return torch.cat(
                [torch.nn.functional.linear(part, module.weight, module.bias) for part in value.chunk(world, dim=1)],
                dim=1,
            )

        handles = [
            module.register_forward_hook(chunk_linear)
            for module in reference.modules()
            if isinstance(module, torch.nn.Linear)
        ]
        try:
            baseline_logits = reference(input_ids=ids, position_ids=positions, use_cache=False).logits
        finally:
            for handle in handles:
                handle.remove()
        baseline_loss = torch.nn.functional.cross_entropy(baseline_logits.reshape(-1, 32), targets.reshape(-1))
        baseline_loss.backward()

        original_attention = ALL_ATTENTION_FUNCTIONS["sdpa"]
        try:
            if use_deepspeed:
                from types import SimpleNamespace

                import deepspeed.utils.groups as ds_groups

                from arctic_platform.model.parallel.groups import register_hf_ulysses

                register_config = copy.deepcopy(text)
                register_config.allow_global_per_layer_attribute_access = False
                sp_groups = register_hf_ulysses(
                    SimpleNamespace(config=register_config),
                    core_attn_implementation="sdpa",
                    sp_size=world,
                    micro_batch_size=1,
                )
                ds_groups.mpu = sp_groups.mpu
                config = {
                    "train_micro_batch_size_per_gpu": 1,
                    "train_batch_size": 1,
                    "gradient_accumulation_steps": 1,
                    "sequence_parallel_size": world,
                    "zero_optimization": {"stage": 1},
                    "zero_allow_untested_optimizer": True,
                    "gradient_clipping": 0.0,
                    "bf16": {"enabled": False},
                    "fp16": {"enabled": False},
                }
                optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
                engine, _, _, _ = deepspeed.initialize(
                    model=model, optimizer=optimizer, config=config, mpu=sp_groups.mpu
                )
                runner = engine
            else:
                attention = HeterogeneousUlyssesSPAttentionHF(
                    attn=original_attention,
                    batch_size=1,
                    attn_head_count=text.num_attention_heads,
                    attn_head_size=text.head_dim,
                    kv_head_count=text.num_key_value_heads,
                    num_hidden_layers=text.num_hidden_layers,
                    process_group=dist.get_world_group(),
                    seq_length_is_variable=True,
                )

                def wrapped(module, query, key, value, attention_mask, *args, **kwargs):
                    return attention(module, query, key, value, None, *args, **kwargs)

                ALL_ATTENTION_FUNCTIONS["sdpa"] = wrapped
                runner = model

            lo, hi = rank * 4, (rank + 1) * 4
            local_logits = runner(input_ids=ids[:, lo:hi], position_ids=positions[:, lo:hi], use_cache=False).logits
            loss = (
                torch.nn.functional.cross_entropy(
                    local_logits.reshape(-1, 32), targets[:, lo:hi].reshape(-1), reduction="sum"
                )
                / 8
            )
            if use_deepspeed:
                engine.backward(loss)
            else:
                loss.backward()
            outputs = [torch.empty_like(local_logits) for _ in range(world)]
            dist.all_gather(outputs, local_logits.detach())
            torch_assert_close(torch.cat(outputs, dim=1), baseline_logits.detach(), rtol=0, atol=1e-5)
            total_loss = loss.detach().clone()
            dist.all_reduce(total_loss)
            torch_assert_close(total_loss, baseline_loss.detach(), rtol=0, atol=1e-5)
            if use_deepspeed:
                engine.step()
            for (name, parameter), (baseline_name, baseline_parameter) in zip(
                model.named_parameters(), reference.named_parameters(), strict=True
            ):
                assert name == baseline_name
                if baseline_parameter.grad is None:
                    if not use_deepspeed:
                        assert parameter.grad is None, name
                    torch_assert_close(parameter.detach(), baseline_parameter.detach(), rtol=0, atol=0, msg=name)
                    continue
                if use_deepspeed:
                    updated = parameter.detach()
                else:
                    dist.all_reduce(parameter.grad)
                    torch_assert_close(parameter.grad, baseline_parameter.grad, rtol=0, atol=1e-5, msg=name)
                    updated = parameter.detach() - 0.01 * parameter.grad
                torch_assert_close(
                    updated, baseline_parameter.detach() - 0.01 * baseline_parameter.grad, rtol=0, atol=1e-6, msg=name
                )
            queue.put((rank, None))
        finally:
            ALL_ATTENTION_FUNCTIONS["sdpa"] = original_attention
            torch.distributed.destroy_process_group()
    except BaseException:
        queue.put((rank, traceback.format_exc()))


@require_deepspeed
@require_torch_multi_gpu
@pytest.mark.parametrize("use_deepspeed", [False, True], ids=["adapter", "deepspeed-zero1"])
def test_gemma4_gpu_sequence_parallel_training_matches_shape_matched_reference(use_deepspeed):
    port = reserve_free_port(get_unique_port_number() + 1, span=7)
    context = torch.multiprocessing.get_context("spawn")
    queue = context.Queue()
    processes = [
        context.Process(target=_gemma_gpu_training_worker, args=(rank, 2, port, queue, use_deepspeed))
        for rank in range(2)
    ]
    try:
        for process in processes:
            process.start()
        for _ in processes:
            rank, error = queue.get(timeout=180)
            assert error is None, f"rank {rank}: {error}"
    finally:
        for process in processes:
            process.join(timeout=10)
            if process.is_alive():
                process.terminate()
                process.join()
    assert all(process.exitcode == 0 for process in processes)
