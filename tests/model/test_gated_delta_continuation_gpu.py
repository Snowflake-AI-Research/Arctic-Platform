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

"""GatedDeltaNet prefix continuation on the real kernels: causal-conv1d, flash-linear-attention and flash-attn.

``test_gated_delta_continuation.py`` checks the continuation logic on CPU against a token-by-token rule and a torch
convolution. These tests run the kernels it depends on, so a change in ``causal_conv1d_fn``'s ``seq_idx`` handling,
in FLA's ``initial_state`` / final-state forward or backward, or in DeepSpeed's Ulysses registration fails here:

* Kernels: FLA ``chunk_gated_delta_rule`` and ``causal_conv1d_fn`` continuing each 128-token shared root (two
  64-token chunks) vs an unshared replay, outputs and input gradients. Root outputs carry no loss, so a root's
  gradient arrives only through the state / conv handoff.
* Whole model at SP=1, tiny random Qwen3.5 (split projections), Qwen3-Next (fused projections) and the custom
  Qwen3.5-MoE: share-off vs per-row and share-on vs share-off, logprobs and every parameter gradient, with forward,
  token-mean NLL and backward inside one ``using_layout``.
* SP=2 (two GPUs, NCCL): Qwen3.5 under DeepSpeed Ulysses registered by ``register_hf_ulysses`` plus GatedDeltaNet
  SP, and the custom Qwen3.5-MoE under its own sequence parallelism, vs the SP=1 runs.

Every case has a negative control that runs the sharing layout with the continuation disabled. A case skips only
when a kernel package is not installed; one that is installed but broken fails.
"""

from __future__ import annotations

import contextlib
import importlib
import os
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as installed_version
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from arctic_platform.common.packing.layout import PackedLayout
from arctic_platform.common.packing.layout import pack_with_layout
from arctic_platform.common.packing.layout import unshared_groups
from arctic_platform.common.packing.layout import using_layout
from arctic_platform.model.implementations.gpu.sp import gated_delta_net
from arctic_platform.model.implementations.gpu.sp.gated_delta_net import gated_delta_continuation
from arctic_platform.model.implementations.gpu.sp.gated_delta_net import packed_causal_convolution
from arctic_platform.model.implementations.gpu.sp.gated_delta_net import packed_gated_delta_rule
from arctic_platform.model.implementations.gpu.sp.gated_delta_net import prefix_continuation_kernel_blocker
from arctic_platform.testing_utils import get_unique_port_number
from arctic_platform.testing_utils import require_torch_gpu
from arctic_platform.testing_utils import require_torch_multi_gpu
from arctic_platform.testing_utils import reserve_free_port
from arctic_platform.testing_utils import set_seed
from arctic_platform.testing_utils import torch_assert_close

KERNEL = 4
VOCAB = 512
PROMPT_LEN = 129
SHARED = PROMPT_LEN - 1
RESPONSES = ((61, 83, 47, 99), (71, 52, 90))
SINGLETON_LEN = 160
LAYER_TYPES = ["linear_attention", "full_attention", "linear_attention", "full_attention"]
INIT_STD = 0.05
_HF_CONFIG = dict(
    vocab_size=VOCAB,
    hidden_size=256,
    intermediate_size=512,
    num_hidden_layers=len(LAYER_TYPES),
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=64,
    layer_types=LAYER_TYPES,
    linear_conv_kernel_dim=KERNEL,
    linear_key_head_dim=64,
    linear_value_head_dim=64,
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    max_position_embeddings=1024,
    initializer_range=INIT_STD,
    use_cache=False,
)
_MOE = dict(
    moe_intermediate_size=128,
    shared_expert_intermediate_size=128,
    num_experts=4,
    num_experts_per_tok=2,
    experts_implementation="eager",
)
HF_MODELS = {
    "qwen3_5": ("Qwen3_5TextConfig", "Qwen3_5ForCausalLM", {}),
    "qwen3_next": ("Qwen3NextConfig", "Qwen3NextForCausalLM", _MOE),
}
CUSTOM = "custom_qwen3_5_moe"
ROUTER_REPLAY = {"qwen3_5": None, "qwen3_next": False, CUSTOM: False}

# Measured on H200 with fla-core 0.6.0 and 0.6.1 and causal-conv1d 1.7.0: kernel outputs and model logprobs are bit-identical
# between share-on, share-off and per-row runs (and SP=2 vs SP=1). Gradients are not, because bf16 parameter
# gradients sum in another order (a prefix's gradient once at its root instead of once per row) and causal-conv1d's
# weight backward accumulates atomically: kernel input gradients <= 5.7e-4 relative (bf16) and 4.1e-5 (fp32), model
# parameter gradients <= 1.2e-2 relative per parameter. The bounds sit a few times above that. A dropped or
# misrouted state / conv gradient is caught by the kernel tests, whose root gradient flows only through the handoff.
KERNEL_REL = {torch.bfloat16: 5e-3, torch.float32: 5e-4}
LOGPROB_ATOL = 1e-3
GRAD_PARAM_REL = 3e-2
# Restarting each continuation from a zero state and an empty conv window moved model logprobs by 2.1 to 3.9, and
# kernel outputs by 7.5e-2 (FLA) and 8.4e-2 (causal-conv1d) relative.
NEGATIVE_LOGPROB_MIN = 0.5
KERNEL_NEGATIVE_REL_MIN = 2e-2


def _installed(distribution):
    try:
        installed_version(distribution)
    except PackageNotFoundError:
        return False
    return True


def _require_gdn_kernels():
    if not _installed("causal-conv1d"):
        pytest.skip("causal-conv1d is not installed")
    if not (_installed("fla-core") or _installed("flash-linear-attention")):
        pytest.skip("flash-linear-attention is not installed")


def _attention(name):
    """The flash attention implementation ``name`` runs, skipping if its package is not installed."""
    if name != CUSTOM:
        if not _installed("flash_attn"):
            pytest.skip("flash_attn is not installed")
        return "flash_attention_2"
    # The custom Qwen3.5-MoE has no FA2 path.
    for version, distribution in ((3, "flash_attn_3"), (4, "flash_attn_4")):
        if _installed(distribution):
            return f"flash_attention_{version}"
    pytest.skip("neither flash_attn_3 nor flash_attn_4 is installed")


def _relative_error(got, want):
    return float((got.float() - want.float()).norm() / (want.float().norm() + 1e-12))


def _batch():
    """Two prompt groups sharing ``PROMPT_LEN`` tokens and one singleton row; right padded, positions 0..L-1."""
    lengths, groups = [], []
    for responses in RESPONSES:
        groups.append(list(range(len(lengths), len(lengths) + len(responses))))
        lengths.extend(PROMPT_LEN + r for r in responses)
    groups.append([len(lengths)])
    lengths.append(SINGLETON_LEN)
    gen = torch.Generator().manual_seed(7)
    width = max(lengths)
    ids = torch.randint(1, VOCAB, (len(lengths), width), generator=gen)
    mask = torch.zeros(len(lengths), width, dtype=torch.long)
    for row, length in enumerate(lengths):
        mask[row, :length] = 1
    for rows in groups:
        ids[rows[1:], :PROMPT_LEN] = ids[rows[0], :PROMPT_LEN]
    ids = ids * mask
    positions = torch.arange(width).expand_as(mask) * mask
    scored = mask.clone()
    scored[:, :PROMPT_LEN] = 0
    batch = {"input_ids": ids, "attention_mask": mask, "position_ids": positions}
    shared = [SHARED if len(rows) > 1 else 0 for rows in groups]
    return batch, scored, groups, shared


def _layouts(batch, groups, shared, device, router_replay=None):
    build = {} if router_replay is None else {"router_replay": router_replay}
    on = PackedLayout.build(
        batch["attention_mask"], groups, shared, batch["position_ids"], input_ids=batch["input_ids"], **build
    )
    off = PackedLayout.build(batch["attention_mask"], *unshared_groups(len(batch["input_ids"])), batch["position_ids"])
    assert on.has_sharing and not off.has_sharing
    # Even, so SP=2 splits every call into two equal windows.
    assert on.num_tokens % 2 == 0 and off.num_tokens % 2 == 0
    return on.to(device), off.to(device)


def _unpack(layout, packed):
    """``[T, ...]`` -> ``[B, S, ...]`` through ``row_index``, without unpack's using_layout backward check."""
    row_index = layout.row_index.to(packed.device)
    out = packed.new_zeros((*row_index.shape, *packed.shape[1:]))
    valid = row_index >= 0
    out[valid] = packed[row_index[valid]]
    return out


def _prefix_grad_expectation(grad_rows, groups, shared):
    """Row gradients of an unshared run, placed where a sharing run puts them: the root row holds its group's sum."""
    want = grad_rows.clone()
    for rows, length in zip(groups, shared):
        if length:
            want[rows[0], :length] = grad_rows[rows, :length].sum(0)
            want[rows[1:], :length] = 0
    return want


def _copy_prefixes(x, groups):
    """Give every row of a group its first row's prompt."""
    for members in groups:
        x[members[1:], :PROMPT_LEN] = x[members[0], :PROMPT_LEN]
    return x


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------


def _rule_inputs(batch, groups, dtype, device):
    gen = torch.Generator().manual_seed(3)
    batch_size, width = batch["input_ids"].shape

    def rows(*shape):
        return _copy_prefixes(torch.randn(batch_size, width, *shape, generator=gen), groups)

    heads, value_heads, dim = 2, 4, 64
    tensors = {
        "q": rows(heads, dim).to(dtype),
        "k": rows(heads, dim).to(dtype),
        "v": rows(value_heads, dim).to(dtype),
        # Log decay in fp32, as every model computes it.
        "g": -F.softplus(rows(value_heads)) * 0.3,
        "beta": rows(value_heads).sigmoid().to(dtype),
    }
    weight = torch.randn(batch_size, width, value_heads, dim, generator=gen)
    weight[:, :PROMPT_LEN] = 0
    weight[batch["attention_mask"] == 0] = 0
    return {k: v.to(device) for k, v in tensors.items()}, weight.to(device)


def _rule_run(rule, layout, inputs, weight, continuation):
    leaves = {k: v.detach().clone().requires_grad_(True) for k, v in inputs.items()}
    packed = [layout.pack(leaves[k]).unsqueeze(0) for k in ("q", "k", "v", "g", "beta")]
    out = packed_gated_delta_rule(
        rule,
        *packed,
        cu_seqlens=layout.cu_seqlens.to(torch.int32),
        continuation=continuation,
        use_qk_l2norm_in_kernel=True,
    )
    rows = _unpack(layout, out[0])
    (rows.float() * weight).sum().backward()
    return rows.detach(), {k: v.grad.detach() for k, v in leaves.items()}


def _assert_handoff_matches(got, got_grads, want, want_grads, groups, shared, valid, bound):
    torch_assert_close(got[valid], want[valid], rtol=0, atol=0, msg="output vs the unshared replay")
    continuation_rows = [row for rows in groups if len(rows) > 1 for row in rows[1:]]
    for key, grad in want_grads.items():
        expected = _prefix_grad_expectation(grad, groups, shared)
        error = _relative_error(got_grads[key][valid], expected[valid])
        assert error <= bound, f"d{key} relative error {error:.3g} > {bound:g}"
        # A continuation row's copy of the prefix is never read; its gradient lands on the root.
        assert got_grads[key][continuation_rows, :SHARED].abs().max() == 0, f"d{key} reached a non-root prefix"


@require_torch_gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
def test_real_fla_state_handoff_matches_an_unshared_replay(dtype):
    _require_gdn_kernels()
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    device = torch.device("cuda")
    batch, _, groups, shared = _batch()
    on, off = _layouts(batch, groups, shared, device)
    inputs, weight = _rule_inputs(batch, groups, dtype, device)
    valid = batch["attention_mask"].bool().to(device)
    plan = gated_delta_continuation(on, KERNEL, device)
    got, got_grads = _rule_run(chunk_gated_delta_rule, on, inputs, weight, plan)
    want, want_grads = _rule_run(chunk_gated_delta_rule, off, inputs, weight, None)
    _assert_handoff_matches(got, got_grads, want, want_grads, groups, shared, valid, KERNEL_REL[dtype])

    # Negative control: every continuation from a zero state.
    restarted, _ = _rule_run(chunk_gated_delta_rule, on, inputs, weight, None)
    error = _relative_error(restarted[valid], want[valid])
    assert error > KERNEL_NEGATIVE_REL_MIN, f"a zero initial state still matched the replay ({error:.3g})"


@require_torch_gpu
def test_real_causal_conv1d_carry_matches_an_unshared_replay():
    _require_gdn_kernels()
    from causal_conv1d import causal_conv1d_fn

    device = torch.device("cuda")
    batch, _, groups, shared = _batch()
    on, off = _layouts(batch, groups, shared, device)
    gen = torch.Generator().manual_seed(5)
    batch_size, width = batch["input_ids"].shape
    channels = 3 * 128
    x = _copy_prefixes(torch.randn(batch_size, width, channels, generator=gen), groups).to(device, torch.bfloat16)
    conv_weight = (torch.randn(channels, KERNEL, generator=gen) * 0.5).to(device, torch.bfloat16)
    out_weight = torch.randn(batch_size, width, channels, generator=gen)
    out_weight[:, :PROMPT_LEN] = 0
    out_weight = out_weight.to(device)
    valid = batch["attention_mask"].bool().to(device)

    def run(layout, continuation):
        leaf = x.detach().clone().requires_grad_(True)
        w = conv_weight.detach().clone().requires_grad_(True)
        # Channel-last [1, C, T], as the models pass it; causal-conv1d takes seq_idx only then.
        packed = layout.pack(leaf).unsqueeze(0).transpose(1, 2)
        out = packed_causal_convolution(
            causal_conv1d_fn,
            packed,
            weight=w,
            bias=None,
            activation="silu",
            cu_seqlens=layout.cu_seqlens.to(torch.int32),
            continuation=continuation,
        )
        rows = _unpack(layout, out[0].transpose(0, 1))
        (rows.float() * out_weight).sum().backward()
        return rows.detach(), {"x": leaf.grad.detach(), "weight": w.grad.detach()}

    got, got_grads = run(on, gated_delta_continuation(on, KERNEL, device))
    want, want_grads = run(off, None)
    torch_assert_close(got[valid], want[valid], rtol=0, atol=0, msg="output vs the unshared replay")
    error = _relative_error(got_grads["x"][valid], _prefix_grad_expectation(want_grads["x"], groups, shared)[valid])
    assert error <= KERNEL_REL[torch.bfloat16], f"dx relative error {error:.3g}"
    error = _relative_error(got_grads["weight"], want_grads["weight"])
    assert error <= KERNEL_REL[torch.bfloat16], f"dweight relative error {error:.3g}"

    # Negative control: every continuation from an empty conv window.
    restarted, _ = run(on, None)
    error = _relative_error(restarted[valid], want[valid])
    assert error > KERNEL_NEGATIVE_REL_MIN, f"an empty conv window still matched the replay ({error:.3g})"


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def _hf_config(name):
    config_name, _, extra = HF_MODELS[name]
    configuration = importlib.import_module(f"transformers.models.{name}.configuration_{name}")
    return getattr(configuration, config_name)(**_HF_CONFIG, **extra)


def _hf_model(name, implementation, device, sp_group):
    from arctic_platform.model.implementations.gpu.sp.gated_delta_net import apply_gated_delta_net_prefix_continuation
    from arctic_platform.model.implementations.gpu.sp.transformers import (
        configure_transformers_sequence_parallel_model,
    )

    modeling = importlib.import_module(f"transformers.models.{name}.modeling_{name}")
    config = _hf_config(name)
    config._attn_implementation = implementation
    set_seed(0)
    model = getattr(modeling, HF_MODELS[name][1])(config).to(device=device, dtype=torch.bfloat16).train()
    assert model.config._attn_implementation == implementation
    if sp_group is None:
        adapted = apply_gated_delta_net_prefix_continuation(model)
    else:
        adapted = configure_transformers_sequence_parallel_model(model, sp_group, fp32_beta=False)
    assert adapted == LAYER_TYPES.count("linear_attention"), adapted
    return model


def _custom_model(implementation, device, sp_group):
    from arctic_platform.model.implementations.moe.layers.lm_head import inject_prime_lm_head
    from arctic_platform.model.implementations.moe.layers.moe import MoE
    from arctic_platform.model.implementations.qwen35.models.qwen3_5_moe import modeling_qwen3_5_moe as qm
    from arctic_platform.model.implementations.qwen35.models.qwen3_5_moe.configuration_qwen3_5_moe import (
        Qwen3_5MoeConfig,
    )

    config = Qwen3_5MoeConfig(
        **{k: v for k, v in _HF_CONFIG.items() if k not in ("intermediate_size", "initializer_range")},
        **{k: v for k, v in _MOE.items() if k != "experts_implementation"},
        pad_token_id=0,
    )
    config._attn_implementation = implementation
    set_seed(0)
    model = qm.Qwen3_5MoeForCausalLM(config)
    with torch.no_grad():
        # Experts are allocated with torch.empty and initialized by the checkpoint loader.
        for parameter in model.parameters():
            if parameter.dim() >= 2:
                parameter.normal_(0.0, INIT_STD)
    inject_prime_lm_head(model)
    for module in model.modules():
        if isinstance(module, MoE):
            module.ep_comm_backend = "local"
    model = model.to(device=device, dtype=torch.bfloat16).train()
    for module in model.modules():
        if isinstance(module, qm.Qwen3_5MoeGatedDeltaNet):
            assert prefix_continuation_kernel_blocker(module._causal_conv1d_fn, module._chunk_gated_delta_rule) is None
    if sp_group is not None:
        import torch.distributed as dist

        from arctic_platform.model.implementations.qwen35.sequence_parallel import apply_sequence_parallelism

        apply_sequence_parallelism(model, dist.get_world_size(sp_group), sp_group)
    return model


def _model(name, implementation, device, sp_group=None):
    if name == CUSTOM:
        return _custom_model(implementation, device, sp_group)
    return _hf_model(name, implementation, device, sp_group)


def _logits(model, input_ids, position_ids):
    out = model(input_ids=input_ids, position_ids=position_ids)
    return out["logits"] if isinstance(out, dict) else out.logits


def _response_logprobs(logits_rows, batch, scored):
    logprobs = torch.log_softmax(logits_rows[:, :-1].float(), dim=-1)
    ids = batch["input_ids"].to(logits_rows.device)
    logprobs = logprobs.gather(-1, ids[:, 1:, None]).squeeze(-1)
    return logprobs[scored[:, 1:].bool().to(logits_rows.device)]


def _grads(model, sp_group=None):
    grads = {}
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        grad = parameter.grad.detach().float().clone()
        if sp_group is not None:
            import torch.distributed as dist

            dist.all_reduce(grad, group=sp_group)
        grads[name] = grad
    return grads


def _run_rows(model, batch, scored, device):
    """Each row on its own: the reference."""
    model.zero_grad(set_to_none=True)
    width = batch["input_ids"].shape[1]
    rows = []
    for row in range(batch["input_ids"].shape[0]):
        length = int(batch["attention_mask"][row].sum())
        ids = batch["input_ids"][row : row + 1, :length].to(device)
        positions = batch["position_ids"][row : row + 1, :length].to(device)
        out = _logits(model, ids, positions)[0]
        rows.append(torch.cat([out, out.new_zeros(width - length, out.shape[-1])]))
    logprobs = _response_logprobs(torch.stack(rows), batch, scored)
    (-logprobs.mean()).backward()
    return logprobs.detach(), _grads(model)


def _run_layout(model, batch, scored, layout, device, sp_group=None):
    """Forward, token-mean NLL and backward inside one ``using_layout``; under SP each rank feeds its window."""
    packed = pack_with_layout({k: v.to(device) for k, v in {**batch, "loss_mask": scored}.items()}, layout)
    ids, positions = packed["input_ids"].to(device), packed["position_ids"].to(device)
    world = 1
    if sp_group is not None:
        import torch.distributed as dist

        world, rank = dist.get_world_size(sp_group), dist.get_rank(sp_group)
        window = slice(rank * layout.num_tokens // world, (rank + 1) * layout.num_tokens // world)
        ids, positions = ids[:, window], positions[:, window]
    model.zero_grad(set_to_none=True)
    with using_layout(model, layout):
        logits = _logits(model, ids, positions)
        if world > 1:
            from torch.distributed.nn.functional import all_gather

            logits = torch.cat(all_gather(logits.contiguous(), group=sp_group), dim=1)
        logprobs = _response_logprobs(layout.unpack(logits), batch, scored)
        # Every rank computes the same loss; all_gather's backward sums the ranks' gradients.
        (-logprobs.mean() / world).backward()
    return logprobs.detach(), _grads(model, sp_group)


def _assert_runs_match(got, want, what):
    torch_assert_close(got[0], want[0], rtol=0, atol=LOGPROB_ATOL, msg=f"{what}: logprobs")
    assert got[1].keys() == want[1].keys(), f"{what}: parameters with gradients differ"
    errors = {name: _relative_error(got[1][name], grad) for name, grad in want[1].items()}
    worst = max(errors, key=errors.get)
    assert errors[worst] <= GRAD_PARAM_REL, f"{what}: {worst} gradient relative error {errors[worst]:.3g}"


def _assert_diverges(negative, share_off, what):
    gap = float((negative[0] - share_off[0]).abs().max())
    assert gap > NEGATIVE_LOGPROB_MIN, f"{what}: the run without continuation still matched (max |dlogprob| {gap:.3g})"


@contextlib.contextmanager
def _no_continuation():
    """Continuations start from a zero state and an empty conv window, as if each were its own row."""
    saved = gated_delta_net.gated_delta_continuation
    gated_delta_net.gated_delta_continuation = lambda layout, kernel_size, device: None
    try:
        yield
    finally:
        gated_delta_net.gated_delta_continuation = saved


@require_torch_gpu
@pytest.mark.parametrize("name", ["qwen3_5", "qwen3_next", CUSTOM])
def test_real_kernel_gated_delta_model_matches_share_off_and_rows(name):
    _require_gdn_kernels()
    implementation = _attention(name)
    device = torch.device("cuda")
    batch, scored, groups, shared = _batch()
    on, off = _layouts(batch, groups, shared, device, ROUTER_REPLAY[name])
    model = _model(name, implementation, device)
    rows = _run_rows(model, batch, scored, device)
    share_off = _run_layout(model, batch, scored, off, device)
    share_on = _run_layout(model, batch, scored, on, device)
    with _no_continuation():
        negative = _run_layout(model, batch, scored, on, device)
    _assert_runs_match(share_off, rows, "share-off vs rows")
    _assert_runs_match(share_on, share_off, "share-on vs share-off")
    _assert_diverges(negative, share_off, "share-on without continuation")


def _sp2_worker(rank, port, name, implementation):
    os.environ.update(
        MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2"
    )
    torch.cuda.set_device(rank)
    import deepspeed
    import torch.distributed as dist

    deepspeed.init_distributed(dist_backend="nccl")
    try:
        device = torch.device("cuda", rank)
        batch, scored, groups, shared = _batch()
        on, off = _layouts(batch, groups, shared, device, ROUTER_REPLAY[name])
        # SP=1 first: Ulysses replaces the attention registry entries for the rest of the process.
        reference = _model(name, implementation, device)
        want_off = _run_layout(reference, batch, scored, off, device)
        want_on = _run_layout(reference, batch, scored, on, device)
        weights = {k: v.detach().clone() for k, v in reference.state_dict().items()}
        del reference

        if name == CUSTOM:
            sp_group = dist.group.WORLD
        else:
            from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

            from arctic_platform.common.packing import layout as layout_module
            from arctic_platform.model.parallel.groups import register_hf_ulysses

            sp_group = register_hf_ulysses(
                SimpleNamespace(config=_hf_config(name)),
                core_attn_implementation=implementation,
                sp_size=2,
                micro_batch_size=1,
            ).sp_group
            entry = ALL_ATTENTION_FUNCTIONS[implementation]
            ulysses = layout_module._ulysses_attention(entry)
            assert ulysses is not None, f"{implementation} is not DeepSpeed's uattn_wrapper after register_hf_ulysses"
            core = ulysses.attn
        model = _model(name, implementation, device, sp_group)
        state = model.state_dict()
        assert state.keys() == weights.keys() and all(torch.equal(weights[k], state[k]) for k in weights)

        share_off = _run_layout(model, batch, scored, off, device, sp_group)
        share_on = _run_layout(model, batch, scored, on, device, sp_group)
        with _no_continuation():
            negative = _run_layout(model, batch, scored, on, device, sp_group)
        if name != CUSTOM:
            assert ALL_ATTENTION_FUNCTIONS[implementation] is entry and ulysses.attn is core
        _assert_runs_match(share_off, want_off, f"rank {rank} SP=2 share-off vs SP=1")
        _assert_runs_match(share_on, want_on, f"rank {rank} SP=2 share-on vs SP=1")
        _assert_runs_match(share_on, share_off, f"rank {rank} SP=2 share-on vs share-off")
        _assert_diverges(negative, share_off, f"rank {rank} SP=2 share-on without continuation")
    finally:
        dist.destroy_process_group()


@require_torch_multi_gpu
@pytest.mark.parametrize("name", ["qwen3_5", CUSTOM])
def test_real_kernel_gated_delta_model_under_sp2_matches_sp1(name):
    _require_gdn_kernels()
    if not _installed("deepspeed"):
        pytest.skip("deepspeed is not installed")
    implementation = _attention(name)
    port = reserve_free_port(get_unique_port_number() + 1)
    torch.multiprocessing.spawn(_sp2_worker, args=(port, name, implementation), nprocs=2, join=True)
