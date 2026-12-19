import functools
from dataclasses import dataclass
from typing import Any
from typing import Optional
from typing import Union

import torch
import torch.nn.functional as F
from torch import Tensor
from torch import nn
from transformers.cache_utils import Cache
from transformers.configuration_utils import PretrainedConfig
from transformers.generation import GenerationMixin
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import MoeModelOutputWithPast
from transformers.modeling_rope_utils import dynamic_rope_update
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs
from transformers.utils import logging

from arctic_platform.common.packing.layout import PREFIX_ALIGNMENT_ATTR
from arctic_platform.common.packing.layout import PREFIX_CONTINUATION_ATTR
from arctic_platform.common.packing.layout import PackedLayout
from arctic_platform.common.packing.layout import dense_causal_attention
from arctic_platform.common.packing.layout import get_sharing_layout
from arctic_platform.common.packing.layout import get_stashed_layout
from arctic_platform.common.packing.layout import layout_for_own_positions
from arctic_platform.common.packing.layout import prefix_varlen_args
from arctic_platform.common.packing.layout import register_native_prefix_attention
from arctic_platform.common.packing.layout import register_prefix_sharing_model
from arctic_platform.common.packing.layout import require_dense_attention_layout
from arctic_platform.common.packing.layout import require_stash_inside_context
from arctic_platform.common.packing.mrope import IMAGE_TOKEN_TYPE
from arctic_platform.common.packing.mrope import VIDEO_TOKEN_TYPE
from arctic_platform.common.packing.mrope import mrope_position_ids
from arctic_platform.model.implementations.debug.determinism import flash_attention_determinism_must_comply
from arctic_platform.model.implementations.debug.determinism import resolve_flash_attention_determinism
from arctic_platform.model.implementations.fp8 import fp8_weight_block_size
from arctic_platform.model.implementations.fp8 import make_linear
from arctic_platform.model.implementations.gpu.action_masks import slice_action_masks_for_logits_to_keep
from arctic_platform.model.implementations.gpu.lm_head import inherit_lm_head_target_validation
from arctic_platform.model.implementations.gpu.lm_head import slice_temperature_for_logits_to_keep
from arctic_platform.model.implementations.gpu.sp.gated_delta_net import GATED_DELTA_CHUNK_SIZE
from arctic_platform.model.implementations.gpu.sp.gated_delta_net import gated_delta_net_prefix_continuation_blocker
from arctic_platform.model.implementations.gpu.sp.gated_delta_net import head_parallel_gated_delta_net
from arctic_platform.model.implementations.gpu.sp.gated_delta_net import repeat_query_key_for_value_heads
from arctic_platform.model.implementations.gpu.vllm_rounding import FusedAddRMSNorm as _FusedAddRMSNorm
from arctic_platform.model.implementations.gpu.vllm_rounding import rms_norm_gated_fp32
from arctic_platform.model.implementations.gpu.vllm_rounding import rope_rotary_slice_fp32 as _rope_rotary_slice_fp32
from arctic_platform.model.implementations.moe.layers.lm_head import PrimeLmOutput
from arctic_platform.model.implementations.moe.layers.moe import FeedForward
from arctic_platform.model.implementations.moe.layers.moe import MoE
from arctic_platform.model.implementations.moe.layers.moe import MoEArgs
from arctic_platform.model.implementations.moe.vlm import DummyVisionForwardMixin
from arctic_platform.model.implementations.moe.vlm import keep_text_varlen_kwargs_out_of

from ..base import PreTrainedModelPrimeRL
from ..layers.rotary_emb import RotaryEmbedding
from ..layers.rotary_emb import RotaryEmbeddingConfig
from ..layers.rotary_emb import apply_rotary_pos_emb
from .configuration_qwen3_5_moe import Qwen3_5MoeConfig
from .converting_qwen3_5_moe import convert_hf_layer_to_tt
from .converting_qwen3_5_moe import convert_hf_to_tt_moe
from .converting_qwen3_5_moe import convert_tt_layer_to_hf
from .converting_qwen3_5_moe import convert_tt_to_hf_moe

# Optional VLM vision encoder. Text-only loading must work even when the
# composite VLM vision class is not present in the installed transformers.
try:
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeVisionModel
except Exception:  # pragma: no cover - depends on installed transformers build
    Qwen3_5MoeVisionModel = None  # type: ignore

# Flash attention v3 (flash-attn-3 / flash_attn_interface, Hopper).
try:
    from flash_attn_interface import flash_attn_varlen_func as flash_attn_3_varlen_func
except ImportError:
    flash_attn_3_varlen_func = None  # type: ignore

# Flash attention v4 (flash-attn-4 / flash_attn.cute, Blackwell). Different varlen
# signature than v3 (qv is the 4th positional arg) -> called by keyword below.
try:
    from flash_attn.cute import flash_attn_varlen_func as flash_attn_4_varlen_func
# Some flash_attn builds raise AttributeError, not ImportError, while importing ``flash_attn.cute``.
except (ImportError, AttributeError):
    flash_attn_4_varlen_func = None  # type: ignore

# Flash linear attention imports (for GatedDeltaNet fast path)
try:
    from causal_conv1d import causal_conv1d_fn
except ImportError:
    causal_conv1d_fn = None  # type: ignore

try:
    from fla.modules import FusedRMSNormGated
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
except ImportError:
    chunk_gated_delta_rule = None  # type: ignore
    FusedRMSNormGated = None  # type: ignore

logger = logging.get_logger(__name__)


# ---------------------------------------------------------------------------
# RMSNorm variants
# ---------------------------------------------------------------------------


class Qwen3_5MoeRMSNorm(nn.Module):
    """RMSNorm with (1+weight) parameterization. Weight initialized to zeros.

    Called with one tensor, it normalizes that tensor and returns the result. Called with ``residual``, it adds
    the residual in fp32, normalizes the fp32 sum (see :class:`_FusedAddRMSNorm`) and returns
    ``(normalized, residual_out)``, where ``residual_out`` is the sum in the input dtype.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            output = self._norm(x.float())
            output = output * (1.0 + self.weight.float())
            return output.type_as(x)
        return _FusedAddRMSNorm.apply(x, residual, self.weight, self.eps)


class Qwen3_5MoeRMSNormGated(nn.Module):
    """RMSNorm with SiLU gating for GatedDeltaNet output."""

    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states, gate=None):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = self.weight * hidden_states.to(input_dtype)
        hidden_states = hidden_states * F.silu(gate.to(torch.float32))
        return hidden_states.to(input_dtype)


# ---------------------------------------------------------------------------
# GatedDeltaNet linear attention
# ---------------------------------------------------------------------------


def l2norm(x: torch.FloatTensor, dim: int = -1, eps: float = 1e-6):
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def torch_chunk_gated_delta_rule(
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    cu_seqlens=None,
):
    """Pure-PyTorch fallback for chunk_gated_delta_rule."""
    if cu_seqlens is not None:
        if output_final_state:
            raise NotImplementedError("torch_chunk_gated_delta_rule does not support output_final_state with cu_seqlens")
        cu = cu_seqlens.tolist()
        outputs = []
        for start, stop in zip(cu[:-1], cu[1:], strict=True):
            if start == stop:
                continue
            seg_out, _ = torch_chunk_gated_delta_rule(
                query[:, start:stop],
                key[:, start:stop],
                value[:, start:stop],
                g[:, start:stop],
                beta[:, start:stop],
                chunk_size=chunk_size,
                initial_state=initial_state,
                output_final_state=False,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )
            outputs.append(seg_out)
        if not outputs:
            return query.new_empty(query.shape[:-1] + (value.shape[-1],)), None
        return torch.cat(outputs, dim=1), None

    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)

    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim).to(value)
        if initial_state is None
        else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)

    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = (q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]).masked_fill_(mask, 0)
        v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1])
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


class Qwen3_5MoeGatedDeltaNet(nn.Module):
    """GatedDeltaNet linear attention with Conv1d, beta/gamma gates, and chunk delta rule."""

    def __init__(self, config: Qwen3_5MoeConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads

        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.activation = config.hidden_act
        self.layer_norm_epsilon = config.rms_norm_eps

        # QKV convolution (depthwise)
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
        )

        # Time step projection
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        A = torch.empty(self.num_v_heads).uniform_(0, 16)
        self.A_log = nn.Parameter(torch.log(A))

        # Gated RMSNorm on output (per-head)
        if FusedRMSNormGated is not None:
            self.norm = FusedRMSNormGated(self.head_v_dim, eps=self.layer_norm_epsilon)
        else:
            self.norm = Qwen3_5MoeRMSNormGated(self.head_v_dim, eps=self.layer_norm_epsilon)

        # Block-FP8 checkpoints quantize these three projections; in_proj_a/b stay BF16.
        fp8_block_size = getattr(config, "fp8_block_size", None)
        self.out_proj = make_linear(self.value_dim, self.hidden_size, fp8_block_size=fp8_block_size)

        # Input projections
        self.in_proj_qkv = make_linear(
            self.hidden_size, self.key_dim * 2 + self.value_dim, fp8_block_size=fp8_block_size
        )
        self.in_proj_z = make_linear(self.hidden_size, self.value_dim, fp8_block_size=fp8_block_size)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.fp32_parity = config.fp32_parity

        # Select best available kernel
        self._causal_conv1d_fn = causal_conv1d_fn
        self._chunk_gated_delta_rule = chunk_gated_delta_rule or torch_chunk_gated_delta_rule
        setattr(self, PREFIX_CONTINUATION_ATTR, self._prefix_continuation_blocker)
        setattr(self, PREFIX_ALIGNMENT_ATTR, (GATED_DELTA_CHUNK_SIZE, int(self.conv_kernel_size) - 1))

    def _prefix_continuation_blocker(self, layout: PackedLayout | None) -> str | None:
        return gated_delta_net_prefix_continuation_blocker(
            layout, self.conv_kernel_size, self._causal_conv1d_fn, self._chunk_gated_delta_rule
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.LongTensor | None = None,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape

        mixed_qkv = self.in_proj_qkv(hidden_states)
        z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)
        query, key, value = torch.split(
            mixed_qkv,
            [self.key_dim, self.key_dim, self.value_dim],
            dim=-1,
        )
        query = query.reshape(batch_size, seq_len, self.num_k_heads, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, self.num_k_heads, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, self.num_v_heads, self.head_v_dim)

        # A sharing layout is the packed call's boundaries (global under SP), and its continuations resume their
        # root's conv inputs and recurrent state. An unshared layout keeps the usual path, with the cu_seqlens
        # the text forward passes.
        layout = get_sharing_layout(self)
        if layout is None:
            require_stash_inside_context(type(self).__name__, get_stashed_layout(self))
        cp_group = getattr(self, "cp_group", None)
        if cp_group is not None or layout is not None:
            global_cu_seqlens = None if layout is not None else getattr(self, "_dss_sp_global_cu_seqlens", None)
            if layout is None and not torch.is_tensor(global_cu_seqlens):
                raise RuntimeError("head-parallel GatedDeltaNet requires global packed cu_seqlens")
            core_attn_out, _ = head_parallel_gated_delta_net(
                self._causal_conv1d_fn,
                self._chunk_gated_delta_rule,
                query,
                key,
                value,
                b,
                a,
                convolution_weight=self.conv1d.weight.squeeze(1),
                convolution_bias=self.conv1d.bias,
                convolution_activation=self.activation,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                process_group=cp_group,
                global_cu_seqlens=global_cu_seqlens,
                num_key_heads=self.num_k_heads,
                num_value_heads=self.num_v_heads,
                fp32_beta=self.fp32_parity,
                layout=layout,
                initial_state=None,
                output_final_state=False,
                use_qk_l2norm_in_kernel=True,
            )
        else:
            mixed_qkv = mixed_qkv.transpose(1, 2)
            if self._causal_conv1d_fn is not None and mixed_qkv.is_cuda:
                seq_idx = None
                if cu_seqlens is not None:
                    seg_lens = cu_seqlens[1:] - cu_seqlens[:-1]
                    seq_idx = torch.repeat_interleave(
                        torch.arange(seg_lens.numel(), dtype=torch.int32, device=hidden_states.device),
                        seg_lens,
                    ).unsqueeze(0)
                mixed_qkv = self._causal_conv1d_fn(
                    x=mixed_qkv,
                    weight=self.conv1d.weight.squeeze(1),
                    bias=self.conv1d.bias,
                    activation=self.activation,
                    seq_idx=seq_idx,
                )
            elif cu_seqlens is not None:
                cu = cu_seqlens.tolist()
                conv_outs = []
                for start, stop in zip(cu[:-1], cu[1:], strict=True):
                    if start == stop:
                        continue
                    conv_outs.append(self.conv1d(mixed_qkv[:, :, start:stop])[:, :, : stop - start])
                mixed_qkv = F.silu(torch.cat(conv_outs, dim=-1))
            else:
                mixed_qkv = F.silu(self.conv1d(mixed_qkv)[:, :, :seq_len])
            mixed_qkv = mixed_qkv.transpose(1, 2)
            query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
            query = query.reshape(batch_size, seq_len, self.num_k_heads, self.head_k_dim)
            key = key.reshape(batch_size, seq_len, self.num_k_heads, self.head_k_dim)
            value = value.reshape(batch_size, seq_len, self.num_v_heads, self.head_v_dim)
            # vLLM evaluates the beta gate as a sigmoid of fp32 ``b`` and keeps it in fp32; a sigmoid of
            # low-precision ``b`` would round the gate before the kernel reads it.
            beta = b.float().sigmoid() if self.fp32_parity else b.sigmoid()
            g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
            gated_delta_rule = self._chunk_gated_delta_rule
            if not mixed_qkv.is_cuda and gated_delta_rule is chunk_gated_delta_rule:
                gated_delta_rule = torch_chunk_gated_delta_rule
            query, key = repeat_query_key_for_value_heads(
                query, key, self.num_k_heads, self.num_v_heads, gated_delta_rule
            )
            core_attn_out, _ = gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=None,
                output_final_state=False,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=cu_seqlens,
            )

        # Gated RMSNorm
        core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
        z = z.reshape(-1, self.head_v_dim)
        if not core_attn_out.is_cuda and FusedRMSNormGated is not None and isinstance(self.norm, FusedRMSNormGated):
            core_attn_out = rms_norm_gated_fp32(
                core_attn_out, z, self.norm.weight, self.layer_norm_epsilon, "silu"
            )
        else:
            core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)

        return self.out_proj(core_attn_out)


# ---------------------------------------------------------------------------
# Gated softmax attention (for full_attention layers)
# ---------------------------------------------------------------------------


@dataclass
class Qwen3_5MoeGatedAttentionConfig:
    hidden_size: int
    head_dim: int
    num_attention_heads: int
    num_key_value_heads: int
    rms_norm_eps: float
    attention_bias: bool = False
    attention_dropout: float = 0.0
    fp32_parity: bool = True
    fp8_block_size: int | None = None


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


class Qwen3_5MoeGatedAttentionBase(nn.Module):
    """Base class for gated softmax attention (Q projects 2x: query + gate)."""

    def __init__(self, config: Qwen3_5MoeGatedAttentionConfig):
        super().__init__()
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.fp32_parity = config.fp32_parity
        self.attention_dropout = config.attention_dropout

        # Q projects 2x: query + gate
        linear = functools.partial(make_linear, bias=config.attention_bias, fp8_block_size=config.fp8_block_size)
        self.q_proj = linear(config.hidden_size, self.num_heads * self.head_dim * 2)
        self.k_proj = linear(config.hidden_size, self.num_key_value_heads * self.head_dim)
        self.v_proj = linear(config.hidden_size, self.num_key_value_heads * self.head_dim)
        self.o_proj = linear(self.num_heads * self.head_dim, config.hidden_size)

        # QK normalization with (1+weight) parameterization
        self.q_norm = Qwen3_5MoeRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3_5MoeRMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def _rotate(
        self, query_states: torch.Tensor, key_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the partial rotary embedding to ``[batch, heads, seq, head_dim]`` queries and keys."""
        if self.fp32_parity:
            return _rope_rotary_slice_fp32(query_states, cos, sin), _rope_rotary_slice_fp32(key_states, cos, sin)
        return apply_rotary_pos_emb(query_states, key_states, cos, sin)

    def output_proj(
        self,
        attn_output: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor:
        input_shape = gate.shape[:-1]
        if attn_output.dim() == 4:
            attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.contiguous().view(*input_shape, -1)
        attn_output = attn_output * torch.sigmoid(gate)
        return self.o_proj(attn_output)


class Qwen3_5MoeGatedSDPAAttention(Qwen3_5MoeGatedAttentionBase):
    """Gated softmax attention using PyTorch's scaled_dot_product_attention."""

    def attn_projections(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states, gate = torch.chunk(
            self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
        )
        gate = gate.reshape(*input_shape, -1)

        query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = self._rotate(query_states, key_states, cos, sin)

        return query_states, key_states, value_states, gate

    def _attention_core(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        cu_seqlens: torch.LongTensor | None = None,
    ) -> torch.Tensor:
        key_states = _repeat_kv(key_states, self.num_key_value_groups)
        value_states = _repeat_kv(value_states, self.num_key_value_groups)
        layout = get_stashed_layout(self)
        describes_call = (
            layout is not None
            and layout.num_segments > 1
            and query_states.shape[0] == 1
            and query_states.shape[2] == layout.num_tokens
        )
        if cu_seqlens is not None and cu_seqlens.numel() > 2 and not describes_call:
            # Boundaries read from the call's own positions (no stash describes it): one causal mask per segment.
            require_dense_attention_layout(type(self).__name__, layout)
            seq_len = query_states.shape[2]
            seg_lens = (cu_seqlens[1:] - cu_seqlens[:-1]).to(device=query_states.device)
            doc_ids = torch.repeat_interleave(
                torch.arange(seg_lens.numel(), device=query_states.device),
                seg_lens,
            )
            q_pos = torch.arange(seq_len, device=query_states.device)
            attn_mask = (doc_ids[:, None] == doc_ids[None, :]) & (q_pos[:, None] >= q_pos[None, :])
            return F.scaled_dot_product_attention(
                query_states,
                key_states,
                value_states,
                attn_mask=attn_mask[None, None, :, :],
                is_causal=False,
                scale=self.scaling,
            )
        return dense_causal_attention(
            type(self).__name__,
            query_states,
            key_states,
            value_states,
            layout,
            scale=self.scaling,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        cu_seqlens: torch.LongTensor | None = None,
        max_seqlen: int | None = None,
    ) -> tuple[torch.Tensor, None]:
        query_states, key_states, value_states, gate = self.attn_projections(hidden_states, position_embeddings)
        attn_output = self._attention_core(query_states, key_states, value_states, cu_seqlens=cu_seqlens)
        return self.output_proj(attn_output, gate), None


@register_native_prefix_attention
class Qwen3_5MoeGatedFlashAttention(Qwen3_5MoeGatedAttentionBase):
    """Gated softmax attention using Flash Attention varlen functions (v3 Hopper / v4 Blackwell).

    Inside ``using_layout`` the segments come from the stashed layout; under sharing each continuation attends to
    its root's K/V too (``prefix_varlen_args``), on the whole packed call (after the Ulysses all-to-all under SP).
    """

    _funcs = {
        3: flash_attn_3_varlen_func,
        4: flash_attn_4_varlen_func,
    }

    def __init__(self, config: Qwen3_5MoeGatedAttentionConfig, flash_attn_version: int = 3):
        super().__init__(config)
        self._flash_attn_version = flash_attn_version
        self.func = self._funcs[flash_attn_version]
        if self.func is None:
            raise ImportError(
                f"flash-attn v{flash_attn_version} varlen entry point is not importable; "
                "install the matching flash-attn package (v3 -> flash_attn_interface, "
                "v4 -> flash_attn.cute)."
            )
        self._flash_attn_call = self.func
        # This direct kernel call must resolve the worker's determinism request at construction.
        self._deterministic = resolve_flash_attention_determinism(
            self.func,
            config.head_dim,
            f"flash_attention_{flash_attn_version}",
            must_comply=flash_attention_determinism_must_comply(),
        )

    def _compute_attention(self, q, k, v, cu_seqlens, max_seqlen, cu_seqlens_k=None, max_seqlen_k=None):
        # Keyword args work for all FA versions; positional differs (FA4 inserts `qv` at arg 4).
        # `deterministic` is passed only when it was asked for, so a job that did not ask calls the entry point
        # with the arguments it always did, and a build whose signature lacks the keyword is reached only by a
        # request that has already been checked against it.
        deterministic = {"deterministic": True} if self._deterministic else {}
        out = self._flash_attn_call(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens if cu_seqlens_k is None else cu_seqlens_k,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen if max_seqlen_k is None else max_seqlen_k,
            causal=True,
            **deterministic,
        )
        if isinstance(out, tuple):
            out = out[0]
        return out

    def _attention_core(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        cu_seqlens: torch.LongTensor | None = None,
        max_seqlen: int | None = None,
    ) -> torch.Tensor:
        key, value, cu_q, cu_k, max_q, max_k = prefix_varlen_args(
            key_states[0], value_states[0], cu_seqlens, max_seqlen, get_stashed_layout(self)
        )
        return self._compute_attention(query_states[0], key, value, cu_q, max_q, cu_k, max_k)

    def attn_projections(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states, gate = torch.chunk(
            self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
        )
        gate = gate.reshape(*input_shape, -1)

        query_states = self.q_norm(query_states.view(hidden_shape))
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape))
        value_states = self.v_proj(hidden_states).view(hidden_shape)

        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)
        cos, sin = position_embeddings
        query_states, key_states = self._rotate(query_states, key_states, cos, sin)
        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)

        return query_states, key_states, value_states, gate

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        cu_seqlens: torch.LongTensor | None = None,
        max_seqlen: int | None = None,
    ) -> tuple[torch.Tensor, None]:
        query_states, key_states, value_states, gate = self.attn_projections(hidden_states, position_embeddings)
        attn_output = self._attention_core(
            query_states,
            key_states,
            value_states,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
        )
        return self.output_proj(attn_output, gate), None


QWEN35MOE_ATTN_IMPL2CLASS = {
    "sdpa": Qwen3_5MoeGatedSDPAAttention,
    "flash_attention_3": functools.partial(Qwen3_5MoeGatedFlashAttention, flash_attn_version=3),
    # HF-style "flash_attention_4" -> FA4 (Blackwell) kernel; recognized by the
    # varlen/cu_seqlens plumbing (model_builder.py and the model forward) below.
    "flash_attention_4": functools.partial(Qwen3_5MoeGatedFlashAttention, flash_attn_version=4),
}


# ---------------------------------------------------------------------------
# Decoder layer
# ---------------------------------------------------------------------------


def _get_gated_attention(config: Qwen3_5MoeConfig) -> nn.Module:
    attn_config = Qwen3_5MoeGatedAttentionConfig(
        hidden_size=config.hidden_size,
        head_dim=config.head_dim,
        num_attention_heads=config.num_attention_heads,
        num_key_value_heads=config.num_key_value_heads,
        rms_norm_eps=config.rms_norm_eps,
        attention_bias=config.attention_bias,
        attention_dropout=config.attention_dropout,
        fp32_parity=config.fp32_parity,
        fp8_block_size=getattr(config, "fp8_block_size", None),
    )

    attn_impl = config._attn_implementation
    if attn_impl == "eager":
        attn_impl = "sdpa"

    if attn_impl not in QWEN35MOE_ATTN_IMPL2CLASS:
        supported = list(QWEN35MOE_ATTN_IMPL2CLASS.keys())
        raise ValueError(
            f"Qwen3.5-MoE attention does not support '{config._attn_implementation}'. "
            f"Supported implementations: {supported}."
        )

    return QWEN35MOE_ATTN_IMPL2CLASS[attn_impl](attn_config)


def _shared_expert_gate(
    hidden_states: torch.Tensor,
    gate: nn.Linear,
) -> torch.Tensor:
    """Compute the scalar shared-expert gate without BF16 GEMM-shape rounding.

    Sequence parallelism changes the token dimension of this ``D -> 1``
    projection. cuBLAS can select a different BF16 kernel for the sharded
    matrix, and a one-ULP gate change is amplified by later residual layers.
    Keeping the reduction and sigmoid in FP32 makes the token-local result
    stable without gathering sequence shards.
    """
    bias = gate.bias.float() if gate.bias is not None else None
    with torch.autocast(device_type=hidden_states.device.type, enabled=False):
        logits = F.linear(hidden_states.float(), gate.weight.float(), bias)
        return torch.sigmoid(logits).to(dtype=hidden_states.dtype)


class Qwen3_5MoeDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Qwen3_5MoeConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.layer_type = config.layer_types[layer_idx]

        # Token mixer: either GatedDeltaNet or gated softmax attention
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen3_5MoeGatedDeltaNet(config)
        elif self.layer_type == "full_attention":
            self.self_attn = _get_gated_attention(config)

        # MoE: routed experts via shared MoE class (no shared experts in MoE itself)
        moe_args = MoEArgs(
            num_experts=config.num_experts,
            num_shared_experts=0,
            score_func="softmax",
            route_norm=True,
            route_scale=1.0,
            score_before_experts=False,
            top_k=config.num_experts_per_tok,
            use_grouped_mm=config.use_grouped_mm,
            load_balance_coeff=config.load_balance_coeff,
            fp8_block_size=getattr(config, "fp8_block_size", None),
        )
        self.mlp = MoE(moe_args, dim=config.hidden_size, hidden_dim=config.moe_intermediate_size)

        # Separate gated shared expert
        self.shared_expert = FeedForward(
            dim=config.hidden_size,
            hidden_dim=config.shared_expert_intermediate_size,
            fp8_block_size=getattr(config, "fp8_block_size", None),
        )
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)

        # Layer norms with (1+weight) parameterization
        self.input_layernorm = Qwen3_5MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3_5MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.fp32_parity = config.fp32_parity

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        cu_seqlens: torch.LongTensor | None = None,
        max_seqlen: int | None = None,
        routed_experts: Optional[torch.LongTensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return ``(branch_output, residual)``.

        With ``fp32_parity`` each residual add is deferred into the next norm, which performs it in fp32 (see
        :class:`_FusedAddRMSNorm`). ``hidden_states`` is the previous layer's MLP output, or the embeddings for
        the first layer, which receives ``residual=None`` because there is nothing to add yet. The returned
        ``branch_output`` is this layer's MLP output, not yet added to the returned ``residual``; the next
        layer's input norm, or the model's final norm, adds them.

        Without ``fp32_parity`` the layer adds its residuals itself, in the input dtype, and returns
        ``(hidden_states, None)``, so the next norm takes its single-tensor path and a checkpointed layer
        boundary holds one tensor.
        """
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        hidden_states = self._token_mixer(hidden_states, position_embeddings, cu_seqlens, max_seqlen)

        # MLP: routed experts + gated shared expert
        if self.fp32_parity:
            hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        else:
            hidden_states = residual + hidden_states
            residual = hidden_states
            hidden_states = self.post_attention_layernorm(hidden_states)

        routed_output, shared_output = self._experts(hidden_states, routed_experts)
        if self.fp32_parity:
            return routed_output + shared_output, residual
        hidden_states = residual + routed_output + shared_output
        return hidden_states, None

    def _token_mixer(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        cu_seqlens: torch.LongTensor | None,
        max_seqlen: int | None,
    ) -> torch.Tensor:
        if self.layer_type == "linear_attention":
            hidden_states = self.linear_attn(hidden_states, cu_seqlens=cu_seqlens)
        elif self.layer_type == "full_attention":
            hidden_states, _ = self.self_attn(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
            )
        return hidden_states

    def _experts(
        self, hidden_states: torch.Tensor, routed_experts: Optional[torch.LongTensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the routed experts' output and the gated shared expert's output."""
        routed_output = self.mlp(hidden_states, routed_experts=routed_experts)

        bs, slen, dim = hidden_states.shape
        hidden_flat = hidden_states.view(-1, dim)
        shared_output = self.shared_expert(hidden_flat)
        shared_output = _shared_expert_gate(hidden_flat, self.shared_expert_gate) * shared_output
        return routed_output, shared_output.view(bs, slen, dim)


# ---------------------------------------------------------------------------
# Model classes
# ---------------------------------------------------------------------------


class Qwen3_5MoeRotaryEmbedding(RotaryEmbedding):
    """Rotary embedding supporting 2-D ``[B, S]`` text positions and 3-D ``[3, B, S]`` interleaved M-RoPE."""

    def __init__(self, config: RotaryEmbeddingConfig, device=None):
        super().__init__(config, device=device)
        rope_params = getattr(self.config, "rope_parameters", None) or getattr(self.config, "rope_scaling", None)
        if isinstance(rope_params, dict) and rope_params.get("mrope_section") is not None:
            self.mrope_section = list(rope_params["mrope_section"])
        else:
            self.mrope_section = [11, 11, 10]

    def _apply_interleaved_mrope(self, freqs: torch.Tensor) -> torch.Tensor:
        """Interleave ``[3, B, S, half_dim]`` T/H/W frequencies into ``[B, S, half_dim]``."""
        freqs_t = freqs[0].clone()
        for dim, offset in enumerate((1, 2), start=1):  # H, W
            length = self.mrope_section[dim] * 3
            idx = slice(offset, length, 3)
            freqs_t[..., idx] = freqs[dim, ..., idx]
        return freqs_t

    @torch.no_grad()
    @dynamic_rope_update  # power user: used with advanced RoPE types (e.g. dynamic rope)
    def forward(self, x, position_ids):
        if position_ids.ndim == 2:
            return super().forward(x, position_ids)
        if position_ids.ndim != 3 or position_ids.shape[0] != 3:
            raise ValueError(
                f"Qwen3_5MoeRotaryEmbedding expects [B, S] or [3, B, S] position_ids, got {tuple(position_ids.shape)}"
            )
        inv_freq_expanded = (
            self.inv_freq[None, None, :, None].float().expand(3, position_ids.shape[1], -1, 1).to(x.device)
        )
        position_ids_expanded = position_ids[:, :, None, :].float()

        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):  # Force float32
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(2, 3)
            freqs = self._apply_interleaved_mrope(freqs)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


def _create_rotary_emb(config: Qwen3_5MoeConfig) -> Qwen3_5MoeRotaryEmbedding:
    rope_params = getattr(config, "rope_parameters", None)
    if isinstance(rope_params, dict):
        rope_type = rope_params.get("rope_type", rope_params.get("type", "default"))
    elif hasattr(config, "rope_scaling") and isinstance(config.rope_scaling, dict):
        rope_type = config.rope_scaling.get("rope_type", config.rope_scaling.get("type", "default"))
    else:
        rope_type = "default"

    rotary_config = RotaryEmbeddingConfig(
        max_position_embeddings=config.max_position_embeddings,
        rope_type=rope_type,
        model_config=config,
    )
    return Qwen3_5MoeRotaryEmbedding(rotary_config)


def _split_position_ids(
    position_ids: torch.LongTensor,
) -> tuple[torch.LongTensor | None, torch.LongTensor]:
    """Return ``(text_position_ids, rotary_position_ids)`` from 2-D, 3-channel, or 4-channel ``position_ids``."""
    if position_ids.ndim == 2:
        return position_ids, position_ids
    if position_ids.ndim == 3 and position_ids.shape[0] == 4:
        return position_ids[0], position_ids[1:]
    if position_ids.ndim == 3 and position_ids.shape[0] == 3:
        return None, position_ids
    raise ValueError(
        f"position_ids must have shape [B, S], [3, B, S], or [4, B, S], got {tuple(position_ids.shape)}"
    )


def _cu_seqlens_from_text_positions(text_position_ids: torch.LongTensor) -> tuple[torch.Tensor, int]:
    """Compute varlen ``(cu_seqlens, max_seqlen)`` from 2-D text positions with row restarts at 0.

    Segment lengths come from boundary indices (where ``position_ids`` resets to 0), not position values, so an SP
    shard carrying global-offset positions still yields local ``cu_seqlens``.
    """
    flat_position_ids = text_position_ids.reshape(-1)
    is_segment_start = flat_position_ids == 0
    is_segment_start[0] = True
    start_indices = torch.nonzero(is_segment_start, as_tuple=False).flatten()
    total_length = flat_position_ids.shape[0]
    boundaries = torch.cat([start_indices, start_indices.new_tensor([total_length])])
    segment_lengths = (boundaries[1:] - boundaries[:-1]).to(torch.int32)
    max_seqlen = int(segment_lengths.max().item())
    cu_seqlens = torch.cat([segment_lengths.new_zeros(1), segment_lengths.cumsum(dim=0, dtype=torch.int32)])
    torch._dynamo.mark_dynamic(cu_seqlens, 0)
    return cu_seqlens, max_seqlen


class Qwen3_5MoePreTrainedModel(PreTrainedModelPrimeRL):
    config_class = Qwen3_5MoeConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Qwen3_5MoeDecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = False
    _supports_attention_backend = True
    _can_compile_fullgraph = False
    _can_record_outputs = {
        "hidden_states": Qwen3_5MoeDecoderLayer,
    }

    @classmethod
    def is_hf_state_dict(cls, state_dict: dict[str, Tensor]) -> bool:
        return any(
            "mlp.experts.1.up_proj" in name
            or "mlp.experts.gate_up_proj" in name
            or "mlp.shared_expert.gate_proj" in name
            for name in state_dict.keys()
        )

    @classmethod
    def is_prime_state_dict(cls, state_dict: dict[str, Tensor]) -> bool:
        return any("mlp.experts.w1" in name for name in state_dict.keys())

    @classmethod
    def convert_to_hf(cls, state_dict: dict[str, Tensor]) -> dict[str, Tensor]:
        convert_tt_to_hf_moe(state_dict)
        return state_dict

    @classmethod
    def convert_to_prime(cls, state_dict: dict[str, Tensor]) -> dict[str, Tensor]:
        convert_hf_to_tt_moe(state_dict)
        return state_dict

    @classmethod
    def convert_layer_to_hf(cls, state_dict: dict[str, Tensor], layer_idx: int) -> dict[str, Tensor]:
        convert_tt_layer_to_hf(state_dict, layer_idx)
        return state_dict

    @classmethod
    def convert_layer_to_prime(cls, state_dict: dict[str, Tensor], layer_idx: int) -> dict[str, Tensor]:
        convert_hf_layer_to_tt(state_dict, layer_idx)
        return state_dict


@register_prefix_sharing_model
class Qwen3_5MoeModel(Qwen3_5MoePreTrainedModel):
    def __init__(self, config: Qwen3_5MoeConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Qwen3_5MoeDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Qwen3_5MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = _create_rotary_emb(config)
        self.gradient_checkpointing = False

        self.post_init()

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        routed_experts: Optional[torch.LongTensor] = None,
    ) -> MoeModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if position_ids is None:
            batch_size, seq_len = inputs_embeds.shape[:2]
            position_ids = torch.arange(seq_len, device=inputs_embeds.device).unsqueeze(0).expand(batch_size, -1)

        text_position_ids, rotary_position_ids = _split_position_ids(position_ids)

        layout = get_sharing_layout(self)
        stashed = get_stashed_layout(self)
        if layout is None and text_position_ids is not None and inputs_embeds.shape[0] == 1:
            # An unshared stash whose positions are this call's: its segments hold for every attention implementation,
            # including SDPA, whose GatedDeltaNet layers would otherwise get no boundaries.
            layout = layout_for_own_positions(stashed, text_position_ids.reshape(-1))
        use_varlen = self.config._attn_implementation in ("flash_attention_2", "flash_attention_3", "flash_attention_4")
        if layout is not None:
            # Not position_ids == 0, which would glue a continuation onto the root before it. Under sharing the
            # mixers read the stash themselves; these only fill the decoder's arguments.
            cu_seqlens = layout.cu_seqlens.to(device=inputs_embeds.device, dtype=torch.int32)
            max_seqlen = layout.max_len_q
        elif use_varlen:
            require_stash_inside_context("Qwen3.5-MoE segment boundaries", stashed)
            if text_position_ids is None:
                raise ValueError(
                    "Varlen flash attention requires 2-D text position_ids ([B, S]) or 4-channel M-RoPE "
                    "position_ids ([4, B, S]) with channel 0 carrying per-row text positions; "
                    f"got {tuple(position_ids.shape)}"
                )
            cu_seqlens, max_seqlen = _cu_seqlens_from_text_positions(text_position_ids)
        elif (
            text_position_ids is not None
            and text_position_ids.shape[0] == 1
            and text_position_ids.shape[1] > 1
            and bool((text_position_ids[0, 1:] == 0).any())
        ):
            require_stash_inside_context("Qwen3.5-MoE segment boundaries", stashed)
            cu_seqlens, max_seqlen = _cu_seqlens_from_text_positions(text_position_ids)
        else:
            max_seqlen = None
            cu_seqlens = None

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, rotary_position_ids)

        # With fp32_parity the residual is threaded between layers so that every residual add, including the last
        # one, happens in fp32 inside a norm. Without it every layer returns a residual of None.
        residual = None
        for layer_idx, decoder_layer in enumerate(self.layers):
            routed_experts_layer = routed_experts[:, :, layer_idx, :] if routed_experts is not None else None
            hidden_states, residual = decoder_layer(
                hidden_states,
                residual,
                position_embeddings=position_embeddings,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                routed_experts=routed_experts_layer,
            )

        if residual is None:
            hidden_states = self.norm(hidden_states)
        else:
            hidden_states, _ = self.norm(hidden_states, residual)
        return MoeModelOutputWithPast(last_hidden_state=hidden_states)


# ---------------------------------------------------------------------------
# VLM composite model body
# ---------------------------------------------------------------------------


def _build_text_config(composite_config: PretrainedConfig) -> Qwen3_5MoeConfig:
    """Build custom PrimeRL text config from HF's composite VLM config."""
    text_dict = composite_config.text_config.to_dict()
    text_config = Qwen3_5MoeConfig(**text_dict)
    attn_impl = getattr(
        composite_config.text_config,
        "_attn_implementation",
        getattr(composite_config, "_attn_implementation", None),
    )
    if attn_impl is not None:
        text_config._attn_implementation = attn_impl
    return text_config


class _Qwen3_5MoeVLMModelBase(nn.Module):
    """Composite VLM body: HF vision encoder + custom PrimeRL text model."""

    def __init__(self, config: PretrainedConfig):
        super().__init__()
        if Qwen3_5MoeVisionModel is None:
            raise ImportError(
                "Qwen3_5MoeVisionModel is not available in the installed transformers build; "
                "the VLM path of the carved-out qwen35 package cannot be used."
            )
        self.config = config
        self.visual = Qwen3_5MoeVisionModel._from_config(config.vision_config)
        self.language_model = Qwen3_5MoeModel(_build_text_config(config))

    def get_input_embeddings(self):
        return self.language_model.embed_tokens

    def set_input_embeddings(self, value):
        self.language_model.embed_tokens = value

    def _scatter_media_embeds(
        self,
        inputs_embeds: torch.Tensor,
        input_ids: torch.LongTensor | None,
        pixel_values: torch.Tensor,
        grid_thw: torch.LongTensor | None,
        *,
        token_id: int,
        modality: str,
    ) -> torch.Tensor:
        if input_ids is None:
            raise ValueError(f"{modality} pixel values require input_ids to locate placeholder tokens")
        if grid_thw is None:
            raise ValueError(f"{modality} pixel values require {modality}_grid_thw")
        pixel_values = pixel_values.type(self.visual.dtype)
        vision_output = self.visual(pixel_values, grid_thw=grid_thw, return_dict=True)
        media_embeds = vision_output.pooler_output.to(inputs_embeds.device, inputs_embeds.dtype)

        media_mask = input_ids == token_id
        num_tokens = int(media_mask.sum().item())
        num_features = int(media_embeds.shape[0])
        if num_tokens != num_features:
            label = modality.capitalize()
            raise ValueError(
                f"{label} features and {modality} tokens do not match, "
                f"tokens: {num_tokens}, features: {num_features}"
            )
        expanded_mask = media_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
        return inputs_embeds.masked_scatter(expanded_mask, media_embeds)

    def _compute_mrope_position_ids(
        self,
        input_ids: torch.LongTensor | None,
        attention_mask: torch.Tensor | None,
        mm_token_type_ids: torch.LongTensor | None,
        image_grid_thw: torch.LongTensor | None,
        video_grid_thw: torch.LongTensor | None,
        device: torch.device,
    ) -> torch.LongTensor:
        if mm_token_type_ids is None:
            if input_ids is None:
                raise ValueError("M-RoPE position_ids require mm_token_type_ids or input_ids when grids are provided")
            mm_token_type_ids = torch.zeros_like(input_ids, dtype=torch.int32)
            image_token_id = getattr(self.config, "image_token_id", None)
            video_token_id = getattr(self.config, "video_token_id", None)
            if image_token_id is not None:
                mm_token_type_ids = mm_token_type_ids.masked_fill(input_ids == image_token_id, IMAGE_TOKEN_TYPE)
            if video_token_id is not None:
                mm_token_type_ids = mm_token_type_ids.masked_fill(input_ids == video_token_id, VIDEO_TOKEN_TYPE)

        batch_size, seq_len = mm_token_type_ids.shape
        spatial_merge_size = int(self.config.vision_config.spatial_merge_size)
        if attention_mask is None:
            flat_types = mm_token_type_ids.reshape(1, -1)
            cu_seqlens = torch.arange(
                0, (batch_size + 1) * seq_len, seq_len, dtype=torch.int32, device=mm_token_type_ids.device
            )
            positions = mrope_position_ids(
                flat_types,
                cu_seqlens,
                spatial_merge_size=spatial_merge_size,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
            )
            return positions.view(4, batch_size, seq_len).to(device=device)

        mask = attention_mask.bool()
        valid_lens = mask.sum(dim=1, dtype=torch.int32)
        cu_seqlens = F.pad(valid_lens.cumsum(dim=0, dtype=torch.int32), (1, 0))
        flat_types = mm_token_type_ids[mask].unsqueeze(0)
        packed_positions = mrope_position_ids(
            flat_types,
            cu_seqlens,
            spatial_merge_size=spatial_merge_size,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
        ).to(device=device)
        positions = torch.zeros((4, batch_size, seq_len), dtype=packed_positions.dtype, device=device)
        positions[:, mask.to(device=device)] = packed_positions[:, 0, :]
        return positions

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        mm_token_type_ids: torch.LongTensor | None = None,
        routed_experts: torch.LongTensor | None = None,
        **kwargs,
    ) -> MoeModelOutputWithPast:
        if inputs_embeds is None:
            inputs_embeds = self.language_model.embed_tokens(input_ids)

        if pixel_values is not None:
            inputs_embeds = self._scatter_media_embeds(
                inputs_embeds,
                input_ids,
                pixel_values,
                image_grid_thw,
                token_id=self.config.image_token_id,
                modality="image",
            )

        if pixel_values_videos is not None:
            inputs_embeds = self._scatter_media_embeds(
                inputs_embeds,
                input_ids,
                pixel_values_videos,
                video_grid_thw,
                token_id=self.config.video_token_id,
                modality="video",
            )

        if position_ids is None:
            if image_grid_thw is not None or video_grid_thw is not None:
                position_ids = self._compute_mrope_position_ids(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    mm_token_type_ids=mm_token_type_ids,
                    image_grid_thw=image_grid_thw,
                    video_grid_thw=video_grid_thw,
                    device=inputs_embeds.device,
                )
            else:
                batch_size, seq_len = inputs_embeds.shape[:2]
                position_ids = torch.arange(seq_len, device=inputs_embeds.device).unsqueeze(0).expand(batch_size, -1)

        return self.language_model(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            routed_experts=routed_experts,
        )


class Qwen3_5MoeVLMModel(DummyVisionForwardMixin, _Qwen3_5MoeVLMModelBase):
    """Composite VLM body with dummy vision forwards on text-only microbatches of media jobs."""

    def dummy_vision_input(self) -> dict[str, Any]:
        """The vision tower's smallest valid input: one frame of one spatial-merge window of patches."""
        vision: Any = self.config.vision_config
        merge = vision.spatial_merge_size
        patch_dim = vision.in_channels * vision.temporal_patch_size * vision.patch_size**2
        reference = next(self.visual.parameters())
        pixel_values = torch.zeros(merge * merge, patch_dim, device=reference.device, dtype=reference.dtype)
        grid_thw = torch.tensor([[1, merge, merge]], device=reference.device)
        return {"hidden_states": pixel_values, "grid_thw": grid_thw, "return_dict": True}


# ---------------------------------------------------------------------------
# Unified CausalLM / VLM class
# ---------------------------------------------------------------------------


def _has_vlm_keys(state_dict: dict[str, Tensor]) -> bool:
    return any(k.startswith("model.language_model.") for k in state_dict)


def _remap_lm_keys(state_dict: dict[str, Tensor], to_flat: bool = True) -> None:
    """Remap language model keys between VLM and flat format for weight conversion.

    to_flat=True:  model.language_model.* -> model.*
    to_flat=False: model.*               -> model.language_model.*

    Vision keys (model.visual.*) are never touched.
    """
    src = "model.language_model." if to_flat else "model."
    dst = "model." if to_flat else "model.language_model."
    for k in [k for k in list(state_dict.keys()) if k.startswith(src) and not k.startswith("model.visual.")]:
        state_dict[dst + k[len(src) :]] = state_dict.pop(k)


class Qwen3_5MoeForCausalLM(Qwen3_5MoePreTrainedModel, GenerationMixin):
    """Unified Qwen3.5 MoE model for both text-only and VLM configs.

    When config has a vision_config, creates a composite model with HF's frozen
    vision encoder + custom text model. Otherwise creates a text-only model.
    """

    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    _checkpoint_conversion_mapping = {}
    _tp_plan = {"lm_head": "colwise_rep"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}

    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        self._is_vlm = hasattr(config, "vision_config")
        # Fine-grained FP8 checkpoints keep their e4m3 weights and FP32 block scales: the text layers read
        # ``fp8_block_size`` and build block-FP8 projections and experts for the modules the checkpoint quantizes.
        fp8_block_size = fp8_weight_block_size(config)
        if getattr(config, "quantization_config", None) and fp8_block_size is None:
            raise NotImplementedError("Qwen3.5-MoE training only supports BF16 or fine-grained FP8 checkpoints")
        (config.text_config if self._is_vlm else config).fp8_block_size = fp8_block_size

        if self._is_vlm:
            self.model = Qwen3_5MoeVLMModel(config)
            keep_text_varlen_kwargs_out_of(self.model.visual)
            text_config = config.text_config
            self._tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}
        else:
            self.model = Qwen3_5MoeModel(config)
            text_config = config

        self.vocab_size = text_config.vocab_size
        self.lm_head = nn.Linear(text_config.hidden_size, text_config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        if self._is_vlm:
            return self.model.get_input_embeddings()
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        if self._is_vlm:
            self.model.set_input_embeddings(value)
        else:
            self.model.embed_tokens = value

    def set_decoder(self, decoder):
        self.model = decoder

    def get_decoder(self):
        return self.model

    # ------------------------------------------------------------------
    # State dict detection & conversion (handles both text-only and VLM)
    # ------------------------------------------------------------------

    @classmethod
    def is_hf_state_dict(cls, state_dict: dict[str, Tensor]) -> bool:
        return any(
            "mlp.experts.gate_up_proj" in name
            or "mlp.experts.1.up_proj" in name
            or "mlp.shared_expert.gate_proj" in name
            for name in state_dict
        )

    @classmethod
    def is_prime_state_dict(cls, state_dict: dict[str, Tensor]) -> bool:
        return any("mlp.experts.w1" in name for name in state_dict)

    @classmethod
    def convert_to_hf(cls, state_dict: dict[str, Tensor]) -> dict[str, Tensor]:
        vlm = _has_vlm_keys(state_dict)
        if vlm:
            _remap_lm_keys(state_dict, to_flat=True)
        convert_tt_to_hf_moe(state_dict)
        if vlm:
            _remap_lm_keys(state_dict, to_flat=False)
        return state_dict

    @classmethod
    def convert_to_prime(cls, state_dict: dict[str, Tensor]) -> dict[str, Tensor]:
        vlm = _has_vlm_keys(state_dict)
        if vlm:
            _remap_lm_keys(state_dict, to_flat=True)
        convert_hf_to_tt_moe(state_dict)
        if vlm:
            _remap_lm_keys(state_dict, to_flat=False)
        return state_dict

    @classmethod
    def convert_layer_to_hf(cls, state_dict: dict[str, Tensor], layer_idx: int) -> dict[str, Tensor]:
        vlm = _has_vlm_keys(state_dict)
        if vlm:
            _remap_lm_keys(state_dict, to_flat=True)
        convert_tt_layer_to_hf(state_dict, layer_idx)
        if vlm:
            _remap_lm_keys(state_dict, to_flat=False)
        return state_dict

    @classmethod
    def convert_layer_to_prime(cls, state_dict: dict[str, Tensor], layer_idx: int) -> dict[str, Tensor]:
        vlm = _has_vlm_keys(state_dict)
        if vlm:
            _remap_lm_keys(state_dict, to_flat=True)
        convert_hf_layer_to_tt(state_dict, layer_idx)
        if vlm:
            _remap_lm_keys(state_dict, to_flat=False)
        return state_dict

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        temperature: Union[float, torch.Tensor, None] = None,
        action_masks: Optional[object] = None,
        routed_experts: Optional[torch.LongTensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        pixel_values_videos: Optional[torch.Tensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        mm_token_type_ids: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> PrimeLmOutput:
        if use_cache:
            raise ValueError("use_cache=True is not supported for custom qwen3_5_moe for now")
        if past_key_values is not None:
            raise ValueError("past_key_values is not supported for custom qwen3_5_moe for now")

        if self._is_vlm:
            outputs: MoeModelOutputWithPast = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
                mm_token_type_ids=mm_token_type_ids,
                routed_experts=routed_experts,
            )
        else:
            if position_ids is None:
                ref = inputs_embeds if inputs_embeds is not None else input_ids
                if ref is not None:
                    position_ids = torch.arange(ref.shape[1], device=ref.device).unsqueeze(0).expand(ref.shape[0], -1)
            outputs = self.model(
                input_ids=input_ids,
                position_ids=position_ids,
                inputs_embeds=inputs_embeds,
                routed_experts=routed_experts,
            )

        hidden_states = outputs.last_hidden_state
        # Action-mask positions index the full sequence, so they have to move into the kept columns' space
        # before the hidden states, labels and temperatures are narrowed to it.
        action_masks = slice_action_masks_for_logits_to_keep(
            action_masks,
            batch_size=int(hidden_states.shape[0]),
            original_seq_len=int(hidden_states.shape[1]),
            logits_to_keep=logits_to_keep,
        )
        if isinstance(logits_to_keep, int):
            slice_indices = slice(-logits_to_keep, None) if logits_to_keep > 0 else slice(None)
        else:
            slice_indices = logits_to_keep
        return self.lm_head(
            hidden_states[:, slice_indices, :],
            inherit_lm_head_target_validation(labels, labels[:, slice_indices]) if labels is not None else None,
            temperature=slice_temperature_for_logits_to_keep(temperature, slice_indices),
            action_masks=action_masks,
        )

    # ------------------------------------------------------------------
    # Buffer init after meta-device loading
    # ------------------------------------------------------------------

    def init_buffers_post_meta(self):
        if self._is_vlm:
            lm_rope = self.model.language_model.rotary_emb
        else:
            lm_rope = self.model.rotary_emb

        if hasattr(lm_rope, "rope_init_fn"):
            inv_freq, lm_rope.attention_scaling = lm_rope.rope_init_fn(lm_rope.config, lm_rope.inv_freq.device)
            lm_rope.inv_freq.copy_(inv_freq)

        if self._is_vlm:
            vis_rope = getattr(self.model.visual, "rotary_pos_emb", None) or getattr(
                self.model.visual, "rotary_emb", None
            )
            if vis_rope is not None and hasattr(vis_rope, "inv_freq"):
                dim = vis_rope.inv_freq.shape[0]
                inv_freq = 1.0 / (
                    10000.0
                    ** (torch.arange(0, dim * 2, 2, dtype=torch.float32, device=vis_rope.inv_freq.device) / (dim * 2))
                )
                vis_rope.inv_freq.copy_(inv_freq)


__all__ = [
    "Qwen3_5MoeForCausalLM",
    "Qwen3_5MoeModel",
    "Qwen3_5MoePreTrainedModel",
]
