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

"""The option entries: one per configurable option that exists in Arctic-Platform today.

Only options with a one-to-one name on the loader side are registered. ``source`` names where each option is set
today: a ``ModelSpec`` or ``Patches`` field, or one of its own ``loader_options``, for the ``huggingface``
loader; for the custom loaders a ``loader_options`` field or a ``ModelSpec`` field the loader accepts, such as
``attn_implementation``; and an environment variable for the sampler. ``peft`` and ``zorro_train`` are training modes: the
profiles settle them, but they keep their own config fields.
"""

from __future__ import annotations

from arctic_platform.common.option_registry import Registry
from arctic_platform.common.option_registry import register_option


def register(registry: Registry) -> None:
    """Register the built-in option entries into ``registry``."""
    register_option(
        "checkpointing.mode",
        runs_in="trainer",
        goal="memory",
        why="Recompute whole blocks or only selected submodules in the backward pass.",
        source="`loader_options.ac_config.mode`",
        registry=registry,
    )
    register_option(
        "checkpointing.freq",
        runs_in="trainer",
        goal="memory",
        why="Checkpoint every Nth block.",
        source="`patches.gradient_checkpointing`; `loader_options.ac_config.freq`",
        registry=registry,
    )
    register_option(
        "checkpointing.targets",
        runs_in="trainer",
        goal="memory",
        why="The submodules that selective checkpointing recomputes.",
        source="`loader_options.ac_config.targets`",
        registry=registry,
    )
    register_option(
        "checkpointing.offload",
        runs_in="trainer",
        goal="memory",
        why="Stream checkpointed block boundaries to CPU memory.",
        source="`patches.activation_offload`; `loader_options.ac_config.offload_config`",
        registry=registry,
    )
    register_option(
        "tiled_mlp.token_chunk_size",
        runs_in="trainer",
        goal="memory",
        why="Recompute the MLP in token tiles of this size.",
        source="`patches.tiled_mlp.token_chunk_size`; `loader_options.tiled_mlp_token_chunk_size`",
        registry=registry,
    )
    register_option(
        "lm_head.fp32",
        runs_in="both",
        goal="parity",
        why="Compute the LM-head projection in fp32, so trainer and sampler log-probs agree.",
        source="`patches.lm_head.fp32`; `loader_options.fp32_lm_head`; sampler `ARCTIC_FP32_LM_HEAD`",
        registry=registry,
    )
    register_option(
        "lm_head.token_chunk_size",
        runs_in="trainer",
        goal="memory",
        why="Token tile size of the chunked LM-head projection.",
        source="`patches.lm_head.token_chunk_size`; `loader_options.fused_lm_head_token_chunk_size`",
        registry=registry,
    )
    register_option(
        "lm_head.vocab_chunk_size",
        runs_in="trainer",
        goal="memory",
        why="Vocabulary tile size of the chunked LM-head projection.",
        source="`patches.lm_head.vocab_chunk_size`",
        registry=registry,
    )
    register_option(
        "lm_head.cross_entropy",
        runs_in="trainer",
        goal="memory",
        why="Fuse the LM head with the cross-entropy so the full logits are never materialized.",
        source="`loader_options.fused_cross_entropy`",
        registry=registry,
    )
    register_option(
        "liger",
        runs_in="trainer",
        goal="speed",
        why="Apply the Liger kernels (RMSNorm, SwiGLU and fused linear cross-entropy) to a HuggingFace model.",
        source="`patches.liger`",
        registry=registry,
    )
    register_option(
        "moe.grouped_mm",
        runs_in="trainer",
        goal="speed",
        why="Run the experts as one grouped matmul.",
        source="`loader_options.moe_use_grouped_mm`",
        registry=registry,
    )
    register_option(
        "moe.sonicmoe",
        runs_in="trainer",
        goal="speed",
        why=(
            "Run BF16 routed experts through SonicMoE on the expert-parallel receive buffer when that kernel applies."
            " Off keeps the grouped GEMM path."
        ),
        source="`loader_options.moe_use_sonicmoe`",
        registry=registry,
    )
    register_option(
        "moe.comm_backend",
        runs_in="trainer",
        goal="speed",
        why="The expert-parallel all-to-all backend.",
        source="`loader_options.ep_comm_backend`",
        registry=registry,
    )
    register_option(
        "moe.comm_sms",
        runs_in="trainer",
        goal="speed",
        why="Streaming multiprocessors reserved for expert-parallel communication.",
        source="`loader_options.deepep_num_sms`",
        registry=registry,
    )
    register_option(
        "moe.comm_token_chunk",
        runs_in="trainer",
        goal="speed",
        why="Token chunk size of the expert-parallel dispatch.",
        source="`loader_options.deepep_token_chunk_size`",
        registry=registry,
    )
    register_option(
        "moe.frozen_expert_offload",
        runs_in="trainer",
        goal="memory",
        why=(
            "Frozen routed experts in pinned host memory, copied into two GPU buffers per experts call with the next"
            " layer prefetched (LoRA)."
        ),
        source="`loader_options.frozen_expert_offload`",
        registry=registry,
    )
    register_option(
        "moe.shard_frozen_dense",
        runs_in="trainer",
        goal="memory",
        why="Each recomputed layer's frozen replicated weights sharded over the ranks, all-gathered per call (LoRA).",
        source="`loader_options.shard_frozen_dense`",
        registry=registry,
    )
    register_option(
        "moe.ultraep_spares",
        runs_in="trainer",
        goal="speed",
        why=(
            "Spare expert slots per GPU that UltraEP fills, in every MoE call, with copies of that call's hottest"
            " experts inside the owner's NVLink domain: trained BF16 experts (full fine-tuning), or frozen block-FP8"
            " or MXFP4 experts with their LoRA. 0 turns it off."
        ),
        source="`loader_options.ultraep_spares`",
        registry=registry,
    )
    register_option(
        "moe.ultraep_ipc_symm",
        runs_in="trainer",
        goal="robustness",
        why=(
            "Map UltraEP's peer buffers through CUDA IPC handles: torch symmetric memory refuses ranks that each see"
            " only their own GPU, as DSS runs them."
        ),
        source="`loader_options.ultraep_ipc_symm`; `ULTRA_EP_IPC_SYMM` when unset",
        registry=registry,
    )
    register_option(
        "moe.expert_replicas",
        runs_in="trainer",
        goal="speed",
        why=(
            "Spare expert slots per GPU for online replicas of the hottest BF16 experts, replanned every micro-batch"
            " from the routed counts. 0 turns them off."
        ),
        source="`loader_options.expert_replicas`",
        registry=registry,
    )
    register_option(
        "moe.expert_placement",
        runs_in="trainer",
        goal="speed",
        why=(
            "A static placement of each MoE layer's experts over the EP ranks, fitted offline from router histograms"
            " so that every node and GPU receives about the same routed load: a JSON file path, the JSON, or its"
            " object."
        ),
        source="`loader_options.expert_placement`",
        registry=registry,
    )
    register_option(
        "moe.w8a8_experts",
        runs_in="trainer",
        goal="speed",
        why=(
            "Frozen block-FP8 routed experts' forward GEMMs as W8A8 through DeepGEMM on Hopper (activations quantized"
            " per token per 128 inputs, the FP8 release's activation_scheme), instead of decoding the weights to BF16;"
            " input gradients stay BF16 GEMMs on the decoded weights."
        ),
        source="`loader_options.w8a8_experts`",
        registry=registry,
    )
    register_option(
        "shard_dense",
        runs_in="trainer",
        goal="memory",
        why=(
            "Full fine-tuning of a Hugging Face model: the decoder layers' and the input embedding's trainable weights"
            " sharded over the GPUs of each node, gathered around each layer call and reduce-scattered in its"
            " backward; the LM head stays whole."
        ),
        source="`patches.dense_shard`",
        registry=registry,
    )
    register_option(
        "attention.backend",
        runs_in="trainer",
        goal="speed",
        why="The attention implementation to run.",
        source="`ModelSpec.attn_implementation`",
        registry=registry,
    )
    register_option(
        "attention.sparse_mla",
        runs_in="trainer",
        goal="speed",
        why="The sparse MLA attention kernel.",
        source="`loader_options.sparse_mla_backend`; `ModelSpec.attn_implementation` on glm5_next",
        registry=registry,
    )
    register_option(
        "numerics.reduce_dtype",
        runs_in="trainer",
        goal="parity",
        why="The dtype gradients are reduced in.",
        source="`loader_options.reduce_dtype`",
        registry=registry,
    )
    register_option(
        "numerics.fp32_parity",
        runs_in="trainer",
        goal="parity",
        why=(
            "Evaluate the residual adds, the partial rotary embedding and the GatedDeltaNet beta gate in fp32, as"
            " vLLM does. Each norm returns the residual in the dtype of the branch output, so with fp32 weights"
            " under bf16 autocast the residual stream and the final hidden state are bf16 rather than fp32, and"
            " under full activation checkpointing every decoder layer after the first holds the residual as a"
            " second tensor at its boundary. Off evaluates all three in the input dtype, the residual adds at the"
            " end of each layer. On GLM-5.3-Flash it rounds each RMSNorm once, after the weight multiply; on"
            " Qwen3.8-Flash-Next it evaluates the QSA rotary embedding, softmax probabilities, P·V product, output"
            " gate and hyper-connection mix and injection in fp32."
        ),
        remove_when="no job needs the residual adds, rotary embedding and beta gate in the input dtype",
        source="`loader_options.fp32_parity`",
        registry=registry,
    )
    register_option(
        "numerics.fp32_residual",
        runs_in="trainer",
        goal="parity",
        why=(
            "Experimental. With fp32_parity on, carry the residual stream of the stock dense Qwen3.5 family in fp32"
            " between decoder layers, from the embeddings on, instead of rounding it to the branch dtype after each"
            " fused add. Checked on CPU against a reference and under checkpointing, offload and compile; its effect"
            " on GPU training is not yet measured. Under full activation checkpointing each decoder layer after the"
            " first holds an fp32 residual at its boundary, twice the bytes of a bf16 one."
        ),
        remove_when="GPU runs show it does not bring training closer to vLLM, or it becomes part of fp32_parity",
        source="`loader_options.fp32_residual`",
        registry=registry,
    )
    register_option(
        "numerics.vllm_aligned",
        runs_in="trainer",
        goal="parity",
        why=(
            "Experimental. For the dense Qwen3 family, run a training forward whose operators call the kernels a"
            " batch-invariant vLLM sampler runs, so trainer and sampler logprobs are bitwise equal at the same"
            " weights. The sampler must run with VLLM_BATCH_INVARIANT=1, enforce_eager, tensor parallelism 1, the"
            " FLASH_ATTN backend, Model Runner V2 and KV-cache page size 16. Requires lm_head.token_chunk_size and"
            " rejects liger, compile, tiled_mlp, activation offload, PEFT, ZoRRo Train and sequence parallelism."
        ),
        remove_when="trainer-sampler bitwise parity is the default forward, or GPU runs show it brings no benefit",
        source="`loader_options.vllm_aligned`",
        registry=registry,
    )
    register_option(
        "numerics.fp32_routed_weighting",
        runs_in="trainer",
        goal="parity",
        why=(
            "GLM-5.3-Flash and Qwen3.8-Flash-Next BF16 experts multiply the down projection's fp32 accumulator by the"
            " routing weight and round once, as vLLM's Triton fused MoE kernel does, instead of rounding the expert"
            " output and then weighting it. Bit-identical to that kernel where a sampler rank computes whole experts;"
            " under sampler tensor parallelism each rank rounds its own partial sum. Off by default: it runs one"
            " fp32-output GEMM per local expert in place of the grouped GEMM, and on H200 the routed experts' forward"
            " plus backward takes 16-19% longer."
        ),
        remove_when="a grouped GEMM with a weighted fp32 epilogue makes it cheap enough to fold into fp32_parity",
        source="`loader_options.fp32_routed_weighting`",
        registry=registry,
    )
    register_option(
        "numerics.fp32_kda",
        runs_in="trainer",
        goal="parity",
        why=(
            "GLM-5.3-Flash normalizes q and k in fp32 as in vLLM's KDA decode, passes fp32 q, k and v to FLA, and"
            " casts the chunk output back to v's dtype. For BF16 inputs, the saved q, k, v and chunk matrices each"
            " take twice the bytes per element. Eligible fp32 matrix products can use TF32 on NVIDIA GPUs."
        ),
        remove_when="GPU runs show it does not bring training closer to vLLM, or it is cheap enough for fp32_parity",
        source="`loader_options.fp32_kda`",
        registry=registry,
    )
    register_option(
        "numerics.fp8_indexer",
        runs_in="trainer",
        goal="parity",
        why=(
            "GLM-5.3-Flash selects its sparse-attention keys as vLLM does: an fp32 head gate, and Hadamard-rotated FP8"
            " query and pooled keys with one power-of-two scale per vector, so that near-ties between pools break the"
            " same way. Selection runs under no_grad, so only which keys are attended changes. The pooled keys are"
            " computed a second time in fp32 for each packed segment."
        ),
        remove_when="GPU runs show it does not bring training closer to vLLM, or selection replay is always on",
        source="`loader_options.fp8_indexer`",
        registry=registry,
    )
    register_option(
        "numerics.row_invariant_projections",
        runs_in="trainer",
        goal="parity",
        why=(
            "Pad short standard linear projections to a common row count to avoid row-dependent split-K rounding."
            " Off by default because the extra projection work grows with workspace size and narrower outputs."
            " Full determinism also enables the pad."
        ),
        source="`loader_options.row_invariant_projections`",
        registry=registry,
    )
    register_option(
        "numerics.optimization_dtype",
        runs_in="trainer",
        goal="parity",
        why="The dtype the trainer keeps and optimizes the weights in: bfloat16 or float32.",
        source="`ModelSpec.dtype` on the custom MoE loaders",
        registry=registry,
    )
    register_option(
        "compile.fullgraph",
        runs_in="trainer",
        goal="speed",
        why="Compile each transformer layer with torch.compile, as one full graph when set.",
        source="`patches.compile.fullgraph`",
        registry=registry,
    )
    register_option(
        "peft",
        runs_in="trainer",
        goal="mode",
        why="Train adapters (LoRA) instead of the full weights.",
        source="`patches.peft`",
        registry=registry,
    )
    register_option(
        "zorro_train",
        runs_in="trainer",
        goal="mode",
        why="Replace the forward with the ZoRRo Train log-prob and entropy path.",
        source="`patches.zorro_train`",
        registry=registry,
    )
