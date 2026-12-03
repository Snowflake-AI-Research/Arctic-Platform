from __future__ import annotations

import re
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from arctic_platform.inference.envs import arctic_inference_effective_enabled

_QUANT_SUFFIXES = re.compile(r"-(FP8|NVFP4|FP4)$", re.IGNORECASE)
# Bounds one engine-step profile trace: each recorded step adds every kernel and CPU op of its forward to the file.
ENGINE_STEP_PROFILE_MAX_STEPS = 100


def normalize_model_name(name: str) -> str:
    basename = name.rstrip("/").split("/")[-1]
    return _QUANT_SUFFIXES.sub("", basename)


class GPUType(str, Enum):
    H200 = "H200"
    B200 = "B200"


class EngineStepProfile(BaseModel):
    """Record engine steps ``start_step`` to ``start_step + num_steps - 1`` of replica 0 with vLLM's torch profiler.

    Steps count the rank-0 GPU worker's ``execute_model`` calls from the moment the engine is ready.
    """

    model_config = ConfigDict(extra="forbid")

    start_step: int = Field(ge=1)
    num_steps: int = Field(ge=1, le=ENGINE_STEP_PROFILE_MAX_STEPS)


class ModelConfig(BaseModel):
    """Configuration for vLLM engine initialization.

    Field names match AsyncEngineArgs where possible so to_engine_kwargs()
    can pass them through directly.
    """

    # A key that is not a field would otherwise be dropped without an error; other engine args go in extra_engine_kwargs.
    model_config = ConfigDict(extra="forbid")

    model: str = Field(description="Model name, HuggingFace ID, or local path")
    tensor_parallel_size: int = 1
    # Pipeline-parallel stages. world_size = tensor_parallel_size *
    # pipeline_parallel_size ranks; the pool sizes its GPU reservation / PG and
    # its multi-node check off that product, not tp alone. Name matches
    # AsyncEngineArgs so to_engine_kwargs() passes it straight through.
    pipeline_parallel_size: int = 1
    distributed_executor_backend: str | None = None
    # The server/DSS path does not currently support Ulysses SP. Keep the field
    # explicit so Pydantic cannot silently ignore an unsupported request.
    ulysses_sequence_parallel_size: int = Field(default=1, exclude=True)
    max_model_len: int = 32768
    max_num_seqs: int = 1024
    gpu_memory_utilization: float = 0.95
    quantization: str | None = None
    enable_chunked_prefill: bool = True
    kv_cache_dtype: str | None = None
    enable_expert_parallel: bool = False
    trust_remote_code: bool = True
    fp32_lm_head: bool = False
    gdn_prefill_backend: str | None = None
    structured_outputs_config: dict[str, Any] | None = None
    speculative_config: dict[str, Any] | None = None

    # Optional vLLM reasoning parser name (e.g. "qwen3", "deepseek_r1"). This
    # is a serving-layer concept, not an AsyncEngineArgs field, so the worker
    # pops it before building the engine.
    reasoning_parser: str | None = None
    # Chat-mode overrides of chat.CHAT_MODELS, which picks parsers by
    # architecture. tool_call_parser is vllm serve's --tool-call-parser.
    # chat_reasoning_parser applies to chat streams only, so /generate keeps
    # reasoning_parser; an engine that already has a reasoner must name the
    # same one. Either field enables chat on an architecture not listed there.
    tool_call_parser: str | None = None
    chat_reasoning_parser: str | None = None
    # When true, include parsed `reasoning` / `content` fields in generate
    # responses. The parser may still be used internally when this is false.
    return_reasoning_content: bool = False

    # Forest Cascade Attention: groups concurrent requests by shared KV-cache
    # prefix and runs one prefix FA call + per-request suffix FA + log-sum-exp
    # merge, eliminating redundant KV reads when many requests share long
    # prompt prefixes (e.g. multi-turn rollouts pinned to the same replica
    # via routing_key).  Default-on with `'{}'` (all backend defaults); FCA
    # transparently falls back to standard FlashAttention when batch
    # conditions don't apply (see attention/README.md).  Set to ``None`` to
    # disable.  Only passed to vLLM when ARCTIC_INFERENCE_ENABLED=1 in the
    # process or ``extra_env`` (otherwise omitted so vanilla AsyncEngineArgs
    # does not error).
    forest_cascade_attn_configs: str | None = "{}"

    text_config_overrides: dict[str, Any] = Field(default_factory=dict, exclude=True)

    # Semi-persistence: restore a pre-warmed CRIU image via
    # semi_persistence.Instance instead of a cold vLLM load. Popped by
    # InferenceWorker.initialize before AsyncEngineArgs is built.
    # The image directory is not a job field: it is derived from a hash of this
    # config and of the container image, under a cache root semip_engine
    # defaults (SEMIP_IMAGE_CACHE in ``extra_env`` still overrides it). That is
    # what lets a dump and a later restore agree on a path, and it is why a job
    # that names its own directory would be naming a cache key it cannot
    # compute.
    semi_p: bool = False

    extra_engine_kwargs: dict[str, Any] = Field(default_factory=dict, exclude=True)
    extra_env: dict[str, str] = Field(default_factory=dict, exclude=True)
    ray_num_gpus: float | None = Field(default=None, exclude=True)
    lora_sync_staging: Literal["cpu", "gpu"] = Field(default="cpu", exclude=True)
    # Clear the prefix cache when a weight sync pauses generation with
    # strategy="pause", pause_mode="keep", so requests after the sync never
    # read KV computed under the old weights. A request's clear_cache=True
    # still forces clearing; set this to False for the run to opt out.
    # Clearing preempts in-flight requests (they re-prefill) and discards
    # reusable prefix KV; False leaves clearing to the best-effort post-load
    # reset, so the cache may be kept across syncs at the cost of possibly
    # reading KV computed under the old weights.
    # pause_mode="abort" is unaffected (it already requires the post-load
    # reset), and drain/skip/hotswap/engine_only syncs issue no pause, so
    # this has no effect on them either. Not an AsyncEngineArgs field.
    clear_cache_on_weight_sync: bool = Field(default=True, exclude=True)
    # Profiles replica 0 for a window of engine steps (engine_step_profile.py); the trace leaves through
    # drain_metrics. Not an AsyncEngineArgs field: ReplicaPool hands it to replica 0's worker on first start only.
    engine_step_profile: EngineStepProfile | None = Field(default=None, exclude=True)

    @model_validator(mode="after")
    def validate_engine_step_profile(self) -> ModelConfig:
        # The worker takes the key from its engine kwargs, which extra_engine_kwargs reach unvalidated on every replica.
        if "engine_step_profile" in self.extra_engine_kwargs:
            raise ValueError("set engine_step_profile on ModelConfig, outside extra_engine_kwargs")
        # A restored engine keeps the profiler settings it was dumped with.
        if self.engine_step_profile is not None and self.semi_p:
            raise ValueError("engine_step_profile cannot be combined with semi_p")
        return self

    @model_validator(mode="after")
    def validate_sequence_parallelism(self) -> ModelConfig:
        requested = {
            "ulysses_sequence_parallel_size": self.ulysses_sequence_parallel_size,
            "extra_engine_kwargs.ulysses_sequence_parallel_size": self.extra_engine_kwargs.get(
                "ulysses_sequence_parallel_size", 1
            ),
        }
        for source, value in requested.items():
            if isinstance(value, str):
                if value.strip() != "1":
                    raise ValueError(
                        f"{source} must be the integer 1, got {value!r}; "
                        "sequence parallelism must be 1"
                    )
                size = 1
            else:
                try:
                    size = int(value)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"{source} must be the integer 1, got {value!r}; "
                        "sequence parallelism must be 1"
                    ) from exc
                if isinstance(value, bool) or size != value:
                    raise ValueError(
                        f"{source} must be the integer 1, got {value!r}; "
                        "sequence parallelism must be 1"
                    )
            if size != 1:
                raise ValueError(
                    f"{source}={size} is unsupported by the ArcticInference "
                    "server; sequence parallelism must be 1"
                )
        return self

    def to_engine_kwargs(self) -> dict[str, Any]:
        kwargs = {k: v for k, v in self.model_dump().items() if v is not None}
        kwargs.update(self.extra_engine_kwargs)
        if len(self.text_config_overrides) > 0:
            if "hf_overrides" in self.extra_engine_kwargs:
                raise ValueError("text_config_overrides cannot be combined with extra_engine_kwargs.hf_overrides")
            # Resolved in the worker: the coordinator calling this may not have the model files.
            kwargs["text_config_overrides"] = self.text_config_overrides
        if not arctic_inference_effective_enabled(self.extra_env):
            kwargs.pop("forest_cascade_attn_configs", None)
        return kwargs

    @classmethod
    def from_registry(
        cls,
        name: str,
        gpu_type: GPUType,
        max_model_len: int = 32768,
    ) -> ModelConfig:
        key = normalize_model_name(name)
        if gpu_type not in MODEL_CONFIGS or key not in MODEL_CONFIGS[gpu_type]:
            raise ValueError(f"No config for model={key!r} on gpu={gpu_type.value}")
        return cls(max_model_len=max_model_len, **MODEL_CONFIGS[gpu_type][key])


MODEL_CONFIGS: dict[GPUType, dict[str, dict[str, Any]]] = {
    GPUType.H200: {
        "Inkling-Small": dict(
            model="thinkingmachines/Inkling-Small",
            tensor_parallel_size=8,
            max_num_seqs=64,
            gpu_memory_utilization=0.90,
            reasoning_parser="inkling",
            tool_call_parser="inkling",
            extra_engine_kwargs={
                "tokenizer_mode": "inkling",
                "dtype": "bfloat16",
                "kernel_config": {"enable_flashinfer_autotune": False},
            },
            extra_env={"VLLM_USE_V2_MODEL_RUNNER": "1"},
        ),
        "Qwen3-30B-A3B": dict(
            model="Qwen/Qwen3-30B-A3B",
            tensor_parallel_size=1,
            quantization="fp8",
        ),
        "Qwen3-30B-A3B-Instruct-2507": dict(
            model="Qwen/Qwen3-30B-A3B-Instruct-2507-FP8",
            tensor_parallel_size=1,
            quantization="fp8",
        ),
        "Qwen3-235B-A22B-Instruct-2507": dict(
            model="Qwen/Qwen3-235B-A22B-Instruct-2507-FP8",
            tensor_parallel_size=2,
        ),
        "Qwen3-Coder-480B-A35B-Instruct": dict(
            model="Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8",
            tensor_parallel_size=4,
        ),
    },
    GPUType.B200: {
        "Qwen3-30B-A3B": dict(
            model="Qwen/Qwen3-30B-A3B",
            quantization="fp8",
            kv_cache_dtype="fp8",
            enable_expert_parallel=True,
            extra_engine_kwargs={
                "compilation_config": {
                    "pass_config": {
                        "enable_fi_allreduce_fusion": True,
                        "enable_noop": True,
                    }
                }
            },
        ),
        "Qwen3-235B-A22B-Instruct-2507": dict(
            model="Qwen/Qwen3-235B-A22B-Instruct-2507-FP8",
            tensor_parallel_size=2,
            kv_cache_dtype="fp8",
            enable_expert_parallel=True,
            extra_env={"VLLM_USE_FLASHINFER_MOE_FP8": "1"},
        ),
    },
}
