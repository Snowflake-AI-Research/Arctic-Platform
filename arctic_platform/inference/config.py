"""Engine configuration for the inference server.

It lives outside ``arctic_platform.inference.server`` so that a caller can validate a config with pydantic alone:
importing anything under ``server`` first runs that package's ``__init__``, which imports vLLM, torch and Ray.
``arctic_platform.inference.server.config`` re-exports these names for existing callers.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

from arctic_platform.inference.envs import arctic_inference_effective_enabled

_QUANT_SUFFIXES = re.compile(r"-(FP8|NVFP4|FP4)$", re.IGNORECASE)
ENGINE_STEP_PROFILE_MAX_STEPS = 100


def normalize_model_name(name: str) -> str:
    basename = name.rstrip("/").split("/")[-1]
    return _QUANT_SUFFIXES.sub("", basename)


class GPUType(str, Enum):
    H200 = "H200"
    B200 = "B200"


class EngineStepProfile(BaseModel):
    """Record a bounded window of rank-0 engine steps."""

    model_config = ConfigDict(extra="forbid")

    start_step: int = Field(ge=1)
    num_steps: int = Field(ge=1, le=ENGINE_STEP_PROFILE_MAX_STEPS)


class OmniGenerationLimits(BaseModel):
    """Upper bounds on one vLLM-Omni request, checked by OmniInferenceWorker before the engine is called.

    The defaults come from Cosmos3's vLLM-Omni pipeline
    (``vllm_omni/diffusion/models/cosmos3/pipeline_cosmos3.py``):

    - ``max_pixels_per_frame``: 1024 x 1024, its text-to-image default size and the largest size it names (its video
      sizes, ``VIDEO_RES_SIZE_INFO`` in ``cosmos3/utils.py``, top out at 1280 x 720).
    - ``max_num_frames``: 253, the most frames Cosmos3 is trained on. A video request without ``num_frames`` gets the
      pipeline's text-to-video default, 189 (``omni_worker.COSMOS3_T2V_DEFAULT_NUM_FRAMES``), and this cap applies to
      it too.
    - ``max_num_inference_steps``: 100, twice its largest default step count (50, text-to-image; 35 for video). The
      pipeline publishes no maximum, so this is a bound on work, not a model limit.
    """

    model_config = ConfigDict(extra="forbid")

    max_pixels_per_frame: int = Field(default=1024 * 1024, gt=0)
    max_num_frames: int = Field(default=253, gt=0)
    max_num_inference_steps: int = Field(default=100, gt=0)


# The ModelConfig fields a vllm_omni job may set: OmniInferenceWorker builds AsyncOmni from extra_engine_kwargs
# alone and drops every other field, so those are refused at anything but their default (validate_omni_fields).
# model is the engine's model; engine and generation_limits pick the worker and bound its requests; guardrails becomes
# the engine's model_config.guardrails; extra_env reaches
# the worker's environment; max_num_seqs is the pool's per-replica admission capacity.
_OMNI_FIELDS = frozenset(
    {"model", "engine", "generation_limits", "guardrails", "extra_engine_kwargs", "extra_env", "max_num_seqs"}
)
# vLLM-Omni's DiffusionParallelConfig degrees whose product is the GPUs one engine spans when num_gpus is not given.
_OMNI_PARALLEL_DEGREES = (
    "pipeline_parallel_size", "data_parallel_size", "tensor_parallel_size", "cfg_parallel_size",
)
_OMNI_SEQUENCE_DEGREES = ("ulysses_degree", "ring_degree", "allgather_degree")


def _positive_int(value: Any, source: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{source} must be a positive integer, got {value!r}")
    return value


def _omni_parallel_world_size(kwargs: dict[str, Any], *, num_gpus_given: bool = False) -> int | None:
    """GPUs vLLM-Omni's diffusion engine spans for these engine kwargs when they give no ``num_gpus``.

    The product of the ``DiffusionParallelConfig`` degrees, read from ``parallel_config`` when it is given and from
    the flat stage keys otherwise, as vLLM-Omni resolves them (``DiffusionParallelConfig.from_stage_overrides``).
    An HSDP engine sizes itself: it needs ``num_gpus`` (*num_gpus_given*), and then this returns ``None``.
    """
    parallel = kwargs.get("parallel_config")
    if parallel is not None and not isinstance(parallel, dict):
        raise ValueError("extra_engine_kwargs.parallel_config must be a mapping of DiffusionParallelConfig fields")
    source = parallel if parallel is not None else kwargs
    prefix = "extra_engine_kwargs.parallel_config." if parallel is not None else "extra_engine_kwargs."
    if source.get("use_hsdp"):
        if num_gpus_given:
            return None
        raise ValueError("an HSDP vllm_omni engine sizes itself: set extra_engine_kwargs.num_gpus")
    size = 1
    for key in _OMNI_PARALLEL_DEGREES:
        if source.get(key) is not None:
            size *= _positive_int(source[key], prefix + key)
    if source.get("sequence_parallel_size") is not None:
        size *= _positive_int(source["sequence_parallel_size"], prefix + "sequence_parallel_size")
    else:
        for key in _OMNI_SEQUENCE_DEGREES:
            if source.get(key) is not None:
                size *= _positive_int(source[key], prefix + key)
    return size


class ModelConfig(BaseModel):
    """Configuration for vLLM engine initialization.

    Field names match AsyncEngineArgs where possible so to_engine_kwargs()
    can pass them through directly.

    With ``engine="vllm_omni"`` the engine is vLLM-Omni's ``AsyncOmni``, built
    from ``model`` and ``extra_engine_kwargs`` only; the text-engine fields
    (``tensor_parallel_size``, ``pipeline_parallel_size``, ``max_model_len``,
    ``gpu_memory_utilization``, ``quantization``, ``enable_expert_parallel``
    and the rest outside ``_OMNI_FIELDS``) do not reach it and are refused at
    anything but their default. Its parallelism is set in
    ``extra_engine_kwargs`` with vLLM-Omni's stage keys, which the worker
    passes to ``AsyncOmni``: ``num_gpus`` (the GPUs one replica's engine
    spans), and ``parallel_config`` (a mapping of ``DiffusionParallelConfig``
    fields) or its flat keys (``tensor_parallel_size`` is not one of them:
    use ``parallel_config``; ``ulysses_degree``, ``ring_degree``,
    ``cfg_parallel_size`` and the like are). Without ``num_gpus`` a replica
    spans the product of those degrees. ``to_engine_kwargs()`` always gives
    the engine ``num_gpus``, and the pool reserves that many GPUs per replica
    (``replica_gpus``), so the two agree; the degrees must divide it, which
    vLLM-Omni checks when it starts.
    """

    # A key that is not a field would otherwise be dropped without an error; other engine args go in extra_engine_kwargs.
    model_config = ConfigDict(extra="forbid")

    model: str = Field(description="Model name, HuggingFace ID, or local path")
    # Which engine serves the model: "vllm" (InferenceWorker) or "vllm_omni"
    # (OmniInferenceWorker, text-to-image and video). Picks the worker class; never an
    # engine argument, so to_engine_kwargs() leaves it out.
    engine: Literal["vllm", "vllm_omni"] = Field(default="vllm", exclude=True)
    # vLLM-Omni only: the worker's caps on one request (OmniGenerationLimits); None takes their defaults.
    # Reaches the worker in to_engine_kwargs(), never AsyncOmni.
    generation_limits: OmniGenerationLimits | None = Field(default=None, exclude=True)
    # vLLM-Omni only: the engine's server-level guardrail gate, given to it as
    # model_config={"guardrails": <value>}. None passes nothing, so vLLM-Omni's
    # own default applies. Not a vLLM engine argument: to_engine_kwargs() adds
    # it only when set, and OmniInferenceWorker turns it into model_config.
    guardrails: StrictBool | None = Field(default=None, exclude=True)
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
    engine_step_profile: EngineStepProfile | None = Field(default=None, exclude=True)

    @model_validator(mode="after")
    def validate_engine_step_profile(self) -> ModelConfig:
        if "engine_step_profile" in self.extra_engine_kwargs:
            raise ValueError("set engine_step_profile on ModelConfig, outside extra_engine_kwargs")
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

    @model_validator(mode="after")
    def validate_guardrails(self) -> ModelConfig:
        if self.engine == "vllm_omni" and "guardrails" in self.extra_engine_kwargs:
            raise ValueError("set guardrails, not extra_engine_kwargs.guardrails")
        if self.guardrails is None:
            return self
        if self.engine != "vllm_omni":
            raise ValueError(f"guardrails applies only to engine 'vllm_omni', not {self.engine!r}")
        model_config = self.extra_engine_kwargs.get("model_config")
        if model_config is None:
            return self
        if not isinstance(model_config, dict):
            raise ValueError("extra_engine_kwargs.model_config must be a mapping when guardrails is set")
        if "guardrails" in model_config and model_config["guardrails"] is not self.guardrails:
            raise ValueError(
                f"guardrails={self.guardrails} conflicts with "
                f"extra_engine_kwargs.model_config.guardrails={model_config['guardrails']!r}"
            )
        return self

    @model_validator(mode="after")
    def validate_omni_fields(self) -> ModelConfig:
        if self.engine != "vllm_omni":
            if self.generation_limits is not None:
                raise ValueError(f"generation_limits applies only to engine 'vllm_omni', not {self.engine!r}")
            return self
        for name, field in type(self).model_fields.items():
            if name in _OMNI_FIELDS:
                continue
            default = field.get_default(call_default_factory=True)
            if getattr(self, name) != default:
                raise ValueError(
                    f"{name} does not reach the vllm_omni engine (it is built from model and extra_engine_kwargs); "
                    f"leave it at its default {default!r}. vLLM-Omni's parallelism goes in extra_engine_kwargs: "
                    "num_gpus and parallel_config"
                )
        fields = sorted(set(self.extra_engine_kwargs) & (set(type(self).model_fields) | {"text_config_overrides"}))
        if fields:
            raise ValueError(
                f"extra_engine_kwargs {fields} would not reach the vllm_omni engine (the worker drops ModelConfig "
                "field names); vLLM-Omni's parallelism goes in extra_engine_kwargs.parallel_config"
            )
        self.replica_gpus  # noqa: B018 - validates num_gpus and the parallel degrees
        return self

    @property
    def replica_gpus(self) -> int:
        """GPUs one replica's engine spans: tensor x pipeline parallel for vLLM; ``num_gpus`` for vLLM-Omni.

        A vllm_omni engine without ``extra_engine_kwargs.num_gpus`` spans the product of its parallel degrees, as
        vLLM-Omni would size it; ``to_engine_kwargs()`` then passes that as ``num_gpus``.
        """
        if self.engine != "vllm_omni":
            return int(self.tensor_parallel_size) * int(self.pipeline_parallel_size)
        num_gpus = self.extra_engine_kwargs.get("num_gpus")
        if num_gpus is not None:
            gpus = _positive_int(num_gpus, "extra_engine_kwargs.num_gpus")
            degrees = _omni_parallel_world_size(self.extra_engine_kwargs, num_gpus_given=True)
            if degrees is not None and gpus % degrees:
                # vLLM-Omni runs its parallel degrees over num_gpus ranks, so they must fit a whole number of times.
                raise ValueError(
                    f"extra_engine_kwargs.num_gpus={gpus} is not a multiple of {degrees}, the product of its "
                    "parallel degrees"
                )
            return gpus
        size = _omni_parallel_world_size(self.extra_engine_kwargs)
        assert size is not None
        return size

    def to_engine_kwargs(self) -> dict[str, Any]:
        kwargs = {k: v for k, v in self.model_dump().items() if v is not None}
        kwargs.update(self.extra_engine_kwargs)
        if len(self.text_config_overrides) > 0:
            if "hf_overrides" in self.extra_engine_kwargs:
                raise ValueError("text_config_overrides cannot be combined with extra_engine_kwargs.hf_overrides")
            # Resolved in the worker: the coordinator calling this may not have the model files.
            kwargs["text_config_overrides"] = self.text_config_overrides
        if self.guardrails is not None:
            kwargs["guardrails"] = self.guardrails
        if not arctic_inference_effective_enabled(self.extra_env):
            kwargs.pop("forest_cascade_attn_configs", None)
        if self.engine == "vllm_omni":
            # The GPUs the pool reserves for a replica (replica_gpus) are the GPUs the engine is told to span.
            kwargs["num_gpus"] = self.replica_gpus
            kwargs["generation_limits"] = (self.generation_limits or OmniGenerationLimits()).model_dump()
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
