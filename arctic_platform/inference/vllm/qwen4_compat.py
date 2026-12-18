# Copyright 2026 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

"""Temporary Qwen4 support for vLLM 0.35.

When vLLM 0.36+ includes the Qwen4 model, config, renderer, and parsers,
remove this module, qwen4_renderer, qwen4_parser, and their plugin registration.
"""

from functools import wraps

from transformers import Qwen4ExpConfig


class Qwen4MoeConfig(Qwen4ExpConfig):
    model_type = "qwen4_moe"

    def __post_init__(self, **kwargs):
        for section in ("text", "vision"):
            config = getattr(self, f"{section}_config", None)
            if isinstance(config, dict):
                config["model_type"] = f"qwen4_exp_{section}"
        super().__post_init__(**kwargs)
        self.model_type = "qwen4_exp"


def ensure_qwen4_compat() -> None:
    import vllm.config.vllm as vllm_config

    from vllm.config.model import ModelConfig
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import (
        MODELS_CONFIG_MAP,
        Qwen4ExpForConditionalGenerationConfig,
    )
    from vllm.reasoning import ReasoningParserManager
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers.registry import TokenizerRegistry
    from vllm.tool_parsers import ToolParserManager
    from vllm.transformers_utils.config import _CONFIG_REGISTRY

    architecture = "Qwen4MoeForConditionalGeneration"
    if architecture not in vllm_config.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES:
        vllm_config.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES |= {architecture}
        vllm_config.default_breakable_cudagraph_architectures.cache_clear()
    if architecture not in ModelRegistry.models:
        ModelRegistry.register_model(architecture, "vllm.models.qwen4_exp:Qwen4ExpForConditionalGeneration")
    MODELS_CONFIG_MAP.setdefault(architecture, Qwen4ExpForConditionalGenerationConfig)
    _CONFIG_REGISTRY.setdefault("qwen4_moe", Qwen4MoeConfig)

    module = "arctic_platform.inference.vllm.qwen4_parser"
    if "qwen4" not in ReasoningParserManager.list_registered():
        ReasoningParserManager.register_lazy_module("qwen4", module, "Qwen4ParserReasoningAdapter")
    if "qwen4" not in ToolParserManager.tool_parsers and "qwen4" not in ToolParserManager.lazy_parsers:
        ToolParserManager.register_lazy_module("qwen4", module, "Qwen4EngineToolParser")
    if "qwen4" not in TokenizerRegistry.tokenizers:
        TokenizerRegistry.register("qwen4", "vllm.tokenizers.hf", "CachedHfTokenizer")
    if "qwen4" not in RENDERER_REGISTRY.renderers:
        RENDERER_REGISTRY.register("qwen4", "arctic_platform.inference.vllm.qwen4_renderer", "Qwen4Renderer")

    post_init = ModelConfig.__post_init__
    if getattr(post_init, "_arctic_qwen4_compat", False):
        return

    @wraps(post_init)
    def configure(self, *args, **kwargs):
        post_init(self, *args, **kwargs)
        if self.architecture == architecture and self.tokenizer_mode == "auto":
            self.tokenizer_mode = "qwen4"

    configure._arctic_qwen4_compat = True
    ModelConfig.__post_init__ = configure
