# Copyright 2026 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0

import asyncio

import pytest

from arctic_platform.testing_utils import require_torch_gpu, tiny_glm5_next_config


@require_torch_gpu
@pytest.mark.parametrize("mode", ["auto", "auto_lora", "auto_custom_codec", "explicit_text", "explicit_multimodal"])
def test_glm_frontend_mode_reaches_renderer(tmp_path, monkeypatch, mode):
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.multimodal.gpu_ipc_memory import reserve_mm_ipc_gpu_memory
    from vllm.renderers.registry import renderer_from_config

    from arctic_platform.inference.server import engine_builder
    from arctic_platform.inference.server.media_prompts import media_modalities

    config = tiny_glm5_next_config()
    config.architectures = ["Glm5NextForConditionalGeneration"]
    config.to_json_file(str(tmp_path / "config.json"), use_diff=False)
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "0")
    monkeypatch.setattr(engine_builder, "_create_async_engine_args", lambda kwargs, **_: AsyncEngineArgs(**kwargs))

    kwargs = {
        "model": str(tmp_path), "skip_tokenizer_init": True,
        "max_model_len": 128, "max_num_batched_tokens": 128,
        "media_io_kwargs": {"video": {"backend": "pynvvideocodec"}},
    }
    if mode == "auto_lora":
        kwargs.update(enable_lora=True, max_lora_rank=8)
    elif mode == "auto_custom_codec":
        kwargs["media_io_kwargs"]["video"]["num_frames"] = 4
    elif mode == "explicit_text":
        kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}
    elif mode == "explicit_multimodal":
        kwargs["language_model_only"] = False

    prepared = engine_builder._PreparedEngine(engine_kwargs=kwargs, arctic_enabled=False)

    def start(vllm_config):
        renderer_from_config(vllm_config)
        return object()

    if mode == "explicit_multimodal":
        with pytest.raises(ValueError, match="multimodal preprocessing requires the Rust frontend"):
            asyncio.run(engine_builder._start(prepared, start=start))
        assert kwargs["language_model_only"] is False
        return

    started = asyncio.run(engine_builder._start(prepared, start=start))
    assert not started.vllm_config.model_config.supports_multimodal_inputs
    assert media_modalities(started.vllm_config.model_config) == {}
    assert kwargs.get("language_model_only") is (True if mode.startswith("auto") else None)
    if mode in ("auto", "auto_lora"):
        assert "media_io_kwargs" not in kwargs
        available = 8 * 1024**3
        assert reserve_mm_ipc_gpu_memory(available, started.vllm_config.model_config.multimodal_config, 1) == available
    else:
        assert "media_io_kwargs" in kwargs


@require_torch_gpu
def test_other_multimodal_model_keeps_media_enabled(tmp_path, monkeypatch):
    from transformers import AutoConfig
    from vllm.engine.arg_utils import AsyncEngineArgs

    from arctic_platform.inference.server import engine_builder

    config = AutoConfig.for_model("qwen3_5")
    config.architectures = ["Qwen3_5ForConditionalGeneration"]
    config.to_json_file(str(tmp_path / "config.json"), use_diff=False)
    monkeypatch.setattr(engine_builder, "_create_async_engine_args", lambda kwargs, **_: AsyncEngineArgs(**kwargs))
    kwargs = {"model": str(tmp_path), "skip_tokenizer_init": True, "max_model_len": 128, "max_num_batched_tokens": 128}
    prepared = engine_builder._PreparedEngine(engine_kwargs=kwargs, arctic_enabled=False)

    started = asyncio.run(engine_builder._start(prepared, start=lambda _: object()))

    assert started.vllm_config.model_config.supports_multimodal_inputs
    assert "language_model_only" not in kwargs
