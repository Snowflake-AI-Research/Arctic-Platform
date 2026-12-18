import asyncio
from types import SimpleNamespace

import numpy as np
from vllm.multimodal.media import MediaWithBytes
from vllm.multimodal.parse import MultiModalDataParser

from arctic_platform.inference.server import media_prompts


def test_single_video_keeps_metadata_for_vllm(monkeypatch):
    frames = np.zeros((2, 4, 4, 3), dtype=np.uint8)
    metadata = {"fps": 2.0, "frames_indices": [0, 1]}
    video = MediaWithBytes((frames, metadata), b"video")
    prompt = {"prompt_token_ids": [1], "multi_modal_data": {"video": video}}
    config = SimpleNamespace(multimodal_config=object())
    renderer = SimpleNamespace(get_mm_processor=lambda: SimpleNamespace(info=object()))
    monkeypatch.setattr(media_prompts, "engine_media_io_kwargs", lambda _config: {})

    decoded = asyncio.run(media_prompts.to_engine_prompt(prompt, config, renderer))
    parsed = MultiModalDataParser(video_needs_metadata=True).parse_mm_data(decoded["multi_modal_data"])
    assert parsed.get_all_counts() == {"video": 1}
    assert parsed["video"].metadata == [metadata]
    assert decoded["multi_modal_data"]["video"][0].original_bytes == b"video"
