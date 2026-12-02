"""Media prompts: vLLM ``TokensPrompt`` keys with ``multi_modal_data``.

A caller that embeds the server imports this module to learn whether a worker
takes media prompts (``SUPPORTS_MEDIA``). Media arrives as raw encoded bytes, one
placeholder token per item; ``decode_media`` turns them into what vLLM's engine takes, with
vLLM's own loaders, keeping the original bytes (``MediaWithBytes``) so that
vLLM's media hashes match.

``decodable_modalities`` says which modalities ``decode_media`` can decode here:
images always (Pillow), video only when the library of the codec the engine's
video loader decodes with is importable. ``decode_media`` refuses video bytes otherwise.

The worker hands a media prompt to vLLM through ``to_engine_prompt``, adds what
vLLM returns for it with ``add_media_result``, and answers ``media_modalities``
from here.

Importing this module does not import vLLM or any video library.
"""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import os
import traceback
from collections.abc import Mapping
from typing import Any

# The encoded formats ``decode_media`` hands to vLLM's loaders live in ``common.media_formats``, which imports
# nothing heavy, so a service without vLLM can run the same check at its edge.
from arctic_platform.common.media_formats import MEDIA_FORMATS
from arctic_platform.common.media_formats import sniff_media_format
from arctic_platform.inference.server.token_prompts import check_token_tensor, is_token_tensor

SUPPORTS_MEDIA = True

logger = logging.getLogger(__name__)

__all__ = [
    "MEDIA_FORMATS",
    "MEDIA_PROMPT_KEYS",
    "SUPPORTS_MEDIA",
    "MediaDecodeError",
    "MediaDecoderError",
    "add_media_result",
    "decodable_modalities",
    "decode_media",
    "is_media_prompt",
    "media_modalities",
    "sniff_media_format",
    "to_engine_prompt",
    "valid_token_ids",
    "validate_media_prompt",
]

MEDIA_PROMPT_KEYS = frozenset(
    {"prompt_token_ids", "multi_modal_data", "mm_processor_kwargs", "multi_modal_uuids"}
)

class MediaDecodeError(ValueError):
    """A media item's bytes could not be decoded.

    The message names only the modality, the item's index and either the
    decoder's exception type or "unsupported format", never the bytes: the
    decoder's own message may echo the input.
    """


class MediaDecoderError(RuntimeError):
    """A media decoder failed in a way bad bytes do not explain (an API change, out of memory).

    Not the caller's input, so not a ``MediaDecodeError``. The message names the
    modality, the item's index and the exception type, never the bytes.
    """


# What a decoder raises for bytes it cannot decode: the builtin classes Pillow, OpenCV and
# PyAV use (PyAV's InvalidDataError is a ValueError; Pillow's UnidentifiedImageError an
# OSError), plus the library classes that subclass none of them.
_BUILTIN_DECODE_ERRORS = (ValueError, OSError, EOFError, SyntaxError)


def _library_decode_errors() -> tuple[type[BaseException], ...]:
    """Pillow's DecompressionBombError and OpenCV's cv2.error, for the libraries already loaded."""
    import sys

    found = []
    image = getattr(sys.modules.get("PIL.Image"), "DecompressionBombError", None)
    cv2_error = getattr(sys.modules.get("cv2"), "error", None)
    for cls in (image, cv2_error):
        if isinstance(cls, type) and issubclass(cls, BaseException):
            found.append(cls)
    return tuple(found)


# vLLM names two things in the ``video`` entry of ``media_io_kwargs``: the video
# loader (``video_backend``, else ``VLLM_VIDEO_LOADER_BACKEND``, else ``"opencv"``;
# an entry of its loader registry, such as ``opencv`` or a model's own loader)
# and the codec that loader decodes with (``backend``, else ``"opencv"``). The
# ``pynvvideocodec`` loader always decodes with PyNvVideoCodec. This is the
# library each codec imports; a codec not named here (``deepstream``, or any
# other) counts as not decodable.
_VIDEO_CODEC_MODULES = {"opencv": "cv2", "torchcodec": "torchcodec", "pynvvideocodec": "PyNvVideoCodec"}


def _video_codec(media_io_kwargs: dict[str, dict[str, Any]] | None) -> Any:
    video = (media_io_kwargs or {}).get("video") or {}
    loader = video.get("video_backend")
    if loader is None:
        loader = os.environ.get("VLLM_VIDEO_LOADER_BACKEND", "opencv")
    if loader == "pynvvideocodec":
        return "pynvvideocodec"
    # Any other loader, a model's or one vLLM does not know, decodes with the codec.
    codec = video.get("backend")
    return "opencv" if codec is None else codec


def _importable(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def decodable_modalities(media_io_kwargs: dict[str, dict[str, Any]] | None = None) -> frozenset[str]:
    """Return the modalities whose raw bytes ``decode_media`` can decode here.

    Always ``"image"``; ``"video"`` when the library of the video codec is
    importable. The codec is ``"pynvvideocodec"`` when the video loader (the
    ``video`` entry's ``video_backend``, else ``VLLM_VIDEO_LOADER_BACKEND``,
    else ``"opencv"``) is ``pynvvideocodec``; otherwise the ``video`` entry's
    ``backend``, else ``"opencv"``. The library is looked up, not imported.
    """
    codec = _video_codec(media_io_kwargs)
    module = _VIDEO_CODEC_MODULES.get(codec) if isinstance(codec, str) else None
    if module is not None and _importable(module):
        return frozenset({"image", "video"})
    return frozenset({"image"})


def is_media_prompt(prompt) -> bool:
    # The key, not the dict, makes a media prompt: any other dict is refused as before.
    return isinstance(prompt, dict) and "multi_modal_data" in prompt


# Prompt token-id bounds: at most this many ids, each in [0, MAX_TOKEN_ID).
MAX_PROMPT_TOKENS = 131072
MAX_TOKEN_ID = 2**31


def valid_token_ids(token_ids) -> bool:
    """Whether *token_ids* is a list of 1..131072 ints in [0, 2**31)."""
    return (
        isinstance(token_ids, list)
        and 0 < len(token_ids) <= MAX_PROMPT_TOKENS
        and all(type(token) is int and 0 <= token < MAX_TOKEN_ID for token in token_ids)
    )


def validate_media_prompt(prompt: dict) -> dict:
    """Check a media prompt's shape and return a copy with ``None`` keys dropped.

    The token ids are the unexpanded ones: vLLM's processor replaces each
    placeholder with the item's tokens. A 1-D token tensor becomes a list. The
    media itself is vLLM's to check.
    """
    unknown = prompt.keys() - MEDIA_PROMPT_KEYS
    if unknown:
        raise ValueError(f"Unknown media prompt keys: {sorted(unknown)}")
    token_ids = prompt.get("prompt_token_ids")
    if is_token_tensor(token_ids):
        token_ids = check_token_tensor(token_ids).tolist()
    if not valid_token_ids(token_ids):
        raise ValueError("Media prompt_token_ids must be 1..131072 nonnegative token IDs")
    media = prompt.get("multi_modal_data")
    if not isinstance(media, dict) or not media:
        raise ValueError("A media prompt needs a non-empty multi_modal_data dict; send token ids as a list")
    for key in ("mm_processor_kwargs", "multi_modal_uuids"):
        if prompt.get(key) is not None and not isinstance(prompt[key], dict):
            raise ValueError(f"Media prompt {key} must be a dict")
    checked = {key: value for key, value in prompt.items() if value is not None}
    checked["prompt_token_ids"] = list(token_ids)
    return checked


def _is_bytes(item: Any) -> bool:
    return isinstance(item, (bytes, bytearray, memoryview))


def _is_allowed_format(modality: str, item: Any) -> bool:
    head = bytes(item[:16])
    return any(head[offset : offset + len(magic)] == magic for offset, magic in MEDIA_FORMATS[modality])


def decode_media(prompt: dict, media_io_kwargs: dict[str, dict[str, Any]] | None = None) -> dict:
    """Return *prompt* with raw encoded image and video bytes decoded for vLLM.

    Each bytes item becomes a ``MediaWithBytes`` made by vLLM's ``ImageMediaIO`` or
    ``VideoMediaIO`` with the engine's ``media_io_kwargs``; items that are not
    bytes (already decoded) pass through. Before anything is decoded, image and
    video bytes not in a ``MEDIA_FORMATS`` format raise ``MediaDecodeError``
    (``unsupported format``). An item whose ``load_bytes`` fails raises
    ``MediaDecodeError``, unchained, and no later item is decoded. Video bytes when
    ``"video"`` is not in ``decodable_modalities`` raise ``MediaDecodeError``
    (``video decoding is not available``) before any loader is built. Video when
    vLLM's video loader cannot be imported, and bytes of any other modality, raise
    ``ValueError``.
    """
    media = prompt["multi_modal_data"]
    if not any(_is_bytes(item) for items in media.values() for item in (items if isinstance(items, list) else [items])):
        return prompt
    videos = media.get("video")
    if any(_is_bytes(item) for item in (videos if isinstance(videos, list) else [videos])) and (
        "video" not in decodable_modalities(media_io_kwargs)
    ):
        raise MediaDecodeError("video decoding is not available")
    for modality, items in media.items():
        if modality not in MEDIA_FORMATS:
            continue
        for index, item in enumerate(items if isinstance(items, list) else [items]):
            if _is_bytes(item) and not _is_allowed_format(modality, item):
                raise MediaDecodeError(f"could not decode {modality} {index} (unsupported format)")
    media_io_kwargs = media_io_kwargs or {}
    loaders: dict[str, Any] = {}

    def loader(modality: str):
        if modality not in loaders:
            loaders[modality] = _make_loader(modality, media_io_kwargs, loaders.get("image"))
        return loaders[modality]

    decoded: dict[str, Any] = {}
    for modality, items in media.items():
        single = not isinstance(items, list)
        out = []
        for index, item in enumerate([items] if single else items):
            if not _is_bytes(item):
                out.append(item)
                continue
            media_io = loader(modality)
            failed = None
            caller_fault = True
            frames: list[str] = []
            try:
                out.append(media_io.load_bytes(bytes(item)))
            except Exception as error:
                failed = type(error).__name__
                caller_fault = isinstance(error, _BUILTIN_DECODE_ERRORS + _library_decode_errors())
                if not caller_fault:
                    # Where it failed, for the operator; not the message, which may echo the input.
                    frames = traceback.format_tb(error.__traceback__)
            if failed is not None:
                # Raised outside the handler, so the decoder's exception is not even the context.
                if caller_fault:
                    raise MediaDecodeError(f"could not decode {modality} {index} ({failed})") from None
                logger.error(
                    "media decoder failed on %s %d (%s; message withheld, it may echo the input):\n%s",
                    modality, index, failed, "".join(frames),
                )
                raise MediaDecoderError(f"{modality} {index}: the decoder failed ({failed})") from None
        decoded[modality] = out[0] if single else out
    return {**prompt, "multi_modal_data": decoded}


def _make_loader(modality: str, media_io_kwargs: dict[str, dict[str, Any]], image_io: Any) -> Any:
    if modality == "image":
        from vllm.multimodal.media.image import ImageMediaIO

        return ImageMediaIO(**ImageMediaIO.merge_kwargs(media_io_kwargs.get("image"), None))
    if modality == "video":
        try:
            from vllm.multimodal.media.image import ImageMediaIO
            from vllm.multimodal.media.video import VideoMediaIO

            image_io = image_io or ImageMediaIO(**ImageMediaIO.merge_kwargs(media_io_kwargs.get("image"), None))
            return VideoMediaIO(image_io, **VideoMediaIO.merge_kwargs(media_io_kwargs.get("video"), None))
        except ImportError as error:
            raise ValueError(f"Cannot decode video: this worker has no vLLM video decoder ({error})") from error
    raise ValueError(f"Cannot decode raw {modality} bytes; send {modality} items already decoded")


async def to_engine_prompt(
    prompt: dict, model_config: Any, renderer: Any, request_id: str
) -> tuple[Any, dict[str, list[str]]]:
    """The vLLM ``TokensPrompt`` for a validated media prompt, and its media hashes.

    Raw bytes are decoded with the engine's ``media_io_kwargs`` (``decode_media``)
    and the decoded items hashed (``_media_hashes``). Raises ``ValueError`` when
    the model takes no media.
    """
    from vllm.inputs import TokensPrompt

    mm_config = model_config.multimodal_config
    if mm_config is None:
        raise ValueError(f"Model {model_config.model} does not take multi_modal_data")

    def decode_and_hash(raw: dict) -> tuple[dict, dict[str, list[str]]]:
        decoded = decode_media(raw, mm_config.media_io_kwargs)
        return decoded, _media_hashes(decoded, model_config, renderer, request_id)

    # Decoding and hashing are CPU work over every media byte: one thread hop, off the event loop.
    decoded, media_hashes = await asyncio.to_thread(decode_and_hash, prompt)
    return TokensPrompt(**decoded), media_hashes


def add_media_result(
    result: dict[str, Any], final_output: Any, media_hashes: dict[str, list[str]], request_id: str
) -> None:
    """Add a media request's expanded ``prompt_token_ids`` and its ``mm_hashes`` to *result*."""
    # RL trains on the expanded ids and keys router replay and prefix caching
    # on them and the media hashes.
    expanded_ids = getattr(final_output, "prompt_token_ids", None)
    if not expanded_ids:
        raise RuntimeError(f"vLLM returned no prompt_token_ids for media request {request_id}")
    result["prompt_token_ids"] = list(expanded_ids)
    result["mm_hashes"] = media_hashes


def media_modalities(model_config: Any) -> dict[str, int]:
    """``{modality: placeholder token id}`` for each modality ``decode_media`` decodes for this engine.

    The modalities from the engine's resolved ``media_io_kwargs`` and this
    process's environment and libraries, the ids from the engine's HF config
    through the model type's media spec (else the config's ``image_token_id`` /
    ``video_token_id``). ``{}`` when the model takes no media. A modality whose
    placeholder id the config lacks is left out.
    """
    mm_config = model_config.multimodal_config
    if mm_config is None:
        return {}
    ids = _placeholder_ids(model_config.hf_config)
    decodable = decodable_modalities(mm_config.media_io_kwargs)
    return {modality: ids[modality] for modality in sorted(decodable) if modality in ids}


# vllm/multimodal/processing/inputs.py (v0.33.0) lines 13-17.
_HF_MODALITY_PROCESSOR_KWARGS = {
    "image": "images_kwargs",
    "video": "videos_kwargs",
    "audio": "audio_kwargs",
}


def _media_hashes(
    prompt: Mapping[str, Any], model_config: Any, renderer: Any, request_id: str
) -> dict[str, list[str]]:
    """The per-item media hashes vLLM uses for its processor and prefix caches.

    vLLM 0.33 does not hand them back: ``RequestOutput`` (vllm/outputs.py,
    v0.33.0, lines 137-200) has no hash field. They exist only inside the engine,
    on the ``MultiModalInput`` the renderer's ``_process_multimodal`` builds
    (vllm/renderers/base.py, v0.33.0, lines 944-985) and on each item's
    ``MultiModalFeatureSpec.mm_hash`` (vllm/multimodal/inputs.py, v0.33.0, lines
    344-373), and ``AsyncLLM.generate`` returns neither. Running the renderer a
    second time to get them would run the HF processor again, touch the processor
    cache and draw a new request id from its counter. So this repeats
    ``ProcessorInputs.get_mm_hashes`` (vllm/multimodal/processing/inputs.py,
    v0.33.0, lines 34-109) with vLLM's own ``MultiModalHasher`` and the engine's
    ``mm_hasher_algorithm`` (vllm/config/multimodal.py, v0.33.0, line 372). The
    items are the ones vLLM hashes: the renderer's own processor parses the data
    (vllm/renderers/base.py, v0.33.0, line 959; a ``None`` modality is dropped,
    vllm/multimodal/parse.py, v0.33.0, lines 861-873) and each item is taken from
    ``get_all_items_for_hash`` (vllm/multimodal/processing/inputs.py, v0.33.0, line
    85). That item is not always the prompt's: a decoded video
    ``MediaWithBytes((frames, metadata), bytes)`` is hashed as
    ``(MediaWithBytes(frames, bytes), metadata)`` (parse.py lines 412-417 and
    650-654), and a PIL image is hashed after its RGB conversion (lines 772-777).
    ``model_id`` is the processor info's ``model_id``, which vLLM passes
    (vllm/multimodal/processing/processor.py, v0.33.0, lines 1396-1401). Each
    item is hashed with ``model_id``, the item (or the caller's uuid in its place)
    and the non-empty ``mm_processor_kwargs``, scoped to the item's modality; a
    caller's uuid is the hash only when those are empty (inputs.py lines 70-105). vLLM's
    other factor, ``media_io_kwargs``, is always empty here: a media prompt cannot
    carry it (``MEDIA_PROMPT_KEYS``).

    The kwargs are the prompt's own, as vLLM's renderer hands them over
    (vllm/renderers/base.py, v0.33.0, lines 1066-1074 and 966-971): the engine's
    ``mm_processor_kwargs`` are not on ``ProcessorInputs`` and its
    ``media_io_kwargs`` only decode, so neither is a hash factor. With
    ``mm_processor_cache_gb == 0`` and prefix caching off, vLLM gives every item
    without a uuid a per-request one instead of hashing its content (lines
    923-938); its ids come from a renderer counter this worker cannot see (line
    957), so this does the same with ``request_id``: the hashes are per request,
    as vLLM's are, and never shared across requests.
    """
    from vllm.multimodal.hasher import MultiModalHasher

    mm_config = model_config.multimodal_config
    if mm_config is None:
        raise ValueError(f"Model {model_config.model} does not take multi_modal_data")
    algorithm = mm_config.mm_hasher_algorithm
    processor_kwargs = prompt.get("mm_processor_kwargs") or {}
    synthetic_uuids = mm_config.mm_processor_cache_gb == 0 and not renderer.config.cache_config.enable_prefix_caching
    uuids = prompt.get("multi_modal_uuids") or {}
    info = renderer.get_mm_processor().info
    hashes: dict[str, list[str]] = {}
    for modality, data_items in info.parse_mm_data(prompt["multi_modal_data"]).items():
        items = data_items.get_all_items_for_hash()
        item_uuids = uuids.get(modality)
        if item_uuids is None:
            item_uuids = [None] * len(items)
        elif not isinstance(item_uuids, list):
            # vllm/multimodal/parse.py (v0.33.0) lines 883-890: a single uuid is a list of one.
            item_uuids = [item_uuids]
        if len(item_uuids) != len(items):
            raise ValueError(f"Got {len(item_uuids)} multi_modal_uuids for {len(items)} {modality} items")
        if synthetic_uuids:
            item_uuids = [
                uuid if uuid is not None else f"{request_id}-{modality}-{i}"
                for i, uuid in enumerate(item_uuids)
            ]
        if modality in _HF_MODALITY_PROCESSOR_KWARGS:
            scoped_key = _HF_MODALITY_PROCESSOR_KWARGS[modality]
            mm_processor_kwargs = {
                key: value
                for key, value in processor_kwargs.items()
                if key not in _HF_MODALITY_PROCESSOR_KWARGS.values() or key == scoped_key
            }
        else:
            mm_processor_kwargs = dict(processor_kwargs)
        hash_factors = {"mm_processor_kwargs": mm_processor_kwargs} if mm_processor_kwargs else {}
        hashes[modality] = [
            MultiModalHasher.hash_kwargs(
                algorithm,
                model_id=info.model_id,
                **{modality: uuid if uuid is not None else item},
                **hash_factors,
            )
            if uuid is None or hash_factors
            else uuid
            for item, uuid in zip(items, item_uuids)
        ]
    return hashes


def _placeholder_ids(hf_config: Any) -> dict[str, int]:
    """``{modality: placeholder token id}`` from a loaded HF config.

    The media spec of the config's ``model_type`` gives them; a model type
    without one falls back to the config's ``image_token_id`` /
    ``video_token_id``, read as the Qwen-VL spec reads them.
    """
    # Imported here, not at module level: this keeps ``common.packing`` (and
    # the ``torch.nn.functional`` it imports) off the import path of this
    # module and of worker.py.
    from arctic_platform.common.packing.media_spec import config_placeholder_ids
    from arctic_platform.common.packing.media_spec import media_spec_for

    spec = media_spec_for(getattr(hf_config, "model_type", None) or "")
    if spec is not None:
        return spec.placeholder_ids(hf_config)
    return config_placeholder_ids(hf_config)
