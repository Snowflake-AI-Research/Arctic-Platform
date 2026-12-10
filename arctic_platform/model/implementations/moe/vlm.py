"""Vision-Language Model (VLM) support utilities.

Central registry for VLM model families. On the DSS text-only path only
``get_language_model`` is exercised (it falls back to ``model.model``), but the
registry and helpers are kept for parity with prime-rl.
"""

import weakref
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from transformers.configuration_utils import PretrainedConfig


@dataclass(frozen=True)
class VLMModelInfo:
    """Per-model-family VLM architecture metadata."""

    vision_encoder_attr: str
    language_model_attr: str


# Central registry: model_type -> architecture info.
VLM_REGISTRY: dict[str, VLMModelInfo] = {
    "glm5_next": VLMModelInfo(vision_encoder_attr="model.visual", language_model_attr="model.language_model"),
    "qwen4_exp": VLMModelInfo(vision_encoder_attr="model.visual", language_model_attr="model.language_model"),
    "qwen3_vl": VLMModelInfo(vision_encoder_attr="model.visual", language_model_attr="model.language_model"),
    "qwen3_5": VLMModelInfo(vision_encoder_attr="model.visual", language_model_attr="model.language_model"),
    "qwen3_5_moe": VLMModelInfo(vision_encoder_attr="model.visual", language_model_attr="model.language_model"),
    "qwen3_vl_moe": VLMModelInfo(vision_encoder_attr="model.visual", language_model_attr="model.language_model"),
}

# Text-only default
DEFAULT_LAYER_PREFIX = "model.layers."


def _unwrap_peft_model(model: nn.Module) -> nn.Module:
    """Return the pretrained model beneath a PEFT wrapper."""
    peft_config = getattr(model, "peft_config", None)
    get_base_model = getattr(model, "get_base_model", None)
    if isinstance(peft_config, dict) and peft_config and callable(get_base_model):
        return get_base_model()
    return model


def get_vision_encoder(model: nn.Module, override: str | None = None) -> nn.Module | None:
    """Get the vision encoder module.

    Checks: config override -> registry. Returns None if not found.
    Raises ValueError on a bad config override. An override is a path on the
    pretrained model. A PEFT wrapper is removed first.
    """
    model = _unwrap_peft_model(model)
    if override is not None:
        result = _resolve_attr(model, override)
        if result is None:
            raise ValueError(f"vlm.vision_encoder_attr='{override}' does not resolve on this model")
        return result

    info = _get_model_info(model)
    if info is not None:
        return _resolve_attr(model, info.vision_encoder_attr)

    return None


def get_language_model(model: nn.Module, override: str | None = None) -> nn.Module:
    """Get the language model module (the part with transformer layers).

    Checks: config override -> registry -> model.model (text-only default).
    Raises ValueError on a bad config override. An override is a path on the
    pretrained model. A PEFT wrapper is removed first.
    """
    model = _unwrap_peft_model(model)
    if override is not None:
        result = _resolve_attr(model, override)
        if result is None:
            raise ValueError(f"vlm.language_model_attr='{override}' does not resolve on this model")
        return result

    info = _get_model_info(model)
    if info is not None:
        result = _resolve_attr(model, info.language_model_attr)
        if result is not None:
            return result

    # Text-only models: language model is directly at model.model
    return model.model


def is_vlm_architecture(model_config: PretrainedConfig) -> bool:
    """Check if the model config belongs to a known VLM architecture."""
    return _get_model_info_from_config(model_config) is not None


def get_layer_prefix(model_config: PretrainedConfig, override: str | None = None) -> str:
    """Return the weight key prefix for language model layers."""
    if override is not None:
        return override
    info = _get_model_info_from_config(model_config)
    if info is not None:
        return info.language_model_attr + ".layers."
    return DEFAULT_LAYER_PREFIX


def _get_model_info(model: nn.Module) -> VLMModelInfo | None:
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    return VLM_REGISTRY.get(model_type) if model_type else None


def _get_model_info_from_config(model_config: PretrainedConfig) -> VLMModelInfo | None:
    model_type = getattr(model_config, "model_type", None)
    return VLM_REGISTRY.get(model_type) if model_type else None


def _resolve_attr(obj, dotted_path: str):
    """Resolve a dotted attribute path like 'model.visual' on an object."""
    for part in dotted_path.split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj


class DummyVisionForwardMixin:
    """Run the vision tower on a dummy input in a text-only training microbatch of a job that takes media.

    A trainable vision tower must take part in every microbatch's backward, so that every rank produces (zero)
    gradients for its parameters and ZeRO's bucketed gradient reduction stays in lockstep across ranks whose
    microbatches differ in media. Mixed in ahead of the Hugging Face model that holds the vision tower (``visual``)
    and the language model (``language_model``); the model supplies ``dummy_vision_input()``, the keyword arguments
    of the smallest valid call of its vision tower.
    """

    # Whether this model trains in a job that takes media (``set_media_job``, once per job). Only then does a text-only
    # microbatch run the dummy vision forward; a text-only job keeps the vision tower out of backward, as before media.
    media_job: bool = False
    # The forward inputs that carry media to the vision tower: a microbatch with any of them runs the real one.
    media_values_keys: tuple[str, ...] = ("pixel_values", "pixel_values_videos")
    # Supplied by the torch.nn.Module this is mixed in ahead of.
    training: bool
    visual: torch.nn.Module

    def dummy_vision_input(self) -> dict[str, Any]:
        raise NotImplementedError(f"{type(self).__name__} must supply dummy_vision_input()")

    def forward(self, *args, **kwargs):
        if not self._needs_dummy_vision_forward(kwargs):
            return super().forward(*args, **kwargs)

        def add_zero(_module, args, language_model_kwargs):
            # Run after the token embedding, as the real vision path does: backward then reaches the vision tower
            # before the embedding on every rank, so ZeRO's gradient buckets fill in the same order on ranks with
            # and without media.
            vision_output = self.visual(**self.dummy_vision_input())
            zero = sum(tensor.sum() for tensor in _output_tensors(vision_output)) * 0
            inputs_embeds = language_model_kwargs["inputs_embeds"]
            language_model_kwargs["inputs_embeds"] = inputs_embeds + zero.to(inputs_embeds.dtype)
            return args, language_model_kwargs

        handle = self.language_model.register_forward_pre_hook(add_zero, with_kwargs=True)
        try:
            return super().forward(*args, **kwargs)
        finally:
            handle.remove()

    def _needs_dummy_vision_forward(self, kwargs) -> bool:
        if not (self.media_job and self.training and torch.is_grad_enabled()):
            return False
        if any(kwargs.get(key) is not None for key in self.media_values_keys):
            return False
        return any(parameter.requires_grad for parameter in self.visual.parameters())


# A packed text call's row boundaries, as varlen model inputs. A VLM forwards its keyword inputs to the vision tower
# too, which builds its own boundaries per image and is given them by keyword under flash attention.
TEXT_VARLEN_KWARGS = frozenset({"cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k", "seq_idx"})


def keep_text_varlen_kwargs_out_of(vision_encoder: nn.Module) -> None:
    """Drop the text call's row boundaries (``TEXT_VARLEN_KWARGS``) from every call of ``vision_encoder``."""

    def drop_text_boundaries(_module, args, kwargs):
        if TEXT_VARLEN_KWARGS.isdisjoint(kwargs):
            return None
        return args, {key: value for key, value in kwargs.items() if key not in TEXT_VARLEN_KWARGS}

    vision_encoder.register_forward_pre_hook(drop_text_boundaries, with_kwargs=True)


# Set on every module of a vision tower whose attention must stay local: each rank runs its own images whole.
_LOCAL_ATTENTION_ATTR = "_arctic_local_attention"


def _keep_attention_local_in(vision_encoder: nn.Module) -> None:
    """Route the attention calls of ``vision_encoder``'s modules to Transformers' stock kernel.

    DeepSpeed's Ulysses registration replaces the core implementation's entry in ``ALL_ATTENTION_FUNCTIONS`` (its
    instance mapping), so every module that names that implementation, a composite model's vision tower included,
    would gather heads across the sequence-parallel group and ask for text ``position_ids``. Before each call of the
    vision tower, the entry its config names becomes a dispatcher that sends that tower's modules to the stock kernel
    (the class mapping) and every other module to whatever the entry held.
    """
    for module in vision_encoder.modules():
        setattr(module, _LOCAL_ATTENTION_ATTR, True)
    name = getattr(getattr(vision_encoder, "config", None), "_attn_implementation", None)
    if not isinstance(name, str):
        return

    def install(_module, _args, _kwargs):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        from transformers.modeling_utils import AttentionInterface

        stock = AttentionInterface._global_mapping.get(name)
        current = ALL_ATTENTION_FUNCTIONS[name] if name in ALL_ATTENTION_FUNCTIONS else None
        if stock is None or current is None or current is stock or getattr(current, _LOCAL_ATTENTION_ATTR, False):
            return None

        def dispatch(module, *args, **kwargs):
            attention = stock if getattr(module, _LOCAL_ATTENTION_ATTR, False) else current
            return attention(module, *args, **kwargs)

        setattr(dispatch, _LOCAL_ATTENTION_ATTR, True)
        ALL_ATTENTION_FUNCTIONS[name] = dispatch
        return None

    vision_encoder.register_forward_pre_hook(install, with_kwargs=True)


def _qwen_vl_dummy_vision_input(self) -> dict[str, Any]:
    """A Qwen-VL vision tower's smallest valid input: one frame of one spatial-merge window of patches."""
    vision: Any = self.config.vision_config
    merge = vision.spatial_merge_size
    patch_dim = vision.in_channels * vision.temporal_patch_size * vision.patch_size**2
    reference = next(self.visual.parameters())
    pixel_values = torch.zeros(merge * merge, patch_dim, device=reference.device, dtype=reference.dtype)
    grid_thw = torch.tensor([[1, merge, merge]], device=reference.device)
    return {"hidden_states": pixel_values, "grid_thw": grid_thw}


def prepare_vision_language_model(model: nn.Module, *, freeze_vision: bool = False) -> None:
    """Ready a stock Transformers vision-language model to train on images and video.

    Its vision tower (``get_vision_encoder``) is frozen with ``freeze_vision``, is kept out of the text call's row
    boundaries (``keep_text_varlen_kwargs_out_of``), and keeps its attention local under sequence parallelism
    (``_keep_attention_local_in``). The module holding the vision tower and the language model
    becomes a ``DummyVisionForwardMixin`` when its vision tower takes Qwen-VL patches, so a trainable tower takes
    part in every microbatch's backward of a media job (``set_media_job``).

    Raises:
        ValueError: If the model has no vision tower this registry knows.
    """
    vision = get_vision_encoder(model)
    if vision is None:
        model_type = getattr(getattr(model, "config", None), "model_type", None)
        raise ValueError(f"model_type {model_type!r} has no vision tower in VLM_REGISTRY to train on images or video")
    if freeze_vision:
        vision.requires_grad_(False)
    keep_text_varlen_kwargs_out_of(vision)
    _keep_attention_local_in(vision)
    holder = next(
        (
            module
            for module in model.modules()
            if getattr(module, "visual", None) is vision and hasattr(module, "language_model")
        ),
        None,
    )
    vision_config = getattr(getattr(holder, "config", None), "vision_config", None)
    if holder is None or isinstance(holder, DummyVisionForwardMixin):
        return
    if not all(hasattr(vision_config, name) for name in ("spatial_merge_size", "temporal_patch_size", "patch_size")):
        return
    cls = type(holder)
    holder.__class__ = type(
        f"{cls.__name__}WithDummyVision",
        (DummyVisionForwardMixin, cls),
        {"dummy_vision_input": _qwen_vl_dummy_vision_input},
    )


# Each model's DummyVisionForwardMixin modules, found on the first set_media_job call.
_MEDIA_MODULES: "weakref.WeakKeyDictionary[nn.Module, tuple[DummyVisionForwardMixin, ...]]" = (
    weakref.WeakKeyDictionary()
)


def set_media_job(engine, media_job: bool) -> None:
    """Tell an engine's (or a model's) ``DummyVisionForwardMixin`` modules whether they train in a job that takes media.

    The flag is the job's, not a call's: ``initialize_training_engine(media_job=...)`` sets it when it builds the
    engine, alike on every rank of the job, and a caller that builds its engine otherwise calls this once itself. In
    such a job a text-only microbatch runs the dummy vision forward, which keeps ZeRO's gradient buckets in step
    across ranks whose microbatches differ in media.
    """
    model = getattr(engine, "module", engine)
    if not isinstance(model, nn.Module):
        return  # an engine stand-in with no modules holds no flag
    modules = _MEDIA_MODULES.get(model)
    if modules is None:
        modules = tuple(module for module in model.modules() if isinstance(module, DummyVisionForwardMixin))
        _MEDIA_MODULES[model] = modules
    for module in modules:
        module.media_job = media_job


def _output_tensors(output: Any) -> list[torch.Tensor]:
    """Every tensor in a module's output: a tensor, a ``ModelOutput``, or a nesting of tuples and lists of them."""
    if torch.is_tensor(output):
        return [output]
    if isinstance(output, Mapping):
        output = list(output.values())
    if isinstance(output, (list, tuple)):
        return [tensor for value in output for tensor in _output_tensors(value)]
    return []
