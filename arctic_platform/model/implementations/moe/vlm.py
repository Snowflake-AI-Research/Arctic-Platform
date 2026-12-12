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
    "cosmos3_omni": VLMModelInfo(vision_encoder_attr="model.visual", language_model_attr="model.language_model"),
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


def has_dummy_vision_forward(model: nn.Module) -> bool:
    """Whether ``model`` holds a ``DummyVisionForwardMixin`` module, which runs its vision tower on every microbatch."""
    return any(isinstance(module, DummyVisionForwardMixin) for module in _unwrap_peft_model(model).modules())


def freeze_vision_encoder_without_dummy_forward(model: nn.Module) -> int:
    """Freeze the vision tower of a media model whose forward has no dummy vision pass; return the count frozen.

    A model type with a media spec (``common.packing.media_spec``) trains on images and video. When its forward runs
    the vision tower only on a microbatch that carries media (transformers' own forward, as for ``cosmos3_omni``), a
    trainable vision tower gets no gradient on a rank whose microbatch is text-only while the towers of other ranks
    do, and ZeRO's bucketed gradient reduction falls out of step across the ranks. Such a model trains its language
    model only: every vision-tower parameter is frozen, so the optimizer built after this holds none of them. The
    weights stay in the model, and so in its checkpoints and weight syncs.

    A model with ``DummyVisionForwardMixin`` runs its vision tower on every microbatch of a media job and keeps it
    trainable: ``qwen4_exp`` and ``qwen3_5_moe`` from their expert-parallel loaders (Arctic modeling), and ``qwen3_5``
    from the ``huggingface`` loader. Built through the ``huggingface`` loader (expert parallelism 1), ``qwen4_exp`` and
    ``qwen3_5_moe`` are transformers' own classes with no mixin, so their tower is frozen in a full job, as for
    ``cosmos3_omni``. Text-only models, and vision models with no media spec, are left as they are. A LoRA model's
    vision tower is frozen already (``exclude_vision_encoder``), so this changes nothing there.
    """
    from arctic_platform.common.packing.media_spec import media_spec_for

    if not isinstance(model, nn.Module):
        return 0
    base = _unwrap_peft_model(model)
    model_type = getattr(getattr(base, "config", None), "model_type", None)
    if not model_type or media_spec_for(model_type) is None or has_dummy_vision_forward(base):
        return 0
    vision = get_vision_encoder(base)
    if vision is None:
        return 0
    frozen = 0
    for parameter in vision.parameters():
        if parameter.requires_grad:
            parameter.requires_grad_(False)
            frozen += 1
    return frozen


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
