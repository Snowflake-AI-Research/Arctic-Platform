"""Vision-Language Model (VLM) support utilities.

Central registry for VLM model families. On the DSS text-only path only
``get_language_model`` is exercised (it falls back to ``model.model``), but the
registry and helpers are kept for parity with prime-rl.
"""

import contextlib
import sys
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
    # Inkling2's text model is ``model`` and holds the tower beside its layers.
    "inkling2": VLMModelInfo(vision_encoder_attr="model.visual", language_model_attr="model"),
    "qwen4_exp": VLMModelInfo(vision_encoder_attr="model.visual", language_model_attr="model.language_model"),
    "qwen4_moe": VLMModelInfo(vision_encoder_attr="model.visual", language_model_attr="model.language_model"),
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


# Model types whose forward runs the vision tower only on a microbatch that carries media and that hold no
# DummyVisionForwardMixin: a media job of theirs with a trainable tower is refused.
_MEDIA_TRAINING_NEEDS_FROZEN_VISION_MODEL_TYPES = frozenset({"cosmos3_omni"})


def refuse_media_training_with_trainable_vision_encoder(model: nn.Module) -> None:
    """Refuse a media job of a ``cosmos3_omni`` model whose vision tower has trainable parameters.

    ``cosmos3_omni`` trains through transformers' own forward, which runs the vision tower only on a microbatch that
    carries an image or a video. A trainable tower then gets no gradient on a rank whose microbatch is text-only while
    the towers of other ranks do, and ZeRO's bucketed gradient reduction falls out of step across the ranks. So a
    full-parameter media job of that type is refused here; a LoRA job passes, since ``apply_peft`` keeps the vision
    tower frozen (``exclude_vision_encoder``). Every other model, and a model of that type holding a
    ``DummyVisionForwardMixin`` module, is left as it is.
    """
    if not isinstance(model, nn.Module):
        return
    base = _unwrap_peft_model(model)
    model_type = getattr(getattr(base, "config", None), "model_type", None)
    if model_type not in _MEDIA_TRAINING_NEEDS_FROZEN_VISION_MODEL_TYPES or has_dummy_vision_forward(base):
        return
    vision = get_vision_encoder(base)
    if vision is None or not any(parameter.requires_grad for parameter in vision.parameters()):
        return
    raise ValueError(
        f"full-parameter media training of {model_type} is not supported: its forward runs the vision tower only on "
        "microbatches with media, so a trainable tower puts ZeRO's gradient reduction out of step across ranks. "
        "Train it with LoRA (its vision tower stays frozen)."
    )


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


# Set on every module of a vision tower whose attention stays local: each rank runs its own images whole.
_LOCAL_ATTENTION_ATTR = "_arctic_local_attention"


def keep_attention_local_in(vision_encoder: nn.Module) -> None:
    """Route the attention calls of ``vision_encoder``'s modules to Transformers' stock kernel.

    DeepSpeed's Ulysses registration replaces the core implementation's entry in ``ALL_ATTENTION_FUNCTIONS`` (its
    instance mapping) rather than registering a name of its own, so every module that names that implementation, a
    composite model's vision tower included, would gather heads across the sequence-parallel group and ask for text
    ``position_ids``. Before each call of the vision tower, the entry its config names becomes a dispatcher that sends
    that tower's modules to the stock kernel (the class mapping) and every other module to whatever the entry held.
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


# Transformers vision towers that vLLM serves with its Qwen3-VL vision transformer, which resamples the learned
# position table in the table's dtype. Each calls ``get_vision_interpolation_indices_and_weights`` from its forward
# with the arguments ``interpolate_position_embeddings_in_table_dtype`` passes; other towers that use the helper pass
# their own grids and merge sizes.
_TABLE_DTYPE_INTERPOLATION_TOWERS = frozenset(
    {
        "Qwen3VLVisionModel",
        "Qwen3VLMoeVisionModel",
        "Qwen3_5VisionModel",
        "Qwen3_5MoeVisionModel",
        "Qwen4ExpVisionModel",
    }
)


def interpolate_position_embeddings_in_table_dtype(vision_encoder: nn.Module) -> None:
    """Resample ``vision_encoder``'s learned position table in the table's dtype, as vLLM's sampler does.

    Qwen-VL towers resample the table to each image's patch grid with Transformers'
    ``get_vision_interpolation_indices_and_weights``, whose weights are fp32: the weighted sum then runs in fp32 and
    is rounded once. vLLM casts the weights to the table's dtype and sums in it, so under bf16 a trained patch got a
    different position embedding than the sampler gave the same patch. Before each call the tower is given the
    helper's own indices with the weights cast to the table's dtype, through the ``interp_indices`` /
    ``interp_weights`` keywords the helper reads, and its forward then does vLLM's products and sum. Towers outside
    ``_TABLE_DTYPE_INTERPOLATION_TOWERS`` are left as they are.
    """
    tower = next((c for c in type(vision_encoder).__mro__ if c.__name__ in _TABLE_DTYPE_INTERPOLATION_TOWERS), None)
    modeling = sys.modules.get(tower.__module__) if tower is not None else None
    interpolation = getattr(modeling, "get_vision_interpolation_indices_and_weights", None)
    if interpolation is None or not isinstance(getattr(vision_encoder, "pos_embed", None), nn.Embedding):
        return

    def cast_interpolation_weights(module, args, kwargs):
        if "interp_indices" in kwargs or "interp_weights" in kwargs:
            return None
        grid_thw = kwargs.get("grid_thw", args[1] if len(args) > 1 else None)
        if grid_thw is None:
            return None
        indices, weights = interpolation(
            grid_thw,
            num_grid_per_side=module.num_grid_per_side,
            mode=module.interpolation_mode,
            align_corners=module.interpolation_align_corners,
            spatial_merge_size=module.config.spatial_merge_size,
        )
        weights = weights.to(module.pos_embed.weight.dtype)
        return args, {**kwargs, "interp_indices": indices, "interp_weights": weights}

    vision_encoder.register_forward_pre_hook(cast_interpolation_weights, with_kwargs=True)


def cast_frozen_vision_to_fp32(vision_encoder: nn.Module) -> None:
    """``fp32_vision``'s cast: a frozen vision tower to fp32 in place, once; a trainable or ZeRO-3 tower is refused.

    The one cast both trainer halves use (qwen4_exp's ``Qwen4ExpModelPrimeRL`` and ``run_frozen_vision_in_fp32``). It
    decides on the parameters themselves, so a tower whose weights were reloaded in bf16 is cast again.
    """
    parameters = list(vision_encoder.parameters())
    trainable = [name for name, parameter in vision_encoder.named_parameters() if parameter.requires_grad]
    if trainable:
        raise ValueError(
            f"fp32_vision runs a frozen vision tower in fp32, but {len(trainable)} of its parameters train "
            f"(e.g. {trainable[0]!r}); the optimizer holds them in the training dtype"
        )
    if any(hasattr(parameter, "ds_id") for parameter in parameters):
        raise ValueError("fp32_vision cannot cast a vision tower whose parameters ZeRO-3 partitions")
    refuse_quantized_vision(vision_encoder, "fp32_vision")
    if all(parameter.dtype == torch.float32 for parameter in parameters):
        return
    vision_encoder.float()


FLOAT_VISION_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def refuse_quantized_vision(vision_encoder: nn.Module, switch: str) -> None:
    """Refuse a quantized vision tower before an fp32 cast: ``.float()`` would widen float8 weights and their scales
    as if they were values. A tower is quantized when one of its modules carries a quantization method other than the
    unquantized one, or one of its parameters or buffers is not bf16, fp16 or fp32."""
    for name, module in vision_encoder.named_modules():
        quant_method = getattr(module, "quant_method", None)
        if quant_method is not None and type(quant_method).__name__ != "UnquantizedLinearMethod":
            raise ValueError(
                f"{switch} cannot run a quantized vision tower in fp32: {name or type(module).__name__} uses "
                f"{type(quant_method).__name__}"
            )
    tensors = list(vision_encoder.named_parameters()) + [
        (name, buffer) for name, buffer in vision_encoder.named_buffers() if buffer.is_floating_point()
    ]
    for name, tensor in tensors:
        if tensor.dtype not in FLOAT_VISION_DTYPES:
            raise ValueError(
                f"{switch} cannot run a quantized vision tower in fp32: {name} is {tensor.dtype}, not bf16, fp16 or "
                f"fp32"
            )


@contextlib.contextmanager
def fp32_vision_precision(device_type: str):
    """The fp32 vision forward in true fp32: autocast off, and neither cuDNN (the patch-embed ``Conv3d``) nor cuBLAS
    matmuls in TF32. A training job leaves cuDNN TF32 on (PyTorch's default), while vLLM's fp32 tower runs its patch
    embedding as a linear at the highest precision; both settings come back as they were after the forward."""
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    matmul_precision = torch.get_float32_matmul_precision()
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    try:
        with torch.autocast(device_type=device_type, enabled=False):
            yield
    finally:
        torch.backends.cudnn.allow_tf32 = cudnn_tf32
        torch.set_float32_matmul_precision(matmul_precision)


# The Transformers vision towers whose vLLM counterpart is Qwen3_VisionTransformer, the one tower ARCTIC_FP32_VISION
# patches (vLLM's qwen3_vl, qwen3_vl_moe and qwen3_5 models): fp32 on the trainer alone would widen the gap.
FP32_VISION_TOWERS = frozenset(
    {"Qwen3VLVisionModel", "Qwen3VLMoeVisionModel", "Qwen3_5VisionModel", "Qwen3_5MoeVisionModel"}
)


def run_frozen_vision_in_fp32(model: nn.Module) -> None:
    """Run a loaded Transformers VLM's frozen vision tower in fp32, as the sampler's ``ARCTIC_FP32_VISION`` does.

    The Transformers counterpart of ``Qwen4ExpModelPrimeRL``'s ``fp32_vision``: the body that owns the tower and its
    ``get_image_features`` (videos reach it through ``get_video_features``) casts the tower to fp32 in place at the
    first media forward, after DeepSpeed's own cast (``cast_frozen_vision_to_fp32``), and runs it with autocast and
    TF32 off (``fp32_vision_precision``); the caller casts the embeddings to the language model's dtype where it
    scatters them into ``inputs_embeds``. A model without a vision tower, a tower the sampler's switch does not
    cover (``FP32_VISION_TOWERS``), a tower that trains, or one ZeRO-3 partitions, is refused.
    """
    vision = get_vision_encoder(model)
    body = next(
        (
            m
            for m in _unwrap_peft_model(model).modules()
            if getattr(m, "visual", None) is vision and vision is not None
        ),
        None,
    )
    if body is None or not callable(getattr(body, "get_image_features", None)):
        raise ValueError(f"fp32_vision needs a vision-language model; {type(model).__name__} has no vision tower")
    if type(vision).__name__ not in FP32_VISION_TOWERS:
        raise ValueError(
            f"fp32_vision runs only the vision towers ARCTIC_FP32_VISION covers on the sampler (vLLM's "
            f"Qwen3_VisionTransformer: {sorted(FP32_VISION_TOWERS)}); {type(model).__name__}'s is "
            f"{type(vision).__name__}"
        )
    get_image_features = body.get_image_features

    def get_image_features_in_fp32(pixel_values, *args, **kwargs):
        cast_frozen_vision_to_fp32(vision)
        with fp32_vision_precision(pixel_values.device.type):
            return get_image_features(pixel_values, *args, **kwargs)

    body.get_image_features = get_image_features_in_fp32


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
