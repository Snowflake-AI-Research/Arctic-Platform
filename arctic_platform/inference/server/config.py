# Moved to arctic_platform.inference.config, which imports without vLLM, torch or Ray; re-exported for existing callers.
from arctic_platform.inference.config import (
    ENGINE_STEP_PROFILE_MAX_STEPS,
    MODEL_CONFIGS,
    EngineStepProfile,
    GPUType,
    ModelConfig,
    OmniGenerationLimits,
    normalize_model_name,
)

__all__ = [
    "ENGINE_STEP_PROFILE_MAX_STEPS",
    "EngineStepProfile",
    "GPUType",
    "MODEL_CONFIGS",
    "ModelConfig",
    "OmniGenerationLimits",
    "normalize_model_name",
]
