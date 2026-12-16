# Moved to arctic_platform.inference.config, which imports without vLLM, torch or Ray; re-exported for existing callers.
from arctic_platform.inference.config import MODEL_CONFIGS
from arctic_platform.inference.config import GPUType
from arctic_platform.inference.config import ModelConfig
from arctic_platform.inference.config import OmniGenerationLimits
from arctic_platform.inference.config import normalize_model_name

__all__ = ["GPUType", "MODEL_CONFIGS", "ModelConfig", "OmniGenerationLimits", "normalize_model_name"]
