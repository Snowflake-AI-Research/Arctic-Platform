# Moved to arctic_platform.inference.config, which imports without vLLM, torch or Ray; re-exported for existing callers.
from arctic_platform.inference.config import GPUType, ModelConfig, normalize_model_name

__all__ = ["GPUType", "ModelConfig", "normalize_model_name"]
