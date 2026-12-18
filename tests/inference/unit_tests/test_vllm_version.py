import pytest

from arctic_platform.inference.utils import VLLM_VERSION_035, require_supported_vllm_version


@pytest.mark.parametrize(
    "version",
    [
        VLLM_VERSION_035,
        f"{VLLM_VERSION_035}+cu130",
        f"{VLLM_VERSION_035}+build.8199363",
    ],
)
def test_require_supported_vllm_version_accepts_validated_versions(version):
    assert require_supported_vllm_version(version=version) == version


@pytest.mark.parametrize(
    "version",
    [
        "0.18.0",
        "0.26.0",
        "0.30.0",
        "0.31.0",
        "0.32.0",
        "0.33.0",
        "0.33.0+cu130",
        "0.33.0rc1.dev1045+gf905e7007",
        "0.34.0",
        "0.34.1",
        "0.34.1+cu130",
        "0.35.1",
    ],
)
def test_require_supported_vllm_version_rejects_unvalidated_versions(version):
    with pytest.raises(RuntimeError, match="supports vLLM .* only"):
        require_supported_vllm_version(version=version)
