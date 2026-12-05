import pytest

from arctic_platform.inference.utils import (
    VLLM_VERSION_034, VLLM_VERSION_QWEN4, get_compatible_vllm_version, require_supported_vllm_version,
)


@pytest.mark.parametrize(
    "requirement,expected",
    [
        ('vllm==0.34.0; extra == "inference"', VLLM_VERSION_034),
        (
            'vllm @ https://wheels.vllm.ai/commit/'
            'vllm-0.35.0rc1.dev267%2Bg937ab3837-cp38-abi3-manylinux_2_28_x86_64.whl ; extra == "inference"',
            VLLM_VERSION_QWEN4,
        ),
    ],
)
def test_compatible_version_from_inference_extra(monkeypatch, requirement, expected):
    monkeypatch.setattr("arctic_platform.inference.utils.requires", lambda _: [requirement])
    assert get_compatible_vllm_version() == expected


@pytest.mark.parametrize(
    "version",
    [
        VLLM_VERSION_034,
        f"{VLLM_VERSION_034}+cu130",
        f"{VLLM_VERSION_034}+build.8199363",
        VLLM_VERSION_QWEN4,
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
        "0.34.1",
        "0.34.1+cu130",
        "0.35.0rc1.dev267",
        "0.35.0rc1.dev267+g000000000",
        "0.35.0",
    ],
)
def test_require_supported_vllm_version_rejects_unvalidated_versions(version):
    with pytest.raises(RuntimeError, match="supports vLLM .* only"):
        require_supported_vllm_version(version=version)
