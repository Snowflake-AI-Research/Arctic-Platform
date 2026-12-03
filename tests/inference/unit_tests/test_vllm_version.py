import pytest

from arctic_platform.inference import utils
from arctic_platform.inference.utils import VLLM_VERSION_V2, require_supported_vllm_version


def test_require_supported_vllm_version_accepts_validated_versions():
    assert require_supported_vllm_version(version=VLLM_VERSION_V2) == VLLM_VERSION_V2


@pytest.mark.parametrize("version", ["0.33.0", "0.33.0+cu130", "0.33.0+build.8199363"])
def test_require_supported_vllm_version_accepts_local_labels_for_release_pins(monkeypatch, version):
    monkeypatch.setattr(utils, "SUPPORTED_VLLM_VERSIONS", ("0.33.0",))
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
        "0.33.1",
        "0.33.0rc1.dev1045",
        "0.33.0rc1.dev1045+g000000000",
        "0.33.0rc1.dev1046+gf905e7007",
    ],
)
def test_require_supported_vllm_version_rejects_unvalidated_versions(version):
    with pytest.raises(RuntimeError, match="supports vLLM .* only"):
        require_supported_vllm_version(version=version)
