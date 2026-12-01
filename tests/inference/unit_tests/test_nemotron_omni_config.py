# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from types import SimpleNamespace

import pytest

from arctic_platform.inference.vllm import nemotron_omni_config
from arctic_platform.inference.vllm.nemotron_omni_config import copy_video_sizing

SUPER_VL_IMAGE_PROCESSOR = {"video_target_num_patches": 1024, "video_maintain_aspect_ratio": True}


def test_super_vl_video_sizing_comes_from_the_image_processor():
    vision_config = SimpleNamespace()
    copy_video_sizing(vision_config, SUPER_VL_IMAGE_PROCESSOR)
    assert vision_config.video_target_num_patches == 1024
    assert vision_config.video_maintain_aspect_ratio is True


@pytest.mark.parametrize("own", [{"video_target_num_patches": 576}, {"video_target_img_size": 384}])
def test_a_vision_config_video_size_is_kept(own):
    vision_config = SimpleNamespace(**own)
    copy_video_sizing(vision_config, SUPER_VL_IMAGE_PROCESSOR)
    assert vars(vision_config) == own


def test_no_video_sizing_anywhere_leaves_the_vision_config_alone():
    vision_config = SimpleNamespace()
    copy_video_sizing(vision_config, {"max_num_patches": 13312})
    assert vars(vision_config) == {}


def test_omni_architectures_get_the_nemotron_vl_hooks(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.model_executor.models import config as model_configs

    monkeypatch.setattr(nemotron_omni_config, "_PATCHED", False)
    monkeypatch.setattr(model_configs, "MODELS_CONFIG_MAP", dict(model_configs.MODELS_CONFIG_MAP))
    for architecture in nemotron_omni_config.OMNI_ARCHITECTURES:
        model_configs.MODELS_CONFIG_MAP.pop(architecture, None)

    nemotron_omni_config.ensure_nemotron_omni_config()

    for architecture in nemotron_omni_config.OMNI_ARCHITECTURES:
        hooks = model_configs.MODELS_CONFIG_MAP[architecture]
        assert issubclass(hooks, model_configs.NemotronHNanoVLV2Config)
    vision_config = SimpleNamespace()
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(vision_config=vision_config),
        hf_image_processor_config=SUPER_VL_IMAGE_PROCESSOR,
        multimodal_config=None,
    )
    model_configs.MODELS_CONFIG_MAP["NemotronH_Omni_Reasoning_V3"].verify_and_update_model_config(model_config)
    assert vision_config.video_target_num_patches == 1024
    assert vision_config.video_maintain_aspect_ratio is True
