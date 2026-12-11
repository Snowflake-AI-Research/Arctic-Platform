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

from importlib.util import find_spec

from packaging.version import Version
from transformers import AutoConfig
from transformers import __version__ as transformers_version

HAS_NATIVE_QWEN4_MOE = find_spec("transformers.models.qwen4_moe") is not None

if HAS_NATIVE_QWEN4_MOE:
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig
else:
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig

    class Qwen4MoeConfig(Qwen4ExpConfig):  # type: ignore[no-redef]
        model_type = "qwen4_moe"


def register_qwen4_moe_config() -> None:
    if not HAS_NATIVE_QWEN4_MOE and Version(transformers_version) >= Version("5.25.0"):
        AutoConfig.register("qwen4_moe", Qwen4MoeConfig, exist_ok=True)
