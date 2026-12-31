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
"""Built-in loaders. Importing this package registers them."""

from arctic_platform.model.loaders import cosmos3_generator  # noqa: F401
from arctic_platform.model.loaders import deepseek_v4  # noqa: F401
from arctic_platform.model.loaders import deepseek_v41  # noqa: F401
from arctic_platform.model.loaders import dflash2  # noqa: F401
from arctic_platform.model.loaders import diffusers_generator  # noqa: F401
from arctic_platform.model.loaders import flash_moe  # noqa: F401
from arctic_platform.model.loaders import generic_moe  # noqa: F401
from arctic_platform.model.loaders import glm_moe_dsa  # noqa: F401
from arctic_platform.model.loaders import huggingface  # noqa: F401
from arctic_platform.model.loaders import inkling  # noqa: F401
from arctic_platform.model.loaders import inkling2  # noqa: F401
from arctic_platform.model.loaders import pi05  # noqa: F401
from arctic_platform.model.loaders import qwen3_5_moe  # noqa: F401
