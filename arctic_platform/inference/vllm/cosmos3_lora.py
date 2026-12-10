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

"""Register the Cosmos3 mapping for adapters trained on the Hugging Face class."""

_REGISTERED = False


def ensure_cosmos3_lora() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    from vllm import ModelRegistry

    # Registered for every Cosmos3 served by vLLM: the override only adds the
    # mapper rule for Hugging Face adapter names; base weights load as before.
    ModelRegistry.register_model(
        "Cosmos3ForConditionalGeneration",
        "arctic_platform.inference.vllm.cosmos3_lora_model:Cosmos3LoRAForConditionalGeneration",
    )
    _REGISTERED = True
