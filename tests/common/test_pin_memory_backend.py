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
"""The job's pin_memory_backend selects the training framework's host pinning in the worker process."""

import pytest

from arctic_platform.common.deepspeed_worker import apply_pin_memory_backend


@pytest.mark.parametrize("backend,ds_backend", [("torch", "torch"), ("framework", "native")])
def test_backend_selects_deepspeed_pinning(monkeypatch, backend, ds_backend):
    monkeypatch.delenv("DS_PIN_MEMORY_BACKEND", raising=False)
    apply_pin_memory_backend(backend)
    import os

    assert os.environ["DS_PIN_MEMORY_BACKEND"] == ds_backend


def test_unknown_backend_is_rejected(monkeypatch):
    monkeypatch.delenv("DS_PIN_MEMORY_BACKEND", raising=False)
    with pytest.raises(ValueError, match="pin_memory_backend"):
        apply_pin_memory_backend("native")
