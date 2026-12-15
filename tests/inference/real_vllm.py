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

"""The real vLLM for a test, in a suite whose other tests leave stand-in vllm modules in sys.modules."""

import sys

import pytest

# The real vLLM modules, kept after the first import: importing vLLM a second time in one process fails (torch
# refuses to register its opaque types twice).
_REAL_VLLM: dict = {}


def use_real_vllm(monkeypatch, *modules: str) -> None:
    """Put the real vLLM in sys.modules for the test (the stand-ins come back after it), or skip without one.

    *modules* are the vLLM modules the test needs; the first test to ask imports them, later ones get the same
    module objects back.
    """
    if not _REAL_VLLM:
        stand_in = sys.modules.get("vllm")
        if stand_in is not None and getattr(stand_in, "__file__", None) is None:
            for name in [name for name in sys.modules if name == "vllm" or name.startswith("vllm.")]:
                monkeypatch.delitem(sys.modules, name)
        pytest.importorskip("vllm")
    else:
        for name, module in _REAL_VLLM.items():
            monkeypatch.setitem(sys.modules, name, module)
    for module in modules:
        __import__(module)
    _REAL_VLLM.update(
        (name, module)
        for name, module in sys.modules.items()
        if (name == "vllm" or name.startswith("vllm.")) and getattr(module, "__file__", None) is not None
    )
