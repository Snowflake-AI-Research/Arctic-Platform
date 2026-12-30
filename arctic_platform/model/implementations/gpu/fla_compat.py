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

from __future__ import annotations

import importlib


def _import_fla_module(current: str, previous: str):
    try:
        return importlib.import_module(current)
    except ModuleNotFoundError as exc:
        if exc.name not in (current, current.rpartition(".")[0]):
            raise
        return importlib.import_module(previous)


def get_causal_conv1d():
    return _import_fla_module("fla.modules.causal_conv1d", "fla.modules.conv").causal_conv1d


def get_rms_norm_gated():
    return _import_fla_module("fla.modules.norm.fused_norm_gate", "fla.modules.fused_norm_gate").rms_norm_gated


def get_norm_fwd_kernels():
    gated = _import_fla_module("fla.modules.norm.fused_norm_gate", "fla.modules.fused_norm_gate")
    l2 = _import_fla_module("fla.modules.norm.l2norm", "fla.modules.l2norm")
    return gated.layer_norm_gated_fwd_kernel, l2.l2norm_fwd_kernel
