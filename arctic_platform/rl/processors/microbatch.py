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

"""A default token budget for test and correctness-harness callers that send an explicit ``mb_spec``.

A worker reads a job's ``mb_spec`` as its call token budget, so a caller that sends this default in every payload
(the correctness harness does) plans with that budget; with no job or request budget,
:func:`arctic_platform.common.call_plan.call_budget` plans ``gradient_accumulation_steps`` calls instead.
"""

DEFAULT_MAX_TOKENS_PER_MB = 10240
