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
"""Cgroup memory usage and limit without a torch dependency."""


def read_cgroup_memory(root: str = "/sys/fs/cgroup", *, strict: bool = False) -> tuple[int | None, int | None]:
    """Return usage and limit in bytes, preferring cgroup v2 over v1.

    Missing files and unlimited values return None. With strict=True, other read and parse errors propagate.
    """

    def read(name: str) -> int | None:
        try:
            with open(f"{root}/{name}") as handle:
                value = handle.read().strip()
            return None if value in ("", "max") else int(value)
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            if strict:
                raise
            return None

    usage = read("memory.current")
    limit = read("memory.max")
    if usage is None:
        usage = read("memory/memory.usage_in_bytes")
        limit = read("memory/memory.limit_in_bytes")
    return usage, limit
