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

"""The job's worker_cpus and cpu_binding give each worker its share of its GPU's NUMA-node cores."""

import pytest

from arctic_platform.common.worker_cpus import node_physical_cores
from arctic_platform.common.worker_cpus import parse_cpulist
from arctic_platform.common.worker_cpus import plan_worker_cpus

# An H200 node's NUMA node 0: 48 physical cores, CPUs 0-47 with hyperthread siblings 96-143.
NODE0 = [(c, c + 96) for c in range(48)]


def _plan(worker_cpus="auto", cpu_binding="numa", *, omp="1", node=0, cores=NODE0, index=0, count=1):
    return plan_worker_cpus(
        worker_cpus,
        cpu_binding,
        inherited_omp=omp,
        numa_node=node,
        node_cores=cores,
        local_index=index,
        local_count=count,
    )


def test_parse_cpulist():
    assert parse_cpulist("0-2,96-97\n") == [0, 1, 2, 96, 97]
    assert parse_cpulist("5") == [5]


def test_node_physical_cores_groups_hyperthread_siblings(tmp_path):
    (tmp_path / "devices/system/node/node1").mkdir(parents=True)
    (tmp_path / "devices/system/node/node1/cpulist").write_text("2-3,6-7\n")
    for cpu, core in ((2, 0), (3, 1), (6, 0), (7, 1)):
        topo = tmp_path / f"devices/system/cpu/cpu{cpu}/topology"
        topo.mkdir(parents=True)
        (topo / "physical_package_id").write_text("1\n")
        (topo / "core_id").write_text(f"{core}\n")
    assert node_physical_cores(1, sysfs=tmp_path) == [(2, 6), (3, 7)]


def test_auto_gives_a_single_worker_the_whole_node():
    plan = _plan()
    assert plan.threads == 48
    assert plan.cpus == tuple(range(48)) + tuple(range(96, 144))
    assert plan.numa_node == 0


def test_auto_splits_the_node_among_its_workers_without_overlap():
    plans = [_plan(index=i, count=4) for i in range(4)]
    assert [p.threads for p in plans] == [12] * 4
    cpus = [set(p.cpus) for p in plans]
    assert all(len(c) == 24 for c in cpus)
    assert set().union(*cpus) == {c for core in NODE0 for c in core}
    assert sum(len(c) for c in cpus) == len(set().union(*cpus))


def test_auto_keeps_a_user_set_thread_count_but_still_binds():
    plan = _plan(omp="32")
    assert plan.threads == 32
    assert plan.cpus is not None


def test_explicit_count_and_no_binding():
    plan = _plan(worker_cpus=8, cpu_binding="none", omp="48")
    assert plan.threads == 8
    assert plan.cpus is None


def test_inherit_changes_nothing():
    plan = _plan(worker_cpus="inherit")
    assert plan.threads is None and plan.cpus is None


def test_unknown_numa_node_sets_threads_without_binding(monkeypatch):
    monkeypatch.setattr("os.cpu_count", lambda: 192)
    plan = _plan(node=None, cores=[])
    assert plan.threads == 192
    assert plan.cpus is None


@pytest.mark.parametrize("bad", ["many", 0, -2, True])
def test_rejects_bad_worker_cpus(bad):
    with pytest.raises(ValueError, match="worker_cpus"):
        _plan(worker_cpus=bad)


def test_rejects_bad_cpu_binding():
    with pytest.raises(ValueError, match="cpu_binding"):
        _plan(cpu_binding="socket")
