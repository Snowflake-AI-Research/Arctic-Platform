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

from arctic_platform.common import worker_cpus as wc
from arctic_platform.common.utils.server_models import JobConfig
from arctic_platform.common.worker_cpus import node_physical_cores
from arctic_platform.common.worker_cpus import parse_cpulist
from arctic_platform.common.worker_cpus import plan_worker_cpus
from arctic_platform.common.worker_cpus import ray_cpu_claim
from arctic_platform.common.worker_cpus import schedulable_claim
from arctic_platform.common.worker_cpus import worker_capacity
from arctic_platform.common.worker_cpus import worker_cpu_options

# An H200 node's NUMA node 0: 48 physical cores, CPUs 0-47 with hyperthread siblings 96-143.
NODE0 = [(c, c + 96) for c in range(48)]


def _plan(worker_cpus="auto", cpu_binding="numa", *, omp="1", ray_cpus=None, node=0, cores=NODE0, index=0, count=1):
    return plan_worker_cpus(
        worker_cpus,
        cpu_binding,
        inherited_omp=omp,
        ray_cpus=ray_cpus,
        numa_node=node,
        node_cores=cores,
        gpu_index=index,
        gpus_on_node=count,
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


def test_auto_splits_the_node_among_its_gpus_without_overlap():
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


# --- Ray CPU claims ---------------------------------------------------------------------------------------------------

H200_NODE = (192.0, 8.0)  # logical CPUs, GPUs


def test_auto_claims_the_per_gpu_share_of_the_smallest_gpu_node():
    assert ray_cpu_claim("auto", [H200_NODE]) == 24
    assert ray_cpu_claim("auto", [H200_NODE, (64.0, 8.0)]) == 8
    assert ray_cpu_claim("auto", [(192.0, 1.0)]) == 192  # one visible GPU
    assert ray_cpu_claim(12, [H200_NODE]) == 12
    assert ray_cpu_claim("inherit", [H200_NODE]) == 0
    assert ray_cpu_claim("auto", []) == 0


def test_capacity_and_the_largest_claim_that_fits():
    assert worker_capacity(24, [H200_NODE]) == 8
    assert worker_capacity(48, [H200_NODE]) == 4
    assert schedulable_claim(48, 8, [H200_NODE]) == 24
    assert schedulable_claim(24, 8, [H200_NODE]) == 24
    assert schedulable_claim(24, 16, [H200_NODE, H200_NODE]) == 24
    assert schedulable_claim(8, 4, [(2.0, 8.0)]) == 0  # Ray started with 2 CPUs: no claim fits four workers


@pytest.fixture
def fake_ray(monkeypatch):
    import ray

    state = {"nodes": [H200_NODE], "available": 192.0}
    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    monkeypatch.setattr(ray, "available_resources", lambda: {"CPU": state["available"]})
    monkeypatch.setattr(wc, "_ray_gpu_nodes", lambda: state["nodes"])
    return state


def test_options_claim_the_share(fake_ray):
    assert worker_cpu_options({"worker_cpus": "auto"}, 8) == {"num_cpus": 24}
    assert worker_cpu_options({"worker_cpus": "inherit"}, 8) == {}


def test_an_unschedulable_claim_is_lowered_with_a_warning(fake_ray, caplog):
    with caplog.at_level("WARNING"):
        assert worker_cpu_options({"worker_cpus": 48}, 8) == {"num_cpus": 24}
    assert "can never be scheduled" in caplog.text


def test_no_claim_fits_so_none_is_made(fake_ray, caplog):
    fake_ray["nodes"] = [(2.0, 8.0)]  # Ray started with 2 CPUs on an 8-GPU node
    with caplog.at_level("WARNING"):
        assert worker_cpu_options({"worker_cpus": 8}, 4) == {}
    assert "can never be scheduled" in caplog.text


def test_busy_cpus_lower_an_auto_claim(fake_ray, caplog):
    fake_ray["available"] = 100.0  # e.g. long-lived actors such as the Ray server's state actor hold the rest
    with caplog.at_level("WARNING"):
        assert worker_cpu_options({"worker_cpus": "auto"}, 8) == {"num_cpus": 12}
    assert "lowered to 12" in caplog.text


def test_busy_cpus_make_an_explicit_claim_wait_with_a_warning(fake_ray, caplog):
    fake_ray["available"] = 100.0
    with caplog.at_level("WARNING"):
        assert worker_cpu_options({"worker_cpus": 24}, 8) == {"num_cpus": 24}
    assert "only 100 are free now" in caplog.text


def test_too_few_gpus_leaves_the_claim_alone(fake_ray, caplog):
    with caplog.at_level("WARNING"):
        assert worker_cpu_options({"worker_cpus": "auto"}, 16) == {"num_cpus": 24}
    assert "GPUs, not CPUs" in caplog.text


def test_placement_group_bundles_cap_the_claim(fake_ray):
    assert worker_cpu_options({"worker_cpus": "auto"}, 8, bundle_cpus=4) == {"num_cpus": 4}


def test_no_ray_no_claim(monkeypatch):
    import ray

    monkeypatch.setattr(ray, "is_initialized", lambda: False)
    assert worker_cpu_options({"worker_cpus": "auto"}, 8) == {}


def test_the_ray_claim_sets_the_cores_and_the_gpu_picks_the_slice():
    plan = _plan(omp="24", ray_cpus=24.0, index=2, count=4)  # 8-GPU node: 24 logical CPUs = 12 cores, GPU 2 of 4
    assert plan.threads == 12
    assert plan.cpus == tuple(range(24, 36)) + tuple(range(120, 132))


def test_a_rebuilt_worker_with_no_claim_keeps_its_static_share(monkeypatch):
    # Rebuilt while its predecessor still holds the CPUs: auto claims nothing and Ray reports its default of 1 CPU.
    plan = _plan(omp="1", ray_cpus=1.0, index=1, count=4)
    assert plan.threads == 12
    assert plan.cpus == tuple(range(12, 24)) + tuple(range(108, 120))


def test_a_rebuilt_worker_keeps_the_threads_the_launch_asked_for_on_as_many_cores():
    plan = _plan(omp="48", ray_cpus=1.0, index=0, count=4)  # OMP_NUM_THREADS=48 numactl ... launch
    assert plan.threads == 48
    assert len(plan.cpus) == 96


def test_an_explicit_count_binds_that_many_cores():
    plan = _plan(worker_cpus=20, index=0, count=4)
    assert plan.threads == 20
    assert len(plan.cpus) == 40


def test_a_claim_beyond_the_numa_node_is_capped_by_it():
    plan = _plan(omp="192", ray_cpus=192.0)  # one visible GPU: Ray grants the whole node's CPUs
    assert plan.threads == 48
    assert len(plan.cpus) == 96


def test_gpu_placement_reads_the_gpus_numa_node_and_position(tmp_path, monkeypatch):
    from types import SimpleNamespace

    for address, node in (("0000:1b:00.0", 0), ("0000:43:00.0", 0), ("0000:52:00.0", 0), ("0000:9d:00.0", 1)):
        dev = tmp_path / "bus/pci/devices" / address
        dev.mkdir(parents=True)
        (dev / "vendor").write_text("0x10de\n")
        (dev / "class").write_text("0x030200\n")
        (dev / "numa_node").write_text(f"{node}\n")
    nic = tmp_path / "bus/pci/devices/0000:1c:00.0"
    nic.mkdir(parents=True)
    (nic / "vendor").write_text("0x15b3\n")
    (nic / "class").write_text("0x020000\n")
    (nic / "numa_node").write_text("0\n")
    props = SimpleNamespace(pci_domain_id=0, pci_bus_id=0x43, pci_device_id=0)
    monkeypatch.setattr(wc.torch.cuda, "get_device_properties", lambda device: props)
    assert wc.gpu_placement(sysfs=tmp_path) == (0, 1, 3)


def test_job_config_keeps_the_worker_host_options():
    config = JobConfig(model_name="m", worker_cpus=12, cpu_binding="none", pin_memory_backend="framework")
    dumped = config.model_dump()
    assert (dumped["worker_cpus"], dumped["cpu_binding"], dumped["pin_memory_backend"]) == (12, "none", "framework")
    assert JobConfig(model_name="m").model_dump()["worker_cpus"] == "auto"
    for bad in ({"worker_cpus": 0}, {"worker_cpus": "many"}, {"cpu_binding": "socket"}, {"pin_memory_backend": "x"}):
        with pytest.raises(ValueError):
            JobConfig(model_name="m", **bad)
