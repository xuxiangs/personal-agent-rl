import json
from pathlib import Path

import pytest

from pa_rl.runtime.resources import parse_topology, validate_profile

PROFILES = Path(__file__).resolve().parents[1] / "configs" / "resources"


def profile(name="h800_4gpu"):
    return json.loads((PROFILES / f"{name}.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "name", ["h800_1gpu", "h800_2gpu", "h800_4gpu", "h800_8gpu", "h800_8gpu_split"]
)
def test_resource_profiles_preserve_global_batch(name):
    config = profile(name)
    result = validate_profile(config, available_gpus=config["hardware"]["gpu_count"])
    assert result["configuration_valid"] and result["sequences_per_update"] == 32
    assert not result["topology_checked"] and not result["nvlink_verified"]
    assert result["unused_gpu_ids"] == []


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("overlap", "disjoint learner and rollout device sets"),
        ("tp", "divisible by tensor_parallel"),
        ("batch", "global sequence count must be divisible"),
        ("duplicate", "duplicate GPU indices"),
        ("unavailable", "available GPUs: 2"),
        ("async_colocated", "requires separate device pools"),
    ],
)
def test_invalid_placement_or_batch_rejected(case, message):
    p = profile()
    kwargs = {}
    if case == "overlap":
        p["placement"] = "split"
    elif case == "tp":
        p["rollout"]["tensor_parallel"] = 3
    elif case == "batch":
        p["batch"]["micro_batch_per_gpu"] = 3
    elif case == "duplicate":
        p["learner"]["gpus"] = [0, 0, 1, 2]
    elif case == "unavailable":
        kwargs["available_gpus"] = 2
    else:
        p["schedule"] = {"mode": "async", "max_policy_lag": 1}
    with pytest.raises(ValueError, match=message):
        validate_profile(p, **kwargs)


def test_split_roles_can_use_bounded_async_schedule_without_overlapping_devices():
    p = profile("h800_8gpu_split")
    p["schedule"] = {"mode": "async", "max_policy_lag": 1}
    result = validate_profile(p)
    assert result["learner_world_size"] == 4
    assert result["rollout_replicas"] == 2 and result["worker_replicas"] == 1
    p["worker"]["gpus"] = [4, 5]
    with pytest.raises(ValueError, match="fixed Worker requires a device pool"):
        validate_profile(p)


def test_nvlink_requires_supplied_topology_and_rejects_pcie_link():
    topo = "GPU0 GPU1 CPU Affinity\nGPU0 * NV12 0-15\nGPU1 NV12 * 16-31\n"
    assert parse_topology(topo)[0, 1] == "NV12"
    assert validate_profile(profile("h800_2gpu"), topology=topo)["nvlink_verified"]
    with pytest.raises(ValueError, match="no verified direct NVLink"):
        validate_profile(profile("h800_2gpu"), topology=topo.replace("NV12", "PHB"))
    with pytest.raises(ValueError, match="Topology is missing GPU2"):
        validate_profile(profile("h800_4gpu"), topology=topo)


def test_single_gpu_topology_is_parseable_without_nvlink():
    result = validate_profile(
        profile("h800_1gpu"), topology="GPU0 CPU Affinity\nGPU0 * 0-15\n"
    )
    assert result["topology_checked"] and not result["nvlink_verified"]


@pytest.mark.parametrize(
    ("topology", "message"),
    [
        ("GPU0 GPU1\nGPU0 *\nGPU1 SYS *\n", "Incomplete GPU topology matrix"),
        ("GPU0 GPU1\nGPU0 * SYS\nGPU1 NV12 *\n", "Invalid or asymmetric"),
        ("GPU0 GPU0\nGPU0 * *\n", "Duplicate GPU topology columns"),
        ("GPU0\nGPU0 nonsense\n", "Invalid GPU topology diagonal"),
        ("GPU0 GPU1\nGPU0 * NV0\nGPU1 NV0 *\n", "Invalid or asymmetric"),
    ],
)
def test_incomplete_or_inconsistent_topology_is_rejected(topology, message):
    with pytest.raises(ValueError, match=message):
        parse_topology(topology)
