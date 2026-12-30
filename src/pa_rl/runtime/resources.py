from __future__ import annotations

import argparse
import itertools
import json
import re
from pathlib import Path


def _positive(value, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _gpu_ids(values, count: int, name: str, *, allow_empty: bool = False) -> list[int]:
    if not isinstance(values, list) or (not values and not allow_empty):
        raise ValueError(f"{name} must be a list of GPU indices")
    if any(
        not isinstance(x, int) or isinstance(x, bool) or not 0 <= x < count
        for x in values
    ):
        raise ValueError(f"{name} indices must be between 0 and {count - 1}")
    if len(values) != len(set(values)):
        raise ValueError(f"{name} contains duplicate GPU indices")
    return values


def parse_topology(text: str) -> dict[tuple[int, int], str]:
    header: list[tuple[int, int]] | None = None
    links: dict[tuple[int, int], str] = {}
    for line in text.splitlines():
        fields = line.split()
        if not fields:
            continue
        if header is None:
            if any(re.fullmatch(r"GPU\d+", x) for x in fields) and "*" not in fields:
                header = [
                    (i, int(x[3:]))
                    for i, x in enumerate(fields)
                    if re.fullmatch(r"GPU\d+", x)
                ]
                if len({gpu for _, gpu in header}) != len(header):
                    raise ValueError("Duplicate GPU topology columns")
            continue
        if re.fullmatch(r"GPU\d+", fields[0]):
            source = int(fields[0][3:])
            if any(a == source for a, _ in links):
                raise ValueError("Duplicate GPU topology row")
            for column, dest in header:
                if column + 1 < len(fields):
                    links[source, dest] = fields[column + 1]
    if header is None or not links:
        raise ValueError("GPU matrix was not found in nvidia-smi topo -m output")
    devices = {gpu for _, gpu in header}
    if set(links) != set(itertools.product(devices, repeat=2)):
        raise ValueError("Incomplete GPU topology matrix")
    for (a, b), link in links.items():
        if a == b:
            if link not in ("*", "X"):
                raise ValueError("Invalid GPU topology diagonal")
        elif (
            not re.fullmatch(r"NV[1-9]\d*|SYS|NODE|PHB|PXB|PIX", link)
            or link != links[b, a]
        ):
            raise ValueError("Invalid or asymmetric GPU topology link")
    return links


def validate_profile(
    profile: dict, *, available_gpus: int | None = None, topology: str | None = None
) -> dict:
    if profile.get("schema_version") != 1:
        raise ValueError("Unsupported resource-profile schema_version")
    count = _positive(profile["hardware"]["gpu_count"], "gpu_count")
    if (
        available_gpus is not None
        and _positive(available_gpus, "available_gpus") < count
    ):
        raise ValueError(f"Required GPUs: {count}; available GPUs: {available_gpus}")
    learner = _gpu_ids(profile["learner"]["gpus"], count, "learner.gpus")
    rollout = _gpu_ids(profile["rollout"]["gpus"], count, "rollout.gpus")
    worker = _gpu_ids(profile["worker"]["gpus"], count, "worker.gpus", allow_empty=True)
    strategy = profile["learner"]["strategy"]
    if strategy not in ("single", "fsdp2") or (
        strategy == "single" and len(learner) != 1
    ):
        raise ValueError(
            "Use single for one learner GPU or fsdp2 for a distributed RL learner"
        )
    placement = profile["placement"]
    if placement == "colocated":
        if set(learner) != set(rollout):
            raise ValueError(
                "colocated placement requires identical learner and rollout device sets"
            )
    elif placement == "split":
        if set(learner) & set(rollout):
            raise ValueError(
                "split placement requires disjoint learner and rollout device sets"
            )
    else:
        raise ValueError("placement must be colocated or split")
    if set(worker) & (set(learner) | set(rollout)):
        raise ValueError(
            "The fixed Worker requires a device pool separate from learner and rollout pools"
        )
    backend = profile["worker"]["backend"]
    if (
        backend not in ("api", "local")
        or (backend == "api" and worker)
        or (backend == "local" and not worker)
    ):
        raise ValueError(
            "An API Worker uses no local GPUs; a local Worker requires assigned GPUs"
        )
    rollout_tp = _positive(
        profile["rollout"]["tensor_parallel"], "rollout.tensor_parallel"
    )
    worker_tp = _positive(
        profile["worker"]["tensor_parallel"], "worker.tensor_parallel"
    )
    if len(rollout) % rollout_tp or (worker and len(worker) % worker_tp):
        raise ValueError("Inference device counts must be divisible by tensor_parallel")
    mode, lag = profile["schedule"]["mode"], profile["schedule"]["max_policy_lag"]
    if not isinstance(lag, int) or isinstance(lag, bool) or lag < 0:
        raise ValueError("max_policy_lag must be a nonnegative integer")
    if mode == "sync":
        if lag != 0:
            raise ValueError("Synchronous scheduling requires max_policy_lag=0")
    elif mode == "async":
        if placement != "split" or lag < 1:
            raise ValueError(
                "Asynchronous scheduling requires separate device pools and a positive policy-lag limit"
            )
    else:
        raise ValueError("schedule.mode must be sync or async")
    batch = profile["batch"]
    prompts = _positive(batch["prompts"], "batch.prompts")
    group = _positive(batch["samples_per_prompt"], "batch.samples_per_prompt")
    micro = _positive(batch["micro_batch_per_gpu"], "batch.micro_batch_per_gpu")
    if group < 2:
        raise ValueError(
            "The GRPO resource baseline requires at least two samples per prompt"
        )
    sequences = prompts * group
    if sequences % (len(learner) * micro):
        raise ValueError(
            "The global sequence count must be divisible by learner GPU count times micro_batch_per_gpu"
        )
    require_nvlink = profile["hardware"]["require_nvlink"]
    if not isinstance(require_nvlink, bool) or (require_nvlink and count < 2):
        raise ValueError(
            "require_nvlink must be a boolean and requires multiple GPUs when enabled"
        )
    checked = False
    if topology is not None:
        links = parse_topology(topology)
        for gpu in set(learner + rollout + worker):
            if (gpu, gpu) not in links:
                raise ValueError(f"Topology is missing GPU{gpu}")
        if require_nvlink:
            groups = [learner]
            groups += [
                rollout[i : i + rollout_tp] for i in range(0, len(rollout), rollout_tp)
            ]
            groups += [
                worker[i : i + worker_tp] for i in range(0, len(worker), worker_tp)
            ]
            for pool in groups:
                for a, b in itertools.permutations(pool, 2):
                    if not re.fullmatch(r"NV\d+", links.get((a, b), "")):
                        raise ValueError(
                            f"Communication group GPU{a}->GPU{b} has no verified direct NVLink/NVSwitch connection"
                        )
        checked = True
    return {
        "profile": profile["name"],
        "configuration_valid": True,
        "scope": "Static placement, batch, and topology checks; no process is started",
        "placement": placement,
        "learner_world_size": len(learner),
        "rollout_replicas": len(rollout) // rollout_tp,
        "worker_replicas": len(worker) // worker_tp if worker else 0,
        "sequences_per_update": sequences,
        "micro_steps_per_update": sequences // (len(learner) * micro),
        "topology_checked": checked,
        "nvlink_verified": checked and require_nvlink,
        "unused_gpu_ids": sorted(set(range(count)) - set(learner + rollout + worker)),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(
        description="Validate GPU resource placement and supplied topology."
    )
    ap.add_argument("--profile", required=True)
    ap.add_argument(
        "--available-gpus",
        type=int,
        default=None,
        help="Explicit available-device count used for planning",
    )
    ap.add_argument(
        "--topology-file", help="Saved nvidia-smi topo -m output using host GPU indices"
    )
    args = ap.parse_args(argv)
    profile = json.loads(Path(args.profile).read_text(encoding="utf-8"))
    topology = (
        Path(args.topology_file).read_text(encoding="utf-8-sig")
        if args.topology_file
        else None
    )
    try:
        result = validate_profile(
            profile, available_gpus=args.available_gpus, topology=topology
        )
    except (KeyError, TypeError, ValueError) as exc:
        ap.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))
