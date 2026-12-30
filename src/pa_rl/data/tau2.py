from __future__ import annotations

import argparse
import json
import subprocess
from hashlib import sha256
from pathlib import Path

from ..env.tau2 import REVISION


def prepare(source: Path, output: Path, validation_tasks=15, seed=42):
    if output.exists():
        raise FileExistsError(output)
    if type(validation_tasks) is not int or validation_tasks < 1:
        raise ValueError("validation_tasks must be a positive integer")
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=source, text=True
    ).strip()
    if head != REVISION:
        raise ValueError("Upstream checkout is not the pinned tau2 revision")
    names = [
        f"data/tau2/domains/{domain}/{name}"
        for domain in ("retail", "airline")
        for name in ("db.json", "policy.md", "tasks.json", "split_tasks.json")
    ]
    names.extend(
        f"data/tau2/user_simulator/{name}"
        for name in ("simulation_guidelines.md", "simulation_guidelines_tools.md")
    )
    files = {
        name: subprocess.check_output(["git", "show", f"{REVISION}:{name}"], cwd=source)
        for name in names
    }
    splits = {}
    for domain in ("retail", "airline"):
        prefix = f"data/tau2/domains/{domain}/"
        tasks = json.loads(files[prefix + "tasks.json"])
        official = json.loads(files[prefix + "split_tasks.json"])
        train, test = official["train"], official["test"]
        ids = {task["id"] for task in tasks}
        if (
            len(ids) != len(tasks)
            or len(set(train)) != len(train)
            or len(set(test)) != len(test)
            or set(train) & set(test)
            or not (set(train) | set(test)) <= ids
        ):
            raise ValueError("Official task IDs or split membership are invalid")
        if validation_tasks >= len(train):
            raise ValueError("Validation reservation leaves no training tasks")
        ordered = sorted(
            train,
            key=lambda task_id: sha256(
                f"{seed}:{domain}:{task_id}".encode()
            ).hexdigest(),
        )
        splits[domain] = {
            "train": ordered[validation_tasks:],
            "validation": ordered[:validation_tasks],
            "test": test,
        }
    output.mkdir(parents=True)
    for name, data in files.items():
        path = output / "raw" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    manifest = {
        "source": "sierra-research/tau2-bench",
        "revision": REVISION,
        "license": "MIT",
        "files": {
            name: {"sha256": sha256(data).hexdigest(), "bytes": len(data)}
            for name, data in files.items()
        },
        "split_seed": seed,
        "splits": splits,
        "validation_scope": "Held out from official RL train; prior SFT exposure is not excluded by this split reservation",
    }
    (output / "source-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def task_ids(source: Path, domain: str, split: str, training=False):
    if training and split != "train":
        raise ValueError("GRPO collection requires the reserved public training split")
    manifest = json.loads((source / "source-manifest.json").read_text(encoding="utf-8"))
    if manifest["revision"] != REVISION:
        raise ValueError("Public task revision differs")
    groups = manifest["splits"][domain]
    if split not in groups:
        raise ValueError("Unknown public task split")
    if any(len(values) != len(set(values)) for values in groups.values()):
        raise ValueError("Reserved public task splits contain duplicate IDs")
    train, validation, test = (
        set(groups[name]) for name in ("train", "validation", "test")
    )
    if train & validation or train & test or validation & test:
        raise ValueError("Reserved public task splits overlap")
    official = json.loads(
        (source / "raw/data/tau2/domains" / domain / "split_tasks.json").read_text(
            encoding="utf-8"
        )
    )
    if train | validation != set(official["train"]) or test != set(official["test"]):
        raise ValueError("Reserved split does not preserve official task membership")
    return groups[split]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Prepare pinned public environment data and reserve validation from official train."
    )
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-tasks", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    print(
        json.dumps(
            prepare(args.upstream, args.output, args.validation_tasks, args.seed),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
