from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from typing import Any

from ..env.synth import generate_user
from ..env.verification import VERIFIER_VERSION


def build_dataset(
    out,
    *,
    train_users: int = 40,
    val_users: int = 10,
    test_users: int = 10,
    seed: int = 0,
) -> dict:
    counts = {"train": train_users, "validation": val_users, "test": test_users}
    if any(
        not isinstance(n, int) or isinstance(n, bool) or not 0 <= n <= 50_000
        for n in counts.values()
    ):
        raise ValueError(
            "Each split must contain 0 to 50000 users to keep seed ranges disjoint"
        )
    root = Path(out)
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise FileExistsError(
            f"Dataset directory is nonempty; use a fresh version directory: {root}"
        )
    root.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "generator": "synthetic_v2",
        "seed": seed,
        "verifier_version": VERIFIER_VERSION,
        "splits": {},
        "files": {},
        "split_limitations": [
            "Users and seed ranges are disjoint; train/validation use template A and test uses template B.",
            "A/B provide wording variants; held-out task structures, temporal distributions, and generator OOD cases are not covered.",
            "Near-duplicates across templates are not grouped or audited.",
        ],
    }
    for split, variant, offset in (
        ("train", "A", 0),
        ("validation", "A", 50_000),
        ("test", "B", 100_000),
    ):
        (root / split).mkdir()
        n_tasks = 0
        for i in range(counts[split]):
            uid = f"{split}{i:03d}"
            tasks = generate_user(
                root / split / uid, uid, seed=seed + offset + i, variant=variant
            )
            n_tasks += len(tasks)
        manifest["splits"][split] = {
            "users": counts[split],
            "tasks": n_tasks,
            "template_variant": variant,
            "seed_offset": offset,
        }
    for path in sorted(root.rglob("*")):
        if path.is_file():
            manifest["files"][path.relative_to(root).as_posix()] = sha256(
                path.read_bytes()
            ).hexdigest()
    (root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(
        description="Build isolated local test fixtures and content manifests."
    )
    ap.add_argument("--out", default="data/v2")
    ap.add_argument("--train-users", type=int, default=40)
    ap.add_argument("--val-users", type=int, default=10)
    ap.add_argument("--test-users", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    manifest = build_dataset(
        args.out,
        train_users=args.train_users,
        val_users=args.val_users,
        test_users=args.test_users,
        seed=args.seed,
    )
    print(
        json.dumps(
            {"out": str(Path(args.out).resolve()), "splits": manifest["splits"]},
            ensure_ascii=False,
            indent=2,
        )
    )
