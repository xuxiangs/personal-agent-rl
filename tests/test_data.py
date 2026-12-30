import json
from hashlib import sha256

import pytest

from pa_rl.config import iter_tasks
from pa_rl.data.build import build_dataset


def test_three_splits_are_disjoint_and_manifest_hashes_match(tmp_path):
    root = tmp_path / "dataset"
    manifest = build_dataset(root, train_users=2, val_users=1, test_users=1, seed=3)
    assert json.loads((root / "manifest.json").read_text(encoding="utf-8")) == manifest
    users, seeds, tasks = set(), set(), set()
    for split, info in manifest["splits"].items():
        records = list(iter_tasks(root / split))
        assert len(records) == info["tasks"] == 7 * info["users"]
        split_users = {t.user_id for _, t in records}
        split_seeds = set(
            range(3 + info["seed_offset"], 3 + info["seed_offset"] + info["users"])
        )
        split_tasks = {t.task_id for _, t in records}
        assert (
            not users & split_users
            and not seeds & split_seeds
            and not tasks & split_tasks
        )
        users.update(split_users)
        seeds.update(split_seeds)
        tasks.update(split_tasks)
    for name, digest in manifest["files"].items():
        assert sha256((root / name).read_bytes()).hexdigest() == digest


def test_dataset_rebuild_is_deterministic_and_does_not_overwrite(tmp_path):
    first = build_dataset(
        tmp_path / "a", train_users=1, val_users=1, test_users=1, seed=8
    )
    second = build_dataset(
        tmp_path / "b", train_users=1, val_users=1, test_users=1, seed=8
    )
    assert first == second
    with pytest.raises(FileExistsError):
        build_dataset(tmp_path / "a", train_users=1, val_users=1, test_users=1, seed=9)
    assert (
        json.loads((tmp_path / "a" / "manifest.json").read_text(encoding="utf-8"))
        == first
    )


@pytest.mark.parametrize("count", [-1, 50_001])
def test_invalid_split_size_rejected_before_generation(tmp_path, count):
    with pytest.raises(ValueError, match="0 to 50000 users"):
        build_dataset(tmp_path / "invalid", train_users=count)
    assert not (tmp_path / "invalid").exists()
