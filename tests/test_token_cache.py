import json
import pickle
from hashlib import sha256

import pytest

pytest.importorskip("numpy")

from pa_rl.training.token_cache import (
    LengthBucketSampler,
    TokenCacheDataset,
    build_cache,
)


def test_cache_preserves_token_mask_identity_and_hashes(tmp_path):
    source, output = tmp_path / "source", tmp_path / "cache"
    (source / "tokenizer").mkdir(parents=True)
    manifest = {
        "format": "assistant_target_tokens_v1",
        "max_length": 10,
        "eos_token_id": 9,
        "files": {},
    }
    for split in ("train", "validation"):
        row = {
            "id": split,
            "group_id": split,
            "input_ids": [1, 2, 3, 9],
            "labels": [-100, -100, 3, 9],
        }
        raw = (json.dumps(row) + "\n").encode()
        (source / f"{split}.jsonl").write_bytes(raw)
        manifest["files"][f"{split}.jsonl"] = sha256(raw).hexdigest()
    (source / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    report = build_cache(source, output)
    dataset = TokenCacheDataset(output, "train", report)
    assert dataset[0]["input_ids"].tolist() == [1, 2, 3, 9]
    assert dataset[0]["labels"].tolist() == [-100, -100, 3, 9]
    assert dataset.records[0]["target_tokens"] == 2
    restored = pickle.loads(pickle.dumps(dataset))
    assert restored[0]["input_ids"].tolist() == [1, 2, 3, 9]
    assert restored[0]["labels"].tolist() == [-100, -100, 3, 9]
    with (output / "train.mask.bin").open("r+b") as stream:
        stream.write(b"\x01")
    with pytest.raises(ValueError, match="hash mismatch"):
        TokenCacheDataset(output, "train", report)


def test_bucket_sampler_visits_every_target_once_and_reduces_padding():
    lengths = [10, 1000, 20, 900, 30, 800, 40, 700] * 4
    plain = LengthBucketSampler(lengths, 2, 42, 0)
    bucketed = LengthBucketSampler(lengths, 2, 42, 32)
    batches = list(bucketed)
    assert sorted(i for batch in batches for i in batch) == list(range(len(lengths)))
    assert list(bucketed) == batches

    def padding(sampler):
        return sum(
            max(lengths[i] for i in b) * len(b) - sum(lengths[i] for i in b)
            for b in sampler
        )

    assert padding(bucketed) < padding(plain)
    bucketed.epoch = 1
    assert list(bucketed) != batches


@pytest.mark.parametrize(
    "mask,targets,ids",
    [
        ([0, 2, 1], 2, [1, 2, 9]),
        ([1, 0, 1], 2, [1, 2, 9]),
        ([0, 1, 0], 1, [1, 2, 9]),
        ([0, 0, 1], 2, [1, 2, 9]),
        ([0, 0, 1], 1, [1, 2, 8]),
    ],
)
def test_cache_rejects_self_consistent_hashes_with_invalid_mask(
    tmp_path, mask, targets, ids
):
    import numpy as np

    (tmp_path / "train.ids.bin").write_bytes(np.array(ids, dtype="<u4").tobytes())
    (tmp_path / "train.mask.bin").write_bytes(bytes(mask))
    (tmp_path / "train.index.json").write_text(
        json.dumps([{"offset": 0, "length": 3, "target_tokens": targets}]),
        encoding="utf-8",
    )
    manifest = {
        "max_length": 10,
        "eos_token_id": 9,
        "files": {
            p.name: sha256(p.read_bytes()).hexdigest() for p in tmp_path.iterdir()
        },
    }
    with pytest.raises(ValueError, match="mask|EOS"):
        TokenCacheDataset(tmp_path, "train", manifest)[0]
