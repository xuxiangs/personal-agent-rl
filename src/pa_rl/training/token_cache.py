from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
from array import array
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

from .sft_data import validate_token_row


def file_sha256(path: Path) -> str:
    checksum = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def build_cache(source: Path, output: Path) -> dict:
    source_path = source / "manifest.json"
    manifest = json.loads(source_path.read_text(encoding="utf-8"))
    if (
        manifest["format"] != "assistant_target_tokens_v1"
        or (source / "FAILED").exists()
    ):
        raise ValueError("A completed assistant-target JSONL dataset is required")
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    result = {
        **manifest,
        "format": "assistant_target_cache_v1",
        "files": {},
        "source_manifest_sha256": file_sha256(source_path),
        "cache_splits": {},
    }
    try:
        for split in ("train", "validation"):
            rows, offset, checksum = [], 0, sha256()
            ids_path, mask_path = (
                output / f"{split}.ids.bin",
                output / f"{split}.mask.bin",
            )
            with (
                (source / f"{split}.jsonl").open("rb") as stream,
                ids_path.open("wb") as ids_file,
                mask_path.open("wb") as mask_file,
            ):
                for line in stream:
                    checksum.update(line)
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    validate_token_row(row, manifest)
                    ids, labels = row["input_ids"], row["labels"]
                    mask = bytes(int(y != -100) for y in labels)
                    tokens = array("I", ids)
                    if sys.byteorder != "little":
                        tokens.byteswap()
                    ids_file.write(tokens.tobytes())
                    mask_file.write(mask)
                    metadata = {
                        k: v for k, v in row.items() if k not in ("input_ids", "labels")
                    }
                    rows.append(
                        {
                            **metadata,
                            "offset": offset,
                            "length": len(ids),
                            "target_tokens": sum(mask),
                        }
                    )
                    offset += len(ids)
            if checksum.hexdigest() != manifest["files"][f"{split}.jsonl"]:
                raise ValueError("Source JSONL hash mismatch")
            if not rows:
                raise ValueError("Each split needs at least one target")
            index = output / f"{split}.index.json"
            index.write_text(
                json.dumps(rows, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            for path in (ids_path, mask_path, index):
                result["files"][path.name] = file_sha256(path)
            result["cache_splits"][split] = {
                "rows": len(rows),
                "tokens": offset,
                "binary_bytes": ids_path.stat().st_size + mask_path.stat().st_size,
            }
        shutil.copytree(source / "tokenizer", output / "tokenizer")
        (output / "manifest.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    except Exception:
        (output / "FAILED").write_text(
            "Cache preparation failed; use a fresh output directory.\n",
            encoding="utf-8",
        )
        raise
    return result


class TokenCacheDataset:
    def __init__(self, root: Path, split: str, manifest: dict, verify=True):
        self.root, self.split = Path(root), split
        self.eos_token_id = manifest["eos_token_id"]
        if (self.root / "FAILED").exists():
            raise ValueError("Incomplete token cache")
        for suffix in ("ids.bin", "mask.bin", "index.json"):
            path = self.root / f"{split}.{suffix}"
            if verify and file_sha256(path) != manifest["files"][path.name]:
                raise ValueError(f"Token cache hash mismatch: {path.name}")
        self.records = json.loads(
            (self.root / f"{split}.index.json").read_text(encoding="utf-8")
        )
        offset = 0
        for row in self.records:
            if (
                any(
                    type(row[key]) is not int
                    for key in ("offset", "length", "target_tokens")
                )
                or row["offset"] != offset
                or not 1 < row["length"] <= manifest["max_length"]
                or not 0 < row["target_tokens"] < row["length"]
            ):
                raise ValueError("Invalid cache row boundaries")
            offset += row["length"]
        if (self.root / f"{split}.ids.bin").stat().st_size != offset * 4 or (
            self.root / f"{split}.mask.bin"
        ).stat().st_size != offset:
            raise ValueError("Token cache binary size mismatch")
        self._ids: np.memmap | None = None
        self._mask: np.memmap | None = None
        self._pid: int | None = None

    def __len__(self):
        return len(self.records)

    def __getstate__(self):
        return {**self.__dict__, "_ids": None, "_mask": None, "_pid": None}

    def __getitem__(self, index):
        import numpy as np

        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        ids_map, mask_map = self._ids, self._mask
        if self._pid != os.getpid() or ids_map is None or mask_map is None:
            ids_map = self._ids = np.memmap(
                self.root / f"{self.split}.ids.bin", dtype="<u4", mode="r"
            )
            mask_map = self._mask = np.memmap(
                self.root / f"{self.split}.mask.bin", dtype="u1", mode="r"
            )
            self._pid = os.getpid()
        row = self.records[index]
        a, b = row["offset"], row["offset"] + row["length"]
        ids = np.array(ids_map[a:b], dtype=np.int64, copy=True)
        mask = mask_map[a:b]
        if (
            not np.isin(mask, [0, 1]).all()
            or mask[0] != 0
            or mask[-1] != 1
            or ids[-1] != self.eos_token_id
            or int(mask.sum()) != row["target_tokens"]
        ):
            raise ValueError("Invalid token cache loss mask or EOS")
        return {**row, "input_ids": ids, "labels": np.where(mask, ids, -100)}


class LengthBucketSampler:
    def __init__(self, lengths, batch_size: int, seed: int, bucket_size=128):
        if batch_size < 1 or bucket_size < 0:
            raise ValueError(
                "Positive batch size and nonnegative bucket size are required"
            )
        self.lengths, self.batch_size, self.seed = lengths, batch_size, seed
        self.bucket_size = (
            max(batch_size, bucket_size // batch_size * batch_size)
            if bucket_size
            else 0
        )
        self.epoch = 0
        self.resume = None

    def __len__(self):
        return math.ceil(len(self.lengths) / self.batch_size)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        order = list(range(len(self.lengths)))
        rng.shuffle(order)
        if self.bucket_size:
            order = [
                i
                for start in range(0, len(order), self.bucket_size)
                for i in sorted(
                    order[start : start + self.bucket_size],
                    key=lambda i: self.lengths[i],
                )
            ]
        batches = [
            order[i : i + self.batch_size]
            for i in range(0, len(order), self.batch_size)
        ]
        full = [batch for batch in batches if len(batch) == self.batch_size]
        tail = [batch for batch in batches if len(batch) < self.batch_size]
        rng.shuffle(full)
        batches = full + tail
        if self.resume and self.resume[0] == self.epoch:
            batches = batches[self.resume[1] :]
        return iter(batches)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Build a checked, memory-mapped SFT token cache."
    )
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(build_cache(args.dataset, args.output)["cache_splits"], indent=2))
