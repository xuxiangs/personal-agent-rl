from __future__ import annotations

import argparse
import json
import sys
from array import array
from hashlib import sha256
from pathlib import Path

from .token_cache import file_sha256


def token_digest(ids):
    packed = array("I", ids)
    if sys.byteorder != "little":
        packed.byteswap()
    return sha256(packed.tobytes()).hexdigest()


def split_targets(root, split):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    path = root / f"{split}.jsonl"
    if (
        manifest["format"] != "assistant_target_tokens_v1"
        or file_sha256(path) != manifest["files"][path.name]
    ):
        raise ValueError("Completed, hash-verified token JSONL is required")
    targets, input_tokens, supervised_tokens, windows = {}, 0, 0, 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            ids, labels = row["input_ids"], row["labels"]
            spans = row.get(
                "assistant_spans",
                [
                    {
                        "assistant_id": row["id"],
                        "start": row["prompt_tokens"],
                        "end": len(ids),
                    }
                ],
            )
            mask = [False] * len(ids)
            for span in spans:
                start, end, key = span["start"], span["end"], span["assistant_id"]
                if (
                    key in targets
                    or labels[start:end] != ids[start:end]
                    or any(mask[start:end])
                ):
                    raise ValueError(
                        "Duplicate target, overlap or altered supervised tokens"
                    )
                mask[start:end] = [True] * (end - start)
                targets[key] = (
                    row["group_id"],
                    row["source"],
                    start,
                    end,
                    token_digest(ids[:end]),
                )
            if mask != [x != -100 for x in labels]:
                raise ValueError("Loss mask differs from retained assistant spans")
            input_tokens += len(ids)
            supervised_tokens += sum(mask)
            windows += 1
    return targets, {
        "windows": windows,
        "assistant_targets": len(targets),
        "input_tokens": input_tokens,
        "supervised_tokens": supervised_tokens,
        "jsonl_bytes": path.stat().st_size,
    }


def audit_equivalence(baseline, optimized):
    splits: dict[str, dict] = {}
    for split in ("train", "validation"):
        old, old_stats = split_targets(baseline, split)
        new, new_stats = split_targets(optimized, split)
        if (
            old != new
            or old_stats["supervised_tokens"] != new_stats["supervised_tokens"]
        ):
            raise ValueError(f"{split}: assistant targets or causal contexts differ")
        splits[split] = {
            "baseline": old_stats,
            "optimized": new_stats,
            "exact_target_and_context_match": True,
            "input_token_reduction": 1
            - new_stats["input_tokens"] / old_stats["input_tokens"],
        }
    return {"baseline": str(baseline), "optimized": str(optimized), "splits": splits}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Audit exact assistant supervision and causal-context preservation after SFT window grouping."
    )
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--optimized", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    report = audit_equivalence(args.baseline, args.optimized)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
