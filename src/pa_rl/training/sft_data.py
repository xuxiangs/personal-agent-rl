from __future__ import annotations

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from ..data.public_inventory import distribution
from ..data.sft import digest
from ..harness.tokenizer import load_tokenizer
from .settings import with_sft_defaults


class AlignmentError(ValueError):
    pass


def tokenizer_fingerprint(tokenizer) -> str:
    return digest(
        {
            "tokenizer": tokenizer.backend_tokenizer.to_str(),
            "chat_template": tokenizer.chat_template,
            "special_tokens": tokenizer.special_tokens_map,
        }
    )


def assistant_targets(row: dict, tokenizer, max_length: int, template_kwargs: dict):
    messages = row["messages"]
    for i, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        kwargs = {"tools": row["tools"], "tokenize": False, **template_kwargs}
        prompt = tokenizer.apply_chat_template(
            messages[:i], add_generation_prompt=True, **kwargs
        )
        completed = tokenizer.apply_chat_template(
            messages[: i + 1], add_generation_prompt=False, **kwargs
        ).rstrip()
        if not completed.startswith(prompt):
            raise AlignmentError(
                f"Generation prefix differs at {row['id']} message {i}"
            )
        if not completed.endswith(tokenizer.eos_token):
            raise AlignmentError("Complete assistant target must include the model EOS")
        prefix_ids = tokenizer.encode(prompt, add_special_tokens=False)
        ids = tokenizer.encode(completed, add_special_tokens=False)
        if ids[: len(prefix_ids)] != prefix_ids:
            raise AlignmentError(f"Token boundary differs at {row['id']} message {i}")
        if len(ids) <= len(prefix_ids) or ids[-1] != tokenizer.eos_token_id:
            raise AlignmentError("Target span or end token is missing")
        sample = {
            "id": f"{row['id']}:assistant:{i}",
            "conversation_id": row["id"],
            "source": row["source"]["dataset"],
            "group_id": row["group_id"],
            "input_ids": ids,
            "labels": [-100] * len(prefix_ids) + ids[len(prefix_ids) :],
            "prompt_tokens": len(prefix_ids),
            "target_tokens": len(ids) - len(prefix_ids),
        }
        yield sample, "over_length" if len(ids) > max_length else None


def read_verified_split(root: Path, split: str, manifest: dict) -> list[dict]:
    path = root / f"{split}.jsonl"
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != manifest["files"][path.name]:
        raise ValueError(f"Dataset hash mismatch: {path}")
    return [
        json.loads(line.decode("utf-8")) for line in raw.splitlines() if line.strip()
    ]


def validate_token_row(row: dict, manifest: dict):
    ids, labels = row["input_ids"], row["labels"]
    if (
        not isinstance(ids, list)
        or not isinstance(labels, list)
        or len(ids) != len(labels)
        or not 1 < len(ids) <= manifest["max_length"]
    ):
        raise ValueError("Invalid token sequence length")
    if any(type(x) is not int or not 0 <= x < 2**32 for x in ids):
        raise ValueError("Token ID outside uint32 integer range")
    if any(type(y) is not int for y in labels):
        raise ValueError("Labels must be integers")
    if labels[0] != -100 or labels[-1] != manifest["eos_token_id"]:
        raise ValueError("Invalid prompt/EOS loss mask")
    if any(y != -100 and y != x for x, y in zip(ids, labels, strict=True)):
        raise ValueError("Labels must match input tokens before the causal shift")


def user_turn_targets(row: dict, tokenizer, max_length: int, template_kwargs: dict):
    groups: dict[int, list[dict]] = {}
    for sample, reason in assistant_targets(
        row, tokenizer, max_length, template_kwargs
    ):
        if reason:
            yield sample, reason
            continue
        assistant_index = int(sample["id"].rsplit(":", 1)[1])
        user_index = max(
            i for i in range(assistant_index) if row["messages"][i]["role"] == "user"
        )
        groups.setdefault(user_index, []).append(sample)
    for user_index, samples in groups.items():
        full = samples[-1]["input_ids"]
        labels = [-100] * len(full)
        spans = []
        for sample in samples:
            end, start = len(sample["input_ids"]), sample["prompt_tokens"]
            if full[:end] != sample["input_ids"] or any(
                y != -100 for y in labels[start:end]
            ):
                raise AlignmentError(
                    "User-turn grouping changed an assistant context or overlapped targets"
                )
            labels[start:end] = full[start:end]
            spans.append({"assistant_id": sample["id"], "start": start, "end": end})
        yield (
            {
                **samples[-1],
                "id": f"{row['id']}:user-turn:{user_index}",
                "labels": labels,
                "prompt_tokens": samples[0]["prompt_tokens"],
                "target_tokens": sum(s["target_tokens"] for s in samples),
                "assistant_spans": spans,
            },
            None,
        )


def select_conversations(rows: list[dict], limits: dict, seed: int) -> list[dict]:
    selected = []
    counts: Counter[str] = Counter()
    for row in sorted(rows, key=lambda r: digest([seed, r["id"]])):
        source = row["source"]["dataset"]
        limit = limits.get(source)
        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError("Source limits must be nonnegative integers")
        if limit is None or counts[source] < limit:
            selected.append(row)
            counts[source] += 1
    return selected


def source_selection(settings: dict) -> dict:
    return {
        key: settings[key]
        for key in ("seed", "train_source_limits", "validation_source_limits")
    }


EXCLUSION_LEVELS = ("write_same_target", "write_exact", "full_solution")


def benchmark_exclusion(spec: dict | None, source_manifest_sha256: str):
    if spec is None:
        return frozenset(), None
    if set(spec) != {"report", "benchmark_splits", "level"}:
        raise ValueError(
            "benchmark_exclusion requires report, benchmark_splits, and level"
        )
    splits = spec["benchmark_splits"]
    if (
        not isinstance(splits, list)
        or not splits
        or len(set(splits)) != len(splits)
        or not set(splits) <= {"train", "test"}
    ):
        raise ValueError("benchmark_splits must list train and/or test once")
    if spec["level"] not in EXCLUSION_LEVELS:
        raise ValueError(f"level must be one of {', '.join(EXCLUSION_LEVELS)}")
    raw = Path(spec["report"]).read_bytes()
    report = json.loads(raw)
    if report.get("format") != "benchmark_overlap_audit_v1":
        raise ValueError("benchmark_exclusion.report must be a benchmark overlap audit")
    if report["sft_manifest_sha256"] != source_manifest_sha256:
        raise ValueError(
            "Benchmark overlap audit was computed for a different SFT dataset"
        )
    excluded = frozenset(
        conversation_id
        for domain in report["domains"].values()
        for split in splits
        for conversation_id in domain["exclusion_candidates"][split][spec["level"]]
    )
    return excluded, {
        "report_sha256": sha256(raw).hexdigest(),
        "benchmark": report["benchmark"],
        "benchmark_splits": sorted(splits),
        "level": spec["level"],
        "candidate_conversations": len(excluded),
    }


def tokenize_dataset(config: dict, input_dir: Path, output: Path, tokenizer) -> dict:
    if output.exists():
        raise FileExistsError(output)
    settings = with_sft_defaults(config)
    if type(settings["max_length"]) is not int or settings["max_length"] < 2:
        raise ValueError("max_length must be at least 2")
    if (input_dir / "FAILED").exists():
        raise ValueError("A completed public SFT dataset is required")
    source_manifest_path = input_dir / "manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if source_manifest.get("format") != "public_sft_manifest_v1":
        raise ValueError("A completed public SFT dataset is required")
    rows = {
        s: read_verified_split(input_dir, s, source_manifest)
        for s in ("train", "validation")
    }
    if {r["group_id"] for r in rows["train"]} & {
        r["group_id"] for r in rows["validation"]
    }:
        raise ValueError("Task group crosses train/validation")
    sample_mode = settings["sample_mode"]
    if sample_mode not in ("assistant", "user_turn"):
        raise ValueError("sample_mode must be assistant or user_turn")
    source_manifest_sha256 = sha256(source_manifest_path.read_bytes()).hexdigest()
    excluded, exclusion = benchmark_exclusion(
        settings["benchmark_exclusion"], source_manifest_sha256
    )
    available = len(rows["train"])
    rows["train"] = [row for row in rows["train"] if row["id"] not in excluded]
    if exclusion:
        exclusion["excluded_train_conversations"] = available - len(rows["train"])
    builder = user_turn_targets if sample_mode == "user_turn" else assistant_targets
    output.mkdir(parents=True)
    report = {
        "format": "assistant_target_tokens_v1",
        "model": settings["model"],
        "sample_mode": sample_mode,
        "tokenizer_sha256": tokenizer_fingerprint(tokenizer),
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "max_length": settings["max_length"],
        "template_kwargs": settings["template_kwargs"],
        "mask_mode": "assistant_spans_within_user_turn"
        if sample_mode == "user_turn"
        else "current_assistant_target",
        "source_manifest_sha256": source_manifest_sha256,
        "source_selection": source_selection(settings),
        "benchmark_overlap_audit": exclusion
        or source_manifest["grouping"]["benchmark_overlap_audit"],
        "source_revisions": [
            {k: s[k] for k in ("source", "revision", "license", "sha256")}
            for s in source_manifest["sources"]
        ],
        "splits": {},
        "files": {},
    }
    try:
        with (output / "skipped.jsonl").open(
            "w", encoding="utf-8", newline="\n"
        ) as skipped:
            for split in ("train", "validation"):
                selected = select_conversations(
                    rows[split],
                    settings[f"{split}_source_limits"],
                    settings["seed"],
                )
                lengths, targets, dropped, conversations = [], [], 0, set()
                sources: Counter[str] = Counter()
                path = output / f"{split}.jsonl"
                assistant_count = 0
                with path.open("w", encoding="utf-8", newline="\n") as stream:
                    for row in selected:
                        for sample, reason in builder(
                            row,
                            tokenizer,
                            settings["max_length"],
                            settings["template_kwargs"],
                        ):
                            if reason:
                                dropped += 1
                                skipped.write(
                                    json.dumps(
                                        {
                                            "id": sample["id"],
                                            "split": split,
                                            "reason": reason,
                                            "tokens": len(sample["input_ids"]),
                                        }
                                    )
                                    + "\n"
                                )
                                continue
                            lengths.append(len(sample["input_ids"]))
                            targets.append(sample["target_tokens"])
                            assistant_count += len(
                                sample.get("assistant_spans", [None])
                            )
                            sources[sample["source"]] += 1
                            conversations.add(sample["conversation_id"])
                            stream.write(json.dumps(sample, ensure_ascii=False) + "\n")
                if not lengths:
                    raise ValueError(f"No complete targets fit in {split}")
                report["splits"][split] = {
                    "selected_conversations": len(selected),
                    "retained_conversations": len(conversations),
                    "targets": len(lengths),
                    "assistant_targets": assistant_count,
                    "skipped_targets": dropped,
                    "sources": dict(sources),
                    "sequence_tokens": distribution(lengths),
                    "supervised_tokens": distribution(targets),
                }
                report["files"][path.name] = sha256(path.read_bytes()).hexdigest()
        report["files"]["skipped.jsonl"] = sha256(
            (output / "skipped.jsonl").read_bytes()
        ).hexdigest()
        tokenizer.save_pretrained(output / "tokenizer")
        (output / "manifest.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    except Exception:
        (output / "FAILED").write_text(
            "Token preparation incomplete; choose a fresh output directory after fixing the error.\n",
            encoding="utf-8",
        )
        raise
    return report


def collate_targets(rows: list[dict], pad_token_id: int):
    import torch
    from torch.nn.utils.rnn import pad_sequence

    ids, labels, lengths = [], [], []
    for row in rows:
        inputs = torch.as_tensor(row["input_ids"], dtype=torch.long)
        targets = torch.as_tensor(row["labels"], dtype=torch.long)
        if len(inputs) != len(targets) or not (targets[1:] != -100).any():
            raise ValueError("Malformed or empty supervised target")
        if row.get("zero_loss"):
            targets = torch.full_like(targets, -100)
        ids.append(inputs)
        labels.append(targets)
        lengths.append(len(inputs))
    inputs = pad_sequence(ids, batch_first=True, padding_value=pad_token_id)
    targets = pad_sequence(labels, batch_first=True, padding_value=-100)
    attention = torch.arange(inputs.shape[1])[None, :] < torch.tensor(lengths)[:, None]
    return {
        "input_ids": inputs,
        "attention_mask": attention.long(),
        "labels": targets,
        "logit_positions": torch.nonzero(
            (targets[:, 1:] != -100).any(dim=0), as_tuple=False
        ).flatten(),
        "num_target_tokens": int((targets[:, 1:] != -100).sum()),
        "num_input_tokens": sum(lengths),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Tokenize complete assistant targets with the pinned chat template."
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--tokenizer-path", type=Path, help="Locally cached pinned tokenizer"
    )
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    tokenizer = load_tokenizer(
        str(args.tokenizer_path or config["model"]["name"]),
        revision=config["model"]["revision"],
        trust_remote_code=False,
    )
    report = tokenize_dataset(config, args.input, args.output, tokenizer)
    print(json.dumps(report["splits"], indent=2))
