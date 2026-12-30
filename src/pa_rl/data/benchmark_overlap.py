from __future__ import annotations

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path
from typing import TypedDict


class OverlapMatch(TypedDict):
    level: int
    level_name: str | None
    conversations_at_level: int
    conversations: list[str]


class TaskOverlap(TypedDict):
    task_id: str
    benchmark_split: str
    users: list[str]
    records: list[str]
    write_actions: int
    overlap: dict[str, OverlapMatch]


DOMAINS = {
    "retail": ("orders", "order_id", "get_order_details"),
    "airline": ("reservations", "reservation_id", "get_reservation_details"),
}
READ_PREFIXES = ("get_", "find_", "list_", "search_")
NON_WRITE_TOOLS = frozenset({"calculate", "think", "transfer_to_human_agents"})
LEVELS = (
    "same_user",
    "same_record",
    "write_same_target",
    "write_exact",
    "full_solution",
)
TOKEN = re.compile(r"#?\w+")
APIGEN = "Salesforce/APIGen-MT-5k"
MAX_LISTED = 20


def is_write(name: str) -> bool:
    return not name.startswith(READ_PREFIXES) and name not in NON_WRITE_TOOLS


def canonical_call(name: str, arguments: dict) -> str:
    return name + json.dumps(
        arguments, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)


def call_arguments(arguments) -> dict:
    decoded = json.loads(arguments) if isinstance(arguments, str) else arguments
    if not isinstance(decoded, dict):
        raise TypeError("Tool-call arguments must decode to an object")
    return decoded


class DomainIndex:
    def __init__(self, db: dict, domain: str):
        table, self.record_key, _ = DOMAINS[domain]
        self.users = set(db["users"])
        self.owners = {
            record_id: record["user_id"] for record_id, record in db[table].items()
        }
        self.by_email = {
            user["email"].lower(): user_id for user_id, user in db["users"].items()
        }
        self.by_name_zip: dict[tuple[str, str, str], set[str]] = {}
        for user_id, user in db["users"].items():
            key = (
                user["name"]["first_name"].lower(),
                user["name"]["last_name"].lower(),
                str(user["address"]["zip"]),
            )
            self.by_name_zip.setdefault(key, set()).add(user_id)

    def profile(self, texts: list[str], calls: list[tuple[str, dict]]) -> dict:
        tokens = {token for text in texts for token in TOKEN.findall(text)}
        tokens |= {
            token
            for _, arguments in calls
            for text in strings(arguments)
            for token in TOKEN.findall(text)
        }
        records = tokens & self.owners.keys()
        users = (tokens & self.users) | {self.owners[record] for record in records}
        for name, arguments in calls:
            if name == "find_user_id_by_email":
                email = str(arguments.get("email", "")).lower()
                users |= {self.by_email[email]} if email in self.by_email else set()
            if name == "find_user_id_by_name_zip":
                key = (
                    str(arguments.get("first_name", "")).lower(),
                    str(arguments.get("last_name", "")).lower(),
                    str(arguments.get("zip", "")),
                )
                users |= self.by_name_zip.get(key, set())
        writes = [(name, arguments) for name, arguments in calls if is_write(name)]
        targets = {
            (name, arguments.get(self.record_key) or arguments.get("user_id"))
            for name, arguments in writes
        }
        return {
            "users": users,
            "records": records,
            "writes": {canonical_call(name, arguments) for name, arguments in writes},
            "targets": {target for target in targets if target[1]},
        }


def overlap_level(task: dict, conversation: dict) -> int:
    if not task["users"] & conversation["users"]:
        return 0
    level = 1
    if task["records"] & conversation["records"]:
        level = 2
    if task["targets"] & conversation["targets"]:
        level = 3
    if task["writes"] & conversation["writes"]:
        level = 4
    if task["writes"] and task["writes"] <= conversation["writes"]:
        level = 5
    return level


def task_profile(index: DomainIndex, task: dict) -> dict:
    instructions = task["user_scenario"]["instructions"]
    texts = (
        [instructions]
        if isinstance(instructions, str)
        else [value for value in instructions.values() if isinstance(value, str)]
    )
    actions = task["evaluation_criteria"].get("actions") or []
    return index.profile(
        texts, [(action["name"], action["arguments"]) for action in actions]
    )


def conversation_domain(row: dict) -> str | None:
    names = {tool["function"]["name"] for tool in row["tools"]}
    matches = [domain for domain, (_, _, marker) in DOMAINS.items() if marker in names]
    return matches[0] if len(matches) == 1 else None


def conversation_profile(index: DomainIndex, row: dict) -> dict:
    texts = [
        message["content"]
        for message in row["messages"]
        if message["role"] == "user" and isinstance(message.get("content"), str)
    ]
    calls = [
        (call["function"]["name"], call_arguments(call["function"]["arguments"]))
        for message in row["messages"]
        if message["role"] == "assistant"
        for call in message.get("tool_calls") or []
    ]
    return index.profile(texts, calls)


def read_checked(path: Path, expected: str) -> bytes:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"File hash differs from its manifest: {path}")
    return raw


def load_benchmark(root: Path, domain: str):
    manifest = json.loads((root / "source-manifest.json").read_text(encoding="utf-8"))
    prefix = f"data/tau2/domains/{domain}"

    def load(name):
        relative = f"{prefix}/{name}"
        return json.loads(
            read_checked(root / "raw" / relative, manifest["files"][relative]["sha256"])
        )

    tasks, splits, db = load("tasks.json"), load("split_tasks.json"), load("db.json")
    split_of = {
        str(task_id): split for split in ("train", "test") for task_id in splits[split]
    }
    if len(split_of) != len(splits["train"]) + len(splits["test"]):
        raise ValueError("Official train and test task IDs overlap")
    unassigned = [task["id"] for task in tasks if str(task["id"]) not in split_of]
    if unassigned:
        raise ValueError(f"Tasks without an official split: {unassigned}")
    return manifest, tasks, split_of, db


def load_conversations(sft: Path):
    manifest_path = sft / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != "public_sft_manifest_v1" or (sft / "FAILED").exists():
        raise ValueError("A completed public SFT dataset is required")
    rows = []
    for split in ("train", "validation"):
        name = f"{split}.jsonl"
        raw = read_checked(sft / name, manifest["files"][name])
        for line in raw.splitlines():
            row = json.loads(line.decode("utf-8"))
            if row["source"]["dataset"] == APIGEN:
                rows.append((split, row))
    return sha256(manifest_path.read_bytes()).hexdigest(), rows


def audit_domain(domain: str, tasks, split_of, db, rows) -> dict:
    index = DomainIndex(db, domain)
    conversations = [
        (split, row["id"], conversation_profile(index, row)) for split, row in rows
    ]
    by_user: dict[str, list[int]] = {}
    for position, (_, _, profile) in enumerate(conversations):
        for user in profile["users"]:
            by_user.setdefault(user, []).append(position)
    task_rows: list[TaskOverlap] = []
    conversation_level = {
        split: [0] * len(conversations) for split in ("train", "test")
    }
    for task in tasks:
        profile = task_profile(index, task)
        benchmark_split = split_of[str(task["id"])]
        best = {"train": 0, "validation": 0}
        matched: dict[str, list[str]] = {"train": [], "validation": []}
        for position in sorted(
            {p for user in profile["users"] for p in by_user.get(user, [])}
        ):
            sft_split, conversation_id, candidate = conversations[position]
            level = overlap_level(profile, candidate)
            levels = conversation_level[benchmark_split]
            levels[position] = max(levels[position], level)
            if level > best[sft_split]:
                best[sft_split], matched[sft_split] = level, []
            if level == best[sft_split]:
                matched[sft_split].append(conversation_id)
        task_rows.append(
            {
                "task_id": str(task["id"]),
                "benchmark_split": benchmark_split,
                "users": sorted(profile["users"]),
                "records": sorted(profile["records"]),
                "write_actions": len(profile["writes"]),
                "overlap": {
                    split: {
                        "level": best[split],
                        "level_name": LEVELS[best[split] - 1] if best[split] else None,
                        "conversations_at_level": len(matched[split]),
                        "conversations": matched[split][:MAX_LISTED],
                    }
                    for split in best
                },
            }
        )
    summary = {}
    for benchmark_split in ("train", "test"):
        selected = [
            row for row in task_rows if row["benchmark_split"] == benchmark_split
        ]
        summary[benchmark_split] = {
            "tasks": len(selected),
            "tasks_without_write_actions": sum(
                not row["write_actions"] for row in selected
            ),
            "tasks_without_resolved_user": sum(not row["users"] for row in selected),
            "tasks_at_or_above_level": {
                sft_split: {
                    name: sum(
                        row["overlap"][sft_split]["level"] >= level for row in selected
                    )
                    for level, name in enumerate(LEVELS, start=1)
                }
                for sft_split in ("train", "validation")
            },
        }
    exclusions = {
        benchmark_split: {
            name: sorted(
                conversation_id
                for (_, conversation_id, _), reached in zip(
                    conversations, conversation_level[benchmark_split], strict=True
                )
                if reached >= level
            )
            for level, name in enumerate(LEVELS, start=1)
            if level >= 3
        }
        for benchmark_split in ("train", "test")
    }
    return {
        "conversations": {
            split: sum(1 for sft_split, _, _ in conversations if sft_split == split)
            for split in ("train", "validation")
        },
        "summary": summary,
        "conversations_matching_benchmark_writes": {
            split: {name: len(ids) for name, ids in groups.items()}
            for split, groups in exclusions.items()
        },
        "exclusion_candidates": exclusions,
        "tasks": task_rows,
    }


def audit(benchmark_root: Path, sft: Path) -> dict:
    sft_manifest_sha256, rows = load_conversations(sft)
    by_domain: dict[str | None, list] = {}
    for split, row in rows:
        by_domain.setdefault(conversation_domain(row), []).append((split, row))
    report: dict = {
        "format": "benchmark_overlap_audit_v1",
        "sft_dataset": sft.name,
        "sft_manifest_sha256": sft_manifest_sha256,
        "sft_source": APIGEN,
        "unclassified_conversations": len(by_domain.get(None, [])),
        "levels": {
            "same_user": "the task and the conversation involve the same database user",
            "same_record": "they also name the same order or reservation",
            "write_same_target": "a state-changing tool is applied to the same order, reservation, or user",
            "write_exact": "at least one state-changing call has identical arguments",
            "full_solution": "every expected state-changing action of the task appears in the conversation",
        },
        "scope": "entity and action identity through the shared databases; paraphrased goals on other records are outside this audit",
        "domains": {},
    }
    for domain in DOMAINS:
        manifest, tasks, split_of, db = load_benchmark(benchmark_root, domain)
        report["benchmark"] = {
            key: manifest[key] for key in ("source", "revision", "license")
        }
        report["domains"][domain] = audit_domain(
            domain, tasks, split_of, db, by_domain.get(domain, [])
        )
    return report


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Audit entity and action overlap between APIGen-MT SFT conversations and pinned benchmark tasks."
    )
    parser.add_argument("--benchmark-root", required=True, type=Path)
    parser.add_argument("--sft", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    report = audit(args.benchmark_root, args.sft)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                domain: {
                    "summary": result["summary"],
                    "conversations_matching_benchmark_writes": result[
                        "conversations_matching_benchmark_writes"
                    ],
                }
                for domain, result in report["domains"].items()
            },
            indent=2,
        )
    )
