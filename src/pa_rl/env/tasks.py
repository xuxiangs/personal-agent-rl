from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

DECISIONS = ("ignore", "self", "escalate")


@dataclass
class Task:
    task_id: str
    user_id: str
    kind: str
    prompt: str
    gold_evidence: list[str]
    gold_decision: str
    allowed_decisions: list[str]
    check: dict

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str) -> Task:
        return cls(**json.loads(line))


def load_tasks(user_dir) -> list[Task]:
    path = Path(user_dir) / "tasks.jsonl"
    return [
        Task.from_json(line)
        for line in path.read_text(encoding="utf-8").split("\n")
        if line.strip()
    ]
