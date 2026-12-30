from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field


def call_key(name: str, arguments: str) -> str:
    try:
        normalized = json.dumps(
            json.loads(arguments or "{}"), sort_keys=True, ensure_ascii=False
        )
    except json.JSONDecodeError:
        normalized = arguments
    return f"{name}:{normalized}"


@dataclass
class ToolEvent:
    call_id: str
    name: str
    arguments: str
    status: str = "ok"
    error_type: str | None = None
    outcome_unknown: bool = False
    latency_s: float = 0.0


@dataclass
class Observation:
    output_index: int
    start: int
    end: int
    ids: list[str]


@dataclass
class Trajectory:
    messages: list[dict] = field(default_factory=list)
    trainable: list[bool] = field(default_factory=list)
    final: dict | None = None
    stop_reason: str = ""
    n_steps: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    env_failures: int = 0
    format_errors: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tool_outputs: list[list[str]] = field(default_factory=list)
    tool_events: list[ToolEvent] = field(default_factory=list)
    generations: list[dict] = field(default_factory=list)
    observed_ids: list[str] = field(default_factory=list)
    observations: list[Observation] = field(default_factory=list)

    def add(self, message: dict, trainable: bool) -> None:
        self.messages.append(message)
        self.trainable.append(trainable)

    def _failure_counts(self) -> tuple[int, int]:
        pending: dict[str, int] = {}
        unknown = recorded = 0
        for event in self.tool_events:
            key = call_key(event.name, event.arguments)
            if event.status == "env_error":
                recorded += 1
                if event.outcome_unknown:
                    unknown += 1
                else:
                    pending[key] = pending.get(key, 0) + 1
            elif event.status == "ok":
                pending.pop(key, None)
        return unknown + max(0, self.env_failures - recorded), sum(pending.values())

    @property
    def unresolved_env_failures(self) -> int:
        return self._failure_counts()[0]

    @property
    def unrecovered_env_failures(self) -> int:
        return self._failure_counts()[1]

    def to_dict(self) -> dict:
        unresolved, unrecovered = self._failure_counts()
        return {
            **asdict(self),
            "unresolved_env_failures": unresolved,
            "unrecovered_env_failures": unrecovered,
        }
