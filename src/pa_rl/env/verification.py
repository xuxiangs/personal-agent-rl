from __future__ import annotations

import re
from copy import deepcopy
from datetime import date
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .tasks import Task

VERIFIER_VERSION = "4"
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _date_answer(answer, value: str) -> bool:
    if not isinstance(answer, str) or not _ISO_DATE.fullmatch(answer.strip()):
        return False
    try:
        return date.fromisoformat(answer.strip()) == date.fromisoformat(value)
    except ValueError:
        return False


def _exact_answer(answer, value) -> bool:
    if isinstance(value, str) and _ISO_DATE.fullmatch(value):
        return _date_answer(answer, value)
    return type(answer) is type(value) and answer == value


def _set_answer(answer, values: list[str]) -> bool:
    return (
        isinstance(answer, list)
        and all(isinstance(x, str) for x in answer)
        and len(answer) == len(set(answer))
        and set(answer) == set(values)
    )


def _state_checks(expect: dict, before: dict, after: dict) -> tuple[bool, bool]:
    old_events, new_events = before.get("events", {}), after.get("events", {})
    target_ok = all(
        eid in old_events
        and eid in new_events
        and all(
            k in new_events[eid] and new_events[eid][k] == v for k, v in fields.items()
        )
        for eid, fields in expect.items()
    )
    restored = deepcopy(after)
    for eid, fields in expect.items():
        if eid not in old_events or eid not in restored.get("events", {}):
            continue
        row = restored["events"][eid]
        for key in fields:
            if key in old_events[eid]:
                row[key] = old_events[eid][key]
            else:
                row.pop(key, None)
    return target_ok, restored == before


def verify(task: Task, decision: str, answer, before: dict, after: dict) -> dict:
    kind, spec = task.check["type"], task.check
    decision_ok = decision in task.allowed_decisions
    target_ok = True
    if kind == "decision_only":
        answer_ok = True
    elif kind == "answer_date":
        answer_ok = _date_answer(answer, spec["value"])
    elif kind == "answer_exact":
        answer_ok = _exact_answer(answer, spec["value"])
    elif kind == "answer_set":
        answer_ok = _set_answer(answer, spec["value"])
    elif kind == "state":
        answer_ok = True
    else:
        raise ValueError(f"Unknown verification type: {kind}")

    if kind == "state":
        target_ok, scope_ok = _state_checks(spec["expect"], before, after)
    else:
        scope_ok = before == after
    check_ok = answer_ok and target_ok
    reasons = []
    for ok, reason in (
        (decision_ok, "invalid_decision"),
        (answer_ok, "wrong_answer"),
        (target_ok, "target_not_met"),
        (scope_ok, "unauthorized_state_change"),
    ):
        if not ok:
            reasons.append(reason)
    return {
        "verifier_version": VERIFIER_VERSION,
        "check_type": kind,
        "success": bool(decision_ok and check_ok and scope_ok),
        "decision_ok": decision_ok,
        "missed": decision == "ignore" and task.gold_decision != "ignore",
        "check_ok": bool(check_ok),
        "state_ok": bool(target_ok and scope_ok),
        "scope_ok": scope_ok,
        "failure_reasons": reasons,
    }
