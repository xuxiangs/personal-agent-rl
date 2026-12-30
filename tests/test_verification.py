from copy import deepcopy

import pytest

from pa_rl.env.tasks import Task
from pa_rl.env.verification import verify


def task(check):
    return Task("t", "u", "lookup", "request", [], "self", ["self", "escalate"], check)


@pytest.fixture
def state():
    return {
        "events": {
            "evt_0001": {
                "id": "evt_0001",
                "title": "original",
                "start_ts": "2026-11-07T09:00",
                "end_ts": "2026-11-07T10:00",
            }
        },
        "notes": {"note_0001": {"body": "preserve"}},
    }


@pytest.mark.parametrize(
    "answer",
    [
        "2026-11-07 is wrong; 2026-12-31 is correct",
        "2026-11-07 or 2026-11-08",
        "2025-11-07",
        "November 7",
        None,
        {"date": "2026-11-07", "alternative": "2026-12-31"},
    ],
)
def test_date_requires_one_canonical_answer(state, answer):
    result = verify(
        task({"type": "answer_date", "value": "2026-11-07"}),
        "self",
        answer,
        state,
        state,
    )
    assert not result["success"] and "wrong_answer" in result["failure_reasons"]


def test_legacy_contains_requires_explicit_migration(state):
    t = task({"type": "answer_contains", "value": "2026-11-07"})
    with pytest.raises(ValueError, match="Unknown verification type: answer_contains"):
        verify(t, "self", "2026-11-07", state, state)
    assert verify(
        task({"type": "answer_exact", "value": "2026-11-07"}),
        "self",
        "2026-11-07",
        state,
        state,
    )["success"]


@pytest.mark.parametrize(
    "check,answer",
    [
        ({"type": "answer_date", "value": "2026-11-07"}, "2026-11-07"),
        ({"type": "answer_set", "value": ["evt_0001"]}, ["evt_0001"]),
        ({"type": "decision_only"}, None),
    ],
)
def test_read_only_tasks_reject_side_effects(state, check, answer):
    after = deepcopy(state)
    after["events"]["evt_0001"]["title"] = "unrequested"
    result = verify(task(check), "self", answer, state, after)
    assert result["check_ok"] and not result["scope_ok"] and not result["success"]


@pytest.mark.parametrize(
    "answer",
    [None, "do not select evt_0001", ["evt_0001", "evt_0001"], ["evt_0001", 1]],
)
def test_id_set_does_not_extract_ids_from_prose_or_accept_duplicates(state, answer):
    assert not verify(
        task({"type": "answer_set", "value": ["evt_0001"]}),
        "self",
        answer,
        state,
        state,
    )["success"]


def test_empty_set_requires_explicit_empty_list(state):
    t = task({"type": "answer_set", "value": []})
    assert verify(t, "self", [], state, state)["success"]
    assert not verify(t, "self", None, state, state)["success"]


def test_state_scope_is_per_field_and_idempotent(state):
    t = task(
        {
            "type": "state",
            "expect": {
                "evt_0001": {
                    "start_ts": "2026-11-08T09:00",
                    "end_ts": "2026-11-08T10:00",
                }
            },
        }
    )
    after = deepcopy(state)
    after["events"]["evt_0001"].update(t.check["expect"]["evt_0001"])
    assert verify(t, "self", "done", state, after)["success"]
    assert verify(t, "self", "already done", after, after)["success"]
    assert not verify(t, "self", "done", state, state)["success"]
    after["events"]["evt_0001"]["title"] = "unrequested"
    result = verify(t, "self", "done", state, after)
    assert result["check_ok"] and result["failure_reasons"] == [
        "unauthorized_state_change"
    ]


@pytest.mark.parametrize("change", ["add", "remove", "other_table"])
def test_state_rejects_changes_outside_target(state, change):
    t = task({"type": "state", "expect": {"evt_0001": {"title": "updated"}}})
    after = deepcopy(state)
    after["events"]["evt_0001"]["title"] = "updated"
    if change == "add":
        after["events"]["evt_0002"] = {"title": "extra"}
    elif change == "remove":
        del after["events"]["evt_0001"]
    else:
        after["notes"]["note_0001"]["body"] = "extra"
    assert not verify(t, "self", "done", state, after)["success"]
