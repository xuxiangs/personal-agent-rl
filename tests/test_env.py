import pytest

from pa_rl.env.store import Store, diff_state
from pa_rl.env.synth import generate_user
from pa_rl.env.tasks import load_tasks
from pa_rl.env.tools import PersonalEnv
from pa_rl.errors import ToolError


def test_generation_is_deterministic(tmp_path):
    a = generate_user(tmp_path / "a", "u", seed=3)
    b = generate_user(tmp_path / "b", "u", seed=3)
    assert [t.to_json() for t in a] == [t.to_json() for t in b]


def test_variant_b_uses_different_templates(tmp_path):
    a = generate_user(tmp_path / "a", "u", seed=3, variant="A")
    b = generate_user(tmp_path / "b", "u", seed=3, variant="B")
    assert [t.prompt for t in a] != [t.prompt for t in b]


def test_task_shapes_and_gold_ids_exist(user):
    root, tasks = user
    assert [t.kind for t in tasks] == [
        "lookup",
        "lookup",
        "conflict",
        "reschedule",
        "event",
        "event",
        "event",
    ]
    assert [t.to_json() for t in load_tasks(root)] == [t.to_json() for t in tasks]
    with Store(root) as s:
        for t in tasks:
            for rid in t.gold_evidence:
                assert s.exists(rid), rid


def test_conflicts_found_by_time_range(user):
    root, tasks = user
    conflict = next(t for t in tasks if t.kind == "conflict")
    with Store(root) as s:
        env = PersonalEnv(s)
        trip = s.get(conflict.gold_evidence[0])
        found = {
            e["id"]
            for e in env.search_events(start=trip["start_ts"], end=trip["end_ts"])
        }
    assert set(conflict.check["value"]) <= found
    assert trip["id"] in found


def test_search_emails_finds_latest_mail(user):
    root, tasks = user
    lookup = tasks[0]
    with Store(root) as s:
        topic = s.get(lookup.gold_evidence[0])["title"].split(" (")[0]
        hits = {h["id"] for h in PersonalEnv(s).search_emails(topic)}
    assert lookup.gold_evidence[1] in hits


def test_tool_errors(user):
    root, _ = user
    with Store(root) as s:
        env = PersonalEnv(s)
        assert env.read_record("evt_0001")["id"] == "evt_0001"
        with pytest.raises(ToolError):
            env.read_record("evt_9999")
        with pytest.raises(ToolError):
            env.update_event("evt_0001", "tomorrow afternoon", "the day after tomorrow")
        with pytest.raises(ToolError):
            env.read_memory("../store.sqlite")
        assert "knowledge/preferences.md" in env.list_memory()


def test_fork_is_isolated(user):
    root, _ = user
    with Store(root) as s:
        before = s.dump()
        with s.fork(root.parent / "fork") as f:
            PersonalEnv(f).update_event(
                "evt_0001", "2026-12-01T10:00", "2026-12-01T11:00"
            )
            assert diff_state(before, f.dump()) == {
                "events": {"added": [], "removed": [], "changed": ["evt_0001"]}
            }
        assert diff_state(before, s.dump()) == {}


@pytest.mark.parametrize("limit", [0, 51, 1.5, "2", True, None])
def test_search_limits_report_invalid_arguments(user, limit):
    root, _ = user
    with (
        Store(root) as store,
        pytest.raises(ToolError, match="integer between 1 and 50"),
    ):
        PersonalEnv(store).search_events(limit=limit)


@pytest.mark.parametrize(
    "name,kwargs",
    [
        ("read_record", {"id": "mail_0001", "offset": "abc"}),
        ("read_record", {"id": "mail_0001", "offset": -1}),
        ("read_record", {"id": "mail_0001", "offset": True}),
        ("read_record", {"id": "mail_0001", "max_chars": "x"}),
        ("read_record", {"id": "mail_0001", "max_chars": -5}),
        ("read_record", {"id": "mail_0001", "max_chars": 0}),
        ("read_record", {"id": "mail_0001", "max_chars": 1201}),
        ("read_record", {"id": ["mail_0001"]}),
        ("search_emails", {"query": 1}),
        ("search_events", {"query": False}),
        ("search_messages", {"query": []}),
        ("search_orders", {"query": {}}),
        ("grep_notes", {"pattern": None}),
        ("read_memory", {"path": 12}),
        ("read_memory", {"path": "a\x00b"}),
        ("search_events", {"start": 0}),
        ("search_events", {"end": False}),
        ("search_events", {"start": "2026-11-02", "end": "2026-11-01"}),
        ("search_events", {"start": "2026-1-2T9:00"}),
        (
            "update_event",
            {"id": 1, "start_ts": "2026-11-02T10:00", "end_ts": "2026-11-02T11:00"},
        ),
        ("update_event", {"id": "evt_0001", "start_ts": None, "end_ts": False}),
        (
            "update_event",
            {"id": "evt_0001", "start_ts": "2026-1-2T9:00", "end_ts": "2026-1-2T9:30"},
        ),
    ],
)
def test_tool_boundary_rejects_invalid_types_and_ranges(user, name, kwargs):
    root, _ = user
    with Store(root) as store, pytest.raises(ToolError):
        getattr(PersonalEnv(store), name)(**kwargs)


def test_read_record_schema_exposes_validated_pagination(user):
    from pa_rl.env.tools import SPECS

    schema = SPECS["read_record"][1]["properties"]
    assert (
        schema["max_chars"]["minimum"] == 1 and schema["max_chars"]["maximum"] == 1200
    )
    assert schema["offset"]["minimum"] == 0
    root, _ = user
    with Store(root) as store:
        env = PersonalEnv(store)
        assert len(env.read_record("mail_0001", max_chars=3)["body"]) == 3


def test_mcp_server_closes_store_on_failure(user, monkeypatch):
    import sys
    from types import ModuleType

    from pa_rl.env import mcp_server as module

    closed = []
    original = module.Store

    class ObservedStore(original):
        def close(self):
            closed.append(True)
            super().close()

    class Server:
        def __init__(self, name):
            pass

        def tool(self, **kwargs):
            return lambda fn: fn

        def run(self):
            raise RuntimeError("fixture server failure")

    fake = ModuleType("mcp.server.fastmcp")
    fake.FastMCP = Server
    monkeypatch.setitem(sys.modules, "mcp", ModuleType("mcp"))
    monkeypatch.setitem(sys.modules, "mcp.server", ModuleType("mcp.server"))
    monkeypatch.setitem(sys.modules, "mcp.server.fastmcp", fake)
    monkeypatch.setattr(module, "Store", ObservedStore)
    with pytest.raises(RuntimeError, match="fixture"):
        module.main([str(user[0])])
    assert closed == [True]


def test_date_only_end_includes_last_minute(user):
    root, tasks = user
    with Store(root) as store:
        env = PersonalEnv(store)
        record = next(t.gold_evidence[0] for t in tasks if t.kind == "lookup")
        env.update_event(record, "2090-01-10T23:59", "2090-01-11T00:30")
        assert [
            r["id"] for r in env.search_events(start="2090-01-10", end="2090-01-10")
        ] == [record]
        assert not env.search_events(start="2090-01-10", end="2090-01-10T23:59")
