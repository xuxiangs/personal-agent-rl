import pytest

from pa_rl.env.store import Store
from pa_rl.env.tools import PersonalEnv
from pa_rl.episode import PipelineConfig, run_episode
from pa_rl.eval.metrics import summarize
from pa_rl.harness.llm import ScriptedLLM, final_turn, tool_turn
from pa_rl.rl.reward import compute_reward


def _task(tasks, kind, n=0):
    return [t for t in tasks if t.kind == kind][n]


@pytest.mark.parametrize("mode", ["all_cloud", "oracle"])
def test_worker_invalid_output_cannot_satisfy_routing_label(user, tmp_path, mode):
    from pa_rl.harness.llm import AssistantTurn

    root, tasks = user
    task = next(
        t
        for t in tasks
        if t.check["type"] == "decision_only" and t.gold_decision == "escalate"
    )
    result = run_episode(
        task,
        root,
        mode,
        workdir=tmp_path / "forks",
        worker_llm=ScriptedLLM([AssistantTurn("invalid", [], {})] * 3),
    )
    assert result.worker_stop == "format_error"
    assert not result.success and result.decision == "invalid"


@pytest.mark.parametrize("evidence", [1, "record", {"id": "record"}, [{"id": []}]])
def test_invalid_evidence_is_a_scored_model_error(user, tmp_path, evidence):
    root, tasks = user
    result = run_episode(
        tasks[0],
        root,
        "router",
        workdir=tmp_path / "forks",
        router_llm=ScriptedLLM(
            [final_turn({"decision": "escalate", "evidence": evidence})]
        ),
    )
    assert result.router_stop == "format_error"
    assert result.router_traj["format_errors"] == 1
    assert result.reward_valid and not result.env_failure and not result.success


def test_router_self_lookup(user, tmp_path):
    root, tasks = user
    t = _task(tasks, "lookup")
    evt = t.gold_evidence[0]
    router = ScriptedLLM(
        [
            tool_turn("read_record", id=evt),
            final_turn(
                {
                    "decision": "self",
                    "answer": t.check["value"],
                    "evidence": [
                        {"id": evt, "quote": "calendar event", "why": "final time"}
                    ],
                    "brief": "",
                }
            ),
        ]
    )
    res = run_episode(
        t,
        root,
        "router",
        router_llm=router,
        worker_llm=ScriptedLLM([]),
        workdir=tmp_path / "w",
    )
    assert res.success and res.decision == "self"
    assert (
        not res.cloud_called
        and res.raw_uploaded_tokens == 0
        and res.evidence_tokens == 0
    )


def test_router_escalates_reschedule_and_worker_executes(user, tmp_path):
    root, tasks = user
    t = _task(tasks, "reschedule")
    expect = t.check["expect"]
    router = ScriptedLLM(
        [
            tool_turn("read_record", id=t.gold_evidence[0]),
            final_turn(
                {
                    "decision": "escalate",
                    "answer": None,
                    "brief": "Move the meetings that conflict with the business trip",
                    "evidence": [
                        {"id": i, "quote": "conflicting meeting"} for i in expect
                    ],
                }
            ),
        ]
    )
    worker = ScriptedLLM(
        [tool_turn("update_event", id=i, **v) for i, v in expect.items()]
        + [final_turn({"decision": "handle", "answer": "rescheduled"})]
    )
    res = run_episode(
        t, root, "router", router_llm=router, worker_llm=worker, workdir=tmp_path / "w"
    )
    assert res.success and res.escalated and res.cloud_called
    assert res.evidence_tokens > 0 and res.raw_uploaded_tokens > 0
    with Store(root) as s:
        for i in expect:
            assert s.get(i)["start_ts"] != expect[i]["start_ts"]


def test_extra_modification_fails_state_check(user, tmp_path):
    root, tasks = user
    t = _task(tasks, "reschedule")
    expect = t.check["expect"]
    worker = ScriptedLLM(
        [tool_turn("update_event", id=i, **v) for i, v in expect.items()]
        + [
            tool_turn(
                "update_event",
                id=t.gold_evidence[0],
                start_ts="2026-12-01T08:00",
                end_ts="2026-12-01T20:00",
            ),
            final_turn({"decision": "handle", "answer": "done"}),
        ]
    )
    res = run_episode(t, root, "all_cloud", worker_llm=worker, workdir=tmp_path / "w")
    assert not res.success


def test_promo_ignore_and_wrong_escalation(user, tmp_path):
    root, tasks = user
    promo = next(t for t in tasks if t.gold_decision == "ignore")
    ok = run_episode(
        promo,
        root,
        "router",
        workdir=tmp_path / "w",
        router_llm=ScriptedLLM(
            [
                final_turn(
                    {"decision": "ignore", "answer": None, "evidence": [], "brief": ""}
                )
            ]
        ),
    )
    assert ok.success and not ok.cloud_called
    bad = run_episode(
        promo,
        root,
        "router",
        workdir=tmp_path / "w",
        router_llm=ScriptedLLM(
            [
                final_turn(
                    {
                        "decision": "escalate",
                        "answer": None,
                        "evidence": [],
                        "brief": "Review this",
                    }
                )
            ]
        ),
        worker_llm=ScriptedLLM([final_turn({"decision": "handle", "answer": None})]),
    )
    assert not bad.success and bad.cloud_called


def test_missed_event_and_fake_ids(user, tmp_path):
    root, tasks = user
    t = next(x for x in tasks if x.kind == "event" and x.gold_decision == "self")
    res = run_episode(
        t,
        root,
        "router",
        workdir=tmp_path / "w",
        router_llm=ScriptedLLM(
            [
                final_turn(
                    {
                        "decision": "ignore",
                        "answer": None,
                        "evidence": [{"id": "evt_9999"}],
                        "brief": "",
                    }
                )
            ]
        ),
    )
    assert res.missed and not res.success and res.n_fake == 1


def test_oracle_conflict(user, tmp_path):
    root, tasks = user
    t = _task(tasks, "conflict")
    worker = ScriptedLLM(
        [final_turn({"decision": "handle", "answer": t.check["value"]})]
    )
    res = run_episode(t, root, "oracle", worker_llm=worker, workdir=tmp_path / "w")
    assert res.success and res.raw_uploaded_tokens > 0


def test_recovered_timeout_retains_reward_and_failure_history(user, tmp_path):
    root, tasks = user
    t = _task(tasks, "lookup")
    rid = t.gold_evidence[0]
    llm = ScriptedLLM(
        [
            tool_turn("read_record", id=rid),
            tool_turn("read_record", id=rid),
            final_turn({"decision": "self", "answer": t.check["value"]}),
        ]
    )
    res = run_episode(
        t,
        root,
        "router",
        router_llm=llm,
        cfg=PipelineConfig(fault_rate=0.5),
        workdir=tmp_path / "w",
        seed=1,
    )
    assert res.success and res.env_failure and res.reward_valid
    assert (
        res.tool_calls == 2
        and res.unresolved_env_failures == res.unrecovered_env_failures == 0
    )
    assert compute_reward(res.outcome()) == 1.0
    summary = summarize([res.to_record()])
    assert (
        summary["recovered_env_failure_rate"] == summary["reward_eligible_rate"] == 1.0
    )


@pytest.mark.parametrize("answer_ok", [True, False])
def test_alternative_query_after_confirmed_timeout_is_scored_by_outcome(
    user, tmp_path, answer_ok
):
    root, tasks = user
    t = _task(tasks, "lookup")
    rid = t.gold_evidence[0]
    with Store(root) as store:
        title = store.get(rid)["title"]
    llm = ScriptedLLM(
        [
            tool_turn("read_record", id=rid),
            tool_turn("search_events", query=title),
            final_turn(
                {
                    "decision": "self",
                    "answer": t.check["value"] if answer_ok else "1999-01-01",
                }
            ),
        ]
    )
    res = run_episode(
        t,
        root,
        "router",
        router_llm=llm,
        cfg=PipelineConfig(fault_rate=0.5),
        workdir=tmp_path / "w",
        seed=1,
    )
    assert res.env_failure and res.reward_valid and res.tool_calls == 2
    assert res.unresolved_env_failures == 0 and res.unrecovered_env_failures == 1
    assert compute_reward(res.outcome()) == float(answer_ok)
    summary = summarize([res.to_record()])
    assert (
        summary["reward_eligible_rate"] == 1.0
        and summary["recovered_env_failure_rate"] == 0.0
    )
    assert summary["eligible_success_rate"] == float(answer_ok)


def test_legacy_records_without_recovery_counts_keep_their_recovered_meaning():
    record = {
        "task_id": "t",
        "kind": "lookup",
        "mode": "router",
        "success": True,
        "decision": "self",
        "gold_decision": "self",
        "gold_evidence": [],
        "evidence_ids": [],
        "cloud_called": False,
        "n_fake": 0,
        "env_failure": True,
        "reward_valid": True,
        "evidence_tokens": 0,
        "raw_uploaded_tokens": 0,
        "cloud_prompt_tokens": 0,
        "cloud_completion_tokens": 0,
        "edge_prompt_tokens": 0,
        "edge_completion_tokens": 0,
        "latency_s": 0.0,
    }
    assert summarize([record])["recovered_env_failure_rate"] == 1.0
    assert (
        summarize([{**record, "unrecovered_env_failures": 1}])[
            "recovered_env_failure_rate"
        ]
        == 0.0
    )


def test_metrics_separate_label_matching_from_task_completion(user, tmp_path):
    root, tasks = user
    lookup = _task(tasks, "lookup")
    promo = next(t for t in tasks if t.gold_decision == "ignore")
    failed = run_episode(
        lookup,
        root,
        "router",
        workdir=tmp_path / "w",
        router_llm=ScriptedLLM([final_turn({"decision": "self", "answer": "wrong"})]),
    )
    ignored = run_episode(
        promo,
        root,
        "router",
        workdir=tmp_path / "w",
        router_llm=ScriptedLLM([final_turn({"decision": "ignore"})]),
    )
    summary = summarize([failed.to_record(), ignored.to_record()])
    assert summary["success_rate"] == 0.5
    assert (
        summary["execution_success_rate"] == 0.0
        and summary["routing_label_success_rate"] == 1.0
    )
    assert summary["failure_reasons"] == {"wrong_answer": 1}
    assert summary["verifier_versions"] == ["4"]


def test_guessed_existing_ids_are_not_grounded(user, tmp_path):
    root, tasks = user
    task = _task(tasks, "lookup")
    result = run_episode(
        task,
        root,
        "router",
        workdir=tmp_path / "work",
        router_llm=ScriptedLLM(
            [
                final_turn(
                    {
                        "decision": "self",
                        "answer": task.check["value"],
                        "evidence": [
                            {"id": rid, "quote": "invented"}
                            for rid in task.gold_evidence
                        ],
                    }
                )
            ]
        ),
    )
    assert result.success and result.n_fake == len(task.gold_evidence)
    assert result.n_bad_quotes == 0
    assert compute_reward(result.outcome()) < 1.0
    assert result.reward_version == "5"


@pytest.mark.parametrize("quote, bad", [("invented quote", 1), ("", 0)])
def test_observed_ids_and_quote_penalties_are_separate(user, tmp_path, quote, bad):
    root, tasks = user
    task = _task(tasks, "lookup")
    rid = task.gold_evidence[0]
    result = run_episode(
        task,
        root,
        "router",
        workdir=tmp_path / "work",
        router_llm=ScriptedLLM(
            [
                tool_turn("read_record", id=rid),
                final_turn(
                    {
                        "decision": "self",
                        "answer": task.check["value"],
                        "evidence": [{"id": rid, "quote": quote}],
                    }
                ),
            ]
        ),
    )
    assert result.n_fake == 0 and result.n_bad_quotes == bad
    assert compute_reward(result.outcome()) == 1.0 - 0.5 * bad
    assert summarize([result.to_record()])["bad_quote_rate"] == float(bad)


def _mail_evidence_result(user, tmp_path, tool, make_quote):
    root, tasks = user
    task = _task(tasks, "lookup")
    rid = task.gold_evidence[1]
    with Store(root) as store:
        mail = store.get(rid)
        sender = store.get(mail["sender_id"])["name"]
    script = (
        [tool_turn("search_emails", query=mail["subject"], limit=3)]
        if tool == "search"
        else [tool_turn("read_record", id=rid)]
    )
    return run_episode(
        task,
        root,
        "router",
        workdir=tmp_path / "work",
        router_llm=ScriptedLLM(
            script
            + [
                final_turn(
                    {
                        "decision": "self",
                        "answer": task.check["value"],
                        "evidence": [{"id": rid, "quote": make_quote(mail, sender)}],
                    }
                )
            ]
        ),
    )


@pytest.mark.parametrize(
    "tool, make_quote, bad",
    [
        ("search", lambda mail, sender: sender, 0),
        ("search", lambda mail, sender: mail["body"][:80] + "\u2026", 0),
        ("search", lambda mail, sender: mail["body"][:30] + "...", 0),
        (
            "read",
            lambda mail, sender: "  " + mail["body"][:40].replace(" ", "  ") + " \n",
            0,
        ),
        ("read", lambda mail, sender: f'"ts": "{mail["ts"]}"', 0),
        ("read", lambda mail, sender: "\u2026", 0),
        ("read", lambda mail, sender: mail["body"][:40].upper(), 1),
        ("read", lambda mail, sender: mail["subject"] + " - " + mail["body"][:20], 1),
    ],
)
def test_quotes_are_checked_against_text_the_router_saw(
    user, tmp_path, tool, make_quote, bad
):
    result = _mail_evidence_result(user, tmp_path, tool, make_quote)
    assert result.n_fake == 0 and result.n_bad_quotes == bad
    assert compute_reward(result.outcome()) == 1.0 - 0.5 * bad


def test_quote_from_a_neighbouring_search_hit_is_not_attributed(user, tmp_path):
    root, tasks = user
    task = _task(tasks, "lookup")
    with Store(root) as store:
        first, second = PersonalEnv(store).search_emails(query="", limit=2)
    assert first["subject"] not in second["subject"]
    result = run_episode(
        task,
        root,
        "router",
        workdir=tmp_path / "work",
        router_llm=ScriptedLLM(
            [
                tool_turn("search_emails", query="", limit=2),
                final_turn(
                    {
                        "decision": "self",
                        "answer": task.check["value"],
                        "evidence": [
                            {"id": second["id"], "quote": first["subject"]},
                            {"id": first["id"], "quote": first["subject"]},
                        ],
                    }
                ),
            ]
        ),
    )
    assert result.n_fake == 0 and result.n_bad_quotes == 1


def test_ids_shown_in_reference_fields_are_grounded(user, tmp_path):
    root, tasks = user
    task = _task(tasks, "lookup")
    event, mail = task.gold_evidence
    with Store(root) as store:
        assert store.get(event)["source_id"] == mail
    result = run_episode(
        task,
        root,
        "router",
        workdir=tmp_path / "work",
        router_llm=ScriptedLLM(
            [
                tool_turn("read_record", id=event),
                final_turn(
                    {
                        "decision": "self",
                        "answer": task.check["value"],
                        "evidence": [{"id": mail, "quote": ""}],
                    }
                ),
            ]
        ),
    )
    assert result.n_fake == 0 and result.grounded_evidence_ids == [mail]


@pytest.mark.parametrize("answer_ok", [True, False])
def test_bad_tool_types_remain_reward_eligible(user, tmp_path, answer_ok):
    root, tasks = user
    task = _task(tasks, "lookup")
    result = run_episode(
        task,
        root,
        "router",
        workdir=tmp_path / "work",
        router_llm=ScriptedLLM(
            [
                tool_turn("read_record", id="mail_0001", offset="abc"),
                final_turn(
                    {
                        "decision": "self",
                        "answer": task.check["value"] if answer_ok else "wrong",
                    }
                ),
            ]
        ),
    )
    assert result.tool_errors == 1 and result.reward_valid and not result.env_failure
    assert compute_reward(result.outcome()) == float(answer_ok)


def test_sync_evaluation_flushes_each_record(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from pa_rl.eval import run_eval

    output = tmp_path / "episodes.jsonl"
    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(run_eval, "iter_tasks", lambda *a: [(None, None), (None, None)])
    calls = 0

    def run(*args, **kwargs):
        nonlocal calls
        if calls:
            assert output.read_text(encoding="utf-8").strip() == "{}"
        calls += 1
        return SimpleNamespace(to_record=lambda **kw: {})

    monkeypatch.setattr(run_eval, "run_episode", run)
    monkeypatch.setattr(run_eval, "summarize", lambda *a: {})
    run_eval.main(
        [
            "--data",
            str(tmp_path),
            "--config",
            str(config),
            "--mode",
            "all_cloud",
            "--seeds",
            "1",
            "--out",
            str(output),
        ]
    )
    assert calls == 2


def test_sync_rollout_flushes_each_training_record(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from pa_rl.rl import collect as module

    output, config = tmp_path / "rollouts.jsonl", tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")

    class Samples(list):
        def __iter__(self):
            yield {}
            assert output.read_text(encoding="utf-8").strip() == "{}"
            yield {}

    group = SimpleNamespace(
        degenerate=False,
        training_samples=lambda: Samples([{}, {}]),
        episodes=[],
        rewards=[],
    )
    monkeypatch.setattr(module, "rollout_group", lambda *a, **kw: group)
    monkeypatch.setattr(
        module,
        "iter_tasks",
        lambda *a: [(None, SimpleNamespace(task_id="fixture", kind="lookup"))],
    )
    module.main(
        ["--data", str(tmp_path), "--config", str(config), "--out", str(output)]
    )


def test_source_excerpt_and_oracle_have_no_evidence_penalty(user, tmp_path):
    root, tasks = user
    task = _task(tasks, "lookup")
    rid = task.gold_evidence[0]
    with Store(root) as store:
        quote = store.get(rid)["title"]
    result = run_episode(
        task,
        root,
        "router",
        workdir=tmp_path / "work",
        router_llm=ScriptedLLM(
            [
                tool_turn("read_record", id=rid),
                final_turn(
                    {
                        "decision": "self",
                        "answer": task.check["value"],
                        "evidence": [{"id": rid, "quote": quote}],
                    }
                ),
            ]
        ),
    )
    assert result.n_fake == result.n_bad_quotes == 0
    oracle = run_episode(
        task,
        root,
        "oracle",
        workdir=tmp_path / "work",
        worker_llm=ScriptedLLM(
            [final_turn({"decision": "handle", "answer": task.check["value"]})]
        ),
    )
    assert (
        oracle.n_fake == oracle.n_bad_quotes == 0
        and oracle.grounded_evidence_ids == task.gold_evidence
    )
