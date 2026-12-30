import pytest

from pa_rl.env.store import Store
from pa_rl.env.tools import ROUTER_TOOLS, PersonalEnv
from pa_rl.errors import ToolTimeout
from pa_rl.harness.llm import (
    AssistantTurn,
    ScriptedLLM,
    ToolCall,
    final_turn,
    tool_turn,
)
from pa_rl.harness.loop import Harness
from pa_rl.utils import extract_json


def _harness(env, **kw):
    return Harness(env.as_tools(ROUTER_TOOLS), env.tool_specs(ROUTER_TOOLS), **kw)


def test_scripted_response_subclass_is_not_invoked_as_a_callback():
    class CallableTurn(AssistantTurn):
        def __call__(self, messages):
            raise AssertionError("A scripted response must not be invoked")

    turn = CallableTurn(content="direct")
    callback_messages = []

    def callback(messages):
        callback_messages.append(messages)
        return AssistantTurn(content="callback")

    messages = [{"role": "user", "content": "hello"}]
    client = ScriptedLLM([turn, callback])
    assert client.chat(messages) is turn
    assert client.chat(messages).content == "callback"
    assert callback_messages == [messages]
    assert client.calls == 2
    with pytest.raises(RuntimeError, match="exhausted"):
        client.chat(messages)


def test_tool_call_then_final_and_mask(user):
    root, _ = user
    with Store(root) as s:
        llm = ScriptedLLM(
            [
                tool_turn("read_record", id="evt_0001"),
                final_turn({"decision": "self", "answer": "ok"}),
            ]
        )
        traj = _harness(PersonalEnv(s)).run(llm, "sys", "user")
    assert traj.stop_reason == "final" and traj.final["answer"] == "ok"
    assert [m["role"] for m in traj.messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert traj.trainable == [False, False, True, False, True]


def test_bad_arguments_and_unknown_tool_are_model_errors(user):
    root, _ = user
    with Store(root) as s:
        llm = ScriptedLLM(
            [
                AssistantTurn(tool_calls=[ToolCall("c1", "read_record", "{not json")]),
                AssistantTurn(tool_calls=[ToolCall("c2", "no_such_tool", "{}")]),
                final_turn({"answer": 1}),
            ]
        )
        traj = _harness(PersonalEnv(s)).run(llm, "sys", "user")
    assert traj.tool_errors == 2 and traj.env_failures == 0
    assert "not a valid JSON" in traj.messages[3]["content"]
    assert traj.final == {"answer": 1}


def test_loop_detection(user):
    root, _ = user
    with Store(root) as s:
        llm = ScriptedLLM([tool_turn("read_record", id="evt_0001")] * 5)
        traj = _harness(PersonalEnv(s), repeat_limit=2).run(llm, "sys", "user")
    assert traj.stop_reason == "loop_detected" and traj.tool_calls == 2


def test_format_retry(user):
    root, _ = user
    with Store(root) as s:
        llm = ScriptedLLM(
            [
                final_turn("Let me think..."),
                final_turn('Sure:\n```json\n{"answer": 2}\n```'),
            ]
        )
        traj = _harness(PersonalEnv(s)).run(llm, "sys", "user")
    assert traj.format_errors == 1 and traj.final == {"answer": 2}
    assert traj.trainable == [False, False, True, False, True]


def test_truncation_leaves_pointer(user):
    root, _ = user
    with Store(root) as s:
        llm = ScriptedLLM([tool_turn("search_events"), final_turn({"answer": None})])
        traj = _harness(PersonalEnv(s), max_tool_chars=50).run(llm, "sys", "user")
    assert (
        "Truncated" in traj.messages[3]["content"]
        and "read_record" in traj.messages[3]["content"]
    )


def test_timeout_is_env_failure(user):
    root, _ = user
    with Store(root) as s:
        llm = ScriptedLLM(
            [tool_turn("read_record", id="evt_0001"), final_turn({"answer": None})]
        )
        traj = _harness(PersonalEnv(s, fault_rate=1.0)).run(llm, "sys", "user")
    assert traj.env_failures == 1 and "timeout" in traj.messages[3]["content"]


def test_extract_json_strips_think():
    assert extract_json('<think>{"x": 0}</think>Answer {"answer": 3}') == {"answer": 3}
    assert extract_json("No JSON") is None


@pytest.mark.parametrize("unknown", [False, True])
def test_retry_distinguishes_pre_execution_timeout_from_unknown_outcome(unknown):
    attempts = 0

    def intermittent(id):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ToolTimeout("injected", outcome_unknown=unknown)
        return {"id": id}

    llm = ScriptedLLM(
        [
            tool_turn("read", id="a"),
            tool_turn("read", id="a"),
            final_turn({"answer": "done"}),
        ]
    )
    traj = Harness({"read": intermittent}, []).run(llm, "sys", "user")
    assert traj.env_failures == 1 and traj.unresolved_env_failures == int(unknown)
    assert traj.unrecovered_env_failures == 0
    assert [e.status for e in traj.tool_events] == ["env_error", "ok"]
    assert all(e.latency_s >= 0 for e in traj.tool_events)
    assert traj.to_dict()["unresolved_env_failures"] == int(unknown)


@pytest.mark.parametrize("unknown", [False, True])
def test_other_call_keeps_eligibility_only_when_execution_did_not_occur(unknown):
    def read(id):
        if id == "a":
            raise ToolTimeout("injected", outcome_unknown=unknown)
        return {"id": id}

    llm = ScriptedLLM(
        [
            tool_turn("read", id="a"),
            tool_turn("read", id="b"),
            final_turn({"answer": "done"}),
        ]
    )
    traj = Harness({"read": read}, []).run(llm, "sys", "user")
    assert traj.unresolved_env_failures == int(unknown)
    assert traj.unrecovered_env_failures == int(not unknown)
    record = traj.to_dict()
    assert (record["unresolved_env_failures"], record["unrecovered_env_failures"]) == (
        int(unknown),
        int(not unknown),
    )


def test_argument_binding_is_model_error_but_internal_type_error_is_environment_error():
    def faulty(id):
        raise TypeError("implementation failure after argument binding")

    llm = ScriptedLLM(
        [
            tool_turn("read", wrong="a"),
            tool_turn("read", id="a"),
            final_turn({"answer": None}),
        ]
    )
    traj = Harness({"read": faulty}, []).run(llm, "sys", "user")
    assert traj.tool_errors == 1 and traj.env_failures == 1
    assert traj.unresolved_env_failures == 1
    assert [e.status for e in traj.tool_events] == ["model_error", "env_error"]
    assert traj.tool_events[-1].outcome_unknown


def test_wrapped_tool_preserves_argument_validation(user):
    root, _ = user
    with Store(root) as store:
        llm = ScriptedLLM(
            [tool_turn("read_record", wrong="a"), final_turn({"answer": None})]
        )
        traj = _harness(PersonalEnv(store)).run(llm, "sys", "user")
    assert traj.tool_errors == 1 and traj.env_failures == 0


@pytest.mark.parametrize(
    "text, expected",
    [
        (
            'Draft: {"decision":"ignore"} Final: {"decision":"self","answer":{"date":"2026-11-02"}}',
            {"decision": "self", "answer": {"date": "2026-11-02"}},
        ),
        ('```json\n{"draft":1}\n``` Final {"answer":2}', {"answer": 2}),
        ('{"answer":2} <think>{"draft":3}</think>', {"answer": 2}),
        ('{"answer":2} [{"nested":3}]', {"answer": 2}),
    ],
)
def test_extract_last_top_level_json(text, expected):
    assert extract_json(text) == expected


@pytest.mark.parametrize(
    "limit, steps, expected", [(1, 2, "loop_detected"), (4, 1, "max_steps")]
)
def test_batch_stop_replies_to_every_call(user, limit, steps, expected):
    root, _ = user
    calls = [ToolCall(f"call_{i}", "list_memory", "{}") for i in range(3)]
    turn = AssistantTurn(tool_calls=calls)
    turn.generation = {"response_token_ids": [11, 12, 13]}
    with Store(root) as store:
        traj = _harness(PersonalEnv(store), repeat_limit=limit, max_steps=steps).run(
            ScriptedLLM([turn]), "sys", "user"
        )
    assert traj.stop_reason == expected
    assert [m["tool_call_id"] for m in traj.messages if m["role"] == "tool"] == [
        c.id for c in calls
    ]
    assert len(traj.messages[2]["tool_calls"]) == 3
    assert traj.generations[0]["response_token_ids"] == [11, 12, 13]
    assert len(traj.messages) == len(traj.trainable)
    assert traj.tool_calls == (1 if limit == 1 else 3)


def test_pre_execution_retry_does_not_use_repeat_budget():
    attempts = 0

    def read():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ToolTimeout("fixture", outcome_unknown=False)
        return "ok"

    traj = Harness({"read": read}, [], repeat_limit=1).run(
        ScriptedLLM(
            [tool_turn("read"), tool_turn("read"), final_turn({"answer": "ok"})]
        ),
        "s",
        "u",
    )
    assert traj.stop_reason == "final" and traj.unresolved_env_failures == 0


def test_format_exit_has_no_dangling_calls():
    traj = Harness({"read": lambda: "ok"}, [], max_format_retries=0).run(
        ScriptedLLM([tool_turn("read"), final_turn("bad")]), "s", "u"
    )
    assert traj.stop_reason == "format_error"
    assert [m["role"] for m in traj.messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
