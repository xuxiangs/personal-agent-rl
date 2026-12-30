import asyncio
import json

import pytest

from pa_rl.eval.next_action import (
    evaluate,
    reference_calls,
    score_turn,
    summarize,
    turn_cases,
)
from pa_rl.harness.llm import AssistantTurn, ToolCall

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "count": {"type": "integer"},
                    "filters": {"type": "object"},
                },
            },
        },
    }
]


def conversation():
    call = {
        "id": "call_0",
        "type": "function",
        "function": {
            "name": "lookup",
            "arguments": {
                "order_id": "007",
                "count": 2.0,
                "filters": {"b": 1, "a": [1, 2]},
            },
        },
    }
    return {
        "id": "c1",
        "source": {"dataset": "fixture/source"},
        "tools": TOOLS,
        "messages": [
            {"role": "system", "content": "policy"},
            {"role": "user", "content": "find order 007"},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {
                "role": "tool",
                "tool_call_id": "call_0",
                "name": "lookup",
                "content": "{}",
            },
            {"role": "assistant", "content": "done"},
        ],
    }


def test_turn_cases_cover_each_assistant_turn_with_its_prefix():
    cases = list(turn_cases([conversation()]))
    assert [c["id"] for c in cases] == ["c1#2", "c1#4"]
    assert len(cases[0]["messages"]) == 2 and cases[1]["messages"][-1]["role"] == "tool"
    assert cases[0]["source"] == "fixture/source"


def test_reference_calls_use_the_serving_parser_types():
    cases = list(turn_cases([conversation()]))
    assert reference_calls(cases[0]["reference"], TOOLS) == [
        ("lookup", {"order_id": "007", "count": 2, "filters": {"b": 1, "a": [1, 2]}})
    ]
    assert reference_calls(cases[1]["reference"], TOOLS) == []


def test_score_turn_separates_decision_name_and_argument_matches():
    call_case, text_case = turn_cases([conversation()])
    exact = AssistantTurn(
        "",
        [
            ToolCall(
                "x",
                "lookup",
                json.dumps(
                    {"filters": {"a": [1, 2], "b": 1}, "count": 2, "order_id": "007"}
                ),
            )
        ],
        {"completion_tokens": 9},
        {"finish_reason": "stop"},
    )
    wrong_args = AssistantTurn(
        "",
        [
            ToolCall(
                "x", "lookup", json.dumps({"order_id": "7", "count": 2, "filters": {}})
            )
        ],
        {"completion_tokens": 9},
        {"finish_reason": "stop"},
    )
    malformed = AssistantTurn(
        "<tool_call>",
        [],
        {"completion_tokens": 3},
        {"finish_reason": "length", "parse_error": "incomplete_tool_markup"},
    )
    assert score_turn(call_case, exact)["exact_match"] is True
    result = score_turn(call_case, wrong_args)
    assert (
        result["decision_match"] and result["name_match"] and not result["exact_match"]
    )
    result = score_turn(call_case, malformed)
    assert result["predicted_kind"] == "malformed" and not result["decision_match"]
    result = score_turn(
        text_case,
        AssistantTurn(
            "finished", [], {"completion_tokens": 2}, {"finish_reason": "stop"}
        ),
    )
    assert result["decision_match"] and "exact_match" not in result


def test_summary_reports_rates_per_source_and_excludes_errors():
    records = [
        {
            "source": "a",
            "reference_kind": "tool_call",
            "predicted_kind": "tool_call",
            "decision_match": True,
            "name_match": True,
            "exact_match": False,
            "completion_tokens": 10,
            "finish_reason": "stop",
        },
        {
            "source": "a",
            "reference_kind": "text",
            "predicted_kind": "malformed",
            "decision_match": False,
            "completion_tokens": 30,
            "finish_reason": "length",
        },
        {"source": "b", "error": {"type": "ValueError"}},
    ]
    summary = summarize(records)
    assert summary["all"]["turns"] == 3 and summary["all"]["errors"] == 1
    assert (
        summary["a"]["decision_accuracy"] == 0.5
        and summary["a"]["tool_exact_accuracy"] == 0.0
    )
    assert (
        summary["a"]["malformed_rate"] == 0.5
        and summary["a"]["length_finish_rate"] == 0.5
    )
    assert summary["b"]["decision_accuracy"] is None


def test_evaluate_writes_each_turn_and_records_request_failures(tmp_path):
    class Client:
        def __init__(self, spec):
            assert spec["max_inflight"] == 2

        def bind(self, seed, session):
            class Bound:
                async def achat(self, messages, tools=None):
                    if messages[-1]["role"] == "tool":
                        raise ValueError(
                            "Prompt plus generation budget exceeds max_model_len"
                        )
                    return AssistantTurn(
                        "",
                        [
                            ToolCall(
                                "x",
                                "lookup",
                                json.dumps(
                                    {
                                        "order_id": "007",
                                        "count": 2,
                                        "filters": {"a": [1, 2], "b": 1},
                                    }
                                ),
                            )
                        ],
                        {"completion_tokens": 5},
                        {"finish_reason": "stop"},
                    )

            return Bound()

        async def close(self):
            pass

    out = tmp_path / "eval.jsonl"
    spec = {
        "model": "fixture",
        "policy_version": "v1",
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 64,
    }
    report = asyncio.run(
        evaluate(spec, list(turn_cases([conversation()])), 2, out, Client)
    )
    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert {line["id"] for line in lines} == {"c1#2", "c1#4"}
    assert (
        report["summary"]["all"]["errors"] == 1
        and report["summary"]["all"]["tool_exact_accuracy"] == 1.0
    )
    with pytest.raises(FileExistsError):
        asyncio.run(evaluate(spec, [], 2, out, Client))
