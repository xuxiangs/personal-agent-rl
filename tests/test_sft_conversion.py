import json

import pytest

pytest.importorskip("jsonschema")

from pa_rl.data.sft import Rejected, assign_groups, convert_row, parse_toolace_calls


def apigen_row(arguments=None):
    return {
        "system": "# Retail agent policy",
        "tools": json.dumps(
            [
                {
                    "name": "lookup",
                    "parameters": {
                        "type": "object",
                        "properties": {"order_id": {"type": "string"}},
                        "required": ["order_id"],
                    },
                }
            ]
        ),
        "conversations": [
            {"from": "human", "value": "Look up my order."},
            {"from": "gpt", "value": "I will check."},
            {
                "from": "function_call",
                "value": json.dumps(
                    {"name": "lookup", "arguments": arguments or '{"order_id":"a"}'}
                ),
            },
            {"from": "observation", "value": '{"status":"done"}'},
            {"from": "gpt", "value": "Your order is done."},
        ],
    }


def test_published_speech_and_call_merge_preserves_observation():
    row = convert_row(apigen_row(), "Salesforce/APIGen-MT-5k", 7, "revision")
    messages = row["messages"]
    assert [m["role"] for m in messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert messages[2]["content"] == "I will check."
    call = messages[2]["tool_calls"][0]
    assert call["function"]["arguments"] == {"order_id": "a"}
    assert messages[3]["tool_call_id"] == call["id"]
    assert row["source"]["row"] == 7


def test_schema_violation_and_empty_observation_are_quarantined():
    with pytest.raises(Rejected, match="argument_schema_violation"):
        convert_row(
            apigen_row({"order_id": 3}), "Salesforce/APIGen-MT-5k", 1, "revision"
        )
    row = apigen_row()
    row["conversations"][3]["value"] = ""
    with pytest.raises(Rejected, match="empty_observation"):
        convert_row(row, "Salesforce/APIGen-MT-5k", 1, "revision")


def test_toolace_parser_handles_spaces_nested_literals_and_json_booleans():
    value = '[Search Tool(query="a)b,c", opts={"ids":[1,-2],"active":true}), Other()]'
    assert parse_toolace_calls(value, ["Search Tool", "Other"]) == [
        ("Search Tool", {"query": "a)b,c", "opts": {"ids": [1, -2], "active": True}}),
        ("Other", {}),
    ]


@pytest.mark.parametrize(
    "value", ['[f(x=__import__("os").system("echo x"))]', "[f(**x)]", "[f(x=1,x=2)]"]
)
def test_toolace_parser_rejects_executable_or_ambiguous_expressions(value):
    with pytest.raises(Rejected):
        parse_toolace_calls(value, ["f"])


def test_toolace_alias_and_parallel_observation_identity():
    tools = [
        {
            "name": name,
            "parameters": {"type": "dict", "properties": {}, "required": None},
        }
        for name in ("First Tool", "Other")
    ]
    row = {
        "system": "Here is a list of functions in JSON format that you can invoke:\n"
        + json.dumps(tools),
        "conversations": [
            {"from": "user", "value": "Use both."},
            {"from": "assistant", "value": "[First Tool(), Other()]"},
            {
                "from": "tool",
                "value": '[{"name":"Other","results":2},{"name":"First Tool","results":1}]',
            },
            {"from": "assistant", "value": "Done."},
        ],
    }
    converted = convert_row(row, "Team-ACE/ToolACE", 1, "revision")
    calls = converted["messages"][2]["tool_calls"]
    assert calls[0]["function"]["name"].startswith("tool_")
    assert converted["messages"][3]["tool_call_id"] == calls[1]["id"]
    assert converted["messages"][4]["content"] == "1"


def test_empty_available_tool_list_retains_clarification_demo():
    row = {
        "system": "Available functions: []",
        "conversations": [
            {"from": "user", "value": "Book a ticket."},
            {"from": "assistant", "value": "No booking tool is available."},
        ],
    }
    result = convert_row(row, "Team-ACE/ToolACE", 1, "revision")
    assert result["tools"] == []


def test_related_task_entities_stay_in_one_split():
    rows = []
    for i in range(30):
        row = convert_row(
            apigen_row({"order_id": str(i // 2)}),
            "Salesforce/APIGen-MT-5k",
            i + 1,
            "revision",
        )
        row["messages"][1]["content"] = f"unique{i} word{i} item{i}"
        row["content_hash"] = str(i)
        rows.append(row)
    assign_groups(rows, 42, 0.2)
    assert {r["split"] for r in rows} == {"train", "validation"}
    for i in range(0, 30, 2):
        assert rows[i]["group_id"] == rows[i + 1]["group_id"]
        assert rows[i]["split"] == rows[i + 1]["split"]


def test_toolace_terminal_call_requires_observation():
    row = {
        "system": 'Available functions: [{"name":"lookup","parameters":{"type":"object"}}]',
        "conversations": [
            {"from": "user", "value": "Look up."},
            {"from": "assistant", "value": "[lookup()]"},
        ],
    }
    with pytest.raises(Rejected, match="missing_tool_observation"):
        convert_row(row, "Team-ACE/ToolACE", 1, "revision")


@pytest.mark.parametrize("value", ["[f(x=1e1000)]", '[f(x={"id":1,"id":2})]'])
def test_toolace_rejects_nonfinite_and_duplicate_literal_values(value):
    with pytest.raises(Rejected):
        parse_toolace_calls(value, ["f"])
