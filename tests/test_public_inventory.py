import json
from hashlib import sha256

import pytest

from pa_rl.data.public_inventory import build_inventory, parse_apigen_call, profile_rows


def test_published_call_argument_encodings_are_equivalent():
    object_call = '{"name":"lookup","arguments":{"id":"a"}}'
    encoded_call = json.dumps({"name": "lookup", "arguments": '{"id":"a"}'})
    assert parse_apigen_call(object_call) == ("lookup", {"id": "a"}, "object")
    assert parse_apigen_call(encoded_call) == ("lookup", {"id": "a"}, "json_string")
    with pytest.raises(ValueError, match="Expected argument object"):
        parse_apigen_call('{"name":"lookup","arguments":"[]"}')


def test_inventory_preserves_empty_observations_and_duplicate_provenance():
    row = {
        "system": "# Retail agent policy",
        "tools": "[]",
        "conversations": [
            {"from": "human", "value": "Look up a"},
            {
                "from": "function_call",
                "value": '{"name":"lookup","arguments":{"id":"a"}}',
            },
            {"from": "observation", "value": ""},
        ],
    }
    report = profile_rows([row, row], "Salesforce/APIGen-MT-5k")
    assert report["raw_rows"] == 2 and report["unique_exact_rows"] == 1
    assert report["exact_duplicate_rows"] == [{"row": 2, "first_row": 1}]
    assert report["empty_message_values_by_role"] == {"observation": 2}
    assert report["domain_counts"] == {"retail": 2}
    assert report["explicit_function_calls_parseable"] == 2
    assert report["usable_sft_rows"] is None


def test_toolace_literal_calls_are_counted_without_execution():
    row = {
        "system": "tools",
        "conversations": [
            {"from": "user", "value": "a"},
            {"from": "assistant", "value": '[Name With Spaces(id="a")]'},
            {"from": "tool", "value": "done"},
        ],
    }
    report = profile_rows([row], "Team-ACE/ToolACE")
    assert report["role_counts"] == {"user": 1, "assistant": 1, "tool": 1}
    assert report["rows_with_tool_observations"] == 1
    assert report["explicit_function_calls_parseable"] == 0


def test_hash_mismatch_stops_inventory(tmp_path):
    revision = tmp_path / "toolace" / "revision"
    raw_dir = revision / "raw"
    raw_dir.mkdir(parents=True)
    raw = b"[]"
    (raw_dir / "data.json").write_bytes(raw)
    manifest = {
        "source": "Team-ACE/ToolACE",
        "revision": "revision",
        "bytes": len(raw),
        "sha256": sha256(raw).hexdigest(),
    }
    (revision / "source-manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    assert build_inventory(tmp_path, "2026-11-08")["total_raw_sft_rows"] == 0
    (raw_dir / "data.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="differs from source manifest"):
        build_inventory(tmp_path, "2026-11-08")


@pytest.mark.parametrize(
    "value",
    [
        '{"name":"f","arguments":{"x":NaN}}',
        '{"name":"f","arguments":{"x":1e1000}}',
        '{"name":"f","arguments":{"id":"a","id":"b"}}',
        '{"name":"f","arguments":"{\\"id\\":1,\\"id\\":2}"}',
    ],
)
def test_apigen_calls_reject_ambiguous_json(value):
    with pytest.raises(ValueError, match="must be finite|Duplicate JSON key"):
        parse_apigen_call(value)
