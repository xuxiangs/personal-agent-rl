import json

import pytest

from pa_rl.env.tools import ROUTER_TOOLS, PersonalEnv
from pa_rl.harness.template import (
    TemplateError,
    assistant_spans,
    generation_prompt_violations,
    parse_xml_tool_calls,
    prefix_violations,
    token_prefix_violations,
)
from pa_rl.harness.tokenizer import load_tokenizer


@pytest.mark.parametrize("invalid", [None, object()])
def test_tokenizer_factory_rejects_an_invalid_backend(monkeypatch, invalid):
    transformers = pytest.importorskip("transformers")
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: invalid
    )
    with pytest.raises(TypeError, match="must return a PreTrainedTokenizerBase"):
        load_tokenizer("local-fixture", local_files_only=True)


def qwen_like(strip_history_thinking: bool = False):
    def render(messages, add_generation_prompt):
        last_query = max(
            (i for i, m in enumerate(messages) if m["role"] == "user"), default=-1
        )
        out = []
        for i, m in enumerate(messages):
            if m["role"] == "assistant":
                body = m.get("content") or ""
                if strip_history_thinking and i < last_query:
                    out.append(f"<|im_start|>assistant\n{body}<|im_end|>\n")
                else:
                    out.append(
                        f"<|im_start|>assistant\n<think>\n{m.get('reasoning_content', '')}\n</think>\n\n{body}<|im_end|>\n"
                    )
            elif m["role"] == "tool":
                out.append(
                    f"<|im_start|>user\n<tool_response>\n{m['content']}\n</tool_response><|im_end|>\n"
                )
            else:
                out.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        if add_generation_prompt:
            out.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        return "".join(out)

    return render


SINGLE_QUERY = [
    {"role": "system", "content": "You are a persistent personal-assistant Router."},
    {
        "role": "user",
        "content": "What is the final date of the weekly project meeting?",
    },
    {
        "role": "assistant",
        "content": "<tool_call>\n<function=search_events>\n<parameter=query>\nweekly project meeting\n</parameter>\n</function>\n</tool_call>",
    },
    {"role": "tool", "content": '[{"id": "evt_0003"}]'},
    {"role": "assistant", "content": '{"decision": "self", "answer": "2026-10-21"}'},
]
TWO_QUERIES = SINGLE_QUERY + [
    {"role": "user", "content": "[New message] Move tomorrow's meeting to 16:00"},
    {"role": "assistant", "content": '{"decision": "self", "answer": null}'},
]


def test_stable_template_and_trainable_spans():
    render = qwen_like()
    assert prefix_violations(render, TWO_QUERIES) == []
    assert generation_prompt_violations(render, TWO_QUERIES) == []
    assert token_prefix_violations(render, list, TWO_QUERIES) == []
    full = render(SINGLE_QUERY, False)
    spans = assistant_spans(render, SINGLE_QUERY)
    assert len(spans) == 2
    for (s, e), msg in zip(spans, [SINGLE_QUERY[2], SINGLE_QUERY[4]], strict=True):
        assert full[s:e] == msg["content"] + "<|im_end|>"


def test_history_thinking_strip_breaks_prefix():
    render = qwen_like(strip_history_thinking=True)
    assert prefix_violations(render, SINGLE_QUERY) == []
    assert prefix_violations(render, TWO_QUERIES) == [5]
    with pytest.raises(TemplateError):
        assistant_spans(render, TWO_QUERIES)


def test_parse_xml_tool_calls_with_schema_types():
    specs = PersonalEnv.tool_specs(ROUTER_TOOLS)
    text = (
        "First, check the calendar during the business trip.\n<tool_call>\n<function=search_events>\n<parameter=start>\n2026-11-11\n</parameter>\n"
        "<parameter=limit>\n5\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=read_record>\n"
        "<parameter=id>\n123\n</parameter>\n</function>\n</tool_call>"
    )
    content, calls = parse_xml_tool_calls(text, specs)
    assert content == "First, check the calendar during the business trip."
    assert [c.name for c in calls] == ["search_events", "read_record"]
    assert json.loads(calls[0].arguments) == {"start": "2026-11-11", "limit": 5}
    assert json.loads(calls[1].arguments) == {"id": "123"}


def test_parse_xml_boolean_and_nullable_scalar_template_values():
    specs = [
        {
            "name": "f",
            "parameters": {
                "properties": {
                    "enabled": {"type": "boolean"},
                    "value": {"type": ["string", "null"]},
                }
            },
        }
    ]
    _, calls = parse_xml_tool_calls(
        "<tool_call><function=f><parameter=enabled>False</parameter><parameter=value>None</parameter></function></tool_call>",
        specs,
    )
    assert json.loads(calls[0].arguments) == {"enabled": False, "value": None}


@pytest.mark.parametrize(
    "text",
    [
        "<tool_call><function=f><parameter=x>1</parameter><parameter=x>2</parameter></function></tool_call>",
        "<tool_call><function=f>discarded text<parameter=x>1</parameter></function></tool_call>",
        "<tool_call><function=f><parameter=x><parameter=y>1</parameter></parameter></function></tool_call>",
        "<tool_call><function=f><tool_call><function=g></function></tool_call></function></tool_call>",
        "<tool_call><function=f></function></tool_call><tool_call><function=g>",
        "<function=f></function><tool_call><function=g></function></tool_call>",
    ],
)
def test_malformed_markup_never_executes_partial_calls(text):
    content, calls = parse_xml_tool_calls(text)
    assert calls == [] and content == text
