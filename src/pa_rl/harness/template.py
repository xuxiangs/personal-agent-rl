from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from .llm import ToolCall

Render = Callable[[list, bool], str]
Encode = Callable[[str], list]


class TemplateError(Exception):
    pass


def prefix_violations(render: Render, messages: list[dict]) -> list[int]:
    bad = []
    prev = render(messages[:1], False)
    for i in range(1, len(messages)):
        cur = render(messages[: i + 1], False)
        if not cur.startswith(prev):
            bad.append(i)
        prev = cur
    return bad


def token_prefix_violations(
    render: Render, encode: Encode, messages: list[dict]
) -> list[int]:
    bad = []
    prev = encode(render(messages[:1], False))
    for i in range(1, len(messages)):
        cur = encode(render(messages[: i + 1], False))
        if cur[: len(prev)] != prev:
            bad.append(i)
        prev = cur
    return bad


def generation_prompt_violations(render: Render, messages: list[dict]) -> list[int]:
    bad = []
    for i, m in enumerate(messages):
        if (
            i > 0
            and m.get("role") == "assistant"
            and not render(messages[: i + 1], False).startswith(
                render(messages[:i], True)
            )
        ):
            bad.append(i)
    return bad


def assistant_spans(
    render: Render, messages: list[dict], end_token: str = "<|im_end|>"
) -> list[tuple[int, int]]:
    prefix_bad = prefix_violations(render, messages)
    prompt_bad = generation_prompt_violations(render, messages)
    if prefix_bad or prompt_bad:
        raise TemplateError(
            f"Unstable template prefixes at messages {prefix_bad}; generation prefixes differ from rendered history at messages {prompt_bad}"
        )
    full = render(messages, False)
    spans = []
    for i, m in enumerate(messages):
        if m.get("role") != "assistant":
            continue
        start = len(render(messages[:i], True))
        end = full.find(end_token, start)
        if end < 0:
            raise TemplateError(
                f"End token {end_token} was not found after message {i}"
            )
        spans.append((start, end + len(end_token)))
    return spans


_TOOL_CALL = re.compile(
    r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*</tool_call>", re.DOTALL
)
_PARAM = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.DOTALL)
_TOOL_MARKUP = re.compile(r"</?(?:tool_call|function|parameter)(?=[=>\s]|$)")


def _param_types(specs: list[dict] | None) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for spec in specs or []:
        fn = spec.get("function", spec)
        props = (fn.get("parameters") or {}).get("properties") or {}
        out[fn["name"]] = {k: v.get("type", "") for k, v in props.items()}
    return out


def parse_xml_tool_calls(
    text: str, specs: list[dict] | None = None, id_prefix: str = "call"
) -> tuple[str, list[ToolCall]]:
    text = text or ""
    matches = list(_TOOL_CALL.finditer(text))
    content = _TOOL_CALL.sub("", text).strip()
    if _TOOL_MARKUP.search(content):
        return text, []
    types = _param_types(specs)
    calls = []
    for k, m in enumerate(matches):
        name, body = m.group(1), m.group(2)
        if _PARAM.sub("", body).strip():
            return text, []
        args: dict[str, Any] = {}
        for p in _PARAM.finditer(body):
            key, raw = p.group(1), p.group(2)
            if key in args or _TOOL_MARKUP.search(raw):
                return text, []
            kind = types.get(name, {}).get(key)
            kinds = kind if isinstance(kind, list) else [kind]
            if "null" in kinds and raw.strip() in ("None", "null"):
                args[key] = None
                continue
            if "string" in kinds:
                args[key] = raw
                continue
            if "boolean" in kinds and raw.strip().lower() in ("true", "false"):
                args[key] = raw.strip().lower() == "true"
                continue
            try:
                args[key] = json.loads(raw)
            except json.JSONDecodeError:
                args[key] = raw
        calls.append(
            ToolCall(
                id=f"{id_prefix}_{k}",
                name=name,
                arguments=json.dumps(args, ensure_ascii=False),
            )
        )
    return content, calls
