from __future__ import annotations

import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from itertools import count
from typing import Any, Protocol


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass
class AssistantTurn:
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    generation: dict | None = None


class LLM(Protocol):
    def chat(
        self, messages: list[dict], tools: list[dict] | None = None
    ) -> AssistantTurn: ...


class OpenAICompatLLM:
    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 1024,
        timeout: float = 120.0,
        extra_body: dict | None = None,
    ):
        from openai import OpenAI

        self.client = OpenAI(
            base_url=base_url,
            api_key=api_key or os.environ.get("OPENAI_API_KEY", "EMPTY"),
            timeout=timeout,
        )
        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.extra_body = extra_body

    def chat(
        self, messages: list[dict], tools: list[dict] | None = None
    ) -> AssistantTurn:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body
        resp = self.client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        calls = [
            ToolCall(
                id=tc.id, name=tc.function.name, arguments=tc.function.arguments or "{}"
            )
            for tc in (msg.tool_calls or [])
        ]
        usage = {}
        if resp.usage is not None:
            usage = {
                "prompt_tokens": resp.usage.prompt_tokens or 0,
                "completion_tokens": resp.usage.completion_tokens or 0,
            }
        return AssistantTurn(content=msg.content, tool_calls=calls, usage=usage)


Script = AssistantTurn | Callable[[list], AssistantTurn]
_call_ids = count(1)


def tool_turn(name: str, **arguments) -> AssistantTurn:
    return AssistantTurn(
        tool_calls=[
            ToolCall(
                id=f"call_{next(_call_ids)}",
                name=name,
                arguments=json.dumps(arguments, ensure_ascii=False),
            )
        ]
    )


def final_turn(obj) -> AssistantTurn:
    return AssistantTurn(
        content=obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
    )


class ScriptedLLM:
    def __init__(self, script: Sequence[Script]):
        self.script = list(script)
        self.calls = 0

    def chat(
        self, messages: list[dict], tools: list[dict] | None = None
    ) -> AssistantTurn:
        if self.calls >= len(self.script):
            raise RuntimeError("ScriptedLLM has exhausted its scripted responses")
        item = self.script[self.calls]
        self.calls += 1
        return item if isinstance(item, AssistantTurn) else item(messages)
