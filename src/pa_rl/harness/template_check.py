from __future__ import annotations

import argparse
import json

from ..env.tools import ROUTER_TOOLS, PersonalEnv
from .template import (
    TemplateError,
    assistant_spans,
    generation_prompt_violations,
    prefix_violations,
    token_prefix_violations,
)
from .tokenizer import load_tokenizer

SAMPLE: list[dict] = [
    {"role": "system", "content": "You are a persistent personal-assistant Router."},
    {
        "role": "user",
        "content": "What is the final date of the weekly project meeting with my colleague Alex Smith?",
    },
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {
                    "name": "search_events",
                    "arguments": {"query": "weekly project meeting", "limit": 5},
                },
            }
        ],
    },
    {
        "role": "tool",
        "tool_call_id": "c1",
        "content": '[{"id": "evt_0003", "start_ts": "2026-10-21T10:00"}]',
    },
    {
        "role": "assistant",
        "content": '{"decision": "self", "answer": "2026-10-21", "evidence": [{"id": "evt_0003"}]}',
    },
    {
        "role": "user",
        "content": "[New message] Alex Smith: Move tomorrow's meeting to 16:00",
    },
    {"role": "assistant", "content": '{"decision": "self", "answer": null}'},
]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(
        description="Check chat-template prefix behavior for multi-turn RL"
    )
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default=None, help="Pinned model-repository commit")
    ap.add_argument(
        "--kwargs",
        default="{}",
        help="Template arguments, for example '{\"enable_thinking\": false}'",
    )
    ap.add_argument("--end-token", default="<|im_end|>")
    args = ap.parse_args(argv)

    tok = load_tokenizer(args.model, revision=args.revision)
    kwargs = json.loads(args.kwargs)
    tools = PersonalEnv.tool_specs(ROUTER_TOOLS)

    def render(messages, add_generation_prompt) -> str:
        text = tok.apply_chat_template(
            messages,
            tools=[*tools],
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )
        if not isinstance(text, str):
            raise TypeError("Single-conversation chat template must return text")
        return text

    def encode(text):
        return tok.encode(text, add_special_tokens=False)

    ok = True
    for name, msgs in (("one_user_turn", SAMPLE[:5]), ("two_user_turns", SAMPLE)):
        p, t, g = (
            prefix_violations(render, msgs),
            token_prefix_violations(render, encode, msgs),
            generation_prompt_violations(render, msgs),
        )
        print(
            f"[{name}] unstable text prefixes: {p or 'none'}; unstable token prefixes: {t or 'none'}; generation-prefix mismatches: {g or 'none'}"
        )
        ok &= not (p or t or g)
        try:
            full = render(msgs, False)
            for s, e in assistant_spans(render, msgs, args.end_token):
                print(f"    Trainable span {s}-{e}: {full[s:e]!r}")
        except TemplateError as err:
            print(f"    {err}")
    print(
        "\nResult: "
        + (
            "The template passed the sample prefix checks."
            if ok
            else "The template rewrites history. Follow docs/TEMPLATE.md for per-turn token preservation and compatible SFT windows."
        )
    )
