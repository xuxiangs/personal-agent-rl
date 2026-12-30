from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

from ..harness.template import parse_xml_tool_calls


def turn_cases(rows):
    for row in rows:
        for i, message in enumerate(row["messages"]):
            if message["role"] == "assistant" and i > 0:
                yield {
                    "id": f"{row['id']}#{i}",
                    "conversation": row["id"],
                    "source": row["source"]["dataset"],
                    "messages": row["messages"][:i],
                    "tools": row.get("tools") or [],
                    "reference": message,
                }


def normalize(value):
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {key: normalize(item) for key, item in value.items()}
    if isinstance(value, list):
        return [normalize(item) for item in value]
    return value


def canonical_calls(calls):
    return sorted(
        json.dumps([name, normalize(args)], sort_keys=True, ensure_ascii=False)
        for name, args in calls
    )


def reference_calls(message, tools):
    blocks = []
    for call in message.get("tool_calls") or []:
        function = call["function"]
        args = function["arguments"]
        args = json.loads(args) if isinstance(args, str) else args
        params = "".join(
            f"<parameter={key}>\n{value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)}\n</parameter>\n"
            for key, value in args.items()
        )
        blocks.append(
            f"<tool_call>\n<function={function['name']}>\n{params}</function>\n</tool_call>"
        )
    if not blocks:
        return []
    _, calls = parse_xml_tool_calls("\n".join(blocks), tools)
    if len(calls) != len(blocks):
        raise ValueError(
            "Reference tool call cannot be expressed in the serving tool-call format"
        )
    return [(call.name, json.loads(call.arguments)) for call in calls]


def score_turn(case, turn):
    reference = reference_calls(case["reference"], case["tools"])
    generation = turn.generation or {}
    predicted = [(call.name, json.loads(call.arguments)) for call in turn.tool_calls]
    reference_kind = "tool_call" if reference else "text"
    predicted_kind = (
        "malformed"
        if generation.get("parse_error")
        else ("tool_call" if predicted else "text")
    )
    result = {
        "reference_kind": reference_kind,
        "predicted_kind": predicted_kind,
        "decision_match": reference_kind == predicted_kind,
        "completion_tokens": turn.usage.get("completion_tokens", 0),
        "finish_reason": generation.get("finish_reason"),
    }
    if reference:
        result["name_match"] = sorted(name for name, _ in reference) == sorted(
            name for name, _ in predicted
        )
        result["exact_match"] = canonical_calls(reference) == canonical_calls(predicted)
        result["reference_calls"] = [[name, args] for name, args in reference]
    result["predicted_calls"] = [[name, args] for name, args in predicted]
    if predicted_kind != "tool_call":
        result["predicted_text"] = (turn.content or "")[:2000]
    return result


def summarize(records):
    groups = defaultdict(list)
    for record in records:
        groups["all"].append(record)
        groups[record["source"]].append(record)
    summary = {}
    for name, items in sorted(groups.items()):
        scored = [r for r in items if "error" not in r]
        tool = [r for r in scored if r["reference_kind"] == "tool_call"]
        text = [r for r in scored if r["reference_kind"] == "text"]

        def rate(rows, key):
            return sum(bool(r[key]) for r in rows) / len(rows) if rows else None

        summary[name] = {
            "turns": len(items),
            "errors": len(items) - len(scored),
            "decision_accuracy": rate(scored, "decision_match"),
            "tool_turns": len(tool),
            "tool_decision_recall": rate(tool, "decision_match"),
            "tool_name_accuracy": rate(tool, "name_match"),
            "tool_exact_accuracy": rate(tool, "exact_match"),
            "text_turns": len(text),
            "text_decision_recall": rate(text, "decision_match"),
            "malformed_rate": sum(r["predicted_kind"] == "malformed" for r in scored)
            / len(scored)
            if scored
            else None,
            "length_finish_rate": sum(r["finish_reason"] == "length" for r in scored)
            / len(scored)
            if scored
            else None,
            "mean_completion_tokens": sum(r["completion_tokens"] for r in scored)
            / len(scored)
            if scored
            else None,
        }
    return summary


async def evaluate(spec, cases, concurrency, out: Path, client_factory=None):
    from ..harness.async_llm import AsyncOpenAICompatLLM
    from ..runtime.concurrency import bounded_map

    client = (client_factory or AsyncOpenAICompatLLM)(
        {**spec, "max_inflight": concurrency}
    )

    async def request(item):
        i, case = item
        turn = await client.bind(i, case["conversation"]).achat(
            case["messages"], case["tools"]
        )
        return score_turn(case, turn)

    records = []
    started = time.perf_counter()
    try:
        with out.open("x", encoding="utf-8") as stream:
            async for result in bounded_map(
                request, list(enumerate(cases)), concurrency
            ):
                case = cases[result.index]
                record = {
                    "id": case["id"],
                    "source": case["source"],
                    **(result.value or {"error": result.error}),
                }
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                records.append(record)
    finally:
        await client.close()
    return {
        "policy_version": spec.get("policy_version"),
        "model": spec["model"],
        "sampling": {
            "temperature": spec["temperature"],
            "top_p": spec["top_p"],
            "max_tokens": spec["max_tokens"],
        },
        "concurrency": concurrency,
        "wall_seconds": time.perf_counter() - started,
        "scope": "teacher-forced next assistant turn on published held-out conversations; no tool execution",
        "summary": summarize(records),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Score next-turn tool decisions and calls against published held-out conversations."
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--router-spec", type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--conversations", type=int)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--concurrency", type=int, default=16)
    args = parser.parse_args(argv)
    summary_path = args.out.with_suffix(".summary.json")
    if args.out.exists() or summary_path.exists():
        raise FileExistsError(args.out)
    if (
        args.max_tokens < 1
        or args.concurrency < 1
        or (args.conversations is not None and args.conversations < 1)
    ):
        raise ValueError("Use positive token, concurrency and conversation limits")
    spec = deepcopy(json.loads(args.config.read_text(encoding="utf-8"))["router"])
    if args.router_spec:
        spec = json.loads(args.router_spec.read_text(encoding="utf-8"))
    spec.update({"temperature": 0.0, "top_p": 1.0, "max_tokens": args.max_tokens})
    rows = []
    with args.data.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
            if args.conversations is not None and len(rows) >= args.conversations:
                break
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = asyncio.run(
        evaluate(spec, list(turn_cases(rows)), args.concurrency, args.out)
    )
    report.update({"data": str(args.data), "conversations": len(rows)})
    summary_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
