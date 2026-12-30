from __future__ import annotations

import argparse
import asyncio
import json
import time
from contextlib import aclosing
from copy import deepcopy
from pathlib import Path

from ..eval.metrics import percentile
from ..harness.async_llm import AsyncOpenAICompatLLM, FrozenPolicyError
from .concurrency import bounded_map


async def benchmark(
    spec, rows, concurrency_values, warmup=True, client_factory=AsyncOpenAICompatLLM
):
    if (
        not rows
        or not concurrency_values
        or any(type(n) is not int or n < 1 for n in concurrency_values)
    ):
        raise ValueError(
            "At least one input and positive concurrency values are required"
        )
    spec = {**spec, "max_inflight": max(concurrency_values)}
    client = client_factory(spec)
    results = []

    async def request(item):
        i, row = item
        start = time.perf_counter()
        turn = await client.bind(i, f"benchmark-{i}").achat(
            row["messages"][:2], row.get("tools")
        )
        return {
            "id": row["id"],
            "latency_seconds": time.perf_counter() - start,
            "usage": turn.usage,
            "finish_reason": turn.generation.get("finish_reason"),
            "queue_seconds": turn.generation.get("queue_seconds", 0),
        }

    try:
        for concurrency in concurrency_values:
            if warmup:
                async with aclosing(
                    bounded_map(request, list(enumerate(rows)), concurrency)
                ) as warmups:
                    async for result in warmups:
                        if result.error:
                            raise RuntimeError(f"Warmup failed: {result.error}")
            started = time.perf_counter()
            attempts = [
                result
                async for result in bounded_map(
                    request, list(enumerate(rows)), concurrency
                )
            ]
            if any(
                r.error and r.error["type"] == "FrozenPolicyError" for r in attempts
            ):
                raise FrozenPolicyError("Benchmark observed a policy identity change")
            elapsed = time.perf_counter() - started
            completed = [r.value for r in attempts if not r.error]
            latencies = [r["latency_seconds"] for r in completed]
            results.append(
                {
                    "concurrency": concurrency,
                    "attempts": len(attempts),
                    "completed": len(completed),
                    "wall_seconds": elapsed,
                    "requests_per_second": len(completed) / elapsed,
                    "completion_tokens_per_second": sum(
                        r["usage"].get("completion_tokens", 0) for r in completed
                    )
                    / elapsed,
                    "latency_p50": percentile(latencies, 0.5),
                    "latency_p95": percentile(latencies, 0.95),
                    "errors": [
                        {"index": r.index, **r.error} for r in attempts if r.error
                    ],
                    "requests": completed,
                }
            )
    finally:
        await client.close()
    return {
        "policy_version": spec.get("policy_version"),
        "model": spec["model"],
        "max_tokens": spec.get("max_tokens"),
        "warmup_all_inputs_per_case": warmup,
        "scope": "single-generation inference throughput; tool execution is measured separately",
        "cases": results,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Measure inference concurrency on published conversation prefixes."
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--router-spec", type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument(
        "--cold",
        action="store_true",
        help="Skip client warmup; existing server caches remain active",
    )
    args = parser.parse_args(argv)
    if args.out.exists() or args.requests < 1 or args.max_tokens < 1:
        raise ValueError("Use a fresh output path and positive request/token limits")
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    spec = deepcopy(cfg["router"])
    if args.router_spec:
        spec = json.loads(args.router_spec.read_text(encoding="utf-8"))
    spec["max_tokens"] = args.max_tokens
    rows = []
    with args.data.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
            if len(rows) >= args.requests:
                break
    report = asyncio.run(benchmark(spec, rows, args.concurrency, not args.cold))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "cases": [
                    {k: v for k, v in c.items() if k != "requests"}
                    for c in report["cases"]
                ]
            },
            indent=2,
        )
    )
