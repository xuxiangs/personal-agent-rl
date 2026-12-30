import asyncio

from pa_rl.harness.llm import AssistantTurn
from pa_rl.runtime.inference_bench import benchmark


def test_benchmark_records_failures_latency_and_completed_tokens():
    clients = []

    class Client:
        def __init__(self, spec):
            self.closed = False
            clients.append(self)

        def bind(self, seed, session):
            class Bound:
                async def achat(self, messages, tools=None):
                    await asyncio.sleep(0.001)
                    if seed == 1:
                        raise RuntimeError("fixture failure")
                    return AssistantTurn(
                        "reply",
                        usage={"prompt_tokens": 20, "completion_tokens": 5},
                        generation={"finish_reason": "stop", "queue_seconds": 0.0},
                    )

            return Bound()

        async def close(self):
            self.closed = True

    rows = [
        {
            "id": str(i),
            "messages": [{"role": "user", "content": "fixture"}],
            "tools": [],
        }
        for i in range(3)
    ]
    report = asyncio.run(
        benchmark(
            {"model": "fixture", "policy_version": "v1"}, rows, [1, 2], False, Client
        )
    )
    assert clients[0].closed
    for case in report["cases"]:
        assert (
            case["attempts"] == 3
            and case["completed"] == 2
            and len(case["errors"]) == 1
        )
        assert case["latency_p95"] >= case["latency_p50"] > 0
        assert case["completion_tokens_per_second"] == 10 / case["wall_seconds"]
