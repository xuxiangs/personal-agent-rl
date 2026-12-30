import asyncio
import math
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from pa_rl.harness.llm import AssistantTurn
from pa_rl.training.logprob_alignment import (
    alignment_stats,
    collect_samples,
    response_logprobs,
)


def test_alignment_stats_report_token_sequence_and_ratio_gaps():
    stats = alignment_stats([[-1.0, -2.0], [-0.5]], [[-1.1, -2.0], [-0.2]], clip=0.2)
    assert stats["tokens"] == 3 and stats["sequences"] == 2
    assert stats["mean_signed_diff"] == pytest.approx((0.1 + 0.0 - 0.3) / 3)
    assert stats["max_abs_diff"] == pytest.approx(0.3)
    assert stats["sequence_abs_sum_diff_max"] == pytest.approx(0.3)
    assert stats["ratio_outside_clip_fraction"] == pytest.approx(1 / 3)
    expected_k3 = sum(math.exp(d) - 1 - d for d in (0.1, 0.0, -0.3)) / 3
    assert stats["k3_kl_mean"] == pytest.approx(expected_k3)
    with pytest.raises(ValueError, match="align"):
        alignment_stats([[-1.0]], [[-1.0, -2.0]])


def test_response_logprobs_score_each_sampled_token_from_its_prefix():
    torch = pytest.importorskip("torch")

    class Model:
        def __call__(self, input_ids, use_cache, logits_to_keep):
            assert use_cache is False
            logits = torch.nn.functional.one_hot(input_ids, 5).float() * 3
            return SimpleNamespace(logits=logits[:, -logits_to_keep:])

    observed = response_logprobs(
        Model(), [1, 2], [2, 4], torch.device("cpu"), nullcontext
    )
    table = torch.log_softmax(torch.eye(5) * 3, dim=-1)
    assert observed == pytest.approx([table[2, 2].item(), table[2, 4].item()])


def test_collect_samples_keeps_input_order_and_sampled_tokens():
    class Client:
        def __init__(self, spec):
            self.closed = False

        def bind(self, seed, session):
            class Bound:
                async def achat(self, messages, tools=None):
                    await asyncio.sleep(0.001 * (3 - seed))
                    return AssistantTurn(
                        "reply",
                        generation={
                            "policy_version": "v1",
                            "prompt_token_ids": [seed],
                            "response_token_ids": [seed, 7],
                            "response_logprobs": [-0.1, -0.2],
                            "finish_reason": "stop",
                            "sampling": {"temperature": 1.0},
                        },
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
    spec = {"backend": "vllm_tokens", "model": "fixture", "max_inflight": 3}
    samples = asyncio.run(collect_samples(spec, rows, Client))
    assert [s["id"] for s in samples] == ["0", "1", "2"]
    assert samples[2]["prompt_token_ids"] == [2] and samples[2][
        "response_logprobs"
    ] == [-0.1, -0.2]
    with pytest.raises(ValueError, match="temperature 1"):
        asyncio.run(collect_samples({**spec, "temperature": 0.7}, rows, Client))
