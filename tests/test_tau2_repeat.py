import asyncio
import json

import pytest

from pa_rl.harness.async_llm import BoundAsyncLLM
from pa_rl.harness.llm import AssistantTurn
from pa_rl.runtime import tau2_collect
from pa_rl.runtime import tau2_repeat as repeat


@pytest.fixture
def paired(tmp_path, monkeypatch):
    (tmp_path / "source-manifest.json").write_text("{}", encoding="utf-8")
    tasks = [str(i) for i in range(15)]
    monkeypatch.setattr(
        tau2_collect, "configure_source", lambda root: {"revision": repeat.REVISION}
    )
    for mod in (tau2_collect, repeat):
        monkeypatch.setattr(mod, "task_ids", lambda *a, **kw: tasks)
    config = {
        "source_root": str(tmp_path),
        "domain": "retail",
        "split": "validation",
        "group_size": 1,
        "tasks_per_round": 15,
        "max_length": 16384,
        "max_response_tokens": 512,
        "max_steps": 100,
        "concurrency": 3,
    }
    specs = {
        name: {
            "backend": "vllm_tokens",
            "max_model_len": 16384,
            "max_tokens": 512,
            "policy_version": name,
            "temperature": 1,
            "top_p": 1,
        }
        for name in repeat.POLICIES
    }
    return config, specs, tmp_path / "run"


class Actor:
    def bind(self, seed, session_id):
        return BoundAsyncLLM(self, seed, session_id)

    async def achat(self, *args, **kwargs):
        return AssistantTurn("Done", [], {}, {"response_token_ids": [1, 2]})


class Episode:
    def __init__(self, domain, task, actor, user, judge, seed, *args):
        self.seed, self.task, self.actor, self.policy = seed, task, actor, user

    def run(self):
        if self.task == "14" and self.seed == 105 and self.policy == "sft":
            raise RuntimeError("Scripted provider failure")
        turn = self.actor.chat([{"role": "user", "content": "Test"}]).generation
        turn["policy_version"] = self.policy
        success = self.policy == "grpo" or self.seed == 101
        return {
            "eligible": True,
            "reward": int(success),
            "termination_reason": "user_stop",
            "turns": [turn],
            "official_reward": {
                "reward_breakdown": {"DB": int(success)},
                "nl_assertions": [{"met": True}],
            },
            "simulation": {
                "messages": [
                    {
                        "role": "assistant",
                        "tool_calls": [{"name": "get_order", "arguments": {"id": 1}}]
                        * 2,
                    },
                    {"role": "tool", "requestor": "assistant", "error": True},
                ]
            },
        }


async def simulated_collect(config, spec, output, kind, matched_openings=None):
    return await tau2_collect.collect_public(
        config,
        spec,
        output,
        actor=Actor(),
        user=spec["policy_version"],
        judge=object(),
        episode_factory=Episode,
        kind=kind,
        matched_openings=matched_openings,
    )


def test_paired_validation_trace_and_reliability(paired, monkeypatch):
    config, specs, out = paired
    monkeypatch.setattr(repeat, "collect_public", simulated_collect)
    plan = repeat.make_plan(config)
    assert plan["attempts"] == 150
    assert [j["policy"] for j in plan["schedule"][:4]] == ["sft", "grpo", "grpo", "sft"]
    result = asyncio.run(repeat.run(config, specs, out))
    assert repeat.replay(config, out, out.parent / "replay") == result
    assert result["status"] == "partial"
    assert result["paired_valid"] == 74
    assert result["first_difference"] == {"unavailable": 74}
    assert result["first_difference_in_outcome_flips"] == {"unavailable": 59}
    assert result["gains"] == 59 and result["losses"] == 0
    assert result["sft"]["tasks_by_success_count"]["1"] == 14
    assert result["incomplete_tasks"] == ["14"]
    assert result["paired_delta"] == pytest.approx(59 / 74)
    assert result["sft"]["average_pass_rate"] == 0.2
    assert result["sft"]["pass_at_5"] == 1 and result["sft"]["pass_power_5"] == 0
    assert result["sft"]["valid_success_rate"] == pytest.approx(15 / 74)
    assert result["grpo"]["pass_power_5"] == 1
    assert result["grpo"]["response_tokens_per_success"] == 2
    assert result["sft"]["response_tokens_per_success"] is None
    assert result["sft"]["outcomes"] == {"success": 15, "invalid": 1, "db": 59}
    assert result["sft"]["repeated_call_rate"] == 0.5
    assert result["sft"]["db_checks"] == 74
    assert result["sft"]["nl_assertion_success_rate"] == 1
    assert result["sft"]["per_task"]["14"][-1] is None
    leg = out / "sft-101"
    training = leg / "rollouts.jsonl"
    training.write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="conditions"):
        repeat.load_leg(leg, plan, config, "sft", 101)
    training.write_bytes(b"")
    first = repeat.read(leg / "diagnostics.json")["0"]
    assert first["repeated_calls"] == first["tool_errors"] == 1
    assert first["response_tokens"] == 2
    with pytest.raises(ValueError, match="conditions"):
        repeat.load_leg(leg, plan, config, "wrong", 101)
    trace = leg / "episodes.jsonl"
    saved = trace.read_bytes()
    trace.write_bytes(saved + saved)
    with pytest.raises(ValueError, match="trace hash"):
        repeat.load_leg(leg, plan, config, "sft", 101)
    summary = repeat.read(leg / "summary.json")
    summary["episodes_sha256"] = repeat.file_sha256(trace)
    (leg / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        repeat.load_leg(leg, plan, config, "sft", 101)
    assert all(not f.stat().st_size for f in out.glob("*/rollouts.jsonl"))


def test_shared_opening_across_repeated_schedule(paired, monkeypatch):
    config, specs, out = paired
    config["share_opening"] = True
    paid = []

    class User:
        def __init__(self, policy):
            self.spec = {"model": "same-simulator"}
            self.policy = policy

        def generate(self, messages, tools):
            paid.append((messages[0]["content"], self.policy))
            return {"message": {"content": self.policy}}

    class Trial:
        def __init__(self, domain, task, actor, user, judge, seed, steps, timeout):
            self.task, self.user, self.seed = task, user, seed

        def run(self):
            opening = self.user.generate([{"content": self.task}])["message"]["content"]
            followup = self.user.generate([{"content": "followup"}])["message"][
                "content"
            ]
            return {
                "eligible": True,
                "reward": 1,
                "termination_reason": "user_stop",
                "turns": [
                    {
                        "policy_version": followup,
                        "prompt_token_ids": [
                            int(self.task),
                            self.seed,
                            int(opening == "sft"),
                        ],
                        "response_token_ids": [int(followup == "sft")],
                    }
                ],
            }

    async def run_leg(config, spec, output, kind, matched_openings):
        return await tau2_collect.collect_public(
            config,
            spec,
            output,
            kind=kind,
            matched_openings=matched_openings,
            actor=Actor(),
            user=User(spec["policy_version"]),
            judge=object(),
            episode_factory=Trial,
        )

    monkeypatch.setattr(repeat, "collect_public", run_leg)
    result = asyncio.run(repeat.run(config, specs, out))
    assert result["paired_valid"] == 75 and result["share_opening"]
    assert result["first_difference"] == {"first_response": 75}
    assert len(paid) == 225
    assert [policy for msg, policy in paid if msg == "0"] == [
        "sft",
        "grpo",
        "sft",
        "grpo",
        "sft",
    ]
    assert sum(msg == "followup" for msg, policy in paid) == 150
    assert result == repeat.replay(config, out, out.parent / "checked")


def test_opening_reuse_matches_task_and_seed_and_keeps_later_turns_live():
    class User:
        def __init__(self):
            self.spec = {"model": "fixed"}
            self.calls = 0

        def generate(self, messages, tools):
            self.calls += 1
            return {"message": {"content": str(self.calls)}, "usage": {}}

    user = User()
    cache = {}
    first = tau2_collect.MatchedUser(user, cache, ("42", 101), True)
    second = tau2_collect.MatchedUser(user, cache, ("42", 101), False)
    req = [{"role": "system", "content": "Start"}]
    first.generate(req)["message"]["content"] = "mutated"
    assert first.generate(req)["message"]["content"] == "2"
    assert second.generate(req)["message"]["content"] == "1"
    assert second.generate(req)["message"]["content"] == "3"
    assert user.calls == 3
    with pytest.raises(tau2_collect.OpeningMismatch, match="unavailable"):
        tau2_collect.MatchedUser(user, cache, ("42", 102), False).generate(req)
    with pytest.raises(tau2_collect.OpeningMismatch, match="differ"):
        tau2_collect.MatchedUser(user, cache, ("42", 101), False).generate(
            req, [{"type": "function"}]
        )


def test_joint_evaluation_rejects_drift_even_if_both_policies_succeed(paired):
    config, _, _ = paired
    with pytest.raises(ValueError, match="share_opening"):
        repeat.make_plan({**config, "share_opening": 1})
    plan = repeat.make_plan({**config, "share_opening": True})
    assert plan["share_opening"]
    runs = {
        (p, s): {
            t: {
                "success": 1,
                "termination": "user_stop",
                "token_fingerprints": [["same", p]],
            }
            for t in plan["task_ids"]
        }
        for p in repeat.POLICIES
        for s in repeat.SEEDS
    }
    assert repeat.compare(plan, runs)["first_difference"] == {"first_response": 75}
    runs["sft", 101]["0"]["token_fingerprints"] = [["other", "sft"]]
    with pytest.raises(ValueError, match="prompts differ"):
        repeat.compare(plan, runs)


def test_first_difference_separates_prompt_drift_from_policy_changes():
    def trace(*pairs):
        return repeat.token_fingerprints(
            [{"prompt_token_ids": [p], "response_token_ids": [a]} for p, a in pairs]
        )

    a = trace((1, 2), (3, 4))
    assert repeat.first_difference(a, trace((6, 7))) == "first_prompt"
    assert repeat.first_difference(a, trace((1, 7))) == "first_response"
    assert repeat.first_difference(a, trace((1, 2), (6, 4))) == "later_prompt"
    assert repeat.first_difference(a, trace((1, 2), (3, 8))) == "later_response"
    assert repeat.first_difference(a, trace((1, 2))) == "turn_count"
    assert repeat.first_difference(a, a) == "identical_recorded_turns"
    assert repeat.first_difference(a, None) == "unavailable"


def test_missing_data_cannot_imply_failure_or_success():
    plan = {"seeds": list(repeat.SEEDS), "task_ids": ["a"]}
    runs = {
        (p, s): {"a": {"success": None, "termination": "fault"}}
        for p in repeat.POLICIES
        for s in repeat.SEEDS
    }
    result = repeat.compare(plan, runs)
    assert result["status"] == "invalid" and result["paired_delta"] is None
    assert result["sft"]["end_to_end_success_rate"] == 0
    assert all(
        result["sft"][key] is None
        for key in (
            "average_pass_rate",
            "pass_at_5",
            "pass_power_5",
            "valid_success_rate",
        )
    )
    runs.popitem()
    with pytest.raises(ValueError, match="grid"):
        repeat.compare(plan, runs)


def test_plan_rejects_unmatched_and_unreserved_inputs(paired):
    config, specs, out = paired
    with pytest.raises(ValueError, match="validation"):
        repeat.make_plan({**config, "split": "test"})
    with pytest.raises(ValueError, match="full reserved"):
        repeat.make_plan({**config, "tasks_per_round": 10})
    with pytest.raises(ValueError, match="distinct frozen"):
        asyncio.run(repeat.run(config, {**specs, "sft": specs["grpo"]}, out))
    specs["grpo"]["max_tokens"] = 32
    with pytest.raises(ValueError, match="matching sampling"):
        asyncio.run(repeat.run(config, specs, out))
    assert not out.exists()


def test_only_new_reservations_and_settlements_enter_costs():
    settled = {
        "status": "settled",
        "charged_cny": 0.25,
        "provenance": {"returned_model": "fixed"},
    }
    requests = {
        "before": settled,
        "new": settled,
        "unknown": {"status": "reserved", "reserved_cny": 0.1},
    }
    assert tau2_collect.request_costs(requests, {"before"}) == {
        "requests": 2,
        "settled_cny": 0.25,
        "reserved_cny": 0.1,
        "returned_models": {"fixed": 1},
    }
