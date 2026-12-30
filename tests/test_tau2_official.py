import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from pa_rl.data.tau2 import task_ids
from pa_rl.env.tau2 import JUDGE, Tau2Episode, configure_source, judge_dispatch, module
from pa_rl.harness.llm import AssistantTurn, ToolCall


@pytest.fixture(scope="module")
def official_source():
    value = os.environ.get("PA_RL_TAU2_SOURCE")
    if not value:
        pytest.skip("Pinned public tau2 runtime and source required")
    source = Path(value)
    configure_source(source)
    return source


class ScriptedUser:
    def __init__(self):
        self.spec = {"model": "scripted-acceptance-user"}
        self.calls = 0

    def generate(self, messages, tools=None):
        self.calls += 1
        return {
            "message": {
                "content": "Please complete my requested change."
                if self.calls == 1
                else "###STOP###"
            },
            "usage": {"prompt_tokens": 0, "completion_tokens": 0},
        }


class ScriptedActor:
    def __init__(self, actions):
        self.actions = iter(actions)

    def chat(self, messages, tools=None):
        action = next(self.actions, None)
        calls = (
            [ToolCall("call", action.name, json.dumps(action.arguments))]
            if action
            else []
        )
        return AssistantTurn(
            None if calls else "Your request is complete.",
            calls,
            {},
            {"format": "scripted_acceptance_only"},
        )


class ScriptedJudge:
    def __init__(self, assertions, passed=True):
        self.spec = {"model": "scripted-acceptance-judge"}
        self.assertions, self.passed = assertions, passed

    def generate(self, messages, tools=None):
        return {
            "message": {
                "content": json.dumps(
                    {
                        "results": [
                            {
                                "expectedOutcome": text,
                                "metExpectation": self.passed,
                                "reasoning": "Scripted acceptance condition",
                            }
                            for text in self.assertions
                        ]
                    }
                )
            }
        }


def public_task(source):
    allowed = set(task_ids(source, "retail", "train", training=True))
    tasks = module("registry").registry.get_tasks_loader("retail")("train")
    return next(
        task
        for task in tasks
        if task.id in allowed
        and task.evaluation_criteria.actions
        and task.evaluation_criteria.nl_assertions
    )


@pytest.mark.parametrize("passed", [False, True])
def test_official_reward_requires_database_and_assertions(official_source, passed):
    task = public_task(official_source)
    actor = ScriptedActor(task.evaluation_criteria.actions)
    judge = ScriptedJudge(task.evaluation_criteria.nl_assertions, passed)
    episode = Tau2Episode("retail", task.id, actor, ScriptedUser(), judge, seed=42)
    record = episode.run()
    assert record["eligible"]
    assert record["official_reward"]["reward_breakdown"]["DB"] == 1
    assert record["reward"] == int(passed)


def test_shared_first_user_message_preserves_live_followups(official_source):
    from pa_rl.runtime.tau2_collect import MatchedUser

    class TrackingUser:
        def __init__(self, name):
            self.spec = {"model": "scripted"}
            self.name = name
            self.calls = []

        def generate(self, messages, tools):
            self.calls.append(messages)
            return {
                "message": {
                    "content": "###STOP###"
                    if any(self.name in (m.get("content") or "") for m in messages)
                    else "Please look up my order."
                },
                "usage": {"prompt_tokens": 0, "completion_tokens": 0},
            }

    class Actor:
        def __init__(self, name):
            self.name = name
            self.prompts = []

        def chat(self, messages, tools=None):
            self.prompts.append(messages)
            return AssistantTurn(
                self.name, [], {}, {"format": "scripted_acceptance_only"}
            )

    task = public_task(official_source)
    cache = {}
    prompts = []
    for capture, name in [(True, "Response Alpha"), (False, "Response Beta")]:
        user = TrackingUser(name)
        actor = Actor(name)
        episode = Tau2Episode(
            "retail",
            task.id,
            actor,
            MatchedUser(user, cache, (task.id, 42), capture),
            ScriptedJudge(task.evaluation_criteria.nl_assertions),
            seed=42,
            max_steps=8,
        )
        result = episode.run()
        assert result["termination_reason"] == "user_stop"
        assert len(actor.prompts) == 1 and len(user.calls) == 1 + int(capture)
        assert any(name in (msg.get("content") or "") for msg in user.calls[-1])
        prompts.append(actor.prompts[0])
    assert prompts[0] == prompts[1]


def test_official_reward_rejects_missing_database_actions(official_source):
    task = public_task(official_source)
    episode = Tau2Episode(
        "retail",
        task.id,
        ScriptedActor([]),
        ScriptedUser(),
        ScriptedJudge(task.evaluation_criteria.nl_assertions),
        seed=42,
    )
    assert episode.run()["reward"] == 0


def test_official_episode_state_is_isolated(official_source):
    task = public_task(official_source)
    judge = ScriptedJudge(task.evaluation_criteria.nl_assertions)
    first = Tau2Episode(
        "retail",
        task.id,
        ScriptedActor(task.evaluation_criteria.actions),
        ScriptedUser(),
        judge,
        seed=42,
    )
    second = Tau2Episode(
        "retail", task.id, ScriptedActor([]), ScriptedUser(), judge, seed=42
    )
    before = second.environment.tools.db.model_dump_json()
    first.run()
    assert second.environment.tools.db.model_dump_json() == before
    assert first.environment.tools.db is not second.environment.tools.db


@pytest.mark.parametrize(
    "results",
    [
        [],
        [
            {
                "expectedOutcome": "required",
                "metExpectation": "false",
                "reasoning": "test",
            }
        ],
        [{"expectedOutcome": "wrong", "metExpectation": True, "reasoning": "test"}],
    ],
)
def test_judge_rejects_missing_or_malformed_assertions(official_source, results):
    judge = SimpleNamespace(
        generate=lambda messages: {
            "message": {"content": json.dumps({"results": results})}
        }
    )
    token = JUDGE.set((judge, ["required"]))
    try:
        with pytest.raises(ValueError, match="Judge must"):
            judge_dispatch(messages=[])
    finally:
        JUDGE.reset(token)
