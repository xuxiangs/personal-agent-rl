import asyncio
import json
from types import SimpleNamespace

import pytest

from pa_rl.harness.async_llm import BoundAsyncLLM
from pa_rl.harness.llm import AssistantTurn
from pa_rl.runtime import tau2_collect


class Actor:
    def bind(self, seed, session_id):
        return BoundAsyncLLM(self, seed, session_id)

    async def achat(self, messages, tools=None, *, seed=None, session_id=None):
        generation = {
            "format": "token_turn_v1",
            "policy_version": "fixed-policy",
            "on_policy_eligible": True,
            "prompt_token_ids": [1, 2],
            "response_token_ids": [3, 4],
            "response_logprobs": [-0.4, -0.5],
            "response_loss_mask": [1, 1],
        }
        return AssistantTurn("response", [], {}, generation)


class Episode:
    def __init__(self, domain, task, actor, user, judge, seed, max_steps, timeout):
        self.actor, self.seed = actor, seed

    def run(self):
        generation = self.actor.chat(
            [{"role": "user", "content": "request"}]
        ).generation
        valid = self.seed != 44
        return {
            "reward": int(self.seed == 42) if valid else None,
            "eligible": valid,
            "turns": [generation],
            "termination_reason": "user_stop" if valid else "user_error",
        }


@pytest.fixture
def collection(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "source-manifest.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        tau2_collect, "configure_source", lambda source: {"revision": "fixed-source"}
    )
    monkeypatch.setattr(
        tau2_collect, "task_ids", lambda *args, **kwargs: ["public-task"]
    )
    config = {
        "source_root": str(source),
        "domain": "retail",
        "split": "train",
        "group_size": 4,
        "tasks_per_round": 1,
        "concurrency": 4,
        "max_steps": 100,
        "max_length": 8192,
        "seed": 42,
    }
    spec = {
        "backend": "vllm_tokens",
        "temperature": 1,
        "top_p": 1,
        "policy_version": "fixed-policy",
    }
    return config, spec, tmp_path / "output"


def test_public_collection_excludes_user_faults_from_advantages(collection):
    config, spec, output = collection
    summary = asyncio.run(
        tau2_collect.collect_public(
            config,
            spec,
            output,
            actor=Actor(),
            user=SimpleNamespace(),
            judge=SimpleNamespace(),
            episode_factory=Episode,
        )
    )
    rows = [
        json.loads(line)
        for line in (output / "rollouts.jsonl").read_text().splitlines()
    ]
    assert summary["attempts"] == 4 and summary["invalid"] == 1
    assert summary["reward_groups"]["mixed"] == 1
    assert summary["valid_episodes"] == 3
    assert summary["task_success_rate"] == pytest.approx(1 / 3)
    assert summary["end_to_end_success_rate"] == 0.25
    assert len(rows) == 3 and {row["seed"] for row in rows} == {42, 43, 45}
    assert sum(row["advantage"] for row in rows) == pytest.approx(0)
    assert rows[0]["advantage"] == pytest.approx(2**0.5)
    assert all(row["policy_version"] == "fixed-policy" for row in rows)
    from pa_rl.training.grpo import load_rollouts

    path = output / "rollouts.jsonl"
    assert len(load_rollouts(path, "fixed-policy", 8192)[0]) == 3
    path.write_bytes(path.read_bytes().replace(b'"reward": 1', b'"reward": 0'))
    with pytest.raises(ValueError, match="differ from the completed collection"):
        load_rollouts(path, "fixed-policy", 8192)
    (output / "summary.json").unlink()
    with pytest.raises(ValueError, match="completed collection summary"):
        load_rollouts(path, "fixed-policy", 8192)


def test_training_resampling_reuses_only_verified_failures(collection, monkeypatch):
    config, spec, out = collection
    tasks = ["rescued", "hard", "easy", "fault", "mixed"]
    monkeypatch.setattr(tau2_collect, "task_ids", lambda *a, **kw: tasks)
    config = {**config, "tasks_per_round": len(tasks)}
    calls = []

    class Group(Episode):
        def __init__(self, domain, task, *args):
            super().__init__(domain, task, *args)
            self.task = task

        def run(self):
            calls.append((self.task, self.seed))
            row = super().run()
            valid = self.task != "fault" or self.seed != 44
            win = (
                self.task == "easy"
                or (self.task == "rescued" and self.seed == 46)
                or (self.task == "mixed" and self.seed == 43)
            )
            return {**row, "eligible": valid, "reward": int(win) if valid else None}

    def collect(target, settings=config, **kw):
        return asyncio.run(
            tau2_collect.collect_public(
                settings,
                spec,
                target,
                actor=Actor(),
                user=SimpleNamespace(),
                judge=SimpleNamespace(),
                episode_factory=Group,
                **kw,
            )
        )

    result = collect(out, extra_per_failure=2)
    assert result["attempts"] == 23 and result["invalid"] == 1
    assert result["resampling"]["extra_by_task"] == {"rescued": 1, "hard": 2}
    assert result["reward_groups"]["mixed"] == 2
    assert result["trainable_episodes"] == 9
    assert not any(t == "fault" and seed >= 46 for t, seed in calls)
    tasks.remove("fault")
    initial = out.parent / "initial"
    collect(initial)
    calls.clear()
    target = out.parent / "extended"
    ext = collect(target, extra_per_failure=2, extend_from=initial)
    assert sorted(calls) == [("hard", 46), ("hard", 47), ("rescued", 46)]
    assert ext["resampling"]["reused_attempts"] == 16
    assert ext["resampling"]["new_attempts"] == 3
    assert ext["trainable_episodes"] == 9
    records = [
        json.loads(line)
        for line in (target / "rollouts.jsonl").read_text().splitlines()
    ]
    rescued = [r for r in records if r["task_id"] == "rescued"]
    assert [r["seed"] for r in rescued] == list(range(42, 47))
    assert [r["advantage"] for r in rescued] == pytest.approx([-0.5] * 4 + [2])
    calls.clear()
    with pytest.raises(ValueError, match="training rollouts"):
        collect(out.parent / "bad-eval", kind="eval", extra_per_failure=1)
    with pytest.raises(ValueError, match="identity"):
        collect(
            out.parent / "wrong-seed",
            {**config, "seed": 99},
            extra_per_failure=1,
            extend_from=initial,
        )
    with (initial / "episodes.jsonl").open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="hash"):
        collect(out.parent / "bad-input", extra_per_failure=1, extend_from=initial)
    assert not calls


def test_public_collection_rejects_wrong_policy_before_learning(collection):
    config, spec, output = collection
    with pytest.raises(ValueError, match="exported policy"):
        asyncio.run(
            tau2_collect.collect_public(
                config,
                {**spec, "policy_version": "wrong"},
                output,
                actor=Actor(),
                user=SimpleNamespace(),
                judge=SimpleNamespace(),
                episode_factory=Episode,
            )
        )
    assert (output / "FAILED").is_file()
    assert not (output / "summary.json").exists()


def test_public_collection_refuses_partial_overlength_trajectory(collection):
    config, spec, output = collection
    with pytest.raises(ValueError, match="refuse partial trajectory"):
        asyncio.run(
            tau2_collect.collect_public(
                {**config, "max_length": 3},
                spec,
                output,
                actor=Actor(),
                user=SimpleNamespace(),
                judge=SimpleNamespace(),
                episode_factory=Episode,
            )
        )
    assert (output / "FAILED").is_file()


def test_public_evaluation_emits_no_training_rows(collection):
    config, spec, output = collection
    result = asyncio.run(
        tau2_collect.collect_public(
            {**config, "split": "validation"},
            spec,
            output,
            actor=Actor(),
            user=SimpleNamespace(),
            judge=SimpleNamespace(),
            episode_factory=Episode,
            kind="eval",
        )
    )
    assert result["kind"] == "eval" and result["attempts"] == 1
    assert result["trainable_episodes"] == 0
    assert (output / "rollouts.jsonl").read_text(encoding="utf-8") == ""


def test_provider_outage_produces_no_policy_score(collection):
    config, spec, output = collection

    class FailedEpisode(Episode):
        def run(self):
            raise RuntimeError("User simulator unavailable")

    result = asyncio.run(
        tau2_collect.collect_public(
            config,
            spec,
            output,
            actor=Actor(),
            user=object(),
            judge=object(),
            episode_factory=FailedEpisode,
            kind="eval",
        )
    )
    assert result["status"] == "invalid"
    assert result["valid_episodes"] == 0
    assert result["task_success_rate"] is None
    assert result["end_to_end_success_rate"] == 0


@pytest.mark.parametrize(
    "rewards,category",
    [
        ([0, 0, 0, 0], "all_failure"),
        ([1, 1, 1, 1], "all_success"),
        ([None, 1, None, None], "insufficient_valid"),
        ([0.5] * 4, "flat_other"),
    ],
)
def test_degenerate_group_breakdown(collection, rewards, category):
    config, spec, output = collection

    class GradedEpisode(Episode):
        def run(self):
            reward = rewards[self.seed - 42]
            return {**super().run(), "eligible": reward is not None, "reward": reward}

    result = asyncio.run(
        tau2_collect.collect_public(
            config,
            spec,
            output,
            actor=Actor(),
            user=object(),
            judge=object(),
            episode_factory=GradedEpisode,
        )
    )
    assert result["reward_groups"][category] == 1
    assert result["degenerate_groups"] == sum(result["reward_groups"].values()) == 1
    assert result["trainable_episodes"] == 0


def test_public_split_refuses_test_training_and_overlap(tmp_path):
    from pa_rl.data.tau2 import REVISION, task_ids

    with pytest.raises(ValueError, match="training split"):
        task_ids(tmp_path, "retail", "test", training=True)
    manifest = {
        "revision": REVISION,
        "splits": {"retail": {"train": ["a"], "validation": ["a"], "test": ["b"]}},
    }
    (tmp_path / "source-manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="splits overlap"):
        task_ids(tmp_path, "retail", "train", training=True)
