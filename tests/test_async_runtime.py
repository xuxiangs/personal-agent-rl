import asyncio
import json
from types import SimpleNamespace
from typing import ClassVar

import pytest

from pa_rl.env.store import Store
from pa_rl.harness.llm import final_turn, tool_turn
from pa_rl.runtime.async_runner import (
    EpisodeJob,
    EpisodeRunner,
    collect,
    training_sample,
)
from pa_rl.runtime.concurrency import bounded_map
from pa_rl.runtime.vllm_server import build_command


def test_bounded_jobs_overlap_preserve_results_and_isolate_failure():
    async def check():
        active = peak = 0

        async def work(i):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            try:
                await asyncio.sleep(0.01)
                if i == 2:
                    raise ValueError("fixture failure")
                return i * 2
            finally:
                active -= 1

        results = [r async for r in bounded_map(work, range(7), 3)]
        assert peak == 3 and active == 0
        assert sorted(r.index for r in results) == list(range(7))
        assert next(r for r in results if r.index == 2).error["type"] == "ValueError"
        assert {r.index: r.value for r in results if not r.error} == {
            i: i * 2 for i in range(7) if i != 2
        }

    asyncio.run(check())


def test_async_episodes_keep_sqlite_on_worker_and_preserve_base(user, tmp_path):
    root, tasks = user
    task = next(t for t in tasks if t.kind == "reschedule")
    edits = list(task.check["expect"].items())

    class Policy:
        active = peak = 0

        async def achat(self, messages, tools=None):
            self.active += 1
            self.peak = max(self.peak, self.active)
            try:
                await asyncio.sleep(0.01)
                step = sum(m["role"] == "assistant" for m in messages)
                if step < len(edits):
                    eid, fields = edits[step]
                    return tool_turn("update_event", id=eid, **fields)
                return final_turn({"decision": "handle", "answer": "done"})
            finally:
                self.active -= 1

    async def check():
        policy = Policy()
        runner = EpisodeRunner(None, policy, 3)
        try:
            results = [
                r
                async for r in collect(
                    [EpisodeJob(root, task, i) for i in range(4)],
                    runner,
                    mode="all_cloud",
                    cfg=None,
                    concurrency=3,
                    workdir=tmp_path / "work",
                )
            ]
            assert all(r.error is None and r.value.success for r in results)
            assert policy.peak > 1
        finally:
            await runner.close()

    with Store(root) as store:
        before = store.dump()
    asyncio.run(check())
    with Store(root) as store:
        assert store.dump() == before
    assert not list((tmp_path / "work").iterdir())


def test_episode_cancellation_cancels_request_and_cleans_snapshot(user, tmp_path):
    root, tasks = user

    class Slow:
        cancelled = False

        async def achat(self, messages, tools=None):
            self.started.set()
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                self.cancelled = True
                raise

    async def check():
        model = Slow()
        model.started = asyncio.Event()
        runner = EpisodeRunner(model, None, 1, episode_timeout=10)
        try:
            task = asyncio.create_task(
                runner.run(EpisodeJob(root, tasks[0], 0), workdir=tmp_path / "work")
            )
            await asyncio.wait_for(model.started.wait(), 3)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert model.cancelled
        finally:
            await runner.close()

    asyncio.run(check())
    assert not list((tmp_path / "work").iterdir())


def test_episode_deadline_preserves_timeout_type(user, tmp_path):
    root, tasks = user

    class Slow:
        async def achat(self, messages, tools=None):
            await asyncio.sleep(10)

    async def check():
        runner = EpisodeRunner(Slow(), None, 1, episode_timeout=0.1)
        try:
            with pytest.raises(TimeoutError):
                await runner.run(
                    EpisodeJob(root, tasks[0], 0), workdir=tmp_path / "work"
                )
        finally:
            await runner.close()

    asyncio.run(check())
    assert not list((tmp_path / "work").iterdir())


def test_token_rollout_requires_one_policy_and_full_turn_coverage():
    episode = SimpleNamespace(
        task_id="task",
        seed=0,
        check_type="state",
        verifier_version="2",
        router_traj={
            "n_steps": 1,
            "messages": [],
            "tool_events": [],
            "generations": [
                {
                    "format": "token_turn_v1",
                    "policy_version": "v1",
                    "on_policy_eligible": True,
                }
            ],
        },
    )
    assert training_sample(episode, 1.0, 0.5, "v1")["sample_format"] == "token_turns_v1"
    with pytest.raises(ValueError, match="one frozen policy"):
        training_sample(episode, 1.0, 0.5, "v2")
    episode.router_traj["n_steps"] = 2
    with pytest.raises(ValueError, match="complete token turns"):
        training_sample(episode, 1.0, 0.5, "v1")


def test_policy_change_aborts_collection_and_cancels_other_jobs(user, tmp_path):
    from pa_rl.harness.async_llm import FrozenPolicyError
    from pa_rl.runtime.async_runner import run_collection

    root, _ = user

    class Client:
        policy_version = "frozen"
        backend = "vllm_tokens"
        spec: ClassVar[dict] = {}
        cancelled = 0

        def bind(self, seed, session_id):
            client = self

            class Bound:
                async def achat(self, messages, tools=None):
                    if seed == 0:
                        await asyncio.sleep(0.05)
                        raise FrozenPolicyError("server changed")
                    try:
                        await asyncio.sleep(20)
                    except asyncio.CancelledError:
                        client.cancelled += 1
                        raise

            return Bound()

    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")
    args = SimpleNamespace(
        config=config,
        router_spec=None,
        concurrency=2,
        group_size=4,
        seeds=1,
        limit=1,
        kind="rollout",
        mode="router",
        data=root.parent,
        out=tmp_path / "rollouts.jsonl",
        seed=0,
        workdir=tmp_path / "work",
    )
    client = Client()
    with pytest.raises(FrozenPolicyError, match="server changed"):
        asyncio.run(run_collection(args, router=client))
    assert client.cancelled >= 1
    assert not list((tmp_path / "work").iterdir())


def test_export_identity_is_verified_before_serving(tmp_path):
    from hashlib import sha256

    from pa_rl.runtime.vllm_server import read_export_manifest

    weight = tmp_path / "model.safetensors"
    weight.write_bytes(b"fixture")
    identity = {weight.name: sha256(weight.read_bytes()).hexdigest()}
    policy = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    (tmp_path / "export_manifest.json").write_text(
        json.dumps(
            {
                "served_model_name": "frozen",
                "identity_files": identity,
                "policy_version": policy,
            }
        ),
        encoding="utf-8",
    )
    assert read_export_manifest(tmp_path)["served_model_name"] == "frozen"
    weight.write_bytes(b"changed")
    with pytest.raises(ValueError, match="identity mismatch"):
        read_export_manifest(tmp_path)


def test_vllm_launch_profile_uses_explicit_policy_and_device_group():
    from pathlib import Path

    cfg = json.loads(
        Path("configs/inference/h800_vllm_1gpu.json").read_text(encoding="utf-8")
    )
    command = build_command(cfg, "python")
    assert "--enable-prefix-caching" in command and "--async-scheduling" in command
    assert command[command.index("--revision") + 1] == cfg["revision"]
    with pytest.raises(ValueError, match="TP"):
        build_command({**cfg, "gpu_ids": [0, 1]})


def test_vllm_launch_environment_exposes_runtime_tools():
    import os
    from pathlib import Path

    from pa_rl.runtime.vllm_server import launch_environment

    python = Path("runtime", "vllm", ".venv", "bin", "python")
    environment = launch_environment(
        [2, 3], {"PATH": "system-bin", "HF_HOME": "cache"}, python
    )
    assert environment["PATH"].split(os.pathsep) == [str(python.parent), "system-bin"]
    assert (
        environment["CUDA_VISIBLE_DEVICES"] == "2,3"
        and environment["HF_HOME"] == "cache"
    )
    assert launch_environment([0], {}, python)["PATH"] == str(python.parent)


@pytest.mark.parametrize("resolution,samples_count", [(0.001, 3), (2.0, 0)])
def test_rollout_collection_accounts_for_failed_requests(
    user, tmp_path, resolution, samples_count
):
    from pa_rl.runtime.async_runner import run_collection

    root, tasks = user
    first = tasks[0]

    class Client:
        policy_version = "frozen"
        backend = "vllm_tokens"
        spec: ClassVar[dict] = {}

        def bind(self, seed, session_id):
            class Bound:
                async def achat(self, messages, tools=None):
                    await asyncio.sleep(0.005)
                    if seed == 1:
                        raise RuntimeError("transport fixture")
                    turn = final_turn(
                        {
                            "decision": "self",
                            "answer": first.check.get("value")
                            if seed != 2
                            else "wrong",
                        }
                    )
                    turn.generation = {
                        "format": "token_turn_v1",
                        "policy_version": "frozen",
                        "on_policy_eligible": True,
                        "prompt_token_ids": [1],
                        "response_token_ids": [2],
                        "response_logprobs": [-1.0],
                        "response_loss_mask": [1],
                    }
                    return turn

            return Bound()

    config = tmp_path / "config.json"
    config.write_text(
        json.dumps({"advantage": {"reward_resolution": resolution}}), encoding="utf-8"
    )
    out = tmp_path / "rollouts.jsonl"
    args = SimpleNamespace(
        config=config,
        router_spec=None,
        concurrency=2,
        group_size=4,
        seeds=1,
        limit=1,
        kind="rollout",
        mode="router",
        data=root.parent,
        out=out,
        seed=0,
        workdir=tmp_path / "snapshots",
    )
    report = asyncio.run(run_collection(args, router=Client()))
    assert report["mode"] == args.mode
    assert report["attempts"] == 4 and report["completed_episodes"] == 3
    assert report["groups"] == 1 and report["training_samples"] == samples_count
    assert len(report["transport_failures"]) == 1
    samples = [
        json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()
    ]
    assert {row["seed"] for row in samples} == ({0, 2, 3} if samples_count else set())
    assert all(row["sample_format"] == "token_turns_v1" for row in samples)
    from pa_rl.training.grpo import load_rollouts

    assert len(load_rollouts(out, "frozen", 3)[0]) == samples_count
    out.with_suffix(".summary.json").unlink()
    with pytest.raises(ValueError, match="completed collection summary"):
        load_rollouts(out, "frozen", 3)


def test_routing_curve_recovers_older_async_summary_mode(tmp_path, capsys):
    from pa_rl.eval.routing_curve import main

    summaries = []
    for mode in ("router", "all_cloud"):
        path = tmp_path / f"{mode}.summary.json"
        path.write_text(
            json.dumps({"success_rate": 1, "cloud_call_rate": 0.5}), encoding="utf-8"
        )
        (tmp_path / f"{mode}.episodes.jsonl").write_text(
            json.dumps({"mode": mode}) + "\n", encoding="utf-8"
        )
        summaries.append(str(path))
    main(summaries)
    assert (
        "Minimum cloud-call rate at 95% of all-cloud success: 0.500"
        in capsys.readouterr().out
    )


@pytest.mark.parametrize(
    "spec",
    [
        {"backend": "chat"},
        {"backend": "vllm_tokens", "temperature": 0.5},
        {"backend": "vllm_tokens", "top_p": 0.9},
    ],
)
def test_rollout_preflight_rejects_before_client_or_episode(
    tmp_path, monkeypatch, spec
):
    from pa_rl.runtime import async_runner

    config = tmp_path / "config.json"
    config.write_text(
        json.dumps({"router": {"model": "fixture", **spec}}), encoding="utf-8"
    )
    args = SimpleNamespace(
        config=config,
        router_spec=None,
        concurrency=1,
        group_size=4,
        seeds=1,
        limit=1,
        kind="rollout",
        mode="router",
        data=tmp_path / "absent",
        out=tmp_path / "out.jsonl",
        seed=0,
        workdir=None,
    )
    monkeypatch.setattr(
        async_runner,
        "AsyncOpenAICompatLLM",
        lambda *a, **k: pytest.fail("client constructed"),
    )
    with pytest.raises(ValueError, match="Rollout requires"):
        asyncio.run(async_runner.run_collection(args))
    assert not args.out.exists()


def test_configured_local_export_is_checked_without_model_path_override(tmp_path):
    from pathlib import Path

    cfg = json.loads(
        Path("configs/inference/h800_vllm_1gpu.json").read_text(encoding="utf-8")
    )
    (tmp_path / "export_manifest.json").write_text(
        json.dumps({"identity_files": {"model.safetensors": "invalid"}}),
        encoding="utf-8",
    )
    (tmp_path / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="identity"):
        build_command({**cfg, "model": str(tmp_path), "served_model_name": "fixture"})


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"port": True}, "Invalid port"),
        ({"tensor_parallel_size": True}, "TP must match its visible GPU count"),
        ({"revision": "x" * 40}, "pinned revision"),
    ],
)
def test_vllm_rejects_invalid_launch_scalars(override, message):
    from pathlib import Path

    cfg = json.loads(
        Path("configs/inference/h800_vllm_1gpu.json").read_text(encoding="utf-8")
    )
    with pytest.raises(ValueError, match=message):
        build_command({**cfg, **override})


@pytest.mark.parametrize("case", ["stale_policy", "extra_file", "failed_export"])
def test_export_rejects_identity_drift(tmp_path, case):
    from hashlib import sha256

    from pa_rl.runtime.vllm_server import read_export_manifest

    weight = tmp_path / "model.safetensors"
    weight.write_bytes(b"fixture")
    identity = {weight.name: sha256(weight.read_bytes()).hexdigest()}
    policy = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    if case == "stale_policy":
        policy = "stale"
    elif case == "extra_file":
        (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    else:
        (tmp_path / "FAILED").write_text("incomplete", encoding="utf-8")
    (tmp_path / "export_manifest.json").write_text(
        json.dumps(
            {
                "served_model_name": "frozen",
                "identity_files": identity,
                "policy_version": policy,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="identity|Incomplete"):
        read_export_manifest(tmp_path)


def test_async_evaluation_flushes_each_record(tmp_path, monkeypatch):
    from pa_rl.runtime import async_runner

    output, config = tmp_path / "episodes.jsonl", tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        async_runner, "iter_tasks", lambda *a: [(tmp_path, None), (tmp_path, None)]
    )
    monkeypatch.setattr(async_runner, "summarize", lambda *a: {})
    args = SimpleNamespace(
        config=config,
        router_spec=None,
        concurrency=1,
        group_size=4,
        seeds=1,
        limit=0,
        kind="eval",
        mode="router",
        data=tmp_path,
        out=output,
        seed=0,
        workdir=None,
    )

    async def records(*a, **kw):
        yield SimpleNamespace(
            index=0,
            error=None,
            value=SimpleNamespace(to_record=lambda **kw: {"success": True}),
        )
        assert output.read_text(encoding="utf-8").strip() == '{"success": true}'
        yield SimpleNamespace(
            index=1,
            error=None,
            value=SimpleNamespace(to_record=lambda **kw: {"success": True}),
        )

    monkeypatch.setattr(async_runner, "collect", records)
    asyncio.run(async_runner.run_collection(args, router=object()))
