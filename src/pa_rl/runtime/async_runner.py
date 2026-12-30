from __future__ import annotations

import argparse
import asyncio
import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing
from dataclasses import asdict, dataclass
from pathlib import Path

from ..config import iter_tasks, load_config, pipeline_config, reward_config
from ..env.tasks import Task
from ..episode import MODES, EpisodeResult, run_episode
from ..eval.metrics import summarize
from ..harness.async_llm import AsyncOpenAICompatLLM, FrozenPolicyError
from ..rl.grpo import AdvantageConfig, group_advantages, is_degenerate
from ..rl.reward import compute_reward
from .concurrency import bounded_map


class ModelBridge:
    def __init__(self, client, loop):
        self.client, self.loop = client, loop
        self.pending = set()
        self.lock = threading.Lock()
        self.cancelled = False

    def chat(self, messages, tools=None):
        with self.lock:
            if self.cancelled:
                raise RuntimeError("Episode model bridge was cancelled")
            future = asyncio.run_coroutine_threadsafe(
                self.client.achat(messages, tools), self.loop
            )
            self.pending.add(future)
        try:
            return future.result()
        finally:
            with self.lock:
                self.pending.discard(future)

    def cancel(self):
        with self.lock:
            self.cancelled = True
            for future in self.pending:
                future.cancel()


@dataclass
class EpisodeJob:
    user_root: Path
    task: Task
    seed: int
    group: int = 0


class EpisodeRunner:
    def __init__(self, router, worker, concurrency=8, episode_timeout=600.0):
        if concurrency < 1 or episode_timeout <= 0:
            raise ValueError("Positive concurrency and episode_timeout are required")
        self.router, self.worker = router, worker
        self.executor = ThreadPoolExecutor(
            max_workers=concurrency, thread_name_prefix="agent-episode"
        )
        self.episode_timeout = episode_timeout

    async def run(self, job: EpisodeJob, mode="router", cfg=None, workdir=None):
        loop = asyncio.get_running_loop()
        session = f"{job.task.task_id}-{job.seed}-{uuid.uuid4().hex}"

        def bridge(client, role):
            if client is None:
                return None
            bound = (
                client.bind(job.seed, session + "-" + role)
                if hasattr(client, "bind")
                else client
            )
            return ModelBridge(bound, loop)

        router, worker = bridge(self.router, "router"), bridge(self.worker, "worker")
        future = loop.run_in_executor(
            self.executor,
            lambda: run_episode(
                job.task,
                job.user_root,
                mode,
                router_llm=router,
                worker_llm=worker,
                cfg=cfg,
                workdir=workdir,
                seed=job.seed,
            ),
        )
        try:
            async with asyncio.timeout(self.episode_timeout):
                return await asyncio.shield(future)
        except (asyncio.CancelledError, TimeoutError):
            for client in (router, worker):
                if client is not None:
                    client.cancel()
            try:
                await asyncio.shield(future)
            except (asyncio.CancelledError, Exception):
                pass
            raise

    async def close(self):
        await asyncio.to_thread(self.executor.shutdown, wait=True, cancel_futures=True)


def training_sample(episode, reward, advantage, policy_version):
    traj = episode.router_traj
    if traj is None or advantage is None:
        return None
    turns = traj.get("generations", [])
    if (
        not turns
        or len(turns) != traj["n_steps"]
        or any(
            turn.get("format") != "token_turn_v1"
            or turn.get("policy_version") != policy_version
            or not turn.get("on_policy_eligible")
            for turn in turns
        )
    ):
        raise ValueError(
            "Rollout training samples require complete token turns from one frozen policy"
        )
    return {
        "sample_format": "token_turns_v1",
        "task_id": episode.task_id,
        "seed": episode.seed,
        "policy_version": policy_version,
        "reward": reward,
        "advantage": advantage,
        "check_type": episode.check_type,
        "verifier_version": episode.verifier_version,
        "reward_version": getattr(episode, "reward_version", "legacy"),
        "messages": traj["messages"],
        "turns": turns,
        "tool_events": traj["tool_events"],
    }


async def collect(jobs, runner, *, mode, cfg, concurrency, workdir=None):
    async def execute(job):
        return await runner.run(job, mode, cfg, workdir)

    async with aclosing(bounded_map(execute, jobs, concurrency)) as results:
        async for result in results:
            yield result


async def run_collection(args, router=None, worker=None):
    cfg = load_config(args.config)
    if args.router_spec:
        cfg["router"] = load_config(args.router_spec)
    runtime = cfg.get("runtime", {})
    concurrency = (
        args.concurrency
        if args.concurrency is not None
        else runtime.get("concurrency", 8)
    )
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("concurrency must be a positive integer")
    if args.group_size < 1 or args.seeds < 1 or args.limit < 0:
        raise ValueError(
            "Positive group size/seeds and nonnegative task limit are required"
        )
    if args.kind == "rollout" and args.mode != "router":
        raise ValueError("Rollout collection trains the router role")
    own_clients = router is None and worker is None
    if args.kind == "rollout":
        spec = cfg.get("router", {}) if own_clients else getattr(router, "spec", {})
        backend = (
            spec.get("backend", "chat")
            if own_clients
            else getattr(router, "backend", None)
        )
        if (
            backend != "vllm_tokens"
            or spec.get("temperature", 1.0) != 1.0
            or spec.get("top_p", 1.0) != 1.0
        ):
            raise ValueError(
                "Rollout requires vllm_tokens with temperature=1.0 and top_p=1.0"
            )
        if not (
            spec.get("policy_version", spec.get("model"))
            if own_clients
            else getattr(router, "policy_version", None)
        ):
            raise ValueError("Rollout requires a frozen policy_version")
    acfg = AdvantageConfig(**cfg.get("advantage", {}))
    output = Path(args.out)
    for path in (
        output,
        output.with_suffix(".episodes.jsonl"),
        output.with_suffix(".summary.json"),
    ):
        if path.exists():
            raise FileExistsError(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    tasks = list(iter_tasks(args.data, args.limit))
    if own_clients:
        router = AsyncOpenAICompatLLM(cfg["router"]) if args.mode == "router" else None
        worker = AsyncOpenAICompatLLM(cfg["worker"]) if cfg.get("worker") else None
    policy = getattr(router, "policy_version", None)
    if args.kind == "rollout" and not policy:
        raise ValueError("Rollout requires a frozen policy_version")
    pipe, rcfg = pipeline_config(cfg), reward_config(cfg)
    runner = EpisodeRunner(
        router, worker, concurrency, runtime.get("episode_timeout", 600.0)
    )
    repeats = args.group_size if args.kind == "rollout" else args.seeds
    jobs = [
        EpisodeJob(root, task, args.seed + sample, group)
        for group, (root, task) in enumerate(tasks)
        for sample in range(repeats)
    ]
    groups: dict[int, dict[int, EpisodeResult | None]] = {}
    records, failures, counts = (
        [],
        [],
        {"groups": 0, "degenerate_groups": 0, "training_samples": 0},
    )
    started = time.perf_counter()
    results = collect(
        jobs,
        runner,
        mode=args.mode,
        cfg=pipe,
        concurrency=concurrency,
        workdir=args.workdir,
    )
    try:
        with (
            output.open("x", encoding="utf-8") as stream,
            output.with_suffix(".episodes.jsonl").open("x", encoding="utf-8") as trace,
        ):
            async for result in results:
                job = jobs[result.index]
                if result.error:
                    failure = {
                        "task_id": job.task.task_id,
                        "seed": job.seed,
                        "error": result.error,
                    }
                    failures.append(failure)
                    trace.write(json.dumps(failure, ensure_ascii=False) + "\n")
                else:
                    record = result.value.to_record(include_traj=True)
                    records.append(result.value.to_record())
                    trace.write(json.dumps(record, ensure_ascii=False) + "\n")
                    if args.kind == "eval":
                        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                        stream.flush()
                trace.flush()
                if result.error and result.error["type"] == "FrozenPolicyError":
                    raise FrozenPolicyError(result.error["message"])
                if args.kind == "rollout":
                    bucket = groups.setdefault(job.group, {})
                    bucket[job.seed] = result.value if not result.error else None
                    if len(bucket) == repeats:
                        episodes = [bucket[args.seed + i] for i in range(repeats)]
                        rewards = [
                            compute_reward(e.outcome(), rcfg) if e is not None else None
                            for e in episodes
                        ]
                        advantages = group_advantages(rewards, config=acfg)
                        counts["groups"] += 1
                        degenerate = is_degenerate(rewards, acfg)
                        counts["degenerate_groups"] += int(degenerate)
                        if not degenerate:
                            for ep, reward, advantage in zip(
                                episodes, rewards, advantages, strict=True
                            ):
                                if ep is None:
                                    continue
                                sample = training_sample(ep, reward, advantage, policy)
                                if sample:
                                    sample["advantage_config"] = asdict(acfg)
                                    stream.write(
                                        json.dumps(sample, ensure_ascii=False) + "\n"
                                    )
                                    counts["training_samples"] += 1
                        stream.flush()
                        del groups[job.group]
    finally:
        await results.aclose()
        await runner.close()
        if own_clients:
            await asyncio.gather(
                *(client.close() for client in (router, worker) if client is not None)
            )
    elapsed = time.perf_counter() - started
    summary = summarize(records, cfg.get("prices_per_mtok")) if records else {}
    summary.update(
        {
            "kind": args.kind,
            "mode": args.mode,
            "concurrency": concurrency,
            "policy_version": policy,
            "advantage_config": asdict(acfg),
            "attempts": len(jobs),
            "completed_episodes": len(records),
            "transport_failures": failures,
            "end_to_end_success_rate": sum(r["success"] for r in records) / len(jobs)
            if jobs
            else None,
            "wall_seconds": elapsed,
            "episodes_per_second": len(records) / elapsed,
            "client_metrics": {
                name: client.metrics
                for name, client in (("router", router), ("worker", worker))
                if client is not None and hasattr(client, "metrics")
            },
            **counts,
        }
    )
    output.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run bounded concurrent agent evaluation or frozen-policy rollout collection."
    )
    parser.add_argument("--kind", choices=("eval", "rollout"), default="eval")
    parser.add_argument("--mode", choices=MODES, default="router")
    parser.add_argument("--data", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--router-spec",
        help="Exported model client.json overrides the router endpoint and policy",
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--concurrency", type=int)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workdir")
    args = parser.parse_args(argv)
    print(json.dumps(asyncio.run(run_collection(args)), indent=2, ensure_ascii=False))
