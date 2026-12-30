from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from ..data.tau2 import task_ids
from ..env.tau2 import REVISION, Tau2Episode, configure_source
from ..harness.async_llm import AsyncOpenAICompatLLM, FrozenPolicyError
from ..rl.grpo import AdvantageConfig, group_advantages, is_degenerate
from ..training.grpo import turn_rows
from ..training.token_cache import file_sha256
from .api_budget import BudgetedChat, BudgetExceeded, BudgetLedger
from .async_runner import ModelBridge
from .concurrency import bounded_map


def request_costs(requests, prior):
    new = [v for k, v in requests.items() if k not in prior]
    return {
        "requests": len(new),
        "settled_cny": sum(r["charged_cny"] for r in new if r["status"] == "settled"),
        "reserved_cny": sum(
            r["reserved_cny"] for r in new if r["status"] == "reserved"
        ),
        "returned_models": dict(
            Counter(
                r.get("provenance", {}).get("returned_model") or "unknown"
                for r in new
                if r["status"] == "settled"
            )
        ),
    }


class OpeningMismatch(ValueError):
    pass


class MatchedUser:
    def __init__(self, user, cache, task, capture):
        self.user = user
        self.spec = user.spec
        self.cache = cache
        self.task = task
        self.capture = capture
        self.first = True

    def generate(self, messages, tools=None):
        if not self.first:
            return self.user.generate(messages, tools)
        self.first = False
        signature = sha256(
            json.dumps([self.spec["model"], messages, tools], sort_keys=True).encode()
        ).hexdigest()
        if self.capture:
            reply = self.user.generate(messages, tools)
            self.cache[self.task] = (signature, deepcopy(reply))
            return reply
        if self.task not in self.cache:
            raise OpeningMismatch("First simulator response was unavailable")
        expected, reply = self.cache[self.task]
        if signature != expected:
            raise OpeningMismatch("Initial simulator requests differ")
        return deepcopy(reply)


def read_initial_group(folder, manifest, jobs, first_seed):
    if (folder / "FAILED").exists():
        raise ValueError("Cannot extend a failed collection")
    stored = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    raw = (folder / "episodes.jsonl").read_bytes()
    if (
        stored != manifest
        or summary["status"] != "complete"
        or summary["kind"] != "rollout"
        or summary["policy_version"] != manifest["policy_version"]
        or summary["attempts"] != len(jobs)
        or summary["valid_episodes"] != len(jobs)
        or summary["episodes_sha256"] != sha256(raw).hexdigest()
    ):
        raise ValueError("Initial collection identity, conditions or hash differ")
    records = {}
    for line in raw.splitlines():
        r = json.loads(line)
        key = (r["task_id"], r["sample_index"])
        if (
            key in records
            or r["eligible"] is not True
            or r["policy_version"] != manifest["policy_version"]
            or type(r["sample_index"]) is not int
            or r["seed"] != first_seed + r["sample_index"]
            or type(r["reward"]) not in (int, float)
            or r["reward"] not in (0, 1)
        ):
            raise ValueError("Invalid initial episode, seed or policy")
        records[key] = r
    if (
        records.keys() != set(jobs)
        or sum(r["reward"] for r in records.values()) != summary["successes"]
    ):
        raise ValueError("Initial collection membership or score differs")
    return records, summary["episodes_sha256"]


async def sampling_waves(execute, tasks, repeats, concurrency, extra):
    active = tasks
    for wave in range(extra + 1):
        samples = range(repeats) if not wave else [repeats + wave - 1]
        jobs = [(task, sample) for task in active for sample in samples]
        left = dict.fromkeys(active, len(samples))
        failures = set(active)
        async with aclosing(bounded_map(execute, jobs, concurrency)) as stream:
            async for result in stream:
                task, sample = jobs[result.index]
                r = result.value
                if result.error or not r["eligible"] or r["reward"] != 0:
                    failures.discard(task)
                left[task] -= 1
                final = left[task] == 0 and (wave == extra or task not in failures)
                yield task, sample, result, final
        active = [task for task in active if task in failures]
        if not active:
            break


async def collect_public(
    config: dict,
    router_spec: dict,
    output: Path,
    round_index=0,
    actor=None,
    user=None,
    judge=None,
    episode_factory=Tau2Episode,
    kind="rollout",
    *,
    extra_per_failure=0,
    extend_from: Path | None = None,
    matched_openings: tuple[dict, bool] | None = None,
):
    if kind not in ("rollout", "eval"):
        raise ValueError("Unknown public collection kind")
    if config.get("share_opening", False) is not (matched_openings is not None):
        raise ValueError("Opening sharing requires an explicit paired evaluation")
    if matched_openings is not None and (
        kind != "eval" or config["split"] != "validation"
    ):
        raise ValueError("Opening sharing is restricted to paired validation")
    if router_spec.get("backend") != "vllm_tokens" or (
        kind == "rollout"
        and (router_spec.get("temperature") != 1 or router_spec.get("top_p") != 1)
    ):
        raise ValueError(
            "Public rollouts require raw tokens with temperature=1 and top_p=1"
        )
    policy = router_spec.get("policy_version")
    if not policy:
        raise ValueError("Public rollouts require a frozen policy version")
    for key in (
        "group_size",
        "tasks_per_round",
        "concurrency",
        "max_steps",
        "max_length",
    ):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if (
        (kind == "rollout" and config["group_size"] < 2)
        or type(round_index) is not int
        or round_index < 0
    ):
        raise ValueError(
            "Public GRPO needs at least two samples and a nonnegative round index"
        )
    if type(extra_per_failure) is not int or extra_per_failure < 0:
        raise ValueError("extra_per_failure must be a nonnegative integer")
    if extend_from is not None and not extra_per_failure:
        raise ValueError("Extending a collection requires extra samples")
    if extra_per_failure and (kind != "rollout" or config["split"] != "train"):
        raise ValueError("Additional samples require training rollouts")
    source = Path(config["source_root"])
    manifest = configure_source(source)
    tasks = task_ids(
        source, config["domain"], config["split"], training=kind == "rollout"
    )
    count = min(config["tasks_per_round"], len(tasks))
    offset = round_index * count % len(tasks)
    selected = (tasks + tasks)[offset : offset + count]
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    acfg = AdvantageConfig(**config.get("advantage", {}))
    run_record = {
        "kind": kind,
        "sampling": {
            k: router_spec.get(k)
            for k in (
                "model",
                "temperature",
                "top_p",
                "max_tokens",
                "max_model_len",
                "template_kwargs",
            )
        },
        "config": config,
        "policy_version": policy,
        "round_index": round_index,
        "task_ids": selected,
        "source_revision": REVISION,
        "source_manifest_sha256": sha256(
            (source / "source-manifest.json").read_bytes()
        ).hexdigest(),
        "advantage_config": asdict(acfg),
        "reward_version": "tau2-official-all-v1",
        "reward_basis": "Published task reward_basis; official DB and NL checks; configured fixed judge",
    }
    repeats = config["group_size"] if kind == "rollout" else 1
    first_seed = config.get("seed", 42) + round_index * (
        config["group_size"] + extra_per_failure
    )
    jobs = [(task, sample) for task in selected for sample in range(repeats)]
    initial = {}
    if extend_from is not None:
        initial, digest = read_initial_group(extend_from, run_record, jobs, first_seed)
        run_record["initial_episodes_sha256"] = digest
    reused = len(initial)
    if extra_per_failure:
        run_record["extra_per_failure"] = extra_per_failure
    own_actor = actor is None
    actor = actor or AsyncOpenAICompatLLM(router_spec)
    ledger = None
    if (user is None) != (judge is None):
        if own_actor:
            await actor.close()
        raise ValueError("Provide both external clients or neither")
    if user is None:
        try:
            ledger = BudgetLedger(Path(config["budget_file"]), config["api_budget_cny"])
            user = BudgetedChat(config["user"], ledger, "user")
            judge = BudgetedChat(config["judge"], ledger, "judge")
        except BaseException:
            if user is not None:
                user.close()
            if ledger is not None:
                ledger.close()
            if own_actor:
                await actor.close()
            raise
    prior = set(ledger.state["requests"]) if ledger is not None else set()
    loop = asyncio.get_running_loop()
    executor = ThreadPoolExecutor(max_workers=config["concurrency"])
    groups = {}
    counts = {
        "attempts": 0,
        "completed": 0,
        "invalid": 0,
        "successes": 0,
        "degenerate_groups": 0,
        "trainable_episodes": 0,
    }
    group_counts = dict.fromkeys(
        ("insufficient_valid", "all_success", "all_failure", "flat_other", "mixed"), 0
    )

    async def execute(job):
        if job in initial:
            return initial.pop(job)
        task, sample = job
        seed = first_seed + sample
        bound = actor.bind(seed, f"tau2-{round_index}-{task}-{sample}")
        bridge = ModelBridge(bound, loop)

        def run():
            started = time.monotonic()
            simulator = user
            if matched_openings is not None:
                cache, capture = matched_openings
                simulator = MatchedUser(user, cache, (task, seed), capture)
            episode = episode_factory(
                config["domain"],
                task,
                bridge,
                simulator,
                judge,
                seed,
                config["max_steps"],
                config.get("episode_timeout", 600),
            )
            record = episode.run()
            record.update(
                task_id=task,
                seed=seed,
                sample_index=sample,
                policy_version=policy,
                elapsed_seconds=time.monotonic() - started,
            )
            return record

        try:
            return await loop.run_in_executor(executor, run)
        except BaseException:
            bridge.cancel()
            raise

    (output / "manifest.json").write_text(
        json.dumps(run_record, indent=2) + "\n", encoding="utf-8"
    )
    stream = sampling_waves(
        execute, selected, repeats, config["concurrency"], extra_per_failure
    )
    extra_by_task = {}
    try:
        with (
            (output / "episodes.jsonl").open("x", encoding="utf-8") as traces,
            (output / "rollouts.jsonl").open("x", encoding="utf-8") as training,
        ):
            async for task, sample, result, final in stream:
                counts["attempts"] += 1
                if sample >= repeats:
                    extra_by_task[task] = extra_by_task.get(task, 0) + 1
                if result.error:
                    traces.write(
                        json.dumps(
                            {
                                "task_id": task,
                                "sample_index": sample,
                                "seed": first_seed + sample,
                                "policy_version": policy,
                                "error": result.error,
                            }
                        )
                        + "\n"
                    )
                    traces.flush()
                    if result.error["type"] == "OpeningMismatch":
                        raise OpeningMismatch(result.error["message"])
                    if result.error["type"] == "FrozenPolicyError":
                        raise FrozenPolicyError(result.error["message"])
                    if result.error["type"] == "BudgetExceeded":
                        raise BudgetExceeded(result.error["message"])
                    record = None
                else:
                    record = result.value
                    traces.write(json.dumps(record) + "\n")
                    traces.flush()
                    counts["completed"] += 1
                    counts["successes"] += int(
                        record["eligible"] and record["reward"] == 1
                    )
                    if not record["eligible"]:
                        record = None
                    elif kind == "rollout" and record["turns"]:
                        checked = {
                            "sample_format": "token_turns_v1",
                            "task_id": task,
                            "seed": record["seed"],
                            "policy_version": policy,
                            "advantage": 0.0,
                            "turns": record["turns"],
                        }
                        rows = list(turn_rows(checked, policy))
                        if any(
                            len(row["input_ids"]) > config["max_length"] for row in rows
                        ):
                            raise ValueError(
                                "Sampled trajectory exceeds learner context; refuse partial trajectory training"
                            )
                counts["invalid"] += int(record is None)
                if kind == "eval":
                    continue
                bucket = groups.setdefault(task, {})
                bucket[sample] = record
                if not final:
                    continue
                episodes = [bucket[i] for i in range(len(bucket))]
                rewards = [record["reward"] if record else None for record in episodes]
                advantages = group_advantages(rewards, config=acfg)
                degenerate = is_degenerate(rewards, acfg)
                valid_rewards = [r for r in rewards if r is not None]
                if not degenerate:
                    category = "mixed"
                elif len(valid_rewards) < 2:
                    category = "insufficient_valid"
                elif min(valid_rewards) == 1:
                    category = "all_success"
                elif max(valid_rewards) == 0:
                    category = "all_failure"
                else:
                    category = "flat_other"
                group_counts[category] += 1
                counts["degenerate_groups"] += int(degenerate)
                if not degenerate:
                    for record, advantage in zip(episodes, advantages, strict=True):
                        if record is None or not record["turns"]:
                            continue
                        sample_record = {
                            "sample_format": "token_turns_v1",
                            "task_id": task,
                            "seed": record["seed"],
                            "policy_version": policy,
                            "reward": record["reward"],
                            "advantage": advantage,
                            "reward_version": run_record["reward_version"],
                            "verifier_version": REVISION,
                            "check_type": "tau2_official",
                            "turns": record["turns"],
                            "advantage_config": asdict(acfg),
                        }
                        training.write(json.dumps(sample_record) + "\n")
                        counts["trainable_episodes"] += 1
                training.flush()
                del groups[task]
        if groups or initial:
            raise RuntimeError("Incomplete sampling wave")
        valid = counts["attempts"] - counts["invalid"]
        summary = {
            **counts,
            "reward_groups": group_counts,
            "provider_cost": request_costs(ledger.state["requests"], prior)
            if ledger is not None
            else None,
            "episodes_sha256": file_sha256(output / "episodes.jsonl"),
            "kind": kind,
            "policy_version": policy,
            "source_revision": manifest["revision"],
            "status": "complete" if valid else "invalid",
            "valid_episodes": valid,
            "rollouts_sha256": file_sha256(output / "rollouts.jsonl"),
            "task_success_rate": counts["successes"] / valid if valid else None,
            "end_to_end_success_rate": counts["successes"] / counts["attempts"],
        }
        if extra_per_failure:
            summary["resampling"] = {
                "initial_attempts": len(jobs),
                "reused_attempts": reused,
                "extra_by_task": extra_by_task,
                "new_attempts": counts["attempts"] - reused,
            }
        (output / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        return summary
    except BaseException:
        (output / "FAILED").write_text(
            "Collection failed; partial rollouts are not eligible for training.\n",
            encoding="utf-8",
        )
        raise
    finally:
        await stream.aclose()
        await asyncio.to_thread(executor.shutdown, wait=True, cancel_futures=True)
        if own_actor:
            await actor.close()
        if ledger is not None:
            user.close()
            if judge is not None:
                judge.close()
            ledger.close()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Collect metered public tau2 trajectories from one frozen policy."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--router-spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--round", type=int, default=0)
    parser.add_argument("--kind", choices=("rollout", "eval"), default="rollout")
    parser.add_argument(
        "--extra-per-failure",
        type=int,
        default=0,
        help="Maximum extra attempts per all-failed training group",
    )
    parser.add_argument(
        "--extend-from", type=Path, help="Verified initial training collection to reuse"
    )
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    router = json.loads(args.router_spec.read_text(encoding="utf-8"))
    print(
        json.dumps(
            asyncio.run(
                collect_public(
                    config,
                    router,
                    args.output,
                    args.round,
                    kind=args.kind,
                    extra_per_failure=args.extra_per_failure,
                    extend_from=args.extend_from,
                )
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
