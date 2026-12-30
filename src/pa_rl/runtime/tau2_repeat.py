from __future__ import annotations

import argparse
import asyncio
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median

from ..data.benchmark_overlap import is_write
from ..data.tau2 import task_ids
from ..env.tau2 import REVISION
from ..training.token_cache import file_sha256
from .tau2_collect import collect_public

POLICIES = ("sft", "grpo")
SEEDS = (101, 102, 103, 104, 105)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def matched_sampling(config, spec):
    return (
        spec["temperature"] == 1
        and spec["top_p"] == 1
        and spec["max_tokens"] == config["max_response_tokens"]
        and spec["max_model_len"] == config["max_length"]
        and spec.get("template_kwargs") in (None, {"enable_thinking": False})
    )


def make_plan(config):
    if type(config.get("share_opening", False)) is not bool:
        raise ValueError("share_opening must be a boolean")
    if (
        config["split"] != "validation"
        or type(config["group_size"]) is not int
        or config["group_size"] != 1
    ):
        raise ValueError("Repeated evaluation requires validation and group_size=1")
    root = Path(config["source_root"])
    tasks = task_ids(root, config["domain"], "validation")
    if not tasks or len(tasks) != config["tasks_per_round"]:
        raise ValueError("Evaluate the full reserved validation split")
    return {
        "source_manifest_sha256": file_sha256(root / "source-manifest.json"),
        "source_revision": REVISION,
        "domain": config["domain"],
        "split": "validation",
        "task_ids": tasks,
        "seeds": list(SEEDS),
        "attempts": len(tasks) * len(SEEDS) * len(POLICIES),
        **({"share_opening": True} if config.get("share_opening") else {}),
        "schedule": [
            {"policy": name, "seed": seed}
            for i, seed in enumerate(SEEDS)
            for name in (POLICIES if i % 2 == 0 else POLICIES[::-1])
        ],
    }


def token_fingerprints(turns):
    if not turns or any(not turn.get("prompt_token_ids") for turn in turns):
        return None
    return [
        [
            sha256(json.dumps(turn[key]).encode()).hexdigest()
            for key in ("prompt_token_ids", "response_token_ids")
        ]
        for turn in turns
    ]


def first_difference(left, right):
    if not left or not right:
        return "unavailable"
    for index, (a, b) in enumerate(zip(left, right, strict=False)):
        if a[0] != b[0]:
            return "later_prompt" if index else "first_prompt"
        if a[1] != b[1]:
            return "later_response" if index else "first_response"
    return "turn_count" if len(left) != len(right) else "identical_recorded_turns"


def episode_stats(row):
    if "error" in row:
        return {"success": None, "termination": row["error"]["type"]}
    reward = row["reward"]
    if (
        type(row["eligible"]) is not bool
        or (
            row["eligible"]
            and (type(reward) not in (int, float) or not 0 <= reward <= 1)
        )
        or (not row["eligible"] and reward is not None)
    ):
        raise ValueError("Invalid episode eligibility or reward")
    official = row.get("official_reward") or {}
    db = (official.get("reward_breakdown") or {}).get("DB")
    assertions = [v["met"] for v in official.get("nl_assertions") or []]
    messages = (row.get("simulation") or {}).get("messages")
    calls = [
        (c["name"], json.dumps(c["arguments"], sort_keys=True))
        for m in messages or []
        if m["role"] == "assistant"
        for c in m.get("tool_calls") or []
    ]
    return {
        "success": int(reward == 1) if row["eligible"] else None,
        "termination": row["termination_reason"],
        "token_fingerprints": token_fingerprints(row["turns"]),
        "db": db,
        "assertions": assertions,
        "response_tokens": sum(len(t["response_token_ids"]) for t in row["turns"]),
        "elapsed_seconds": row["elapsed_seconds"],
        "calls": len(calls) if messages is not None else None,
        "write_calls": sum(is_write(name) for name, _ in calls)
        if messages is not None
        else None,
        "repeated_calls": len(calls) - len(set(calls))
        if messages is not None
        else None,
        "tool_errors": sum(
            bool(m.get("error"))
            for m in messages or []
            if m["role"] == "tool" and m.get("requestor") == "assistant"
        )
        if messages is not None
        else None,
    }


def load_leg(folder, plan, config, policy, seed):
    if (folder / "FAILED").exists():
        raise ValueError("Failed evaluation cannot enter the comparison")
    manifest, summary = read(folder / "manifest.json"), read(folder / "summary.json")
    trace = folder / "episodes.jsonl"
    sampling = manifest["sampling"]
    training = folder / "rollouts.jsonl"
    if (
        manifest["config"] != {**config, "seed": seed}
        or not matched_sampling(config, sampling)
        or summary["trainable_episodes"] != 0
        or training.stat().st_size != 0
        or file_sha256(training) != summary["rollouts_sha256"]
        or manifest["round_index"] != 0
        or manifest["reward_version"] != "tau2-official-all-v1"
        or manifest["task_ids"] != plan["task_ids"]
        or manifest["source_manifest_sha256"] != plan["source_manifest_sha256"]
        or any(
            rec["policy_version"] != policy
            or rec["kind"] != "eval"
            or rec["source_revision"] != plan["source_revision"]
            for rec in (manifest, summary)
        )
        or summary["episodes_sha256"] != file_sha256(trace)
    ):
        raise ValueError("Evaluation conditions or trace hash changed")
    rows = {}
    with trace.open(encoding="utf-8") as stream:
        for line in stream:
            r = json.loads(line)
            if (
                r["seed"] != seed
                or r["policy_version"] != policy
                or any(
                    turn.get("policy_version") != policy
                    or ("model" in turn and turn["model"] != sampling["model"])
                    for turn in r.get("turns", [])
                )
                or r["task_id"] in rows
                or r["sample_index"] != 0
            ):
                raise ValueError("Duplicate task or mismatched evaluation identity")
            rows[r["task_id"]] = episode_stats(r)
    valid = [r["success"] for r in rows.values() if r["success"] is not None]
    if (
        set(rows) != set(plan["task_ids"])
        or summary["attempts"] != len(rows)
        or summary["valid_episodes"] != len(valid)
        or summary["successes"] != sum(valid)
        or summary["invalid"] != len(rows) - len(valid)
        or summary["status"] != ("complete" if valid else "invalid")
    ):
        raise ValueError("Evaluation counts or task membership differ")
    return rows


def ratio(n, d):
    return n / d if d else None


def failure_reason(row):
    if row["success"] is None:
        return "invalid"
    if row["success"]:
        return "success"
    db = row.get("db") == 0
    nl = False in row.get("assertions", [])
    if db and nl:
        return "db_and_assertions"
    if db or nl:
        return "db" if db else "assertions"
    return row["termination"]


def diagnostics(rows, success):
    measured = [r for r in rows if r.get("calls") is not None]
    calls = sum(r["calls"] for r in measured)
    tokens = [r["response_tokens"] for r in rows if "response_tokens" in r]
    elapsed = [r["elapsed_seconds"] for r in rows if "elapsed_seconds" in r]
    return {
        "outcomes": dict(Counter(map(failure_reason, rows))),
        "episodes_with_messages": len(measured),
        "tool_calls": calls,
        "write_calls": sum(r["write_calls"] for r in measured),
        "tool_errors": sum(r["tool_errors"] for r in measured),
        "repeated_call_rate": ratio(sum(r["repeated_calls"] for r in measured), calls),
        "episodes_with_usage": len(tokens),
        "observed_response_tokens": sum(tokens),
        "response_tokens_per_success": ratio(sum(tokens), success)
        if len(tokens) == len(rows)
        else None,
        "median_observed_episode_seconds": median(elapsed) if elapsed else None,
    }


def compare(plan, runs):
    seeds = plan["seeds"]
    tasks = plan["task_ids"]
    if (
        len(seeds) != 5
        or len(set(seeds)) != 5
        or not tasks
        or len(set(tasks)) != len(tasks)
    ):
        raise ValueError("Expected distinct tasks and five distinct seeds")
    if set(runs) != {(name, s) for name in POLICIES for s in seeds} or any(
        set(v) != set(tasks) for v in runs.values()
    ):
        raise ValueError("Incomplete paired grid")
    scores = {
        name: {t: [runs[name, s][t]["success"] for s in seeds] for t in tasks}
        for name in POLICIES
    }
    complete = [
        t for t in tasks if all(None not in scores[name][t] for name in POLICIES)
    ]
    pairs = [
        (scores["sft"][t][i], scores["grpo"][t][i]) for t in tasks for i in range(5)
    ]
    valid_pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
    differences: Counter[str] = Counter()
    flips: Counter[str] = Counter()
    for task in tasks:
        for seed in seeds:
            left, right = (runs[name, seed][task] for name in POLICIES)
            if left["success"] is None or right["success"] is None:
                continue
            where = first_difference(
                left.get("token_fingerprints"), right.get("token_fingerprints")
            )
            differences[where] += 1
            if left["success"] != right["success"]:
                flips[where] += 1
    if plan.get("share_opening") and (
        differences["first_prompt"] or differences["unavailable"]
    ):
        raise ValueError("Paired opening prompts differ or are missing")
    out = {
        **({"share_opening": True} if plan.get("share_opening") else {}),
        "first_difference": dict(differences),
        "first_difference_in_outcome_flips": dict(flips),
        "status": "complete"
        if len(complete) == len(tasks)
        else ("partial" if valid_pairs else "invalid"),
        "paired_valid": len(valid_pairs),
        "unpaired_attempt_pairs": len(pairs) - len(valid_pairs),
        "gains": sum(a < b for a, b in valid_pairs),
        "losses": sum(a > b for a, b in valid_pairs),
        "paired_delta": ratio(sum(b - a for a, b in valid_pairs), len(valid_pairs)),
        "jointly_complete_tasks": complete,
        "incomplete_tasks": [t for t in tasks if t not in complete],
        "seeds": seeds,
    }
    for name in POLICIES:
        rows = [runs[name, s][t] for s in seeds for t in tasks]
        valid = [r for r in rows if r["success"] is not None]
        success = sum(r["success"] for r in valid)
        db = [r["db"] for r in valid if r.get("db") is not None]
        nl = [a for r in valid for a in r.get("assertions", [])]
        counts = [sum(scores[name][t]) for t in complete]
        out[name] = {
            **diagnostics(rows, success),
            "attempts": len(rows),
            "valid": len(valid),
            "successes": success,
            "valid_success_rate": ratio(success, len(valid)),
            "end_to_end_success_rate": success / len(rows),
            "average_pass_rate": ratio(sum(counts), 5 * len(complete)),
            "pass_at_5": ratio(sum(k > 0 for k in counts), len(complete)),
            "pass_power_5": ratio(sum(k == 5 for k in counts), len(complete)),
            "tasks_by_success_count": {str(i): counts.count(i) for i in range(6)},
            "db_checks": len(db),
            "db_success_rate": ratio(sum(v == 1 for v in db), len(db)),
            "nl_assertions": len(nl),
            "nl_assertion_success_rate": ratio(sum(nl), len(nl)),
            "terminations": dict(Counter(r["termination"] for r in rows)),
            "per_task": scores[name],
        }
    return out


def check_versions(versions):
    if (
        set(versions) != set(POLICIES)
        or not all(isinstance(v, str) and v.strip() for v in versions.values())
        or len(set(versions.values())) != len(POLICIES)
    ):
        raise ValueError("Expected two distinct frozen policies")


async def run(config, routers, output):
    plan = make_plan(config)
    versions = {name: routers[name]["policy_version"] for name in POLICIES}
    check_versions(versions)
    for spec in routers.values():
        if spec["backend"] != "vllm_tokens" or not matched_sampling(config, spec):
            raise ValueError("Use matching sampling, template and context settings")
    output.mkdir(parents=True, exist_ok=False)
    write(output / "plan.json", {**plan, "versions": versions})
    cache = {}
    for index, job in enumerate(plan["schedule"]):
        name, seed = job["policy"], job["seed"]
        openings = None
        if plan.get("share_opening"):
            capture = index % 2 == 0
            if capture:
                cache = {}
            openings = (cache, capture)
        folder = output / f"{name}-{seed}"
        summary = await collect_public(
            {**config, "seed": seed},
            routers[name],
            folder,
            kind="eval",
            matched_openings=openings,
        )
        if summary["status"] == "invalid":
            raise RuntimeError(
                "No valid episodes in evaluation leg, stopping metered evaluation"
            )
    return replay(config, output, output)


def replay(config, source, output):
    plan = make_plan(config)
    saved = read(source / "plan.json")
    versions = saved.pop("versions")
    check_versions(versions)
    if saved != plan:
        raise ValueError("Saved evaluation plan differs from validation inputs")
    runs = {}
    costs: dict[str, list[dict]] = {name: [] for name in POLICIES}
    for job in plan["schedule"]:
        name, seed = job["policy"], job["seed"]
        folder = source / f"{name}-{seed}"
        runs[name, seed] = load_leg(folder, plan, config, versions[name], seed)
        charge = read(folder / "summary.json")["provider_cost"]
        if charge is not None:
            costs[name].append(charge)
    result = {**compare(plan, runs), "versions": versions}
    result["scripted_acceptance_only"] = config.get("scripted_acceptance_only", False)
    for name, charges in costs.items():
        if len(charges) != len(SEEDS):
            continue
        settled = sum(r["settled_cny"] for r in charges)
        reserved = sum(r["reserved_cny"] for r in charges)
        result[name]["provider_cost"] = {
            "settled_cny": settled,
            "reserved_cny": reserved,
            "requests": sum(r["requests"] for r in charges),
            "returned_models": dict(
                sum((Counter(r["returned_models"]) for r in charges), Counter())
            ),
            "settled_cny_per_success": ratio(settled, result[name]["successes"])
            if not reserved
            else None,
        }
    if output != source:
        output.mkdir(parents=True, exist_ok=False)
    for (name, seed), leg in runs.items():
        folder = output / f"{name}-{seed}"
        if output != source:
            folder.mkdir()
        write(folder / "diagnostics.json", leg)
    write(output / "comparison.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Plan or run paired five-seed tau2 validation."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--replay",
        type=Path,
        help="Verify and summarize a completed run locally without model calls.",
    )
    mode.add_argument(
        "--execute",
        action="store_true",
        help="Run metered clients with the shared configured API budget.",
    )
    for name in POLICIES:
        parser.add_argument(f"--{name}-router", type=Path)
    args = parser.parse_args(argv)
    config = read(args.config)
    if args.replay:
        if args.replay.resolve() == args.output.resolve():
            parser.error("Replay requires a fresh output directory")
        report = replay(config, args.replay, args.output)
    elif args.execute:
        if not args.sft_router or not args.grpo_router:
            parser.error("Execution requires both frozen router specifications")
        routers = {name: read(getattr(args, name + "_router")) for name in POLICIES}
        report = asyncio.run(run(config, routers, args.output))
    else:
        report = make_plan(config)
        args.output.mkdir(parents=True, exist_ok=False)
        write(args.output / "plan.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
