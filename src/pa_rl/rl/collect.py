from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..config import (
    iter_tasks,
    load_config,
    make_llm,
    pipeline_config,
    reward_config,
)
from .grpo import AdvantageConfig
from .rollout import rollout_group


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Collect grouped Router trajectories")
    ap.add_argument("--data", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--keep-success-only",
        action="store_true",
        help="Keep only successful, reward-valid trajectories for SFT",
    )
    ap.add_argument("--workdir", default=None)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    router_llm, worker_llm = make_llm(cfg.get("router")), make_llm(cfg.get("worker"))
    pipe, rcfg = pipeline_config(cfg), reward_config(cfg)
    acfg = AdvantageConfig(**cfg.get("advantage", {}))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    n_groups = n_degenerate = n_samples = 0
    with out.open("w", encoding="utf-8") as f:
        for user_dir, task in iter_tasks(args.data, args.limit):
            g = rollout_group(
                task,
                user_dir,
                router_llm,
                worker_llm,
                args.group_size,
                pipe,
                rcfg,
                args.workdir,
                advantage_cfg=acfg,
            )
            n_groups += 1
            n_degenerate += g.degenerate
            if args.keep_success_only:
                samples = [
                    {
                        "sample_format": "messages_v1",
                        "task_id": e.task_id,
                        "check_type": e.check_type,
                        "verifier_version": e.verifier_version,
                        "reward_version": e.reward_version,
                        "messages": e.router_traj["messages"],
                        "trainable": e.router_traj["trainable"],
                    }
                    for e, reward in zip(g.episodes, g.rewards, strict=True)
                    if e.success and e.router_traj and reward is not None
                ]
            else:
                samples = [] if g.degenerate else g.training_samples()
            for s in samples:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
                f.flush()
            n_samples += len(samples)
            ok = sum(e.success for e in g.episodes)
            print(
                f"{task.task_id} [{task.kind}] success {ok}/{len(g.episodes)}  rewards {g.rewards}"
            )
    print(
        f"Groups: {n_groups}; degenerate groups: {n_degenerate}; samples written: {n_samples} -> {out}"
    )
