from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..config import iter_tasks, load_config, make_llm, pipeline_config
from ..episode import MODES, run_episode
from .metrics import summarize


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(
        description="Run evaluation and write episode records and a summary"
    )
    ap.add_argument(
        "--data", required=True, help="Dataset split directory, such as data/test"
    )
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument(
        "--seeds",
        type=int,
        default=3,
        help="Trials per task with different environment-fault seeds; reports pass^k",
    )
    ap.add_argument(
        "--out",
        required=True,
        help="Episode JSONL output; aggregate results use the .summary.json suffix",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum number of tasks; 0 selects all tasks",
    )
    ap.add_argument(
        "--save-traj",
        action="store_true",
        help="Save complete trajectories in episode records",
    )
    ap.add_argument(
        "--workdir",
        default=None,
        help="Snapshot directory; defaults to the system temporary directory",
    )
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    pipe = pipeline_config(cfg)
    router_llm = make_llm(cfg.get("router")) if args.mode == "router" else None
    worker_llm = make_llm(cfg.get("worker"))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    records = []
    with out.open("w", encoding="utf-8") as f:
        for user_dir, task in iter_tasks(args.data, args.limit):
            for seed in range(args.seeds):
                res = run_episode(
                    task,
                    user_dir,
                    args.mode,
                    router_llm=router_llm,
                    worker_llm=worker_llm,
                    cfg=pipe,
                    workdir=args.workdir,
                    seed=seed,
                )
                rec = res.to_record(include_traj=args.save_traj)
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                f.flush()
                records.append(rec)

    summary = summarize(records, cfg.get("prices_per_mtok"))
    summary["mode"] = args.mode
    summary["label"] = out.stem
    out.with_suffix(".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    main()
