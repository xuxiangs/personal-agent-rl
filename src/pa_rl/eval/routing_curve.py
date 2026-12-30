from __future__ import annotations

import argparse
import json
from pathlib import Path

from .metrics import cloud_rate_at_quality


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(
        description="Routing curve: success rate versus cloud-call rate"
    )
    ap.add_argument("summaries", nargs="+")
    ap.add_argument("--frac", type=float, default=0.95)
    args = ap.parse_args(argv)

    rows = []
    for p in args.summaries:
        path = Path(p)
        s = json.loads(path.read_text(encoding="utf-8"))
        mode = s.get("mode")
        if mode is None:
            trace = path.with_suffix("").with_suffix(".episodes.jsonl")
            if trace.is_file():
                with trace.open(encoding="utf-8") as stream:
                    records = (json.loads(line) for line in stream if line.strip())
                    modes = {row["mode"] for row in records if "mode" in row}
                if len(modes) == 1:
                    mode = modes.pop()
        if mode not in ("router", "all_cloud", "oracle"):
            raise ValueError(
                f"Evaluation summary requires an identifiable episode mode: {path}"
            )
        if s.get("cloud_call_rate") is None or s.get("success_rate") is None:
            raise ValueError(f"Evaluation summary has no scored episodes: {path}")
        rows.append(
            (
                s.get("label", path.stem),
                mode,
                s["cloud_call_rate"],
                s["success_rate"],
            )
        )
    print(f"{'label':<28}{'mode':<12}{'cloud_rate':>10}{'success':>10}")
    for label, mode, rate, succ in sorted(rows, key=lambda r: r[2]):
        print(f"{label:<28}{mode:<12}{rate:>10.3f}{succ:>10.3f}")

    base = [succ for _, mode, _, succ in rows if mode == "all_cloud"]
    if base:
        points = [(rate, succ) for _, mode, rate, succ in rows if mode == "router"]
        v = cloud_rate_at_quality(points, base[0], args.frac)
        print(
            f"\nMinimum cloud-call rate at {args.frac:.0%} of all-cloud success: {'not reached' if v is None else f'{v:.3f}'}"
        )
