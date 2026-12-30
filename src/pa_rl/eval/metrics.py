from __future__ import annotations

from collections import Counter, defaultdict
from math import comb


def _mean(xs) -> float | None:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def pass_hat_k(trials: dict[str, list[bool]], k: int) -> float | None:
    vals = []
    for succ in trials.values():
        n, c = len(succ), sum(succ)
        if n >= k:
            vals.append(comb(c, k) / comb(n, k))
    return _mean(vals)


def evidence_pr(pred: list[str], gold: list[str]) -> tuple[float | None, float | None]:
    p, g = set(pred), set(gold)
    recall = len(p & g) / len(g) if g else None
    precision = len(p & g) / len(p) if p else None
    return recall, precision


def routing_report(pairs: list[tuple[str, str]]) -> dict:
    n = len(pairs)
    pred_esc = sum(p == "escalate" for p, _ in pairs)
    gold_esc = sum(g == "escalate" for _, g in pairs)
    tp = sum(p == "escalate" and g == "escalate" for p, g in pairs)
    should_handle = sum(g != "ignore" for _, g in pairs)
    should_ignore = sum(g == "ignore" for _, g in pairs)
    not_esc = sum(g != "escalate" for _, g in pairs)
    return {
        "should_act_episodes": should_handle,
        "should_ignore_episodes": should_ignore,
        "unwarranted_intervention_rate": sum(
            p in ("self", "escalate") and g == "ignore" for p, g in pairs
        )
        / should_ignore
        if should_ignore
        else None,
        "escalate_precision": tp / pred_esc if pred_esc else None,
        "escalate_recall": tp / gold_esc if gold_esc else None,
        "miss_rate": sum(p == "ignore" and g != "ignore" for p, g in pairs)
        / should_handle
        if should_handle
        else None,
        "unnecessary_escalation_rate": sum(
            p == "escalate" and g != "escalate" for p, g in pairs
        )
        / not_esc
        if not_esc
        else None,
        "invalid_rate": sum(p == "invalid" for p, _ in pairs) / n if n else None,
    }


def percentile(xs: list[float], q: float) -> float | None:
    xs = sorted(xs)
    if not xs:
        return None
    pos = (len(xs) - 1) * q
    lo, hi = int(pos), min(int(pos) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def cloud_rate_at_quality(
    points: list[tuple[float, float]], all_cloud_success: float, frac: float = 0.95
) -> float | None:
    target = frac * all_cloud_success
    ok = [rate for rate, success in points if success >= target]
    return min(ok) if ok else None


def episode_cost(r: dict, prices: dict) -> float:
    return (
        r["edge_prompt_tokens"] * prices.get("edge_in", 0)
        + r["edge_completion_tokens"] * prices.get("edge_out", 0)
        + r["cloud_prompt_tokens"] * prices.get("cloud_in", 0)
        + r["cloud_completion_tokens"] * prices.get("cloud_out", 0)
    ) / 1e6


def summarize(records: list[dict], prices: dict | None = None) -> dict:
    if not records:
        return {"episodes": 0}
    by_task: dict[str, list[bool]] = defaultdict(list)
    by_kind: dict[str, list[bool]] = defaultdict(list)
    for r in records:
        by_task[r["task_id"]].append(bool(r["success"]))
        by_kind[r["kind"]].append(bool(r["success"]))
    max_k = max(len(v) for v in by_task.values())
    recalls, precisions, grounded_recalls, grounded_precisions = [], [], [], []
    for r in records:
        if (
            r["mode"] == "router"
            and r["gold_evidence"]
            and r["decision"] in ("self", "escalate")
        ):
            rec, prec = evidence_pr(r["evidence_ids"], r["gold_evidence"])
            recalls.append(rec)
            if prec is not None:
                precisions.append(prec)
            if "grounded_evidence_ids" in r:
                gr, gp = evidence_pr(r["grounded_evidence_ids"], r["gold_evidence"])
                grounded_recalls.append(gr)
                grounded_precisions.append(gp)
    latencies = [r["latency_s"] for r in records]
    execution = [
        r
        for r in records
        if r.get("check_type")
        in {"answer_date", "answer_exact", "answer_contains", "answer_set", "state"}
    ]
    routing_only = [r for r in records if r.get("check_type") == "decision_only"]
    eligible = [
        r
        for r in records
        if r.get("reward_valid") is True
        or (r.get("reward_valid") is None and not r["env_failure"])
    ]
    out = {
        "episodes": len(records),
        "tasks": len(by_task),
        "success_rate": _mean(r["success"] for r in records),
        "execution_success_rate": _mean(r["success"] for r in execution),
        "routing_label_success_rate": _mean(r["success"] for r in routing_only),
        "execution_episodes": len(execution),
        "routing_label_episodes": len(routing_only),
        "verifier_versions": sorted(
            {r.get("verifier_version", "unknown") for r in records}
        ),
        "reward_versions": sorted({r.get("reward_version", "legacy") for r in records}),
        "failure_reasons": dict(
            Counter(
                reason
                for r in records
                for reason in r.get("verification", {}).get("failure_reasons", [])
            )
        ),
        "scope_violation_rate": _mean(
            "unauthorized_state_change" in r["verification"].get("failure_reasons", [])
            for r in records
            if "verification" in r
        ),
        "reward_eligible_rate": len(eligible) / len(records),
        "eligible_success_rate": _mean(r["success"] for r in eligible),
        "recovered_env_failure_rate": _mean(
            r["env_failure"]
            and r.get("reward_valid") is True
            and not r.get("unrecovered_env_failures", 0)
            for r in records
        ),
        "mean_tool_calls": _mean(r["tool_calls"] for r in records if "tool_calls" in r),
        "mean_tool_latency_s": _mean(
            r["tool_latency_s"] for r in records if "tool_latency_s" in r
        ),
        "pass^k": {str(k): pass_hat_k(by_task, k) for k in range(1, max_k + 1)},
        "success_by_kind": {k: _mean(v) for k, v in sorted(by_kind.items())},
        "routing": routing_report(
            [(r["decision"], r["gold_decision"]) for r in records]
        ),
        "cloud_call_rate": _mean(r["cloud_called"] for r in records),
        "evidence_recall": _mean(x for x in recalls if x is not None),
        "evidence_precision": _mean(precisions),
        "fake_id_rate": _mean(r["n_fake"] > 0 for r in records),
        "bad_quote_rate": _mean(
            r["n_bad_quotes"] > 0 for r in records if "n_bad_quotes" in r
        ),
        "grounded_evidence_recall": _mean(x for x in grounded_recalls if x is not None),
        "grounded_evidence_precision": _mean(
            x for x in grounded_precisions if x is not None
        ),
        "env_failure_rate": _mean(r["env_failure"] for r in records),
        "mean_evidence_tokens": _mean(r["evidence_tokens"] for r in records),
        "mean_raw_uploaded_tokens": _mean(r["raw_uploaded_tokens"] for r in records),
        "mean_cloud_tokens": _mean(
            r["cloud_prompt_tokens"] + r["cloud_completion_tokens"] for r in records
        ),
        "mean_edge_tokens": _mean(
            r["edge_prompt_tokens"] + r["edge_completion_tokens"] for r in records
        ),
        "latency_p50_s": percentile(latencies, 0.5),
        "latency_p95_s": percentile(latencies, 0.95),
    }
    if prices:
        out["mean_cost_usd"] = _mean(episode_cost(r, prices) for r in records)
    return out
