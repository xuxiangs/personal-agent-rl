from __future__ import annotations

import json
import shutil
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .agents.router import Router, RouterConfig
from .agents.worker import Worker, WorkerConfig
from .env.store import Store
from .env.tasks import Task
from .env.tools import ALL_TOOLS, PersonalEnv
from .env.verification import verify
from .harness.evidence import EvidenceItem, EvidencePackage
from .harness.llm import LLM
from .harness.loop import Trajectory
from .rl.reward import REWARD_VERSION, EpisodeOutcome
from .utils import estimate_tokens

MODES = ("router", "all_cloud", "oracle")


@dataclass
class PipelineConfig:
    router: RouterConfig = field(default_factory=RouterConfig)
    worker: WorkerConfig = field(default_factory=WorkerConfig)
    fault_rate: float = 0.0
    keep_forks: bool = False


@dataclass
class EpisodeResult:
    task_id: str
    kind: str
    mode: str
    seed: int
    gold_decision: str
    gold_evidence: list[str]
    decision: str
    answer: object
    success: bool
    decision_ok: bool
    missed: bool
    escalated: bool
    cloud_called: bool
    evidence_ids: list[str]
    evidence_tokens: int
    n_fake: int
    env_failure: bool
    edge_prompt_tokens: int
    edge_completion_tokens: int
    cloud_prompt_tokens: int
    cloud_completion_tokens: int
    raw_uploaded_tokens: int
    latency_s: float
    router_stop: str | None = None
    worker_stop: str | None = None
    router_traj: dict | None = None
    worker_traj: dict | None = None
    check_type: str = "unknown"
    verifier_version: str = "unknown"
    verification: dict = field(default_factory=dict)
    reward_valid: bool | None = None
    tool_calls: int = 0
    tool_errors: int = 0
    tool_latency_s: float = 0.0
    unresolved_env_failures: int = 0
    unrecovered_env_failures: int = 0
    n_bad_quotes: int = 0
    grounded_evidence_ids: list[str] = field(default_factory=list)
    reward_version: str = REWARD_VERSION

    def outcome(self) -> EpisodeOutcome:
        return EpisodeOutcome(
            success=self.success,
            evidence_tokens=self.evidence_tokens,
            n_fake=self.n_fake,
            escalated=self.escalated,
            missed=self.missed,
            env_failure=self.env_failure,
            reward_valid=self.reward_valid,
            n_bad_quotes=self.n_bad_quotes,
        )

    def to_record(self, include_traj: bool = False) -> dict:
        d = asdict(self)
        if not include_traj:
            d.pop("router_traj")
            d.pop("worker_traj")
        return d


def quote_of(row: dict) -> str:
    if "subject" in row:
        return f"{row['ts']} {row['subject']}｜{row['body']}"
    if "start_ts" in row:
        return f"{row['title']} {row['start_ts']}～{row['end_ts']} @{row['location']}"
    if "title" in row:
        return f"{row['title']}｜{row['body']}"
    return json.dumps(row, ensure_ascii=False)


def oracle_evidence(store: Store, ids: list[str]) -> EvidencePackage:
    items = [
        EvidenceItem(i, quote_of(row), "Reference evidence")
        for i in ids
        if (row := store.get(i))
    ]
    return EvidencePackage(
        items=items,
        brief="(oracle: reference evidence for controlled retrieval and failure analysis)",
    )


def _uploaded_tokens(
    mode: str, sent: EvidencePackage, w_traj: Trajectory | None
) -> int:
    if w_traj is None:
        return 0
    reads = sum(
        estimate_tokens(text)
        for name, text in w_traj.tool_outputs
        if name != "update_event"
    )
    return reads if mode == "all_cloud" else estimate_tokens(sent.render()) + reads


def run_episode(
    task: Task,
    user_root,
    mode: str,
    *,
    router_llm: LLM | None = None,
    worker_llm: LLM | None = None,
    cfg: PipelineConfig | None = None,
    workdir=None,
    seed: int = 0,
) -> EpisodeResult:
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode}; choose from {MODES}")
    cfg = cfg or PipelineConfig()
    base_dir = Path(workdir) if workdir else Path(tempfile.gettempdir()) / "pa_rl_forks"
    fork_dir = base_dir / f"{task.task_id}-{mode}-s{seed}-{uuid.uuid4().hex[:8]}"
    base = Store(user_root)
    try:
        store = base.fork(fork_dir)
    finally:
        base.close()

    try:
        env = PersonalEnv(store, fault_rate=cfg.fault_rate, seed=seed)
        before = store.dump()
        t0 = time.perf_counter()
        decision, answer = "invalid", None
        sent = claimed = EvidencePackage()
        r_traj: Trajectory | None = None
        w_traj: Trajectory | None = None
        sources = {}

        if mode == "router":
            if router_llm is None:
                raise ValueError("router mode requires router_llm")
            r = Router(router_llm, env, cfg.router).handle(task.prompt)
            decision, answer, sent, claimed, r_traj = (
                r.decision,
                r.answer,
                r.evidence,
                r.claimed,
                r.trajectory,
            )
            old_rows = {
                rid: row for table in before.values() for rid, row in table.items()
            }
            for rid in r_traj.observed_ids:
                row = store.get(rid)
                if row is not None:
                    versions = [old_rows[rid], row] if rid in old_rows else [row]
                    sources[rid] = [
                        text
                        for version in versions
                        for text in [
                            quote_of(version),
                            *(v for v in version.values() if isinstance(v, str)),
                        ]
                    ]
            for seen in r_traj.observations:
                shown = r_traj.tool_outputs[seen.output_index][1][seen.start : seen.end]
                for rid in seen.ids:
                    if rid in sources:
                        sources[rid].append(shown)
            if decision == "escalate":
                final, w_traj = Worker(worker_llm, env, cfg.worker).solve(
                    task.prompt, sent
                )
                answer = final.get("answer")
        else:
            if mode == "all_cloud":
                worker = Worker(worker_llm, env, cfg.worker, tools=ALL_TOOLS)
                final, w_traj = worker.solve(task.prompt, None)
            else:
                sent = claimed = oracle_evidence(store, task.gold_evidence)
                sources = {item.id: [item.quote] for item in claimed.items}
                final, w_traj = Worker(worker_llm, env, cfg.worker).solve(
                    task.prompt, sent
                )
            decision = {"ignore": "ignore", "handle": "escalate"}.get(
                str(final.get("decision", "")).strip().lower(), "invalid"
            )
            answer = final.get("answer")

        latency = time.perf_counter() - t0
        v = verify(task, decision, answer, before, store.dump())
        escalated = mode == "router" and decision == "escalate"
        return EpisodeResult(
            task_id=task.task_id,
            kind=task.kind,
            mode=mode,
            seed=seed,
            gold_decision=task.gold_decision,
            gold_evidence=list(task.gold_evidence),
            decision=decision,
            answer=answer,
            success=v["success"],
            decision_ok=v["decision_ok"],
            missed=v["missed"],
            escalated=escalated,
            cloud_called=w_traj is not None,
            evidence_ids=claimed.ids(),
            evidence_tokens=sent.n_tokens() if escalated else 0,
            n_fake=len(claimed.fake_ids(sources.__contains__)),
            n_bad_quotes=len(claimed.bad_quotes(sources)),
            grounded_evidence_ids=[rid for rid in claimed.ids() if rid in sources],
            env_failure=any(
                t is not None and t.env_failures > 0 for t in (r_traj, w_traj)
            ),
            edge_prompt_tokens=r_traj.prompt_tokens if r_traj else 0,
            edge_completion_tokens=r_traj.completion_tokens if r_traj else 0,
            cloud_prompt_tokens=w_traj.prompt_tokens if w_traj else 0,
            cloud_completion_tokens=w_traj.completion_tokens if w_traj else 0,
            raw_uploaded_tokens=_uploaded_tokens(mode, sent, w_traj),
            latency_s=latency,
            router_stop=r_traj.stop_reason if r_traj else None,
            worker_stop=w_traj.stop_reason if w_traj else None,
            router_traj=r_traj.to_dict() if r_traj else None,
            worker_traj=w_traj.to_dict() if w_traj else None,
            check_type=task.check["type"],
            verifier_version=v["verifier_version"],
            verification=v,
            reward_valid=all(
                t is None or t.unresolved_env_failures == 0 for t in (r_traj, w_traj)
            ),
            tool_calls=sum(t.tool_calls for t in (r_traj, w_traj) if t is not None),
            tool_errors=sum(t.tool_errors for t in (r_traj, w_traj) if t is not None),
            tool_latency_s=sum(
                e.latency_s
                for t in (r_traj, w_traj)
                if t is not None
                for e in t.tool_events
            ),
            unresolved_env_failures=sum(
                t.unresolved_env_failures for t in (r_traj, w_traj) if t is not None
            ),
            unrecovered_env_failures=sum(
                t.unrecovered_env_failures for t in (r_traj, w_traj) if t is not None
            ),
        )
    finally:
        store.close()
        if not cfg.keep_forks:
            shutil.rmtree(fork_dir, ignore_errors=True)
