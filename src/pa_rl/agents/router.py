from __future__ import annotations

from dataclasses import dataclass

from ..env.synth import ANCHOR
from ..env.tasks import DECISIONS
from ..env.tools import ROUTER_TOOLS, PersonalEnv
from ..harness.evidence import EvidencePackage
from ..harness.llm import LLM
from ..harness.loop import Harness, Trajectory

ROUTER_SYSTEM = """You are a persistent personal-assistant Router monitoring the user's event stream. Today is {today}. Use tools to search email, calendars, group chats, notes, orders, and memory files, and to update calendar events.

For each request or event, retrieve the necessary information and select one decision:
- ignore: the event is irrelevant or requires no action, such as an advertisement or subscription notice.
- self: complete the request reliably yourself, such as a lookup or a single calendar change; call update_event when a calendar change is needed.
- escalate: delegate complex reasoning, writing, or multi-step work to the fixed Worker. The Worker receives your brief and evidence.

Return one JSON object as the final output:
{"decision": "ignore|self|escalate", "answer": <the final answer for self, otherwise null>, "evidence": [{"id": "record ID", "quote": "source excerpt", "why": "relevance"}], "brief": "<task brief for an escalation, otherwise an empty string>"}

Evidence must reference real record IDs visible in this trajectory's tool results, including memory links and reference fields. Each nonempty quote must be an excerpt of the cited record or of the tool result that showed it. Use an empty quote when only the ID is known. Keep the evidence within {budget} tokens. Use YYYY-MM-DDTHH:MM timestamps.
For date queries, answer with a YYYY-MM-DD string. For event-set queries, answer with an array of unique IDs, using [] for an empty result.
Keep data unchanged during lookup tasks. For modification tasks, change only the records and fields requested by the user."""


@dataclass
class RouterConfig:
    evidence_budget: int = 400
    max_steps: int = 10
    max_tool_chars: int = 1500


@dataclass
class RouterResult:
    decision: str
    answer: object
    evidence: EvidencePackage
    claimed: EvidencePackage
    trajectory: Trajectory


class Router:
    def __init__(self, llm: LLM, env: PersonalEnv, cfg: RouterConfig | None = None):
        self.llm = llm
        self.cfg = cfg or RouterConfig()
        self.harness = Harness(
            env.as_tools(ROUTER_TOOLS),
            env.tool_specs(ROUTER_TOOLS),
            max_steps=self.cfg.max_steps,
            max_tool_chars=self.cfg.max_tool_chars,
        )

    def system_prompt(self) -> str:
        return ROUTER_SYSTEM.replace("{today}", ANCHOR.isoformat()).replace(
            "{budget}", str(self.cfg.evidence_budget)
        )

    def handle(self, prompt: str) -> RouterResult:
        traj = self.harness.run(self.llm, self.system_prompt(), prompt)
        final = traj.final or {}
        decision = str(final.get("decision", "")).strip().lower()
        if decision not in DECISIONS:
            decision = "invalid"
        try:
            claimed = EvidencePackage.from_final(final)
        except (TypeError, ValueError):
            traj.format_errors += 1
            traj.stop_reason = "format_error"
            decision, claimed = "invalid", EvidencePackage()
        return RouterResult(
            decision,
            final.get("answer"),
            claimed.clip(self.cfg.evidence_budget),
            claimed,
            traj,
        )
