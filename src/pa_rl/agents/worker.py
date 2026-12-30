from __future__ import annotations

from dataclasses import dataclass

from ..env.synth import ANCHOR
from ..env.tools import WORKER_TOOLS, PersonalEnv
from ..harness.evidence import EvidencePackage
from ..harness.llm import LLM
from ..harness.loop import Harness, Trajectory

WORKER_SYSTEM = """You are the fixed, capable assistant Worker. Today is {today}. Your initial context contains the Router's task brief and evidence package.
Use read_record with a record ID for details and update_event for calendar changes. Use YYYY-MM-DDTHH:MM timestamps.
For date queries, answer with a YYYY-MM-DD string. For event-set queries, answer with an array of unique IDs, using [] for an empty result.
Keep data unchanged during lookup tasks. For modification tasks, change only the requested records and fields.
Return one final JSON object: {"decision": "handle", "answer": <final answer>}"""

ALL_CLOUD_SYSTEM = """You are a personal assistant. Today is {today}. Use tools to search email, calendars, group chats, notes, orders, and memory files, and to update calendar events using YYYY-MM-DDTHH:MM timestamps.
Set decision to ignore for requests or events that require no action, such as advertisements or subscription notices.
For date queries, answer with a YYYY-MM-DD string. For event-set queries, answer with an array of unique IDs, using [] for an empty result.
Keep data unchanged during lookup tasks. For modification tasks, change only the requested records and fields.
Return one final JSON object: {"decision": "ignore|handle", "answer": <final answer or null>}"""


@dataclass
class WorkerConfig:
    max_steps: int = 10
    max_tool_chars: int = 3000


class Worker:
    def __init__(
        self,
        llm: LLM | None,
        env: PersonalEnv,
        cfg: WorkerConfig | None = None,
        tools: list[str] | None = None,
    ):
        if llm is None:
            raise ValueError("Worker requires an LLM")
        self.llm = llm
        self.cfg = cfg or WorkerConfig()
        names = tools or WORKER_TOOLS
        self.harness = Harness(
            env.as_tools(names),
            env.tool_specs(names),
            max_steps=self.cfg.max_steps,
            max_tool_chars=self.cfg.max_tool_chars,
        )

    def solve(
        self, user_prompt: str, evidence: EvidencePackage | None
    ) -> tuple[dict, Trajectory]:
        today = ANCHOR.isoformat()
        if evidence is None:
            system, user = ALL_CLOUD_SYSTEM.replace("{today}", today), user_prompt
        else:
            system = WORKER_SYSTEM.replace("{today}", today)
            user = f"User request: {user_prompt}\n\n{evidence.render()}"
        traj = self.harness.run(self.llm, system, user)
        return traj.final or {}, traj
