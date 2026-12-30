from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path

from .agents.router import RouterConfig
from .agents.worker import WorkerConfig
from .env.tasks import Task, load_tasks
from .episode import PipelineConfig
from .rl.reward import RewardConfig


def load_config(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def make_llm(spec: dict | None):
    if not spec:
        return None
    from .harness.llm import OpenAICompatLLM

    return OpenAICompatLLM(
        model=spec["model"],
        base_url=spec.get("base_url"),
        api_key=os.environ.get(spec.get("api_key_env", "OPENAI_API_KEY"), "EMPTY"),
        temperature=spec.get("temperature", 0.0),
        top_p=spec.get("top_p", 1.0),
        max_tokens=spec.get("max_tokens", 1024),
        extra_body=spec.get("extra_body"),
    )


def pipeline_config(cfg: dict) -> PipelineConfig:
    p = cfg.get("pipeline", {})
    return PipelineConfig(
        router=RouterConfig(
            evidence_budget=p.get("evidence_budget", 400),
            max_steps=p.get("router_max_steps", 10),
        ),
        worker=WorkerConfig(max_steps=p.get("worker_max_steps", 10)),
        fault_rate=p.get("fault_rate", 0.0),
    )


def reward_config(cfg: dict) -> RewardConfig:
    return RewardConfig(**cfg.get("reward", {}))


def iter_tasks(data_dir, limit: int = 0) -> Iterator[tuple[Path, Task]]:
    n = 0
    for user_dir in sorted(Path(data_dir).iterdir()):
        if not (user_dir / "tasks.jsonl").exists():
            continue
        for task in load_tasks(user_dir):
            yield user_dir, task
            n += 1
            if limit and n >= limit:
                return
