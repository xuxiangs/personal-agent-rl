from __future__ import annotations

import importlib
import importlib.metadata
import json
import math
import os
import time
from collections import Counter
from contextvars import ContextVar
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from typing import Any

REVISION = "5bfa7e37b36656b37dc6d022156be6563c1007f3"
JUDGE = ContextVar("tau2_budgeted_judge")


class ModelActionError(ValueError):
    pass


def module(name: str) -> Any:
    return importlib.import_module("tau2." + name)


def configure_source(source_root: Path):
    source_root = Path(source_root).resolve()
    provenance = importlib.metadata.distribution("tau2").read_text("direct_url.json")
    if (
        not provenance
        or json.loads(provenance).get("vcs_info", {}).get("commit_id") != REVISION
    ):
        raise ValueError("Installed tau2 must match the pinned source revision")
    data = source_root / "raw" / "data"
    manifest = json.loads(
        (source_root / "source-manifest.json").read_text(encoding="utf-8")
    )
    if manifest["revision"] != REVISION:
        raise ValueError("Public environment data revision differs")
    for name, expected in manifest["files"].items():
        path = (source_root / "raw" / name).resolve()
        if not path.is_relative_to(source_root / "raw"):
            raise ValueError("Source file escapes the public data root")
        if sha256(path.read_bytes()).hexdigest() != expected["sha256"]:
            raise ValueError(f"Public environment source hash differs: {name}")
    for name in ("simulation_guidelines.md", "simulation_guidelines_tools.md"):
        if f"data/tau2/user_simulator/{name}" not in manifest["files"]:
            raise ValueError("User simulator guidelines require source hashes")
    os.environ["TAU2_DATA_DIR"] = str(data)
    loaded = module("utils").DATA_DIR.resolve()
    if loaded != data:
        raise ValueError("tau2 was already imported with another data directory")
    module("evaluator.evaluator_nl_assertions").generate = judge_dispatch
    return manifest


def api_messages(messages):
    return [
        {key: value for key, value in row.items() if value is not None}
        for row in module("utils.llm_utils").to_litellm_messages(messages)
    ]


def judge_dispatch(*, messages, **kwargs):
    chat, expectations = JUDGE.get()
    response = chat.generate(api_messages(messages))
    content = response["message"].get("content")
    value = json.loads(content)
    results = value.get("results")
    if not isinstance(results, list) or any(
        not isinstance(row, dict)
        or type(row.get("metExpectation")) is not bool
        or not isinstance(row.get("expectedOutcome"), str)
        or not isinstance(row.get("reasoning"), str)
        for row in results
    ):
        raise ValueError("Judge must return typed assertion results")
    if Counter(row["expectedOutcome"] for row in results) != Counter(expectations):
        raise ValueError("Judge must score every expected assertion exactly once")
    return module("data_model.message").AssistantMessage(
        role="assistant", content=content
    )


def build_agent(actor, tools, policy, generations):
    messages = module("data_model.message")
    base = module("agent.llm_agent").LLMAgent

    class TokenAgent(base):
        def _generate_next_message(self, message, state):
            state.messages.extend(
                message.tool_messages
                if isinstance(message, messages.MultiToolMessage)
                else [message]
            )
            try:
                response = actor.chat(
                    api_messages(state.system_messages + state.messages),
                    [tool.openai_schema for tool in self.tools],
                )
            except ValueError as exc:
                if str(exc) == "Prompt plus generation budget exceeds max_model_len":
                    raise ModelActionError("Agent context budget exhausted") from exc
                raise
            if response.generation is None:
                raise ValueError("Agent response requires generation provenance")
            generations.append(deepcopy(response.generation))
            if response.generation.get("parse_error"):
                raise ModelActionError("Agent emitted malformed tool markup")
            calls = []
            for call in response.tool_calls:
                try:
                    arguments = json.loads(call.arguments)
                    if not isinstance(arguments, dict):
                        raise TypeError("Tool arguments must be an object")
                except (ValueError, TypeError) as exc:
                    raise ModelActionError(
                        "Agent emitted invalid tool arguments"
                    ) from exc
                calls.append(
                    messages.ToolCall(id=call.id, name=call.name, arguments=arguments)
                )
            return messages.AssistantMessage(
                role="assistant", content=response.content, tool_calls=calls or None
            )

    return TokenAgent(tools=tools, domain_policy=policy, llm="local-frozen-policy")


def build_user(chat, task, tools):
    messages = module("data_model.message")
    base = module("user.user_simulator").UserSimulator

    class MeteredUser(base):
        def _generate_next_message(self, message, state):
            if isinstance(message, messages.MultiToolMessage):
                state.messages.extend(message.tool_messages)
            elif (
                isinstance(message, messages.ToolMessage)
                or message.has_content()
                or message.is_tool_call()
            ):
                state.messages.append(message)
            response = chat.generate(
                api_messages(state.system_messages + state.flip_roles()),
                [tool.openai_schema for tool in self.tools] if self.tools else None,
            )
            generated = response["message"]
            calls = [
                messages.ToolCall(
                    id=call["id"],
                    name=call["function"]["name"],
                    arguments=json.loads(call["function"]["arguments"]),
                    requestor="user",
                )
                for call in generated.get("tool_calls") or []
            ]
            return messages.UserMessage(
                role="user",
                content=generated.get("content"),
                tool_calls=calls or None,
                usage=response["usage"],
            )

    return MeteredUser(
        llm=chat.spec["model"], instructions=task.user_scenario, tools=tools or None
    )


class Tau2Episode:
    def __init__(
        self, domain, task_id, actor, user, judge, seed, max_steps=100, timeout=600
    ):
        registry = module("registry").registry
        self.domain, self.judge = domain, judge
        task = next(
            (
                task
                for task in registry.get_tasks_loader(domain)()
                if task.id == task_id
            ),
            None,
        )
        if task is None:
            raise ValueError("Unknown public task ID")
        self.task: Any = task
        self.environment = registry.get_env_constructor(domain)()
        tools = self.environment.get_tools()
        user_tools = (
            self.environment.get_user_tools(include=self.task.user_tools)
            if self.environment.user_tools
            else []
        )
        self.generations = []
        self.orchestrator: Any = module("orchestrator.orchestrator").Orchestrator(
            domain=domain,
            agent=build_agent(
                actor, tools, self.environment.get_policy(), self.generations
            ),
            user=build_user(user, self.task, user_tools),
            environment=self.environment,
            task=self.task,
            max_steps=max_steps,
            seed=seed,
            timeout=timeout,
            validate_communication=True,
        )

    def reset(self):
        orchestrator = self.orchestrator
        orchestrator._run_start_time = module("utils.utils").get_now()
        orchestrator._run_start_perf = time.perf_counter()
        orchestrator.initialize()

    def step(self):
        self.orchestrator.step()
        self.orchestrator._check_termination()

    def run(self):
        malformed = None
        try:
            self.reset()
            while not self.orchestrator.done:
                try:
                    self.step()
                except ModelActionError as exc:
                    malformed = str(exc)
                    break
            if malformed:
                reason = (
                    "agent_context_limit"
                    if malformed == "Agent context budget exhausted"
                    else "malformed_agent_action"
                )
                return {
                    "reward": 0.0,
                    "eligible": True,
                    "termination_reason": reason,
                    "turns": self.generations,
                    "model_error": malformed,
                }
            simulation = self.orchestrator._finalize()
            reason = simulation.termination_reason.value
            if reason in ("user_error", "timeout"):
                return {
                    "reward": None,
                    "eligible": False,
                    "termination_reason": reason,
                    "turns": self.generations,
                }
            expectations = (
                self.task.evaluation_criteria.nl_assertions
                if self.task.evaluation_criteria
                else []
            )
            token = JUDGE.set((self.judge, expectations or []))
            try:
                evaluator = module("evaluator.evaluator")
                scored = evaluator.evaluate_simulation(
                    simulation,
                    self.task,
                    evaluator.EvaluationType.ALL,
                    False,
                    self.domain,
                )
            finally:
                JUDGE.reset(token)
            if not math.isfinite(scored.reward) or not 0 <= scored.reward <= 1:
                raise ValueError(
                    "Official reward must be finite and between zero and one"
                )
            return {
                "reward": scored.reward,
                "eligible": True,
                "termination_reason": reason,
                "turns": self.generations,
                "official_reward": scored.model_dump(mode="json"),
                "simulation": simulation.model_dump(mode="json"),
            }
        finally:
            self.orchestrator._cleanup()
