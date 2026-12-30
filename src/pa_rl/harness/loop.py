from __future__ import annotations

import inspect
import json
import time
from collections.abc import Callable

from ..errors import ToolError, ToolTimeout
from ..utils import extract_json
from .context import observed_fragments, render_tool_result
from .llm import LLM, ToolCall
from .trajectory import Observation, ToolEvent, Trajectory, call_key

FORMAT_HINT = "System hint: No tool call or valid JSON was found. Call a tool or return one JSON object matching the final-answer format."


class Harness:
    def __init__(
        self,
        tools: dict[str, Callable],
        specs: list[dict],
        max_steps: int = 12,
        max_tool_chars: int = 1500,
        repeat_limit: int = 3,
        max_format_retries: int = 2,
    ):
        self.tools = tools
        self.signatures = {
            name: inspect.signature(tool) for name, tool in tools.items()
        }
        self.specs = specs
        self.max_steps = max_steps
        self.max_tool_chars = max_tool_chars
        self.repeat_limit = repeat_limit
        self.max_format_retries = max_format_retries

    def run(self, llm: LLM, system: str, user: str) -> Trajectory:
        traj = Trajectory()
        traj.add({"role": "system", "content": system}, False)
        traj.add({"role": "user", "content": user}, False)
        seen: dict[str, int] = {}
        for _ in range(self.max_steps):
            turn = llm.chat(traj.messages, self.specs or None)
            self._append_turn(turn, traj)

            if not turn.tool_calls:
                final = (
                    None
                    if (turn.generation or {}).get("parse_error")
                    else extract_json(turn.content)
                )
                if final is not None:
                    traj.final, traj.stop_reason = final, "final"
                    return traj
                traj.format_errors += 1
                if traj.format_errors > self.max_format_retries:
                    traj.stop_reason = "format_error"
                    return traj
                traj.add({"role": "user", "content": FORMAT_HINT}, False)
                continue

            for index, call in enumerate(turn.tool_calls):
                key = call_key(call.name, call.arguments)
                seen[key] = seen.get(key, 0) + 1
                if seen[key] > self.repeat_limit:
                    for pending in turn.tool_calls[index:]:
                        traj.add(
                            {
                                "role": "tool",
                                "tool_call_id": pending.id,
                                "content": "Error: Call cancelled because the repeated-call limit stopped this trajectory. Execution did not occur.",
                            },
                            False,
                        )
                        traj.tool_events.append(
                            ToolEvent(
                                pending.id,
                                pending.name,
                                pending.arguments,
                                status="cancelled",
                                error_type="loop_detected",
                            )
                        )
                    traj.stop_reason = "loop_detected"
                    return traj
                content = self._execute(call, traj)
                event = traj.tool_events[-1]
                if event.status == "env_error" and not event.outcome_unknown:
                    seen[key] -= 1
                traj.add(
                    {"role": "tool", "tool_call_id": call.id, "content": content}, False
                )
        traj.stop_reason = "max_steps"
        return traj

    def _append_turn(self, turn, traj):
        traj.n_steps += 1
        traj.prompt_tokens += turn.usage.get("prompt_tokens", 0)
        traj.completion_tokens += turn.usage.get("completion_tokens", 0)
        msg = {"role": "assistant", "content": turn.content}
        if turn.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments},
                }
                for c in turn.tool_calls
            ]
        traj.add(msg, True)
        if turn.generation is not None:
            traj.generations.append(
                {**turn.generation, "message_index": len(traj.messages) - 1}
            )

    def _execute(self, call: ToolCall, traj: Trajectory) -> str:
        traj.tool_calls += 1
        event = ToolEvent(call.id, call.name, call.arguments)
        traj.tool_events.append(event)
        start = time.perf_counter()
        try:
            return self._execute_recorded(call, traj, event)
        finally:
            event.latency_s = time.perf_counter() - start

    def _execute_recorded(
        self, call: ToolCall, traj: Trajectory, event: ToolEvent
    ) -> str:
        fn = self.tools.get(call.name)
        if fn is None:
            traj.tool_errors += 1
            event.status, event.error_type = "model_error", "unknown_tool"
            return f"Error: Unknown tool {call.name}. Available tools: {', '.join(self.tools)}"
        try:
            args = json.loads(call.arguments or "{}")
            if not isinstance(args, dict):
                raise ValueError("Arguments must be a JSON object")
        except ValueError as e:
            traj.tool_errors += 1
            event.status, event.error_type = "model_error", "invalid_arguments"
            return f"Error: Arguments are not a valid JSON object ({e}). Correct them and retry."
        try:
            self.signatures[call.name].bind(**args)
        except TypeError as e:
            traj.tool_errors += 1
            event.status, event.error_type = "model_error", "invalid_arguments"
            return f"Error: Arguments do not match the tool signature ({e})."
        try:
            result = fn(**args)
            text = render_tool_result(result, self.max_tool_chars)
        except ToolTimeout as e:
            traj.env_failures += 1
            event.status, event.error_type = "env_error", "timeout"
            event.outcome_unknown = e.outcome_unknown
            hint = (
                "The outcome is unknown. Check the state before repeating the operation."
                if e.outcome_unknown
                else "The operation can be retried later."
            )
            return f"Error: Tool timeout ({e}). {hint}"
        except ToolError as e:
            traj.tool_errors += 1
            event.status, event.error_type = "model_error", type(e).__name__
            return f"Error: {e}"
        except Exception as e:
            traj.env_failures += 1
            event.status, event.error_type = "env_error", type(e).__name__
            event.outcome_unknown = True
            return f"Error: Internal tool failure {type(e).__name__}: {e}"
        for start, end, ids in observed_fragments(result, self.max_tool_chars):
            traj.observations.append(
                Observation(len(traj.tool_outputs), start, end, sorted(ids))
            )
            traj.observed_ids = sorted(set(traj.observed_ids) | ids)
        traj.tool_outputs.append([call.name, text])
        return text
