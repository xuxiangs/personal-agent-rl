from __future__ import annotations

import json
import math
import os
import threading
import time
import uuid
from hashlib import sha256
from pathlib import Path
from typing import Any


class BudgetExceeded(RuntimeError):
    pass


class BudgetLedger:
    def __init__(self, path: Path, limit_cny: float):
        if not math.isfinite(limit_cny) or limit_cny <= 0:
            raise ValueError("API budget must be positive and finite")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handoff_path = self.path.with_suffix(self.path.suffix + ".handoff.json")
        self.blocked_path = self.path.with_suffix(self.path.suffix + ".blocked")
        if self.handoff_path.exists():
            raise RuntimeError("API budget is frozen for transfer to another host")
        self.lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        self.lock_fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(
            self.lock_fd,
            json.dumps(
                {"pid": os.getpid(), "ledger": str(self.path.resolve())}
            ).encode(),
        )
        os.fsync(self.lock_fd)
        self.lock = threading.Lock()
        try:
            if self.handoff_path.exists():
                raise RuntimeError("API budget is frozen for transfer to another host")
            if self.blocked_path.exists():
                raise BudgetExceeded("API budget is blocked pending usage review")
            self.state: dict = (
                json.loads(self.path.read_text(encoding="utf-8"))
                if self.path.exists()
                else {"limit_cny": limit_cny, "spent_cny": 0.0, "requests": {}}
            )
            if self.state["limit_cny"] != limit_cny:
                raise ValueError("Existing API budget limit differs")
            if set(self.state) != {"limit_cny", "spent_cny", "requests"}:
                raise ValueError("Invalid API budget ledger fields")
            spent = self.state["spent_cny"]
            if (
                type(spent) not in (int, float)
                or not math.isfinite(spent)
                or not 0 <= spent <= limit_cny
            ):
                raise ValueError("Invalid API budget spending record")
            if not isinstance(self.state["requests"], dict):
                raise TypeError("API budget requests must be an object")
            for row in self.state["requests"].values():
                if (
                    row["status"] not in ("reserved", "settled")
                    or not math.isfinite(row["reserved_cny"])
                    or row["reserved_cny"] <= 0
                ):
                    raise ValueError("Invalid API request reservation")
                if (
                    row["status"] == "settled"
                    and not 0 <= row["charged_cny"] <= row["reserved_cny"]
                ):
                    raise ValueError("Invalid settled API request")
            settled = sum(
                row["charged_cny"]
                for row in self.state["requests"].values()
                if row["status"] == "settled"
            )
            pending = sum(
                row["reserved_cny"]
                for row in self.state["requests"].values()
                if row["status"] == "reserved"
            )
            if (
                not math.isclose(settled, spent, abs_tol=1e-10)
                or spent + pending > limit_cny + 1e-10
            ):
                raise ValueError("API budget totals do not reconcile")
            self._save()
        except BaseException:
            self.close()
            raise

    def _save(self):
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps(self.state, indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.path)

    def reserve(self, amount: float, role: str) -> str:
        if not math.isfinite(amount) or amount <= 0:
            raise ValueError("Reservation must be positive and finite")
        with self.lock:
            if self.blocked_path.exists():
                raise BudgetExceeded("API budget is blocked pending usage review")
            reserved = sum(
                row["reserved_cny"]
                for row in self.state["requests"].values()
                if row["status"] != "settled"
            )
            if self.state["spent_cny"] + reserved + amount > self.state["limit_cny"]:
                raise BudgetExceeded("API budget cannot cover the next request")
            key = uuid.uuid4().hex
            self.state["requests"][key] = {
                "role": role,
                "status": "reserved",
                "reserved_cny": amount,
            }
            self._save()
            return key

    def settle(self, key: str, amount: float, usage: dict, provenance=None):
        with self.lock:
            row = self.state["requests"][key]
            if row["status"] != "reserved":
                raise ValueError("Request has already been settled")
            if not math.isfinite(amount) or amount < 0:
                raise ValueError("Reported API usage exceeds its reservation")
            if amount > row["reserved_cny"]:
                self.blocked_path.write_text(
                    "Reported usage exceeds the declared request bound. Review provider accounting before further requests.\n",
                    encoding="utf-8",
                )
                raise BudgetExceeded(
                    "Reported API usage exceeds its reservation; budget blocked"
                )
            row.update(status="settled", charged_cny=amount, usage=usage)
            if provenance is not None:
                row["provenance"] = provenance
            self.state["spent_cny"] += amount
            self._save()

    def record_failure(self, key: str, error_type: str, http_status, attempt: int):
        with self.lock:
            self.state["requests"][key]["failure"] = {
                "error_type": error_type,
                "http_status": http_status,
                "attempt": attempt,
            }
            self._save()

    def close(self):
        descriptor = getattr(self, "lock_fd", None)
        if descriptor is not None:
            os.close(descriptor)
            self.lock_fd = None
            self.lock_path.unlink()


def freeze_for_transfer(path: Path, destination: str):
    state = json.loads(path.read_text(encoding="utf-8"))
    ledger = BudgetLedger(path, state["limit_cny"])
    try:
        record = {
            "destination": destination,
            "ledger_sha256": sha256(path.read_bytes()).hexdigest(),
            "status": "local_spending_frozen",
        }
        with ledger.handoff_path.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(record, indent=2) + "\n")
        return record
    finally:
        ledger.close()


class BudgetedChat:
    def __init__(self, spec: dict, ledger: BudgetLedger, role: str, client=None):
        from openai import OpenAI

        self.spec, self.ledger, self.role = spec, ledger, role
        allowed = {
            "base_url",
            "api_key_env",
            "model",
            "max_tokens",
            "timeout",
            "input_usd_per_million",
            "output_usd_per_million",
            "usd_to_cny",
            "billing_multiplier",
            "max_attempts",
            "retry_delay_seconds",
            "disable_thinking",
        }
        if set(spec) - allowed:
            raise ValueError(
                "Unknown API settings; credentials belong in environment variables"
            )
        for field in (
            "input_usd_per_million",
            "output_usd_per_million",
            "usd_to_cny",
            "billing_multiplier",
        ):
            value = spec[field]
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{field} must be positive and finite")
        if type(spec["max_tokens"]) is not int or spec["max_tokens"] < 1:
            raise ValueError("max_tokens must be a positive integer")
        self.max_attempts = spec.get("max_attempts", 1)
        self.disable_thinking = spec.get("disable_thinking", False)
        if type(self.disable_thinking) is not bool:
            raise ValueError("disable_thinking must be a boolean")
        self.retry_delay = spec.get("retry_delay_seconds", 10)
        if type(self.max_attempts) is not int or not 1 <= self.max_attempts <= 3:
            raise ValueError("max_attempts must be an integer between one and three")
        if (
            type(self.retry_delay) not in (int, float)
            or not math.isfinite(self.retry_delay)
            or not 1 <= self.retry_delay <= 60
        ):
            raise ValueError("retry_delay_seconds must be between one and sixty")
        self.client = client or OpenAI(
            base_url=spec["base_url"],
            api_key=os.environ[spec["api_key_env"]],
            timeout=spec.get("timeout", 60),
            max_retries=0,
        )

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        s = self.spec
        return (
            (
                prompt_tokens * s["input_usd_per_million"]
                + completion_tokens * s["output_usd_per_million"]
            )
            * s["usd_to_cny"]
            * s["billing_multiplier"]
            / 1_000_000
        )

    def generate(self, messages: list[dict], tools=None) -> dict:
        from openai import OpenAIError

        payload: dict[str, Any] = {
            "messages": messages,
            **({"tools": tools} if tools else {}),
        }
        prompt_bound = (
            len(json.dumps(payload, ensure_ascii=False).encode("utf-8")) + 2048
        )
        if self.disable_thinking:
            payload["extra_body"] = {"thinking": {"type": "disabled"}}
        response: Any = None
        reservation = ""
        for attempt in range(self.max_attempts):
            reservation = self.ledger.reserve(
                self.cost(prompt_bound, self.spec["max_tokens"]), self.role
            )
            try:
                response = self.client.chat.completions.create(
                    model=self.spec["model"],
                    temperature=0,
                    max_tokens=self.spec["max_tokens"],
                    stream=False,
                    **payload,
                )
                break
            except (OpenAIError, OSError) as exc:
                status = getattr(exc, "status_code", None)
                self.ledger.record_failure(
                    reservation, type(exc).__name__, status, attempt + 1
                )
                headers = getattr(getattr(exc, "response", None), "headers", {})
                try:
                    retry_after = float(headers.get("retry-after", 0))
                    if not math.isfinite(retry_after) or retry_after < 0:
                        raise ValueError("Invalid retry delay")
                    delay = max(
                        self.retry_delay * 2**attempt,
                        retry_after,
                    )
                except (TypeError, ValueError):
                    delay = math.inf
                if (
                    attempt + 1 == self.max_attempts
                    or status not in (429, 500, 502, 503, 504)
                    or not math.isfinite(delay)
                    or delay > 60
                ):
                    raise RuntimeError(
                        f"{self.role} API request failed ({type(exc).__name__}, HTTP {status}); reservation retained"
                    ) from None
                time.sleep(delay)
        data = response.model_dump()
        usage = data.get("usage") or {}
        prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
        if (
            type(prompt) is not int
            or prompt < 0
            or type(completion) is not int
            or completion < 0
        ):
            raise ValueError("API response requires nonnegative token usage")
        self.ledger.settle(
            reservation,
            self.cost(prompt, completion),
            usage,
            {
                "requested_model": self.spec["model"],
                "returned_model": data.get("model"),
                "request_id": data.get("id"),
                "base_url": self.spec["base_url"],
            },
        )
        if len(data.get("choices", [])) != 1:
            raise ValueError("API response requires exactly one choice")
        choice = data["choices"][0]
        if choice.get("finish_reason") not in ("stop", "tool_calls"):
            raise ValueError("Simulator or judge response did not finish normally")
        return {
            "message": choice["message"],
            "usage": usage,
            "request_id": data.get("id"),
        }

    def close(self):
        self.client.close()
