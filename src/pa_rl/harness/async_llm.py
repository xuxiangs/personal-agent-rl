from __future__ import annotations

import asyncio
import json
import math
import os
import threading
import time
import uuid
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from typing import Any, NotRequired, Protocol, TypedDict

from .llm import AssistantTurn, ToolCall
from .template import parse_xml_tool_calls
from .tokenizer import InferenceTokenizer, load_tokenizer

TOKEN_SAMPLING = {
    "top_k": -1,
    "min_p": 0.0,
    "repetition_penalty": 1.0,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
}


class FrozenPolicyError(ValueError):
    pass


class SamplingRequest(TypedDict):
    model: str
    temperature: float
    top_p: float
    max_tokens: int
    seed: NotRequired[int]


class AsyncLLM(Protocol):
    async def achat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        *,
        seed: int | None = None,
        session_id: str | None = None,
    ) -> AssistantTurn: ...


@dataclass
class BoundAsyncLLM:
    parent: AsyncLLM
    seed: int
    session_id: str

    async def achat(
        self, messages: list[dict], tools: list[dict] | None = None
    ) -> AssistantTurn:
        return await self.parent.achat(
            messages, tools, seed=self.seed, session_id=self.session_id
        )


class AsyncOpenAICompatLLM:
    def __init__(
        self, spec: dict, tokenizer: InferenceTokenizer | None = None, clients=None
    ):
        from openai import AsyncOpenAI

        self.spec = deepcopy(spec)
        self.model = spec["model"]
        self.policy_version = spec.get("policy_version", self.model)
        self.backend = spec.get("backend", "chat")
        if self.backend not in ("chat", "vllm_tokens"):
            raise ValueError("backend must be chat or vllm_tokens")
        if self.backend == "vllm_tokens" and any(
            key not in TOKEN_SAMPLING or value != TOKEN_SAMPLING[key]
            for key, value in spec.get("extra_body", {}).items()
        ):
            raise ValueError(
                "Token sampling requires unmodified policy logits; unsupported extra_body settings"
            )
        concurrency = spec.get("max_inflight", 8)
        if type(concurrency) is not int or concurrency < 1:
            raise ValueError("max_inflight must be a positive integer")
        self.semaphore = asyncio.Semaphore(concurrency)
        urls = spec.get("base_urls") or [
            spec.get("base_url", "http://127.0.0.1:8001/v1")
        ]
        if not urls or any(not isinstance(url, str) for url in urls):
            raise ValueError("At least one inference URL is required")
        self.clients = clients or [
            AsyncOpenAI(
                base_url=url,
                api_key=os.environ.get(
                    spec.get("api_key_env", "OPENAI_API_KEY"), "EMPTY"
                ),
                timeout=spec.get("timeout", 120.0),
                max_retries=0,
            )
            for url in urls
        ]
        self.tokenizer = tokenizer
        self.tokenizer_lock = threading.Lock()
        self.observed_weight_versions: dict[int, Any] = {}
        if self.backend == "vllm_tokens" and self.tokenizer is None:
            model = spec["tokenizer"]
            self.tokenizer = load_tokenizer(
                model["name"], revision=model["revision"], trust_remote_code=False
            )
        self.metrics = {
            "requests": 0,
            "errors": 0,
            "request_seconds": 0.0,
            "queue_seconds": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "inflight": 0,
            "peak_inflight": 0,
        }

    def bind(self, seed: int, session_id: str):
        return BoundAsyncLLM(self, seed, session_id)

    async def close(self):
        await asyncio.gather(*(client.close() for client in self.clients))

    def _require_tokenizer(self) -> InferenceTokenizer:
        if self.tokenizer is None:
            raise ValueError("Token backend requires a tokenizer")
        return self.tokenizer

    def _prompt_ids(self, messages, tools) -> list[int]:
        tokenizer = self._require_tokenizer()
        normalized = deepcopy(messages)
        for message in normalized:
            for call in message.get("tool_calls", []):
                args = call["function"]["arguments"]
                if isinstance(args, str):
                    call["function"]["arguments"] = json.loads(args)
        with self.tokenizer_lock:
            text = tokenizer.apply_chat_template(
                normalized,
                tools=tools or [],
                tokenize=False,
                add_generation_prompt=True,
                **self.spec.get("template_kwargs", {"enable_thinking": False}),
            )
            if not isinstance(text, str):
                raise TypeError("Single-conversation chat template must return text")
            return tokenizer.encode(text, add_special_tokens=False)

    async def achat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        *,
        seed: int | None = None,
        session_id: str | None = None,
    ) -> AssistantTurn:
        session_id = session_id or uuid.uuid4().hex
        endpoint = int(sha256(session_id.encode()).hexdigest()[:8], 16) % len(
            self.clients
        )
        queued = time.perf_counter()
        async with self.semaphore:
            queue_s = time.perf_counter() - queued
            self.metrics["queue_seconds"] += queue_s
            self.metrics["requests"] += 1
            self.metrics["inflight"] += 1
            self.metrics["peak_inflight"] = max(
                self.metrics["peak_inflight"], self.metrics["inflight"]
            )
            start = time.perf_counter()
            try:
                common: SamplingRequest = {
                    "model": self.model,
                    "temperature": self.spec.get("temperature", 1.0),
                    "top_p": self.spec.get("top_p", 1.0),
                    "max_tokens": self.spec.get("max_tokens", 1024),
                }
                if seed is not None:
                    common["seed"] = seed
                extra = dict(self.spec.get("extra_body", {}))
                if self.backend == "vllm_tokens":
                    prompt_ids = await asyncio.to_thread(
                        self._prompt_ids, messages, tools
                    )
                    if len(prompt_ids) + common["max_tokens"] > self.spec.get(
                        "max_model_len", 16384
                    ):
                        raise ValueError(
                            "Prompt plus generation budget exceeds max_model_len"
                        )
                    extra.update(
                        {
                            "return_token_ids": True,
                            "return_tokens_as_token_ids": True,
                            "return_weight_versions": True,
                            "skip_special_tokens": False,
                            "stop_token_ids": [self._require_tokenizer().eos_token_id],
                            **TOKEN_SAMPLING,
                            "session_id": session_id,
                        }
                    )
                    response = await self.clients[endpoint].completions.create(
                        prompt=prompt_ids, logprobs=0, extra_body=extra, **common
                    )
                    turn = self._token_turn(
                        response.model_dump(), prompt_ids, tools, common, endpoint
                    )
                else:
                    chat_request: dict[str, Any] = {
                        **common,
                        "messages": messages,
                        **({"tools": tools} if tools else {}),
                        "extra_body": extra,
                    }
                    response = await self.clients[endpoint].chat.completions.create(
                        **chat_request,
                    )
                    choice = response.choices[0]
                    calls = [
                        ToolCall(c.id, c.function.name, c.function.arguments or "{}")
                        for c in choice.message.tool_calls or []
                    ]
                    turn = AssistantTurn(
                        choice.message.content,
                        calls,
                        response.usage.model_dump() if response.usage else {},
                        {
                            "format": "chat_metadata_v1",
                            "policy_version": self.policy_version,
                            "request_id": response.id,
                            "finish_reason": choice.finish_reason,
                            "endpoint_index": endpoint,
                        },
                    )
                assert turn.generation is not None
                turn.generation.update(
                    {
                        "request_seconds": time.perf_counter() - start,
                        "queue_seconds": queue_s,
                    }
                )
                for key in ("prompt_tokens", "completion_tokens"):
                    self.metrics[key] += turn.usage.get(key, 0)
                return turn
            except Exception:
                self.metrics["errors"] += 1
                raise
            finally:
                self.metrics["request_seconds"] += time.perf_counter() - start
                self.metrics["inflight"] -= 1

    def _token_turn(
        self, response, prompt_ids, tools, sampling, endpoint
    ) -> AssistantTurn:
        if response.get("model") != self.model:
            raise FrozenPolicyError("Unexpected served model")
        if len(response.get("choices", [])) != 1:
            raise ValueError("Unexpected completion count")
        choice = response["choices"][0]
        ids = choice.get("token_ids")
        returned_prompt = choice.get("prompt_token_ids")
        logprobs = (choice.get("logprobs") or {}).get("token_logprobs")
        if returned_prompt is not None and returned_prompt != prompt_ids:
            raise ValueError("Server prompt token IDs differ from submitted IDs")
        if (
            not isinstance(ids, list)
            or not ids
            or not isinstance(logprobs, list)
            or len(ids) != len(logprobs)
        ):
            raise ValueError("Aligned raw response token IDs and logprobs are required")
        if any(type(x) is not int or x < 0 for x in ids) or any(
            not isinstance(x, (int, float)) or not math.isfinite(x) or x > 1e-5
            for x in logprobs
        ):
            raise ValueError("Invalid sampled token IDs or logprobs")
        spans = choice.get("weight_versions")
        if spans:
            cursor, versions = 0, set()
            for span in spans:
                if span["start"] != cursor or not cursor < span["end"] <= len(ids):
                    raise ValueError("Invalid server weight-version token ranges")
                versions.add(span["version"])
                cursor = span["end"]
            if cursor != len(ids) or len(versions) != 1:
                raise FrozenPolicyError("Completion crossed a policy version boundary")
            version = next(iter(versions))
            previous = self.observed_weight_versions.setdefault(endpoint, version)
            if previous != version:
                raise FrozenPolicyError(
                    "Frozen inference server changed weight version"
                )
        tokenizer = self._require_tokenizer()
        with self.tokenizer_lock:
            raw = tokenizer.decode(ids, skip_special_tokens=False)
        if not isinstance(raw, str):
            raise TypeError("Single-sequence tokenizer decode must return text")
        content = raw
        eos_token = tokenizer.eos_token
        if (
            ids[-1] == tokenizer.eos_token_id
            and eos_token
            and content.endswith(eos_token)
        ):
            content = content[: -len(eos_token)]
        content, calls = parse_xml_tool_calls(
            content, tools, id_prefix=response.get("id", "call")
        )
        parse_error = None
        if (
            raw.count("<tool_call>") != raw.count("</tool_call>")
            or raw.count("<tool_call>") != len(calls)
            or raw.count("<parameter=") != raw.count("</parameter>")
            or any(
                marker in content
                for marker in (
                    "<tool_call",
                    "</tool_call",
                    "<function",
                    "</function",
                    "<parameter",
                    "</parameter",
                )
            )
        ):
            parse_error, content, calls = "incomplete_tool_markup", raw, []
        return AssistantTurn(
            content,
            calls,
            response.get("usage")
            or {"prompt_tokens": len(prompt_ids), "completion_tokens": len(ids)},
            {
                "format": "token_turn_v1",
                "policy_version": self.policy_version,
                "model": self.model,
                "tokenizer": self.spec.get("tokenizer"),
                "template_kwargs": self.spec.get(
                    "template_kwargs", {"enable_thinking": False}
                ),
                "request_id": response.get("id"),
                "endpoint_index": endpoint,
                "prompt_token_ids": prompt_ids,
                "response_token_ids": ids,
                "response_logprobs": logprobs,
                "response_loss_mask": [1] * len(ids),
                "on_policy_eligible": sampling["temperature"] == 1.0
                and sampling["top_p"] == 1.0,
                "raw_response": raw,
                "finish_reason": choice.get("finish_reason"),
                "parse_error": parse_error,
                "server_weight_versions": spans,
                "sampling": {
                    **sampling,
                    **TOKEN_SAMPLING,
                    "logprobs_mode": "raw_logprobs",
                },
            },
        )
