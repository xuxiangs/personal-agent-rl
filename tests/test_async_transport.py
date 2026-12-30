import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("openai")

from pa_rl.harness.async_llm import AsyncOpenAICompatLLM


class TokenizerFixture:
    eos_token = "\x03"
    eos_token_id = 3

    def apply_chat_template(self, messages, **kwargs):
        for message in messages:
            for call in message.get("tool_calls", []):
                assert isinstance(call["function"]["arguments"], dict)
        return json.dumps(messages)

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


def payload(prompt, text, version="v1"):
    ids = list(map(ord, text))
    return {
        "id": "cmpl-fixture",
        "object": "text_completion",
        "created": 1,
        "model": "router",
        "choices": [
            {
                "index": 0,
                "text": text,
                "finish_reason": "stop",
                "token_ids": ids,
                "prompt_token_ids": prompt,
                "weight_versions": [{"version": version, "start": 0, "end": len(ids)}],
                "logprobs": {
                    "tokens": [f"token_id:{i}" for i in ids],
                    "token_logprobs": [-0.1] * len(ids),
                    "text_offset": list(range(len(ids))),
                    "top_logprobs": [{} for _ in ids],
                },
            }
        ],
        "usage": {
            "prompt_tokens": len(prompt),
            "completion_tokens": len(ids),
            "total_tokens": len(prompt) + len(ids),
        },
    }


@pytest.mark.parametrize("operation", ["template", "decode"])
def test_token_backend_rejects_batch_output_for_a_single_sequence(operation):
    class BatchTokenizer(TokenizerFixture):
        def apply_chat_template(self, messages, **kwargs):
            return ["unexpected batch"]

        def decode(self, ids, **kwargs):
            return ["unexpected batch"]

    client = AsyncOpenAICompatLLM(
        {"model": "router", "backend": "vllm_tokens"},
        tokenizer=BatchTokenizer(),
        clients=[object()],
    )
    with pytest.raises(TypeError, match="must return text"):
        if operation == "template":
            client._prompt_ids([{"role": "user", "content": "hello"}], [])
        else:
            client._token_turn(
                payload([1], "answer\x03"),
                [1],
                [],
                {"temperature": 1.0, "top_p": 1.0},
                0,
            )


@pytest.mark.parametrize(
    "extra", [{"top_k": 10}, {"stop": "custom"}, {"repetition_penalty": 1.1}]
)
def test_token_sampling_rejects_configuration_that_changes_policy_logits(extra):
    with pytest.raises(ValueError, match="unmodified policy logits"):
        AsyncOpenAICompatLLM(
            {"model": "fixture", "backend": "vllm_tokens", "extra_body": extra},
            tokenizer=TokenizerFixture(),
        )


def test_real_async_sdk_http_preserves_raw_tool_tokens_and_logprobs():
    requests = []
    raw = "<tool_call>\n<function=read_record>\n<parameter=id>\n123\n</parameter>\n</function>\n</tool_call>\x03"

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            encoded = json.dumps(payload(body["prompt"], raw)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    async def check():
        client = AsyncOpenAICompatLLM(
            {
                "model": "router",
                "policy_version": "frozen-v1",
                "backend": "vllm_tokens",
                "base_url": f"http://127.0.0.1:{server.server_port}/v1",
                "max_tokens": 1000,
            },
            tokenizer=TokenizerFixture(),
        )
        try:
            tools = [
                {
                    "type": "function",
                    "function": {
                        "name": "read_record",
                        "parameters": {
                            "type": "object",
                            "properties": {"id": {"type": "string"}},
                        },
                    },
                }
            ]
            turn = await client.bind(7, "episode").achat(
                [{"role": "user", "content": "read"}], tools
            )
            assert json.loads(turn.tool_calls[0].arguments) == {"id": "123"}
            assert turn.generation["raw_response"] == raw
            assert turn.generation["response_token_ids"][-1] == 3
            assert len(turn.generation["response_logprobs"]) == len(raw)
            assert turn.generation["on_policy_eligible"] is True
            assert requests[0]["logprobs"] == 0 and requests[0]["seed"] == 7
            assert requests[0]["return_token_ids"] is True
            broken = payload(requests[0]["prompt"], raw, "v2")
            with pytest.raises(ValueError, match="changed weight version"):
                client._token_turn(
                    broken,
                    requests[0]["prompt"],
                    tools,
                    {"temperature": 1.0, "top_p": 1.0},
                    0,
                )
            malformed = client._token_turn(
                payload(requests[0]["prompt"], '{"id": "123"}<tool_call>\x03'),
                requests[0]["prompt"],
                tools,
                {"temperature": 1.0, "top_p": 1.0},
                0,
            )
            assert malformed.generation["parse_error"] and not malformed.tool_calls
            from pa_rl.harness.llm import ScriptedLLM, final_turn
            from pa_rl.harness.loop import Harness

            trajectory = Harness({}, []).run(
                ScriptedLLM([malformed, final_turn({"answer": "fixed"})]),
                "system",
                "user",
            )
            assert trajectory.format_errors == 1 and trajectory.final == {
                "answer": "fixed"
            }
        finally:
            await client.close()

    try:
        asyncio.run(check())
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
