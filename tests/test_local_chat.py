import json
from types import SimpleNamespace

import pytest

from pa_rl.runtime.local_chat import generate, load_session, read_request


def test_local_request_preserves_tool_schemas_and_rejects_invalid_roles(tmp_path):
    path = tmp_path / "request.json"
    request = {
        "messages": [{"role": "user", "content": "Find my order"}],
        "tools": [{"type": "function", "function": {"name": "lookup"}}],
    }
    path.write_text(json.dumps(request), encoding="utf-8")
    assert read_request(path) == request
    request["messages"][0]["role"] = "unknown"
    path.write_text(json.dumps(request), encoding="utf-8")
    with pytest.raises(ValueError, match="supported role"):
        read_request(path)


def test_local_adapter_integrity_precedes_base_model_loading(tmp_path):
    for module in ("torch", "peft", "huggingface_hub"):
        pytest.importorskip(module)
    (tmp_path / "adapter_model.safetensors").write_bytes(b"changed")
    config = {"adapters": {"sft": {"path": str(tmp_path), "sha256": "0" * 64}}}
    with pytest.raises(ValueError, match="verified imported artifact"):
        load_session(config, "sft", "cpu", False)


def test_local_context_overflow_is_rejected_before_generation():
    torch = pytest.importorskip("torch")

    class Batch(dict):
        def to(self, device):
            return self

    tokenizer = SimpleNamespace(
        apply_chat_template=lambda *args, **kwargs: Batch(
            input_ids=torch.tensor([[1, 2, 3]])
        )
    )
    model = SimpleNamespace(device=torch.device("cpu"))
    with pytest.raises(ValueError, match="context budget"):
        generate(
            model, tokenizer, {"messages": [{"role": "user", "content": "Test"}]}, 2, 4
        )
