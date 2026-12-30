from __future__ import annotations

import argparse
import json
import os
import time
from hashlib import sha256
from pathlib import Path
from typing import Any

from ..harness.tokenizer import load_tokenizer
from ..training.lora import load_base_model


def read_request(path: Path):
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict) or set(value) - {"messages", "tools"}:
        raise ValueError("Request must contain messages and optional tools")
    messages = value.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("Request requires a nonempty messages list")
    for row in messages:
        if not isinstance(row, dict) or row.get("role") not in (
            "system",
            "user",
            "assistant",
            "tool",
        ):
            raise ValueError("Each message requires a supported role")
        if not isinstance(row.get("content"), (str, type(None))):
            raise TypeError("Message content must be text or null")
    if "tools" in value and not isinstance(value["tools"], list):
        raise ValueError("Tools must be a list of schemas")
    return value


def load_session(config: dict, name: str, device_name: str, download: bool):
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel

    adapter = Path(config["adapters"][name]["path"])
    weights = adapter / "adapter_model.safetensors"
    with weights.open("rb") as stream:
        digest = sha256(stream.read()).hexdigest()
    if digest != config["adapters"][name]["sha256"]:
        raise ValueError("Local adapter differs from the verified imported artifact")
    base = config["model"]
    snapshot = snapshot_download(
        base["name"],
        revision=base["revision"],
        local_files_only=not download,
        allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"],
    )
    device = (
        "cuda" if device_name == "auto" and torch.cuda.is_available() else device_name
    )
    if device == "auto":
        device = "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable; use the isolated local runtime or --device cpu"
        )
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tokenizer = load_tokenizer(adapter, local_files_only=True, trust_remote_code=False)
    model: Any = load_base_model({"name": snapshot, "revision": None}, dtype, "sdpa")
    model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.to(device).eval()
    provenance = {
        "model": base,
        "adapter": str(adapter),
        "adapter_sha256": digest,
        "device": device,
        "dtype": str(dtype),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
    }
    return model, tokenizer, provenance


def generate(model, tokenizer, request, max_new_tokens, max_context):
    import torch

    if max_new_tokens < 1 or max_context < 1:
        raise ValueError("Token limits must be positive")
    encoded = tokenizer.apply_chat_template(
        request["messages"],
        tools=request.get("tools"),
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors="pt",
        return_dict=True,
    ).to(model.device)
    prompt_tokens = encoded["input_ids"].shape[1]
    if prompt_tokens + max_new_tokens > max_context:
        raise ValueError(
            "Conversation exceeds the context budget; use /reset or a shorter request"
        )
    started = time.perf_counter()
    if model.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        output = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
    if model.device.type == "cuda":
        torch.cuda.synchronize()
    tokens = output[0, prompt_tokens:].tolist()
    elapsed = time.perf_counter() - started
    return {
        "text": tokenizer.decode(tokens, skip_special_tokens=True),
        "prompt_tokens": prompt_tokens,
        "generated_tokens": len(tokens),
        "finish_reason": "eos"
        if tokens and tokens[-1] == tokenizer.eos_token_id
        else "length",
        "elapsed_seconds": elapsed,
        "tokens_per_second": len(tokens) / elapsed,
        "response_token_ids": tokens,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated()
        if model.device.type == "cuda"
        else None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Chat with a verified local SFT or GRPO adapter. Tool calls are displayed and never executed."
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/local/imported_models.json")
    )
    parser.add_argument("--model", choices=("sft", "grpo"), default="sft")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Allow downloading the pinned base model",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--prompt")
    source.add_argument(
        "--request",
        type=Path,
        help="JSON object with messages and optional tool schemas",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-context", type=int, default=4096)
    parser.add_argument(
        "--output", type=Path, help="Fresh JSON output path for a single request"
    )
    args = parser.parse_args(argv)
    if args.output and not (args.prompt or args.request):
        parser.error("--output requires --prompt or --request")
    if args.output and args.output.exists():
        raise FileExistsError(args.output)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    model, tokenizer, provenance = load_session(
        config, args.model, args.device, args.download
    )
    print(f"Loaded {args.model} on {provenance['device']}.", flush=True)
    if args.prompt or args.request:
        request = (
            read_request(args.request)
            if args.request
            else {"messages": [{"role": "user", "content": args.prompt}]}
        )
        result = {
            "provenance": provenance,
            "request": request,
            **generate(
                model, tokenizer, request, args.max_new_tokens, args.max_context
            ),
        }
        print(result["text"], flush=True)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                json.dump(result, stream, ensure_ascii=False, indent=2)
        return
    request = {"messages": []}
    print(
        "Enter a message. /reset clears history; /exit quits. Tool calls are not executed."
    )
    while True:
        try:
            prompt = input("You> ")
        except (EOFError, KeyboardInterrupt):
            break
        if prompt == "/exit":
            break
        if prompt == "/reset":
            request["messages"].clear()
            continue
        if not prompt.strip():
            continue
        request["messages"].append({"role": "user", "content": prompt})
        try:
            answer = generate(
                model, tokenizer, request, args.max_new_tokens, args.max_context
            )
        except ValueError as exc:
            request["messages"].pop()
            print(str(exc))
            continue
        request["messages"].append({"role": "assistant", "content": answer["text"]})
        print("Assistant> " + answer["text"], flush=True)
