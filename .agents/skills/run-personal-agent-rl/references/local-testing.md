[English](local-testing.md) | [Chinese](local-testing.zh-CN.md)

# Local testing and adapter chat

## Saved artifacts

configs/local/imported_models.json selects the verified SFT control or the 8-update GRPO adapter by SHA-256. The original imports, optimizer state, tokenizer files, and evaluation traces remain under runs/imported/. The base model is Qwen/Qwen3.5-2B at revision 15852e8c16360a2fea060d615a32b45270f8a8fc. Weights are cached by Hugging Face and can be downloaded independently of the A800 host.

The local chat command tests inference and displays proposed tool calls; it does not execute tools or reproduce environment task success.

## CPU regression

Run these commands from the repository root in PowerShell 7. The root .venv retains the CPU test environment and PyTorch 2.15.0.

~~~powershell
uv run --no-sync python tools/verify_docs.py
uv run --frozen --extra sft --extra llm pytest -q
uv run --no-sync ty check
uvx ruff@0.17.4 check .
uvx ruff@0.17.4 format --check .
~~~

The public tau2 integration tests require their separate pinned runtime and prepared source. The default suite reports those tests as skipped when the source environment is absent. Use the public tau2 workflow for dedicated environment acceptance. CPU regressions do not call paid APIs.

## Isolated local GPU environment

runtime/local/ pins Python 3.12, PyTorch 2.11.0 with CUDA 12.8, Transformers 5.22.2, and PEFT 0.21.2 for local inference. This matches the installed driver capability of the RTX 5060 Laptop GPU with 8 GB VRAM. The training environment and its PyTorch 2.15.0 remain separate. Do not use the local inference environment to claim exact reproduction of training numerics.

~~~powershell
uv sync --frozen --project runtime/local --python 3.12
uv run --no-sync --project runtime/local python scripts/chat_local.py --model sft --download --prompt "Hello. What can you help me with?" --max-new-tokens 64
~~~

The first call downloads the pinned base weights if they are absent. Subsequent commands use the existing cache and require no A800 connection or external model API. The default context budget is 4096 tokens including generation. The command rejects overflow explicitly and verifies the adapter hash before loading the base model. GPU memory usage also depends on other desktop applications.

## Interactive chat and tool-call smoke

~~~powershell
uv run --no-sync --project runtime/local python scripts/chat_local.py --model sft
uv run --no-sync --project runtime/local python scripts/chat_local.py --model grpo
~~~

Enter /reset to clear conversation history and /exit to quit. Each command loads one frozen adapter. Use --device cpu for CPU inference, which is slower and uses system RAM. The default device selects CUDA when available.

~~~powershell
uv run --no-sync --project runtime/local python scripts/chat_local.py --model sft --request configs/local/tool_smoke.json --max-new-tokens 64
uv run --no-sync --project runtime/local python scripts/chat_local.py --model grpo --request configs/local/tool_smoke.json --max-new-tokens 64
~~~

The request supplies a read-only order-status tool schema and asks about order ORD-123. Inspect whether the proposed tool name and order_id argument are correct. No order system is contacted. For reproducible records, add --output with a fresh JSON path under results/local/; output includes exact token IDs, latency, GPU memory, model revision, and adapter hash. Existing output paths are rejected.
