[English](local-testing.md) | [中文](local-testing.zh-CN.md)

# 本地测试与 adapter 对话

## 已保存产物

configs/local/imported_models.json 按 SHA-256 选择已校验的 SFT 对照模型或完成 8 次更新的 GRPO adapter。原始下载、优化器状态、分词器文件和评估轨迹保留在 runs/imported/。基座模型为 Qwen/Qwen3.5-2B，版本为 15852e8c16360a2fea060d615a32b45270f8a8fc。权重由 Hugging Face 缓存管理，可独立于 A800 主机下载。

本地对话命令检验推理并显示建议的工具调用；它不执行工具，也不复现环境任务成功率。

## CPU 回归

在仓库根目录使用 PowerShell 7 运行以下命令。根目录 .venv 保留 CPU 测试环境和 PyTorch 2.15.0。

~~~powershell
uv run --no-sync python tools/verify_docs.py
uv run --frozen --extra sft --extra llm pytest -q
uv run --no-sync ty check
uvx ruff@0.17.4 check .
uvx ruff@0.17.4 format --check .
~~~

公开 tau2 集成测试需要独立的固定版本运行时和已准备的源数据。缺少源数据环境时，默认测试集会将这些测试报告为跳过。专门的环境验收参见公开 tau2 工作流。CPU 回归不调用付费 API。

## 独立本地 GPU 环境

runtime/local/ 为本地推理固定 Python 3.12、带 CUDA 12.8 的 PyTorch 2.11.0、Transformers 5.22.2 和 PEFT 0.21.2。这与本机 RTX 5060 Laptop GPU 的已安装驱动能力及 8 GB 显存对应。训练环境及其 PyTorch 2.15.0 保持独立。本地推理环境不能作为精确复现训练数值的证据。

~~~powershell
uv sync --frozen --project runtime/local --python 3.12
uv run --no-sync --project runtime/local python scripts/chat_local.py --model sft --download --prompt "Hello. What can you help me with?" --max-new-tokens 64
~~~

首次调用会在缺少权重时下载固定版本基座。之后的命令使用现有缓存，不需要连接 A800 或外部模型 API。默认上下文预算为 4096 个 token，包含生成部分。命令会显式拒绝超限请求，并在加载基座前校验 adapter 哈希。GPU 显存占用也取决于其他桌面应用。

## 交互对话与工具调用冒烟测试

~~~powershell
uv run --no-sync --project runtime/local python scripts/chat_local.py --model sft
uv run --no-sync --project runtime/local python scripts/chat_local.py --model grpo
~~~

输入 /reset 清空对话历史，输入 /exit 退出。每条命令加载一个冻结的 adapter。可使用 --device cpu 进行 CPU 推理，其速度较慢并使用系统内存。默认设备在 CUDA 可用时选择 CUDA。

~~~powershell
uv run --no-sync --project runtime/local python scripts/chat_local.py --model sft --request configs/local/tool_smoke.json --max-new-tokens 64
uv run --no-sync --project runtime/local python scripts/chat_local.py --model grpo --request configs/local/tool_smoke.json --max-new-tokens 64
~~~

该请求提供只读的订单状态工具 schema，并询问订单 ORD-123。检查生成的工具名称与 order_id 参数是否正确。测试不会连接任何订单系统。需要可复现记录时，添加 --output 并指定 results/local/ 下的新 JSON 路径；输出包含准确 token ID、延迟、GPU 显存、模型版本和 adapter 哈希。已有输出路径会被拒绝。
