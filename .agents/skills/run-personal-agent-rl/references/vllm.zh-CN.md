[English](vllm.md) | [中文](vllm.zh-CN.md)

# vLLM 推理与并发 Agent 执行

在 Linux NVIDIA 主机上从仓库根目录运行。主环境运行 SFT 和客户端。独立运行时使用自己的锁文件运行 vLLM 0.33.0：该版本要求 torch 2.14.0 且 Transformers 低于 5.21.0；SFT 使用 torch 2.15.0 和 Transformers 5.22.2。两套环境都保持完整。来源：[vLLM 发布元数据](https://pypi.org/project/vllm/0.33.0/)、[服务 API](https://docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/)。

## 安装与启动

~~~bash
uv sync --frozen --extra sft --extra llm --extra kernels
uv sync --project runtime/vllm --frozen
uv run --project runtime/vllm --frozen python scripts/serve_vllm.py --config configs/inference/h800_vllm_1gpu.json --manifest results/inference/base-server.json
~~~

该配置固定 Qwen3.5-2B 的 revision、BF16、TP=1、16K 上下文、前缀缓存、分块 prefill、异步调度、16 条活跃序列和 80% 的设备显存预算。仅语言模型的开关用于服务文本请求。生成默认值来自 vLLM；token 客户端显式控制采样。启动清单记录命令和 GPU 映射。CPU 检查覆盖 --dry-run，GPU 上的服务实测见 [PERFORMANCE.md](../../../../docs/PERFORMANCE.md)。

启动器设置 CUDA_VISIBLE_DEVICES，并把自身解释器所在目录加到 PATH 最前面。FlashInfer 首次启动时用运行时自带的 ninja 和 nvcc 编译采样模块，因此不经 uv run、直接通过 runtime/vllm/.venv/bin/python 启动也能找到这些工具。在一张 A800 上，基座模型和 float32 的 SFT 导出都用该配置启动，并在并发 1、4 和 8 下服务了 32 条公开验证前缀，没有请求错误。删除 FlashInfer 缓存且系统 PATH 中没有 ninja 时，直接通过运行时解释器启动会重新构建采样模块并正常服务请求（results/inference/a800-align-sft1500-v1-server.json）。

对于 SFT 流程导出的 adapter：

~~~bash
uv run --project runtime/vllm --frozen python scripts/serve_vllm.py --config configs/inference/h800_vllm_1gpu.json --model-path runs/export/router-sft-v1 --manifest results/inference/sft-server.json
~~~

启动器读取导出中与策略对应的服务名；无论本地导出是通过配置还是 --model-path 提供，都会检查文件哈希、文件清单、策略身份和导出是否完成。客户端命令接受 --router-spec runs/export/router-sft-v1/client.json。client.json 中的 tokenizer 路径是绝对路径；移动导出后需要更新它。一次采集运行期间服务端保持冻结。切换导出前先结束进行中的请求，并为新策略使用新的输出文件。

在单张 H800 上，先完成训练和导出，再运行推理。进入下一个训练阶段前先释放服务进程。GRPO 循环也按这种方式交替进行两个阶段。

## 多 GPU

每个独立的 TP=1 副本使用单独的终端。各副本加载同一个导出和同一个服务名：

~~~bash
uv run --project runtime/vllm --frozen python scripts/serve_vllm.py --config configs/inference/h800_vllm_1gpu.json --model-path runs/export/router-sft-v1 --gpu-ids 0 --port 8001 --manifest results/inference/replica-0.json
uv run --project runtime/vllm --frozen python scripts/serve_vllm.py --config configs/inference/h800_vllm_1gpu.json --model-path runs/export/router-sft-v1 --gpu-ids 1 --port 8002 --manifest results/inference/replica-1.json
~~~

把 router.base_urls 或导出的 client.json 中的 base_urls 设为这两个端点。稳定的会话哈希让一个 episode 始终落在同一个副本上。测试模型并行时，对单个服务使用 --gpu-ids 0 1 --tensor-parallel-size 2。在分配的设备组上验证 NVLink 拓扑和 NCCL。用相同的模型、任务列表和生成预算比较 TP 与多副本，并依据实测吞吐和延迟选择布局。

Worker 使用自己的端点和冻结版本。configs/eval_vllm.json 包含一个 localhost:8000 的 Worker 示例；执行任务前配置实际的服务。公开对话推理基准只使用 Router。

## 推理基准

服务端运行期间，在主环境中运行客户端：

~~~bash
uv run --frozen --extra sft --extra llm python scripts/benchmark_inference.py --config configs/eval_vllm.json --router-spec runs/export/router-sft-v1/client.json --data data/processed/public-sft-v2/validation.jsonl --requests 32 --max-tokens 128 --concurrency 1 4 8 --out results/inference/sft-throughput.json
~~~

针对固定版本的基座服务时省略 router-spec。每个并发档位先预热所选的全部公开前缀，再测量每秒请求数、每秒生成 token 数、p50/p95 延迟、排队时间和失败数。每条前缀执行一次生成。工具执行和端到端任务质量由 agent 运行器测量。--cold 跳过客户端预热；需要全新服务端缓存的实验时，另行重启服务。基座与 SFT 的请求 ID、token 预算、预热流程和硬件保持一致。

## 下一轮工具调用评测

服务端运行期间，在主环境中运行客户端：

~~~bash
uv run --frozen --extra sft --extra llm python scripts/eval_next_action.py --config configs/eval_vllm.json --router-spec runs/export/router-sft-v1/client.json --data data/processed/public-sft-v2/validation.jsonl --max-tokens 512 --concurrency 16 --out results/eval/next-action-sft.jsonl
~~~

针对固定版本的基座服务时省略 router-spec。每条留出对话中的每个助手轮次，连同它之前的已发布历史，构成一条 prompt；生成采用贪心解码。参考调用按服务端的 XML 格式渲染，并用与模型输出相同的 schema 类型解析，因此示范中的调用可以被精确复现。逐轮 JSONL 保留预测调用和参考调用；.summary.json 文件按来源和整体报告决策准确率、工具轮次的名称准确率与参数完全匹配准确率、文本轮次召回率、格式错误输出、长度截断和请求失败。历史加生成预算超过 max_model_len 的 prompt，对每个策略都记为失败。评分以发布方的示范作为唯一参考，因此合理的替代动作会计为未命中；环境成功率由 agent 运行器测量。

## 采样器与学习器的 logprob 对齐

在主环境中从运行中的导出采样，停止服务，然后在释放出来的 GPU 上对相同的 token ID 重新计算：

~~~bash
uv run --frozen --extra sft --extra llm python scripts/check_logprob_alignment.py sample --router-spec runs/export/router-sft-v1/client.json --data data/processed/public-sft-v2/validation.jsonl --requests 64 --max-tokens 256 --out results/inference/align-sft-samples.jsonl
uv run --frozen --extra sft --extra llm python scripts/check_logprob_alignment.py score --export runs/export/router-sft-v1 --samples results/inference/align-sft-samples.jsonl --out results/inference/align-sft.json
~~~

采样要求使用 token 后端，且 temperature 为 1、top_p 为 1，这样 vLLM 为每个采样 token 返回原始的策略 logprob。评分读取导出清单，拒绝来自其他 policy_version 的样本，并在完全相同的 prompt ID 和 response ID 上评估三种 Transformers 变体：以 BF16 服务的合并权重；BF16 基座加未合并的 adapter，并像 SFT 一样使用 BF16 autocast；以及同一 adapter 在关闭 TF32 的 IEEE FP32 下。报告针对每种变体，分别相对采样器和相对 FP32 参考，给出有符号差、绝对差和逐序列差，重要性比率落在 PPO 裁剪范围之外的比例，以及 k3 KL 估计。A800 实测结果汇总在 [PERFORMANCE.md](../../../../docs/PERFORMANCE.zh-CN.md)。

## Agent 评测与分组 rollout

当前的任务加载器读取本仓库的本地夹具格式。使用已有的夹具 split 验证执行基础设施：

~~~bash
uv run --frozen --extra sft --extra llm python scripts/run_async.py --kind eval --mode router --data data/fixtures/validation --config configs/eval_vllm.json --router-spec runs/export/router-sft-v1/client.json --concurrency 8 --seeds 3 --out results/inference/agent-eval.jsonl
uv run --frozen --extra sft --extra llm python scripts/run_async.py --kind rollout --mode router --data data/fixtures/train --config configs/eval_vllm.json --router-spec runs/export/router-sft-v1/client.json --concurrency 8 --group-size 4 --out results/inference/router-rollouts.jsonl
~~~

把夹具路径替换为已存在的数据集。τ²-bench 官方任务通过[公开 tau2 流程](grpo-tau2.md)运行。

运行器限制并发 episode 数，让每个 SQLite 快照始终留在同一个工作线程上，并通过共享的原生异步客户端发送模型请求。同一 episode 内的工具调用保持依赖顺序。传输失败写入 episode 轨迹，并计入端到端尝试次数。奖励沿用现有的有效性规则。退化分组会被计数，并从策略样本中剔除。消费方取消时会排空未完成的请求并关闭快照。

Token 模式的调用使用 /v1/completions 和本地渲染的 prompt ID。响应保留原始采样 token ID、logprob、EOS、逐轮 prompt、mask、模型别名、采样设置和 policy_version。用于执行的结构化工具调用另行解析得到。On-policy 导出要求覆盖完整轮次，且 temperature=1、top_p=1；截断在 finish_reason 中保持显式。只要服务端返回权重版本区间就进行检查，版本变化会中止冻结策略的采集。来源：[completion 协议](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/entrypoints/openai/completion/protocol.py)、[工具调用](https://docs.vllm.ai/en/latest/features/tool_calling/)。

输出包括所请求的 JSONL、.episodes.jsonl 和 .summary.json。摘要把已完成 episode 的指标与全部尝试的成功率分开，并包含排队时间和推理时间。与这些产物一起收集模型和 tokenizer 的哈希、服务启动清单、worker revision、GPU 清单和各进程的显存占用。

## 基于冻结策略轨迹的 GRPO 更新

采集结束后停止服务，再更新采样这些轨迹的策略所对应的 adapter：

~~~bash
uv run --frozen --extra sft --extra kernels python scripts/train_grpo.py --config configs/grpo/a800_1gpu.json --rollouts results/inference/router-rollouts.jsonl --export runs/export/router-sft-v1 --output runs/grpo/router-grpo-v1
~~~

Trainer 读取导出清单，从其中记录的 adapter 出发，只接受带有该 policy_version 且采样设置未被修改的 token 轮次。每个轮次构成一条序列，采样得到的回复 token 是动作位置，回合的组内优势作用于全部动作位置。裁剪目标在每个累积组内按动作 token 取平均；metrics.jsonl 逐次更新记录 loss、旧策略 KL 估计、平均比率、裁剪比例、熵和梯度范数。用 SFT 的导出命令导出得到的 adapter，即可获得新的 policy_version 用于下一轮采集。CPU 测试覆盖小模型上的更新和优势符号效应，完整模型的 GRPO 运行见 [RESULTS.md](../../../../docs/RESULTS.md)。
