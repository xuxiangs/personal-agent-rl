[English](DISTRIBUTED.md) | [中文](DISTRIBUTED.zh-CN.md)

# 单卡与多卡运行

## 共用流程

不管用几张卡，流程都一样：任务 → Harness → 原始 token 适配器 → SFT 或 GRPO → 校验器与评测。数据切分、奖励和成功标准都不变。SFT 用 PyTorch DDP 扩展，推理用 vLLM 的独立副本，任务由异步客户端并发执行。

完整模型的运行使用了一张 A800 和最多 2 张 RTX PRO 6000，吞吐和显存见 [PERFORMANCE.md](PERFORMANCE.md)。4 卡和 8 卡配置通过了下文的静态检查。

## SFT 与推理

| GPU 数 | SFT 配置 | 每卡 micro-batch | 累积次数 | 全局窗口数 |
| --- | --- | --- | --- | --- |
| 1 | configs/sft/h800_1gpu.json | 2 | 8 | 16 |
| 2 | configs/sft/h800_2gpu.json | 2 | 4 | 16 |
| 4 | configs/sft/h800_4gpu.json | 2 | 2 | 16 |
| 8 | configs/sft/h800_8gpu.json | 2 | 1 | 16 |

单卡直接运行训练脚本，多卡由 torchrun 建立进程组。DDP 下每张卡都保存完整的基座模型，累积期间用 no_sync 跳过同步，只在最后一个 micro-batch 同步 LoRA 梯度。损失按全局监督 token 数归一化。最后一个不完整的批次用零损失行补齐，因此所有 rank 的步数相同，优化目标也与单卡一致。数值核对和数据侧节省见 [PERFORMANCE.md](PERFORMANCE.md)。

推理端由 vLLM 启动器设置 GPU 编号、张量并行规模、端口和导出模型的身份。2B Router 使用多个 TP=1 副本，异步客户端把每个 episode 固定在一个副本上，让 prefix cache 保持命中。单卡时，GRPO 循环交替进行推理服务和训练，每次采集期间服务权重保持冻结。

命令见 [SFT 流程](../.agents/skills/run-personal-agent-rl/references/sft-h800.md) 和 [vLLM 流程](../.agents/skills/run-personal-agent-rl/references/vllm.md)。推理使用 runtime/vllm/uv.lock，训练使用根目录的 uv.lock。

## 资源配置

每份配置描述一种单机设备分配，可以用静态检查验证。本仓库的 GRPO 循环在单卡上运行，所以下表中的 FSDP2 learner 只是分配方案。

| 文件 | learner | rollout | Worker | 节奏 |
| --- | --- | --- | --- | --- |
| h800_1gpu.json | GPU 0，单卡 | 同一张卡，TP=1 | API | 采样与更新交替 |
| h800_2gpu.json | GPU 0–1，FSDP2 | 同一设备池，2 个 TP=1 副本 | API | 同步共置 |
| h800_4gpu.json | GPU 0–3，FSDP2 | 同一设备池，4 个 TP=1 副本 | API | 同步共置 |
| h800_8gpu.json | GPU 0–7，FSDP2 | 同一设备池，8 个 TP=1 副本 | API | 同步共置 |
| h800_8gpu_split.json | GPU 0–3，FSDP2 | GPU 4–5，2 个 TP=1 副本 | GPU 6–7，TP=2 | 同步，设备池分离 |

每份配置都把一轮固定为 8 个 prompt × 4 条采样 = 32 条序列，每卡 micro-batch=1，因此增加 GPU 时工作量不变。

## 几种并行方式

- **DDP** 是 SFT 的数据并行方式。每张卡保存完整权重，只在累积边界同步可训练的 LoRA 梯度。
- **多副本** 并行处理相互独立的 episode。对 2B 模型来说，多个 TP=1 副本比一个切分后的实例更合适。
- **张量并行** 把一个推理实例切到多张卡上。分离设备池的配置把它分给更大的本地 Worker。
- **异步执行** 让不同 episode 的模型请求和工具调用重叠进行。采样与训练从不重叠，所以同一轮的轨迹都来自同一个策略版本。

卡间通信走 NVLink 或 PCIe，设备分配决定每张卡的显存占用。H800 SXM 的 NVLink 上限是 400 GB/s，不到 H100、H200 或 H20 的一半。流程中哪些部分受这个上限影响，见 [GPU_COMPARISON.md](GPU_COMPARISON.md)。

## 静态检查的范围

runtime.resources 检查 GPU 编号、设备池重叠、张量并行整除、全局批量换算、调度约束，以及保存下来的 nvidia-smi topo -m 矩阵。要求 NVLink 的配置，在 learner 组内和每个张量并行组内都必须有直连的 NV 链路。如果主机的 GPU 分组不同，就调整设备分配，或者使用没有这项要求的配置。

检查只根据输入给出 configuration_valid、topology_checked 和 nvlink_verified，不启动进程，也不测量带宽。配置里的编号是宿主机 GPU 编号，因此要记录它们与 CUDA_VISIBLE_DEVICES 的对应关系。用法见[运行 skill](../.agents/skills/run-personal-agent-rl/SKILL.md)。

## 新主机上的检查

1. 记录 GPU 型号、显存、驱动、CUDA 版本和 nvidia-smi topo -m 输出，并确认可见设备与申请的一致。
2. 运行 SFT 主机检查，它会执行一次 BF16 反向传播和 Gated Delta Rule 内核。
3. 运行 2 步 SFT，检查 loss 有限、adapter 张量已更新、冻结权重不变、重载差异为零。
4. 在一份冻结的导出模型上比较采样端与训练端的对数概率。
5. 在几档并发下运行推理压测，再在相同数据、监督 token 和全局批量下比较不同卡数。

硬件报告同时记录吞吐、单次更新耗时、GPU 小时、峰值显存、p95 延迟和任务质量，因为只有在质量和成本相当时，提速才有意义。
