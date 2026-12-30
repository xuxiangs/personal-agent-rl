[English](PERFORMANCE.md) | [中文](PERFORMANCE.zh-CN.md)

# 推理与训练效率

## 执行结构

推理运行在独立环境中的 vLLM 0.33.0 上，Agent 客户端则用 AsyncOpenAI 搭配有并发上限的任务调度器。每个任务各自拿着一份 SQLite 快照，在单一工作线程里完成状态读写，再把模型请求扔进共享事件循环。这样一个任务在等模型吐 token 时，别的任务照样可以并发生成或调工具，同时单个任务内有前后依赖的工具调用依然老老实实按顺序走。

vLLM 配置打开了 prefix caching、chunked prefill 和 async scheduling。多个 TP=1 副本用来并行扛独立任务，而 TP 组则把单个大一点的模型实例切到多卡上。客户端按 session 把请求钉到固定副本上，同时记下排队耗时、请求耗时和原始 token（[vLLM 服务配置](https://docs.vllm.ai/en/latest/cli/serve/)）。

SFT 采用 PyTorch 2.15.0、Transformers 5.22.2 和 PEFT 0.21.2，按明确的 optimizer step 推进，靠 DataLoader 预取和固定内存 CUDA 传输给 GPU 持续喂料。DDP 只在梯度累积末尾跨卡同步梯度；单卡场景下训练与推理分阶段独占显存，互不打架。GRPO 每一轮都从同一份冻结的导出策略采样，下一轮再从新发布的策略采样。

## 已验证的数据侧优化

固定同一批 1,500 条公开训练对话、官方 tokenizer、8K 长度上限和完全相同的助手目标，把同一次用户发言后的多个助手轮次打包进同一个窗口，就能省掉将近一半重复计算的前缀 token：

| 指标 | 逐助手窗口 | 同用户轮次合并窗口 |
| --- | --- | --- |
| 训练窗口 | 9,327 | 5,336 |
| 助手目标 | 9,327 | 9,327 |
| 监督 token | 834,272 | 834,272 |
| 输入 token | 47,953,274 | 27,315,268 |
| 输入 token 降幅 | 基准 | 43.04% |

打包前会逐条核对每个目标的历史前缀，保证因果上下文、监督 token 和 EOS 一个不错。在固定权重、关闭 dropout 的测试里，两种排布算出的 loss 和梯度完全一致。当然，优化器步数和随机 dropout 还是会影响整条训练轨迹，所以做对照时一定会把窗口模式、更新次数和监督 token 预算一并记清。

磁盘占用和无效 padding 也一起瘦身了不少：两个 split 原始的逐助手 JSONL 加起来有 594,352,489 字节，合并后的二进制 token/mask 文件只剩 148,771,140 字节（索引与 tokenizer 另算），训练时直接通过内存映射按需读取。在 batch=2、seed=42 下对比训练集，随机凑批会白白填进 5,169,306 个 padding token，换成 128 大小的长度分桶后直接砍到 160,304 个。这组数字来自数据审计，不是 GPU 计时。

除此之外，我们还接上了只在监督位置算词表投影、按有效 token 归一化累积、BF16、梯度检查点、SDPA、CUDA fused AdamW、固定内存传输和 DataLoader 预取。Linux 下的 kernels extra 固定了 FLA 0.6.0，主机检查里也包含真实的 Gated Delta Rule 反向探针。

## 单卡与多卡的一致性

1/2/4/8 卡四份 SFT 配置全部守住每次更新 16 个窗口：每卡 micro-batch 为 2，累积次数顺次是 8/4/2/1。为了抵消 DDP 默认的梯度平均，每个 rank 把局部损失总和乘以 world size，再除以全局归约后的监督 token 总数，只在最后一个 micro-batch 做跨卡同步（[PyTorch DDP](https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html)）。

本地验收拿两个真实 Gloo 进程跟单进程打擂台，用微型 Qwen3.5 模型和公开样本各跑两步更新、处理完全相同的 142 个监督 token，最终单双进程 adapter 最大差异为 0，重载差异也是 0。下一节给出通过 NCCL 运行的全尺寸模型结果。

## 2026-12-11 RTX PRO 6000 实测

用单卡和双卡 RTX PRO 6000 Blackwell Server Edition 运行 Qwen3.5-2B BF16 LoRA SFT。两次每个优化步处理 16 个窗口，2 卡运行通过主机 SYS 拓扑做 NCCL 通信。两次都更新了 372 个 LoRA 张量，冻结参数保持原样，重载差异为零。见[主机记录](../evidence/sft/pro6000-host.json)、[单卡结果](../evidence/sft/pro6000-ddp-1gpu-20261211-v1/result.json)和[双卡结果](../evidence/sft/pro6000-ddp-2gpu-20261211-v1/result.json)。

| 卡数 | 更新步数 | 输入 token | 监督 token | 训练耗时（秒） | 输入 token/s | 峰值分配显存（GiB） | 验证 CE |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 8 | 639,392 | 20,946 | 149.22 | 4,285 | 10.10 | 0.23436 → 0.21860 |
| 2 | 8 | 698,798 | 22,139 | 42.96 | 16,268 | 10.55 | 0.23436 → 0.21932 |

两次处理的 token 数与梯度累积方式不同。表中吞吐是各次运行的实测值。要比较扩展效率，需要让两次运行在每步使用相同窗口和监督 token。

服务压测使用同一份去除测试集写操作重叠的 SFT 导出和 vLLM 0.33.0。每档并发使用 32 条验证提示，生成上限为 128 token，并在测量前预热。[单副本](../evidence/inference/pro6000-20261211-v1/sft_1gpu_throughput.json)和[双副本](../evidence/inference/pro6000-20261211-v1/sft_2replicas_throughput.json)请求均全部完成。

| 并发 | 单副本请求/秒 | 双副本请求/秒 | 单副本 p95（秒） | 双副本 p95（秒） |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4.08 | 4.59 | 0.547 | 0.346 |
| 4 | 12.01 | 14.27 | 0.575 | 0.383 |
| 8 | 17.73 | 20.05 | 0.732 | 0.507 |
| 16 | 22.80 | 23.46 | 0.906 | 0.863 |

这里测的是预热后的单次生成请求。TP=2 在引擎初始化期间停止，尚无吞吐结果。

采样端与训练端的对齐检查为每个冻结策略使用 64 条提示。相对 BF16 训练端，SFT 与 GRPO 后的 logprob 平均绝对差分别为 0.00928 与 0.00952，k3 KL 分别为 0.000335 与 0.000368。两组请求分别生成 2,777 和 2,685 个响应 token。见[对齐记录](../evidence/evaluation/pro6000-tau2-retail-20261211-v2/grpo.json)。

## 单卡 A800 实测

我们在单张 NVIDIA A800-SXM4-80GB 上测了三档数据规模的全模型 SFT：configs/sft/h800_1gpu.json（1,500 条对话）、configs/sft/a800_1gpu_5k.json（5,000 条对话）和 configs/sft/a800_1gpu_full.json（13,390 条对话）。（第一次跑时单卡配置还叫旧名字 configs/sft/h20_1gpu.json，改名成 h800_1gpu.json 时内容丝毫未动。）三次运行共用相同的 150 条验证对话池、BF16 LoRA r=16、micro-batch 2 和累积 8。需要留意的是，前两次只评了 32 个验证窗口，全量那次评了 256 个，所以验证 CE 只能在窗口集合一致时横向比。运行报告存在 evidence/sft/a800-public-v1、evidence/sft/a800-5k-v2 和[全量记录](../evidence/sft/a800-full-v1/result.json)，主机核对见 evidence/sft/a800-host.json。

| 运行 | 更新数 | 输入 token | 监督 token | 训练墙钟 | 输入 token/s | 峰值显存分配 | 验证 CE 训练前 → 训练后 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1,500 条对话 | 334 | 27,315,268 | 834,272 | 4,309 s | 6,339 | 11.9 GB | 0.2336 → 0.1708 |
| 5,000 条对话 | 1,099 | 89,812,070 | 2,736,999 | 14,218 s | 6,317 | 19.1 GB | 0.2336 → 0.1542 |
| 13,390 条对话 | 1,787 | 111,181,006 | 4,168,502 | 18,563 s | 5,989 | 18.5 GB | 0.3183 → 0.1837 |

三次运行里，全部 372 个 adapter 张量都确实更新了，冻结的基座参数一动不动，checkpoint 重载后的 logit 差也是零。float32 导出在 IEEE FP32 下也通过了合并/未合并探针，偏差约 1e-5（evidence/export）。

推理吞吐这边，我们用 vLLM 以 BF16 加载各份导出，在 32 条公开验证前缀上设 128 token 生成上限、temperature 1 做压测（evidence/inference/a800-*-throughput.json），所有请求全部成功：

| 策略 | 并发 1 / 4 / 8 的 requests/s | 并发 1 / 4 / 8 的 p50 延迟 | 平均生成 token |
| --- | --- | --- | --- |
| Base | 2.26 / 7.22 / 10.44 | 0.48 / 0.56 / 0.68 s | 77 |
| SFT，1,500 条对话 | 3.20 / 8.99 / 12.65 | 0.28 / 0.36 / 0.46 s | 45 |
| SFT，5,000 条对话 | 3.16 / 9.91 / 12.69 | 0.28 / 0.33 / 0.47 s | 44 |

先别急着把请求速率的涨势当成纯速度提升——看最后一列就明白了：SFT 写出来的回复短得多（44–45 个 token 对 77 个），请求速率的提升大半来自这里，所以不同策略之间的生成 token/s 不能直接硬比。

为了摸清采样端和训练端的数值对齐情况，我们对每个导出各抽 64 条 temperature 1 样本（evidence/inference/a800-align-*.json），把 vLLM 吐出的原始 logprob 和 Transformers 对同一批 token 的重算结果逐个比对；训练端那一行用 BF16 基座加未合并 adapter，在 BF16 autocast 下算，跟 SFT 完全一致：

| 导出 | 回复 token | 比较 | 平均有符号差 | 平均绝对差 | p99 绝对差 | 比率超出 1±0.2 | k3 KL |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5,000 条对话 | 2,565 | 训练端 vs 采样端 | −0.0008 | 0.0108 | 0.126 | 0.27% | 4.6e-4 |
| 5,000 条对话 | 2,565 | FP32 参考 vs 采样端 | −0.0010 | 0.0088 | 0.097 | 0 | 2.3e-4 |
| 1,500 条对话 | 2,770 | 训练端 vs 采样端 | −0.0010 | 0.0129 | 0.130 | 0.14% | 5.2e-4 |
| 1,500 条对话 | 2,770 | FP32 参考 vs 采样端 | −0.0009 | 0.0098 | 0.091 | 0 | 2.4e-4 |

BF16 训练端和 BF16 采样端离 IEEE FP32 参考的距离差不多，平均有符号差也紧贴着零，说明实测差距属于正常的 BF16 舍入噪声，没有系统性偏移。这项检查对每份导出只覆盖一个冻结策略，使用的都是正常以 EOS 结束的单轮短验证回复。上文 RTX PRO 6000 一节在 GRPO 之后重复了同样的检查。多轮 Agent 轨迹没有测量。

## 测量约定

为了让不同实验的数字能摆到一起比，推理统一报 requests/s、生成 token/s、排队耗时、p50/p95 延迟和失败率；Agent 评测统一报全量尝试成功率、完成回合吞吐、工具等待和费用；SFT 统一报训练区间内的输入与监督 token/s、padding 比例、峰值显存、更新步数和验证 loss。GPU 小时按实际卡数乘运行时间算，模型下载和初始化单独记账。

CPU 记录保存在 evidence/optimization/userturn-equivalence.json、userturn-cache-audit.json，以及 evidence/sft/cpu-userturn-v1 和 cpu-ddp-v1。要在 GPU 主机上重新运行推理和训练，按 [SFT 流程](../.agents/skills/run-personal-agent-rl/references/sft-h800.md) 与 [vLLM 流程](../.agents/skills/run-personal-agent-rl/references/vllm.md) 执行。
