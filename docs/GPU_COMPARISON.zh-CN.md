[English](GPU_COMPARISON.md) | [中文](GPU_COMPARISON.zh-CN.md)

# H20、H800、H100 与 H200：对本项目意味着什么

这篇笔记把 H800 与 H20、H100、H200 放在一起，说明每项规格差异对本项目四类负载意味着什么：2B Router 的 LoRA SFT 与 GRPO 更新、vLLM rollout 采样、27B Worker 本地服务，以及多卡通信。跑过全量 SFT 的 A800 在表中作为基准。硬件规格全部取自公开资料，出处列在表后，由此推出的 Hopper 卡表现属于估计。A800 和 RTX PRO 6000 的实测数字见 [PERFORMANCE.md](PERFORMANCE.md)。

## 规格

下表是 SXM 形态的单卡数据。Tensor Core 算力都按 dense 口径列；NVIDIA 产品页常挂的是含稀疏值，正好是 dense 的两倍。

| 项目 | A800 SXM4（参照） | H20 | H800 SXM | H100 SXM | H200 SXM |
| --- | --- | --- | --- | --- | --- |
| 架构 | Ampere | Hopper | Hopper | Hopper | Hopper |
| 显存 | 80 GB HBM2e | 96 GB HBM3 | 80 GB HBM3 | 80 GB HBM3 | 141 GB HBM3e |
| 显存带宽 | 2.0 TB/s | 4.0 TB/s | 3.35 TB/s | 3.35 TB/s | 4.8 TB/s |
| BF16 Tensor Core（dense） | 312 TFLOPS | 148 TFLOPS | 989 TFLOPS | 989 TFLOPS | 989 TFLOPS |
| FP8 Tensor Core（dense） | 不支持 | 296 TFLOPS | 1,979 TFLOPS | 1,979 TFLOPS | 1,979 TFLOPS |
| 单卡 NVLink | 400 GB/s | 900 GB/s | 400 GB/s | 900 GB/s | 900 GB/s |

几条值得留意的来源与前提：

- H100 和 H200 的数据直接取自 NVIDIA 官方的 [H100](https://www.nvidia.com/en-us/data-center/h100/) 与 [H200](https://www.nvidia.com/en-us/data-center/h200/) 页面（NVIDIA 将 H200 数据标为初步规格）。
- NVIDIA 没有放出 H800 SXM 的公开产品页。DeepSeek 介绍自家 H800 集群时指出，H800 与 H100 共用同一套 Hopper 芯片设计，只是削了 FP64 算力并把 NVLink 从 900 GB/s 砍到 400 GB/s；同篇论文的通信实测里，名义 200 GB/s 链路实际大概能跑出 160 GB/s（[arXiv 2505.09343](https://arxiv.org/abs/2505.09343) 第 4.1 和 4.3 节）。因此 H800 的 Tensor Core 和显存数据沿用 H100 SXM。
- 千万注意 PCIe 版 H800 完全是另一款卡：80 GB HBM2e、2 TB/s 带宽、BF16 含稀疏 1,513 TFLOPS（[Lenovo Press](https://lenovopress.lenovo.com/lp1814-thinksystem-nvidia-h800-pcie-gen5-gpu)）。它的显存带宽更接近 A800 而非 H100，套用这篇笔记前务必先确认机器里插的是哪一版。
- NVIDIA 同样没有 H20 官方产品页，上面这组数据在 [TweakTown](https://www.tweaktown.com/news/95224/nvidia-tweaked-h20-ai-gpu-enters-mass-production-in-q2-2024-destined-for-china/index.html) 等公开报道中口径一致，按报道值参考即可。
- A800 本质上是把 NVLink 从 600 GB/s 降到 400 GB/s 的 A100（[Lenovo Press](https://lenovopress.lenovo.com/lp1813-thinksystem-nvidia-a800-80gb-pcie-gen4-gpu)），其余规格取自 [A100 80GB SXM](https://www.nvidia.com/en-us/data-center/a100/) 页面（BF16 含稀疏 624 TFLOPS、带宽 2,039 GB/s）。

H800 和 H20 同样削减了 FP64 算力，但我们训练和推理全程只用 BF16 和 FP32，这一点毫无影响。

## 相对已实测 A800 的倍数

| 项目 | H20 | H800 | H100 | H200 |
| --- | --- | --- | --- | --- |
| BF16 dense 算力 | 0.47× | 3.2× | 3.2× | 3.2× |
| 显存带宽 | 2.0× | 1.6× | 1.6× | 2.4× |
| 显存容量 | 1.2× | 1.0× | 1.0× | 1.8× |
| NVLink 带宽 | 2.25× | 1.0× | 2.25× | 2.25× |

把这些倍数当成理论上限就好，千万别当成实际加速比承诺——真实任务到底能吃到多少峰值，全看内核实现、序列长度和固定开销。

## 本项目的负载

| 负载 | 主要瓶颈 | 实测依据 |
| --- | --- | --- |
| Router 的 LoRA SFT 与 GRPO 更新 | BF16 算力 | 单张 A800：输入 5,989–6,339 token/s，峰值显存 11.9–19.1 GB |
| Router rollout 采样 | 长上下文 prefill 看算力，decode 看显存带宽，低并发看固定开销 | 单张 A800：并发 1–8 时 2.26–12.69 请求/s |
| 本地 Worker 服务 | 显存容量 | 未测；Worker 默认走外部 API |
| 多卡 LoRA SFT | 单卡算力；梯度同步量极小 | 两张 RTX PRO 6000 通过 NCCL 运行；CPU 双进程与单进程完全一致 |
| 分片训练与权重发布 | NVLink 带宽 | 未测 |

完整的 A800 实测数据见 [PERFORMANCE.md](PERFORMANCE.md)。

### Router 的 SFT 与 GRPO 更新

Router 一共有 2,230,060,864 个参数，其中 LoRA 可训部分是 16,819,200 个（[运行清单](../evidence/sft/a800-full-v1/run_manifest.json)）。单张 A800 跑全量 SFT 花了 18,563 s 完成 1,787 次更新，输入吞吐 5,989 token/s，峰值显存 18.5 GB。因为窗口长达 8,192 token 且开了梯度检查点，更新速度大概率牢牢卡在 BF16 矩阵算力上。

- H800、H100 和 H200 的 BF16 峰值一模一样（都是 A800 的 3.2×），训起 Router 来速度应当难分伯仲。面对峰值显存不到 20 GB 的模型，H200 多出来的显存和带宽基本派不上大用场。
- H20 的 BF16 峰值连 A800 的一半都不到，只有 H800 的大概 15%，在四款卡里训练慢出一大截——再高的显存带宽也救不了受算力卡死的反向传播。
- 四款卡的显存都非常宽裕。如果上机后发现 GPU 利用率吃不满，把 micro_batch_size 往上调、同时按比例压低 gradient_accumulation_steps，保持全局批量不动即可，和现有 SFT 配置跨卡数时的做法一致。

### vLLM rollout 采样

Router 每一轮都要吞下由历史对话、工具 schema 和观察结果拼成的长上下文，再吐出短短几十个 token：两个 SFT 导出模型在验证前缀上的平均补全长度只有 44–45 个 token。prefix caching 能省掉共享前缀的重复计算，但每来一条新工具观察还是得老老实实走一遍 prefill。prefill 吃算力，H800、H100 和 H200 的峰值是 H20 的 6.7×；等到大量序列凑在同一拍时，decode 变成吃带宽，这时 H200（4.8 TB/s）和 H20（4.0 TB/s）会反超 H800 和 H100（3.35 TB/s）。至于低并发场景，其实固定开销才是大头：并发 1 时 A800 给基座跑出约 174 token/s，而它的显存带宽在最多 4.46 GB 的 BF16 权重上理论上能撑起约 450 步/s 的 decode（vLLM 配置只加载语言模型，所以实际服务权重比完整的 2,230,060,864 个参数还小）。

既然 Agent 每一轮都重度偏 prefill，哪怕显存带宽低一档，H800 在本项目的 rollout 上依然应该比 H20 快；到了高并发则是 H200 占优。rollout 副本走 TP=1，NVLink 压根不沾边。A800 实测用的就是同一份 80 GB 显存下的 vLLM 配置，显存参数直接照搬到 H800 就行。

### Worker 服务

当前配置的 Worker 是 Qwen3.8-27B，BF16 权重约 54 GB，能放哪儿全看显存容量。平时 Worker 默认走外部 API，只有分离设备池配置才会把它拉到本地跑。

| GPU | 显存 | 27B BF16 Worker 的放置方式 |
| --- | --- | --- |
| H800、H100 | 80 GB | 单卡装得下权重，按 0.90 利用率算还剩约 18 GB；分离池配置改用两张卡做 TP=2，好给长上下文和高并发留足余量 |
| H20 | 96 GB | 单卡即可，按 0.90 利用率算还剩约 32 GB |
| H200 | 141 GB | 单卡轻松放下，按 0.90 利用率算还剩约 73 GB——分离池配置直接能省出一整张卡 |

跑 TP=2 时两张卡在每一层都会交换激活值。但在本项目的批量规模下，这些消息很小、主要卡在通信延迟上，H800 的 NVLink 带宽上限不太可能拖后腿，不过这一点没有实测。

### 多卡通信

H800 唯一明显不如 H100 和 H200 的地方就是 NVLink：单卡 400 GB/s 对 900 GB/s。这到底有多痛，全看链路上跑的是什么：

- 眼下已经落地的多卡路径是 DDP LoRA SFT，每次更新只同步 16,819,200 个可训参数，FP32 梯度顶多 67 MB。按 H800 约 160 GB/s 的实际带宽算，传一遍只要一毫秒上下，对比 A800 单次更新动辄 10 s 的耗时，NVLink 带宽在这里完全可以忽略不计。
- rollout 副本彼此独立跑 TP=1，互相不通信。
- RL 资源配置里为 learner 规划的 FSDP2，每次前向和反向都要把 4.46 GB 的 BF16 基座权重 all-gather 一遍——H800 的 NVLink 天花板卡的偏偏就是这种流量。2B 模型塞进单张 80 GB 显存绰绰有余，按 DDP 方式每卡留一份完整权重就能彻底省掉这笔通信，所以 DDP 更适合 Router。
- 向 rollout 副本发布新权重最多传 4.46 GB 的 BF16 数据。不过当前做法是落盘导出再重启服务，光磁盘和重启开销就远超链路传输本身。

顺带提一句，资源预检扫 nvidia-smi topo -m 只确认卡间有没有直连 NV 链路，不量带宽，所以 H800 和 H100 过的是同一道静态检查；真实 NCCL 带宽必须另行实测记录。

### 内核与数值

四款 Hopper 卡的计算能力都是 9.0、走同一套内核，所以在一款 Hopper 卡上得到的结果除了速度外，基本能推广到其余几款。但从计算能力 8.0 的 A800 换到 Hopper 卡，PyTorch、FLA 的 Triton 内核以及 vLLM 的算子选择都会换一批，所以数值检查（采训 logprob 对齐、float32 导出探针和续训差异）要在新卡上重做。另外 Hopper 支持 A800 没有的 FP8，本项目的训练和服务都使用 BF16。

## H800 的结论

- 落在本项目上，H800 用起来基本等同于 H100：Router 训练和 rollout 都能跑出 H100 的水准，只有当 learner 用 FSDP2 分片权重，或者 Worker 开更大张量并行时，400 GB/s 的 NVLink 上限才会露头。
- H800 比 H20 合适得多，在 SFT、GRPO 更新和 rollout prefill 上能给到它大约 6.7× 的 BF16 算力。H20 只在显存容量和 decode 带宽上占便宜，主要利好单卡硬扛 27B Worker 的场景。
- 对比 H200，H800 少的是显存容量（80 vs 141 GB）和显存带宽（3.35 vs 4.8 TB/s）——这两样帮得到 Worker 服务和高并发 rollout，对 Router 训练却没太大加成。
- 继续沿用现有布局就行：单卡交替跑训练、导出和服务；Router 靠 TP=1 副本扩展；多卡 LoRA SFT 用 DDP；Worker 走外部 API，或者在分离池配置里用 TP=2。
