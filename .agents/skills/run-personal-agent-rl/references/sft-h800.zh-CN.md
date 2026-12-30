[English](sft-h800.md) | [中文](sft-h800.zh-CN.md)

# 公开数据 SFT 与 H800

训练使用固定版本 Qwen3.5-2B、官方 tokenizer/template、文本层 LoRA，以及 PyTorch + Transformers + PEFT。单卡与 torchrun DDP 共用训练函数。公开环境上的在线 RL 见 [GRPO 流程](grpo-tau2.md)。

## 数据准备

从仓库根目录运行。以下版本目录已经存在于开发工作区，重新准备时更换输出名称。

~~~powershell
uv sync --frozen --extra sft --extra llm
uv run --frozen --extra sft python scripts/prepare_sft.py --config configs/data/sft_public.json --output data/processed/public-sft-v2
uv run --frozen --extra sft python scripts/tokenize_sft.py --config configs/sft/h800_1gpu.json --input data/processed/public-sft-v2 --output data/tokenized/qwen35-userturn-v1
uv run --frozen --extra sft python scripts/cache_sft.py --dataset data/tokenized/qwen35-userturn-v1 --output data/cached/qwen35-userturn-v1
~~~

原始文件和 revision 由 configs/data/sft_public.json 指定，来源清单位于 raw 的上一级目录。下载流程见[数据准备](data-preparation.md)。已有官方 tokenizer 缓存时，传入 --tokenizer-path data/tokenizers/qwen3.5-2b-15852e8。

转换器校验原始文件哈希、schema、调用返回配对和任务组。ToolACE 参数使用字面量解析器，工具名通过稳定别名映射处理。来源行号、过滤原因、近重复分组及数据哈希保留在产物中。

sample_mode=user_turn 先构造各助手目标，再合并同一次用户发言后的多个助手输出。合并前逐目标检查完整 token 前缀，工具观察和模板前缀保持 labels=-100，助手输出和 EOS 参与监督。超长目标单独记录。缓存使用 uint32 token、uint8 mask 和索引，通过内存映射读取。

| 当前产物 | train | validation |
| --- | --- | --- |
| public-sft-v2 来源对话 | 13,390 | 1,488 |
| 首轮选择的来源对话 | 1,500 | 150 |
| userturn-v1 训练窗口 | 5,336 | 496 |
| 保留的助手目标 | 9,327 | 832 |
| 监督 token | 834,272 | 77,945 |
| 输入 token | 27,315,268 | 2,438,960 |
| 超过 8,192 token 的目标 | 213 | 30 |

训练窗口长度中位数 5,068.5，p95 为 7,699.5。两个 split 的二进制 token/mask 合计 148,771,140 字节；索引和 tokenizer 另计。[数据准备](data-preparation.md)中的 τ²-bench 重叠审计列出了合并公开环境实验前需要移除的对话。

旧逐助手数据仍保留在 data/tokenized/qwen35-sft-v1。以下审计已对全部保留目标检查上下文前缀、mask、来源组与监督 token 一致性：

~~~powershell
uv run --frozen --extra sft python scripts/audit_sft_windows.py --baseline data/tokenized/qwen35-sft-v1 --optimized data/tokenized/qwen35-userturn-v1 --output results/optimization/userturn-equivalence.json
~~~

## CPU 验收

~~~powershell
uv run --frozen --extra sft --extra llm pytest -q
uv run --frozen --extra sft python scripts/validate_sft_cpu.py --config configs/sft/h800_1gpu.json --dataset data/cached/qwen35-userturn-v1 --output results/sft/cpu-userturn-v1
uv run --frozen --extra sft python scripts/validate_sft_distributed.py --acceptance-root results/sft/cpu-userturn-v1 --output results/sft/cpu-ddp-v1
~~~

CPU 验收使用随机初始化的小配置 Qwen3.5、官方 tokenizer 和公开样本。已完成两步更新、30 个 adapter 张量改变、冻结参数检查和重载差异 0。双进程 Gloo 与单进程使用相同全局批量和监督 token，adapter 最大差异为 0。梯度测试另行覆盖各 rank 目标长度不同及多次累积。验收夹具的清单记录它自己的小型基座模型，训练入口对它执行与正式运行相同的模型身份校验。在该校验引入之前生成的验收目录，需要换新的输出名称重新生成，再运行分布式对比。

## 单 H800

将代码、主 uv.lock、完整 data/cached/qwen35-userturn-v1 目录移到 Linux GPU 主机。正式模型由固定 revision 下载。单卡训练阶段释放推理服务占用的显存。SFT 配置不含硬件字段，a800_* 配置在 H800 上同样可以直接使用；单张 A800 上的运行峰值显存为 11.9–19.1 GB，远低于 80 GB。预期差异见 [GPU 对比](../../../../docs/GPU_COMPARISON.md)。

~~~bash
uv sync --frozen --extra sft --extra llm --extra kernels
export CUDA_VISIBLE_DEVICES=0
uv run --frozen --extra sft --extra kernels python scripts/check_sft_host.py --require-fla --output results/sft/h800-host.json
uv run --frozen --extra sft --extra kernels python scripts/train_sft.py --config configs/sft/h800_1gpu.json --dataset data/cached/qwen35-userturn-v1 --output runs/sft/h800-smoke --max-steps 2
~~~

固定训练包为 PyTorch 2.15.0、Transformers 5.22.2、PEFT 0.21.2、Accelerate 1.15.0。Linux kernels extra 固定 flash-linear-attention 0.6.0；host 检查实际执行 BF16 矩阵反向和 Gated Delta Rule 内核反向。驱动与 PyTorch wheel 的 CUDA 运行时需要匹配。FLA 的 CUDA 编译、数值与全模型更新在 H800 上验收。[FLA 上游](https://github.com/fla-org/flash-linear-attention)

检查 smoke/result.json 中的有限 loss、梯度、权重改变、冻结参数、重载差异和峰值显存后，执行一轮：

~~~bash
uv run --frozen --extra sft --extra kernels python scripts/train_sft.py --config configs/sft/h800_1gpu.json --dataset data/cached/qwen35-userturn-v1 --output runs/sft/h800-public-v1
~~~

默认 BF16、micro-batch 2、累积 8、LoRA rank 16、梯度检查点和 SDPA；DataLoader 使用 2 个工作进程、预取、固定内存及长度分桶。损失按累积组的监督 token 总数归一化，词表投影只计算监督位置。调整 micro-batch 时同步调整累积次数，记录全局批量及总监督 token。

## 移除重叠后的全量 A800 对照

configs/sft/a800_1gpu_full_no_test_overlap.json 对官方基准测试 split 应用 write_same_target 排除级别。固定版本审计在两个 SFT split 中识别出 119 条对话，其中 118 条位于训练 split，剩余训练对话为 13,272 条。验证选择和优化设置与全量基线一致。本对照从固定版本基座初始化；已经训练过这些被排除对话的 adapter 会保留其影响。

已验证的 A800 模型缓存位于 /root/autodl-tmp/hf。通过非登录 SSH 启动时显式设置 HF_HOME。主机环境使用 Python 3.12；通过 `uv sync --frozen --python .venv/bin/python --extra sft --extra llm --extra kernels` 同步，保留该解释器和已选内核依赖。

~~~bash
export HF_HOME=/root/autodl-tmp/hf
CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/tokenize_sft.py --config configs/sft/a800_1gpu_full_no_test_overlap.json --input data/processed/public-sft-v2 --output data/tokenized/qwen35-userturn-full-no-test-overlap-v1 --tokenizer-path data/tokenizers/qwen3.5-2b-15852e8
CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/cache_sft.py --dataset data/tokenized/qwen35-userturn-full-no-test-overlap-v1 --output data/cached/qwen35-userturn-full-no-test-overlap-v1
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/train_sft.py --config configs/sft/a800_1gpu_full_no_test_overlap.json --dataset data/cached/qwen35-userturn-full-no-test-overlap-v1 --output runs/sft/a800-full-no-test-overlap-v1
~~~

后续尝试使用新的输出名称。记录排除报告哈希、排除对话数、token/cache 清单及源码提交。单卡上先完成基线导出和留出集评测，再启动对照 trainer。公开环境 GRPO 按数据和 vLLM 参考文档中的环境适配器、冻结策略采样和官方奖励校验顺序推进。

## NVLink 多卡 SFT

保存 GPU UUID、驱动版本和 nvidia-smi topo -m 输出；按项目运行 skill 完成资源拓扑检查。DDP 在每张卡保留完整基座，LoRA 梯度在累积组末尾同步。NCCL 通信和实际显存由目标主机验证。

~~~bash
CUDA_VISIBLE_DEVICES=0,1 uv run --frozen --extra sft --extra kernels torchrun --standalone --nproc-per-node=2 scripts/train_sft.py --config configs/sft/h800_2gpu.json --dataset data/cached/qwen35-userturn-v1 --output runs/sft/h800-2gpu-smoke --max-steps 2
~~~

4/8 卡分别使用 h800_4gpu.json、h800_8gpu.json 和对应进程数。所有配置的全局批量为 16 个窗口：每卡 micro-batch=2，累积次数为 8/4/2/1。训练器校验实际进程数。尾部以零损失窗口补齐以对齐各 rank 步数，并记录其数量；当前 5,336 个训练窗口可被 1/2/4/8 整除。比较固定一轮数据的总时间、GPU 小时、监督 token/s 和每卡峰值；各 rank 的梯度按全局监督 token 数归一化。

## 导出并交给 vLLM

~~~bash
uv run --frozen --extra sft --extra kernels python scripts/export_sft.py --config configs/sft/h800_1gpu.json --adapter runs/sft/h800-public-v1/adapter --output runs/export/router-sft-v1 --device cuda --dtype float32
~~~

导出合并 LoRA，检查合并前后 logits，保存完整模型、tokenizer、export_manifest.json 和 client.json。模型与 tokenizer 文件哈希共同确定 policy_version 及服务别名。推理端使用独立环境，启动和并发测量见 [vLLM 流程](vllm.md)。

float32 导出以 IEEE FP32 执行合并检查：关闭 cuBLAS 与 cuDNN 的 TF32，并将 Triton 的 FP32 默认精度设为 ieee；export_manifest.json 记录 merge_probe_float32_precision。在单张 A800 上用 1,500 条对话的 adapter 实测：IEEE 检查差异为 6.2e-6，容差 1e-4；同一 float32 检查在 TF32 内核下为 1.2e-3；bfloat16 合并为 0.18，超过容差 0.05，导出终止。vLLM 按配置的 bfloat16 dtype 加载 float32 导出，因此训练与服务之间的 logprob 差异单独测量，结果见 [PERFORMANCE.md](../../../../docs/PERFORMANCE.md)。在装有 kernels extra 的 Linux 主机上使用 `--device cuda` 导出；该主机在无可见 GPU 时 CPU 导出失败，原因是 FLA 调用 Triton 内核。

run_manifest.json 记录数据/模型版本、world size、全局批量和依赖；metrics.jsonl 记录逐步 loss、目标 token、梯度及学习率；result.json 记录训练区间吞吐、padding、验证和重载结果。周期 checkpoint 保存 adapter、优化器、调度器、采样位置和各 rank 的 RNG 状态。

续训中断的运行时，使用相同的配置、数据集和 --max-steps 值，并指定新的输出目录：

~~~bash
uv run --frozen --extra sft --extra kernels python scripts/train_sft.py --config configs/sft/h800_1gpu.json --dataset data/cached/qwen35-userturn-v1 --output runs/sft/h800-public-v1-resumed --resume-from runs/sft/h800-public-v1/checkpoint-000100
~~~

续训的 metrics.jsonl 从 checkpoint 之后的步数开始，run_manifest.json 记录 resumed_from。影响参数更新的设置必须与 checkpoint 一致；eval_steps、eval_samples、save_steps 和 DataLoader worker 设置可以不同。CPU 单进程和双进程续训得到与不中断运行完全相同的 adapter。单张 A800 上，4 次更新的运行从第 2 次更新续训，adapter 与不中断运行的最大差异为 7.0e-5，小于两次相同的不中断运行之间的 4.0e-4（evidence/sft/a800-resume-smoke/comparison.json）。

在 SFT 配置中将 eval_steps 设为正的更新间隔，即可在 metrics.jsonl 中增加周期 validation_ce。默认 0 保留初始/最终验证，所有分布式 rank 都参与。验证使用前 eval_samples 个窗口，窗口顺序沿用两个来源混合后的带种子对话顺序。configs/sft/a800_1gpu_5k.json 将 eval_samples 设为 256、eval_steps 设为 100，每个保存的 checkpoint 都有对应的 validation_ce；H800 配置保持 32 个窗口和初始/最终验证。本次小型 CPU 对照中，启用或关闭周期验证得到相同 adapter 张量。导出的 client.json 使用绝对 tokenizer 路径，移动导出目录时须更新该路径。FAILED 标记未完成导出，并阻止启动服务。
