[English](README.md) | [中文](README.zh-CN.md)

# Personal Agent RL：受约束的多轮工具执行

这个项目对 Qwen3.5-2B 做后训练，让它完成多轮工具任务。项目覆盖完整流程：清洗公开对话、LoRA SFT、基于 vLLM 采样的同步 GRPO，以及 τ²-bench 官方评分。GRPO 训练器直接用 PyTorch 实现，没有使用 RL 框架。

被训练的模型叫 Router。它查资料、调用工具、从失败的调用中恢复，并在步数和调用次数的限制内给出答案。在包含邮件、日历、订单和记忆的本地环境里，它还可以把任务升级给更强的固定模型 Worker。τ²-bench 实验只使用 Router。

SFT 使用两份公开数据集：APIGen-MT-5k 和 ToolACE。RL 与评测使用 τ²-bench Retail。来源版本都已固定，官方切分和评分规则保持不变，见[数据准备](.agents/skills/run-personal-agent-rl/references/data-preparation.md)。

## 结果

| 指标 | 基座模型 | SFT 之后 |
| --- | ---: | ---: |
| 1,488 条留出对话上的工具调用精确匹配率 | 71.3% | 82.1% |
| τ²-bench Retail 官方测试题完成数 | 0/40 | 18/40 |

- **数据：** 16,300 条公开对话清洗后保留 14,878 条，并移除了 118 条与测试题写入同一目标的训练对话。在 1,500 条对话的数据集上，按用户轮次打包让输入 token 减少 43.04%，监督 token 不变。
- **GRPO：** 4 轮同步训练共采样 256 条轨迹，覆盖 59 道公开训练题，完成 32 次更新。每轮都发布一份新策略，重载差异为零。
- **数值一致性：** 在 64 条提示上，vLLM 与训练端的 token 对数概率平均相差 0.0093。
- **硬件：** SFT 使用一张 A800。DDP SFT、推理服务和 GRPO 使用 RTX PRO 6000，最多同时使用 2 张。

[结果](docs/RESULTS.md)列出每个策略的成功率、重复实验、训练对照、失败分析和原始记录。

## 工作流程

| 阶段 | 做什么 | 代码 |
| --- | --- | --- |
| 数据 | 转换对话、检查 schema，把相关任务分到同一组后再切分，并审计与评测集的重叠 | [data/](src/pa_rl/data) |
| SFT | 在按用户轮次打包的窗口上训练 LoRA，支持单卡、DDP 和精确续训 | [training/sft.py](src/pa_rl/training/sft.py) |
| 导出与服务 | 合并 adapter、核对合并前后的数值，并用 vLLM 部署带版本号的策略 | [training/export.py](src/pa_rl/training/export.py)、[runtime/vllm_server.py](src/pa_rl/runtime/vllm_server.py) |
| GRPO | 每题采样 4 条轨迹，计算组内优势，更新 adapter，再发布下一版策略 | [training/grpo.py](src/pa_rl/training/grpo.py)、[runtime/grpo_loop.py](src/pa_rl/runtime/grpo_loop.py) |
| 评测 | 运行 τ²-bench 官方任务和奖励，支持配对种子与离线回放 | [env/tau2.py](src/pa_rl/env/tau2.py)、[runtime/tau2_repeat.py](src/pa_rl/runtime/tau2_repeat.py) |

## 快速开始

~~~bash
uv sync --frozen --extra sft --extra llm
uv run --frozen --extra sft --extra llm pytest -q
~~~

这两条命令安装训练环境并运行 CPU 测试。数据准备、SFT、推理服务、GRPO 和评测的命令见[运行 skill](.agents/skills/run-personal-agent-rl/SKILL.md)。

## 文档

| 文档 | 内容 |
| --- | --- |
| [结果](docs/RESULTS.md) | 实测数据、硬件、适用范围和原始记录链接 |
| [实验设计](docs/EXPERIMENTS.md) | 每个实验要回答的问题、控制变量和衡量指标 |
| [实现状态](docs/STATUS.md) | 每个组件以及它的检查方式 |
| [范围与阶段](docs/PLAN.md) | 项目分阶段做了什么 |
| [系统架构](docs/ARCHITECTURE.md) | 模块分工、轨迹契约、校验与奖励 |
| [训练设计](docs/TRAINING.md) | SFT 与 GRPO 的目标函数、loss mask、原始 token 和诊断顺序 |
| [单卡与多卡](docs/DISTRIBUTED.md) | DDP 与服务配置、资源检查，以及新主机上的检查步骤 |
| [效率实测](docs/PERFORMANCE.md) | 异步执行、数据侧节省、DDP 数值核对和 GPU 吞吐 |
| [GPU 对比](docs/GPU_COMPARISON.md) | A800、H20、H800、H100、H200 的规格与本项目各类负载的关系 |
| [数据规模与工程决策](docs/KNOWHOW.md) | 公开数据统计、设计决策与对应代码，以及实验中的经验 |
| [模板约定](docs/TEMPLATE.md) | 对话模板如何与训练 mask 及采样上下文保持一致 |
| [缺陷复核](docs/REVIEW_FINDINGS.md) | 已复现并修复的缺陷，以及每处改动的理由 |
| [File guide](docs/FILE_GUIDE.md) | 源码、配置与产物的英文文件导览 |
| [SFT 操作流程](.agents/skills/run-personal-agent-rl/references/sft-h800.md) | token 缓存、CPU 验收、单卡与多卡训练，以及 adapter 导出 |
| [vLLM 操作流程](.agents/skills/run-personal-agent-rl/references/vllm.md) | 独立推理环境、多副本服务、并发压测和轨迹采样 |
| [GRPO 操作流程](.agents/skills/run-personal-agent-rl/references/grpo-tau2.md) | 公开任务准备、API 预算、同步训练循环和配对评测 |
| [数据准备](.agents/skills/run-personal-agent-rl/references/data-preparation.md) | 公开数据集、SFT 格式转换、RL 环境和重叠审计 |
| [验证 skill](.agents/skills/verify-personal-agent-rl/SKILL.md) | 本地回归检查与 GPU 主机检查 |

## 结构

~~~text
src/pa_rl/
  data/        Data construction, splits, and hash manifests
  env/         Fixture worlds, tools, tasks, verification, and the public environment
  harness/     Model interfaces, loops, traces, templates, and evidence
  agents/      Router / Worker prompts and role configuration
  episode.py   Snapshot execution and result assembly
  rl/          Rewards, grouped sampling, advantages, and reference losses
  training/    SFT templates, cache, single-device/DDP LoRA, GRPO, export, acceptance
  eval/        Baseline execution and metric aggregation
  runtime/     vLLM launch, concurrent execution, GRPO loop, benchmarks, resource checks
configs/       Data, SFT, GRPO, inference, resource, and local-chat settings
runtime/       Separate vLLM, public-environment, and local-chat runtimes with lockfiles
scripts/       CLI entry points; business logic lives in src/pa_rl
tools/         Repository checks kept outside the installed package
docs/          Results, experiments, design, and file guide
evidence/      Tracked run records and audits cited by the documentation
.agents/skills/ Execution, verification, and hardware procedures
tests/         CPU regression tests
~~~
