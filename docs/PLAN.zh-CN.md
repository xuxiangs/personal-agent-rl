[English](PLAN.md) | [中文](PLAN.zh-CN.md)

# 项目范围与阶段

## 目标

这个项目训练一个小模型完成多轮工具任务，并测量 SFT 和 GRPO 如何改变它的行为。训练数据、任务和评分都来自公开来源，因此每个数字都能追溯到固定版本。

核心场景是需要多次前后依赖的工具调用才能完成的请求。模型要查清事实，只做必要的修改，在工具出错时恢复，并让记录停在预期的终态。在本地个人助理环境里，它还要决定忽略请求、自己处理，还是升级给更强的固定模型 Worker。

## 阶段

| 编号 | 阶段 | 完成的工作 |
| --- | --- | --- |
| M0 | 环境与评测 | 精确答案与终态校验、工具故障归因，执行任务与路由任务分开统计 |
| M1 | 数据与基线 | 固定版本的公开数据、分组后的 train 与 validation 切分、评测集重叠审计，以及基座模型在留出对话和官方任务上的成绩 |
| M2 | SFT | mask 检查、单卡与双卡 LoRA 训练、精确续训、带版本号的导出和留出集评测 |
| M3 | 同步 GRPO | 保留原始采样 token 与对数概率，每轮使用冻结的采样策略，完成 4 轮采样与更新，并加入模仿成功轨迹的对照 |
| M4 | 诊断与效率 | 有效组与训练覆盖率、KL 与裁剪监控、配对重复评测、失败回放，以及单卡和双卡吞吐 |

[STATUS.md](STATUS.md) 列出这些阶段对应的组件，[RESULTS.md](RESULTS.md) 给出实测数字。项目不涉及跨天提醒、从用户反馈中学习、模型合并和多模态输入。

## 数据设计

训练使用公开发布的任务、示范和可执行环境：APIGen-MT-5k 用于多轮 SFT，ToolACE 补充工具选择和参数覆盖，τ²-bench Retail 官方训练集用于在线 RL。

每份下载的数据都记录数据集名称、revision、文件哈希、来源 ID、许可证和原始切分。SFT 验证集按任务实体、初始请求和近重复组划分。RL 保持上游的 train 和 test 切分不变，验证题从 train 中划出。APIGen-MT 与 τ²-bench 的领域相同，所以要审计 SFT 示范与测试题的重叠，并移除重叠的训练对话。data.build 和 bootstrap 数据是本地回归测试夹具。细节见[数据准备](../.agents/skills/run-personal-agent-rl/references/data-preparation.md)。

重复对比和训练对照使用预留的 15 道验证题。40 道官方测试题对基座、SFT 和 GRPO 策略各运行一次。

## 奖励与任务质量

τ²-bench 实验直接使用官方任务奖励。

在本地环境里，奖励从任务成功出发，再扣除升级、证据长度、未观察到或无效的 ID、无依据引用和漏处理的成本，并用奖励版本号区分较早的运行。成功项和漏处理项部分依赖 allowed_decisions 与 gold_decision 标签，decision_only 只检查路由标签，因此 execution_success_rate 和 routing_label_success_rate 始终分开报告。

终态校验能发现错误结果和越界修改，但看不到写错之后又撤销的操作，所以每次工具调用还会作为事件记录下来。

## 公平对照

同一组对照固定数据、基座模型、工具、停止规则和采样预算。[EXPERIMENTS.md](EXPERIMENTS.md) 列出每组对照及其控制变量。训练 token、API 花费、重复评测和训练种子分开统计。每个实验都保存配置、依赖版本、数据清单、逐题结果和校验和，结果与适用范围一起报告。

## 算力

单卡和多卡运行共用同一套数据、轨迹、损失和评测契约。单卡上采样与训练交替进行。多卡时，SFT 使用 DDP，推理服务使用相互独立的副本。布局见 [DISTRIBUTED.md](DISTRIBUTED.md)，硬件对比见 [GPU_COMPARISON.md](GPU_COMPARISON.md)。

## 设计参考

- Router/Worker 分工参考了 [DeepSeek Super-agent](https://github.com/deepseek-ai/dsh-superagent-prototype)。
- 证据包参考了 [s3](https://arxiv.org/abs/2505.14146)。
- 单轨迹 actor-critic 参考实现参考了 [SAO](https://arxiv.org/abs/2607.07508)。
- 把不必要的介入和漏处理作为两个指标分开报告，对应 [Proactive AI for Superintelligent Agents](https://empathyang.github.io/Proactive-AI-for-Superintelligent-Agents/) 中关于是否介入的问题。
