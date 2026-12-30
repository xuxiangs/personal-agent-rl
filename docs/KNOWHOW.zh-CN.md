[English](KNOWHOW.md) | [中文](KNOWHOW.zh-CN.md)

# 数据规模与工程决策

本页记录公开数据的规模、RL 使用的任务数量、主要设计决策与对应代码，以及从实验中得到的经验。

## 公开数据实际盘点

2026-11-08，我们从官方 Hugging Face 仓库下载了两份固定版本的数据。原始文件共 164,915,991 字节，约 157.28 MiB，SHA-256 与本地来源清单一致。下表按完整对话统计，消息数包含用户、助手和工具消息。

| 数据 | 原始对话 | 源内精确去重后 | 含多次用户发言 | 含工具返回 | 消息数中位数 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [APIGen-MT-5k](https://huggingface.co/datasets/Salesforce/APIGen-MT-5k) | 5,000 | 5,000 | 4,995 | 4,977 | 18 / 28 |
| [ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE) | 11,300 | 11,297 | 509 | 797 | 2 / 6 |
| 合计 | 16,300 | 16,297 | 5,504 | 5,774 | 按来源分别统计 |

APIGen-MT 固定在 revision `abc4a517d67c541f85f6470cbd8fd3186b36830e`，ToolACE 固定在 `6bda777c88d21e5a204703c1ee45597a8fa4f734`。精确去重只规范化 system、tools 和 conversations 的外层 JSON，不改动原始字符串内容。

原始文件有几处需要转换器专门处理的地方。APIGen-MT 有 3,411 条零售对话、1,589 条航空对话和 21,955 次显式工具调用。其中 16,929 次调用的参数是 JSON 对象，5,026 次是 JSON 字符串，两种写法都能解析。它还有 849 条空的工具返回，转换时按工具语义检查。ToolACE 有 3 条完全重复的对话、5 条空助手消息，以及带空格的函数名。

两份数据的作用互补。APIGen-MT 教多轮交互，ToolACE 覆盖工具选择、参数格式和澄清提问。两份数据都由上游合成并公开发布，我们直接使用官方版本。SFT 学习这些示范，在线 RL 则由当前策略在公开环境中采样新轨迹。许可条款和下载命令见[数据准备](../.agents/skills/run-personal-agent-rl/references/data-preparation.md)。

完整盘点会生成到 `results/data/public-inventory-2026-11-08.json`，包含来源、哈希、重复行号、角色和消息长度分布。其中的原始长度按 Unicode 字符计算，训练序列长度用目标 tokenizer 测量。

经过 schema 检查、调用与返回配对、空消息清理和格式检查后，保留 14,878 条对话，再按任务实体和近重复请求切分为 13,390 条 train 和 1,488 条 validation。首轮运行使用 1,500 条训练对话和 150 条验证对话，得到 9,327 和 832 个助手目标，打包成 5,336 和 496 个用户轮次窗口。训练窗口长度的中位数为 5,068.5 个 token，p95 为 7,699.5。打包让训练输入 token 从 47,953,274 降到 27,315,268，并逐条审计了监督目标和因果上下文。另有 213 条训练目标和 30 条验证目标超过 8,192 个 token，单独记录。脚本和产物见 [SFT 流程](../.agents/skills/run-personal-agent-rl/references/sft-h800.md)。

## 在线 RL 的任务数量

我们检查了 τ²-bench 在 commit `5bfa7e37b36656b37dc6d022156be6563c1007f3` 下的切分文件，确认每个领域内 train 与 test 的 ID 没有交集。

| 领域 | train | test | 在本项目中的用途 |
| --- | ---: | ---: | --- |
| [τ² retail](https://github.com/sierra-research/tau2-bench/blob/5bfa7e37b36656b37dc6d022156be6563c1007f3/data/tau2/domains/retail/split_tasks.json) | 74 | 40 | GRPO 训练、验证与官方测试 |
| [τ² airline](https://github.com/sierra-research/tau2-bench/blob/5bfa7e37b36656b37dc6d022156be6563c1007f3/data/tau2/domains/airline/split_tasks.json) | 30 | 20 | 与 SFT 数据的重叠审计 |
| [τ² telecom](https://github.com/sierra-research/tau2-bench/blob/5bfa7e37b36656b37dc6d022156be6563c1007f3/data/tau2/domains/telecom/split_tasks.json) | 74 | 40 | 只检查切分 |

74 道零售训练题中，15 道留作验证，59 道用于 GRPO。每题采样 4 条时，完整遍历一次训练题得到 236 条轨迹。每份报告都分别列出任务数、尝试采样的轨迹数、有效轨迹数和优势非零的组数。

## 设计决策与实现

| 主题 | 决策 | 实现 |
| --- | --- | --- |
| 动作与 loss mask | 环境看到的是一次工具调用，策略概率分解到工具名和参数的每个 token。工具返回作为上下文可见，直接损失只作用于模型动作 | [SFT 目标](../src/pa_rl/training/sft_data.py)、[训练](../src/pa_rl/training/sft.py)、[GRPO loss](../src/pa_rl/rl/grpo.py) |
| 任务正确性与奖励 | 分别检查答案、目标状态和允许改动的字段，再在奖励里计入成本和漏处理扣分 | [校验器](../src/pa_rl/env/verification.py)、[奖励](../src/pa_rl/rl/reward.py) |
| 工具故障归因 | 区分参数错误、执行前超时和结果未知。确认没有执行的故障照常评分，结果未知的不给奖励 | [ToolEvent 与恢复](../src/pa_rl/harness/trajectory.py)、[episode 装配](../src/pa_rl/episode.py) |
| 升级与证据预算 | Router 决定自己处理还是升级，Worker 保持固定，同时记录证据大小、漏处理和成本 | [Router](../src/pa_rl/agents/router.py)、[证据包](../src/pa_rl/harness/evidence.py) |
| GRPO 的有效信号 | 奖励相同的组优势为零，所以全成功、全失败和因故障缺样的组分开统计，重采样设上限 | [组内优势](../src/pa_rl/rl/grpo.py)、[公开任务采集](../src/pa_rl/runtime/tau2_collect.py) |
| 每次更新只用一个策略 | 训练端直接使用采样时的原始 token，拒绝来自其他策略版本或采样设置的轮次 | [token 客户端](../src/pa_rl/harness/async_llm.py)、[GRPO 训练器](../src/pa_rl/training/grpo.py) |
| 多卡扩展 | 改变卡数时，数据、全局批量和有效 token 归一化保持不变 | [DDP 训练](../src/pa_rl/training/distributed.py)、[资源预检](../src/pa_rl/runtime/resources.py) |
| 配对评测 | 各策略共用任务 ID、种子和用户开场，保存的轨迹可以离线重新评分 | [配对评测器](../src/pa_rl/runtime/tau2_repeat.py) |

## 实验中的经验

1. **检查训练器实际用了多少数据。** 在 4 轮 GRPO 中，更新次数上限让大部分轮次没有用到，只有 10.52% 的动作 token 进入优化器。现在会记录轮次、token、任务和 episode 的覆盖率。
2. **统计有信号的组。** 在一批数据里，16 道题中有 10 道的 4 次采样奖励完全相同，没有贡献梯度。同样的采样预算能教会多少，取决于任务难度。
3. **比较策略时固定用户的开场。** 只共用种子并不能固定模拟用户的措辞。在共用开场之前，75 对记录里有 49 对的首条提示不同。
4. **用数据库回放失败轨迹。** 改正已记录的写入后可以看出，最难的题错在写入参数和漏写，即使语言检查已经通过。
5. **SFT 之前先审计重叠。** APIGen-MT 与 τ²-bench 共用用户和订单，40 道零售测试题中有 10 道在 SFT 数据里有完全相同的写入。GRPO 所用的 SFT 策略是去掉重叠对话后重新训练的。

这些结论背后的数字见 [RESULTS.md](RESULTS.md)。
