[English](data-preparation.md) | [中文](data-preparation.zh-CN.md)

# 公开数据与环境准备

正式训练采用发布方公开版本。准备工作包括来源核对、版本固定、筛选、去重、格式转换和环境适配；RL 在公开任务上运行当前策略并记录交互轨迹。单卡和多卡共用相同的数据版本与评测协议。

以下来源已于 2026-11-08 查阅官方数据卡或仓库。APIGen-MT-5k 和 ToolACE 原始文件已下载、固定 revision、转换并完成 SFT 分词；τ²-bench Retail 环境在固定的 commit 上运行。实测分布与技术积累见[数据规模](../../../../docs/KNOWHOW.md)。

## 选型

| 来源 | 公开内容 | 本项目用途 | 发布说明 |
| --- | --- | --- | --- |
| [APIGen-MT-5k](https://huggingface.co/datasets/Salesforce/APIGen-MT-5k) | 5,000 条多轮轨迹，零售与航空领域，含政策和工具定义 | 多轮 SFT | CC-BY-NC-4.0；数据卡含模型用途附加条款 |
| [ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE) | 11,300 条工具使用对话 | 工具选择、参数生成、澄清和拒绝调用的 SFT 补充 | Apache-2.0 |
| [τ²-bench](https://github.com/sierra-research/tau2-bench) | 用户交互、业务政策、可执行工具、任务奖励与 Gym 接口 | 在 retail 上运行在线 RL 和评测 | MIT；固定 release/commit 和任务切分 |

APIGen-MT-5k 和 ToolACE 是发布方合成后公开的数据。项目直接使用其现成版本并保留来源信息，τ²-bench 提供发布方构建的任务环境与评分规则。

## 步骤

1. 用 APIGen-MT-5k 学习多轮行为，用 ToolACE 补充工具选择、参数填写，以及没有合适工具时不调用。
2. 先用 1,500 条对话检查格式转换和 LoRA SFT，再用 5,000 条和全量数据训练。
3. 去掉与官方测试题重叠的对话，用全量数据重新训练。
4. 在 τ²-bench Retail 官方 train 任务上运行同步 GRPO，从 train 留出验证任务，官方 test 只用于最终评测。

APIGen-MT 来自 τ²-bench 的零售和航空领域，所以下文的重叠审计把目标实体和工具参数与每个官方任务逐一比较。用于 τ²-bench 的 SFT 策略是在移除重叠对话之后训练的。

## 获取与版本管理

从上表的官方发布入口获取文件和许可证；需要账号访问的仓库按其页面流程完成。首次下载记录来源 URL、revision/commit、下载日期、原始文件 SHA-256、许可证、原始 split 和过滤规则。

目录：

~~~text
data/public/
  apigen-mt-5k/<revision>/raw/
  toolace/<revision>/raw/
  processed/<version>/sft_train.jsonl
  processed/<version>/sft_validation.jsonl
  processed/<version>/manifest.json
data/environments/
  tau2-bench/<commit>/
~~~

原始文件按版本保存，格式转换写入 data/processed，token 样本写入 data/tokenized。data.build 用于本地测试夹具，data.sft 与 training.sft_data 负责公开数据准备。原始统计入口是 scripts/profile_public_data.py；转换和训练步骤见[单卡 SFT](sft-h800.md)。

锁定的 APIGen-MT revision 为 `abc4a517d67c541f85f6470cbd8fd3186b36830e` ，ToolACE revision 为 `6bda777c88d21e5a204703c1ee45597a8fa4f734`。原始对话分别为 5,000 和 11,300 条，源内精确去重后合计 16,297 条。原始统计产物是 `results/data/public-inventory-2026-11-08.json`；格式转换与 schema 筛选后保留 14,878 条，详情记录在 `data/processed/public-sft-v2/manifest.json`。

## SFT 格式转换

APIGen-MT 提供 conversations、system 和 tools 字段。转换时保留原始消息与工具 schema，建立角色映射：

| 原始角色 | 训练消息角色 | 处理 |
| --- | --- | --- |
| human | user | 保留用户输入，loss mask 为 0 |
| gpt | assistant | 保留模型回复，按输出位置计算监督损失 |
| function_call | assistant.tool_calls | 保留工具名和完整参数，生成稳定 call ID |
| observation | tool | 关联对应调用，保留原始返回，loss mask 为 0 |

APIGen-MT 的 tools 字段是 JSON 字符串；21,955 次显式调用中，16,929 次 arguments 为对象，5,026 次 arguments 为 JSON 字符串。统计解析器已覆盖两种参数表示。849 条 observation 的内容为空，转换时结合工具定义和调用结果语义决定保留规则。

ToolACE 的调用采用其发布格式，函数名可带空格，转换器已实现工具别名、字面量参数解析和 schema 检查。原始文本通过来源 revision、行号与记录哈希溯源。当前发现 3 条精确重复对话和 5 条空 assistant 消息。工具返回保持源内容语义，并与 call ID 配对；缺失或解析失败的记录按质量规则过滤，保存原始行号与原因。

train/validation 按任务实体、初始请求与近重复组划分，分别包含 13,390 和 1,488 条对话。工具 schema 留出作为单独的迁移评测。已用官方 tokenizer 构造首轮 1,500/150 条来源对话的训练/验证目标，检查生成前缀、完整调用、EOS 和 padding mask，记录长度筛选清单。

## Benchmark 重叠审计

APIGen-MT 对话使用 τ²-bench 零售和航空领域的数据库，因此两边会出现相同的用户、订单和预订。审计通过固定版本的数据库解析用户和记录，把每个官方任务与同领域的全部 APIGen-MT 对话逐一比较：

~~~powershell
uv run python scripts/audit_benchmark_overlap.py --benchmark-root data/environments/tau2-bench/5bfa7e37b36656b37dc6d022156be6563c1007f3 --sft data/processed/public-sft-v2 --output results/data/benchmark-overlap.json
~~~

以下是 public-sft-v2 对 τ²-bench commit 5bfa7e37b36656b37dc6d022156be6563c1007f3 的实测结果。每格统计至少有一条 SFT 训练对话达到或超过该级别的官方任务数：

| Benchmark 切分 | 领域 | 任务数 | 同用户 | 同记录 | 对同一目标的写操作 | 完全相同的写调用 | 完整解答 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 测试 | 零售 | 40 | 37 | 37 | 27 | 10 | 5 |
| 测试 | 航空 | 20 | 13 | 6 | 2 | 2 | 1 |
| 训练 | 零售 | 74 | 71 | 68 | 43 | 9 | 4 |
| 训练 | 航空 | 30 | 20 | 9 | 6 | 3 | 0 |

完全相同的写调用指参数一致的状态修改工具调用。完整解答指任务期望的每个状态修改动作都出现在同一条对话里。在 SFT 的 train 和 validation 两个切分中，有 115 条零售对话和 4 条航空对话对官方测试任务的同一目标执行了状态修改工具，其中 19 条和 4 条包含完全相同的调用。报告按级别列出这些对话 ID 作为移除候选。用于 τ²-bench 的 SFT 策略按“对同一目标的写操作”级别做了移除，共去掉 118 条训练对话。在 SFT 配置中把 benchmark_exclusion 设为报告路径、benchmark 切分和级别后，分词会移除列出的训练对话，并在清单中记录报告哈希和移除数量；训练会拒绝移除设置与配置不一致的数据集。审计比较的是实体和动作的同一性；针对其他记录的同义目标不在审计范围内。受版本控制的报告位于 evidence/data/benchmark-overlap-tau2-5bfa7e3-public-sft-v2.json。

## RL 环境

τ²-bench 提供 [Gym 接口](https://github.com/sierra-research/tau2-bench/blob/main/src/tau2/gym/README.md)，OpenEnv 也提供 [τ²-bench 适配文档](https://huggingface.co/docs/openenv/main/environments/tau2)。

OpenEnv 文档固定的上游数据 commit 为 5bfa7e37b36656b37dc6d022156be6563c1007f3。已读取该快照的 split_tasks.json：retail 为 74 个 train / 40 个 test，airline 为 30 / 20，telecom 为 74 / 40，合计 178 / 100；三个领域的 train/test ID 各自无交集。本项目的任务、工具、用户模拟器指南和评分规则都使用同一个 commit。

适配器提供：

- reset：加载公开训练任务、初始状态、政策和工具定义。
- step：执行模型工具调用或用户回复，回传工具观察、用户消息、停止状态和官方奖励。
- trace：保存原始 token、动作 mask、采样 logprob、policy_version、工具事件与环境版本。
- evaluation：固定用户模拟器与 judge，保留官方成功指标；调用成本和延迟另行记录。
- isolation：并发回合各自拥有独立状态，沿用上游任务 ID 和切分。

用户模拟器、judge 和可选 Worker 分别配置并计费。run_eval / collect_rollouts 接收本地夹具任务，公开环境通过对应适配器运行。

## 状态

| 项目 | 状态 |
| --- | --- |
| 公开来源、用途、许可证与版本策略 | 已整理 |
| 原始数据下载与固定 revision | APIGen-MT-5k、ToolACE 已完成，共约 157.28 MiB |
| 原始行数、角色、轮数、精确重复、哈希检查 | 已完成；16,300 条原始对话，源内精确去重后 16,297 条 |
| SFT 转换、schema 检查、任务分组与源内切分 | 已实现，14,878 条对话；组、内容哈希和关键实体跨 split 交集均为 0 |
| 官方 tokenizer、逐助手目标、mask 与长度筛选 | 已实现，首轮 train/validation 为 9,327 / 832 个目标 |
| 独立 benchmark 测试任务重叠审计 | 已对 τ²-bench 零售和航空任务实测；移除候选已记录；SFT 分词可按选定级别移除；用于 τ²-bench 的 SFT 策略在移除重叠对话后训练 |
| τ²-bench 环境适配 | 已实现；官方任务的采样和评测都通过它运行 |
| 本地 bootstrap 数据 | 用于协议调试和单元测试 |

相关接口见[代码与数据边界](../../../../docs/ARCHITECTURE.md)，训练验收见[训练设计](../../../../docs/TRAINING.md)。
