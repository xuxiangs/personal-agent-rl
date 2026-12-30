[English](ARCHITECTURE.md) | [中文](ARCHITECTURE.zh-CN.md)

# 系统架构与数据契约

本项目为个人助理训练一个小型 Router 模型。每收到一条请求，Router 先用工具查阅用户的邮件、日程、订单和记忆，再决定是忽略这条请求、自己处理，还是升级给能力更强的 Worker 模型。Worker 在一次实验中保持不变，只有 Router 参与学习。本文介绍代码如何按模块划分、数据和轨迹如何在模块之间流动，以及校验、奖励和指标依赖哪些契约。

## 整体流程

正式训练从公开发布的数据集开始。data/sft.py 转换公开对话并按组切分，training/sft_data.py 用官方对话模板渲染每个助手目标并生成 loss mask，SFT 训练器再在缓存好的 token 上训练 LoRA 适配器。之后 training/export.py 合并并导出模型，导出文件决定了它的 policy_version。

采样端用 vLLM 部署这份导出模型。run_async 并发运行大量任务，记录每一轮实际采样到的 token 和 logprob，计算奖励和组内优势，然后写出训练样本。training/grpo.py 只用同一个 policy_version 采样出的轮次来更新适配器，下一次导出会得到新的版本号。评测在固定数据上运行同样的 episode 并计算指标。data/build.py 生成的本地夹具用户则用于回归测试和快照检查。

```mermaid
flowchart TB
    subgraph PREP ["数据准备"]
        RAW["公开数据集<br/>固定来源版本"] --> CONV["data/sft.py<br/>格式转换与分组切分"]
        FIX["data/build.py<br/>本地夹具用户"]
    end
    subgraph TRAIN ["训练"]
        TOK["training/sft_data.py<br/>模板目标与 loss mask"] --> CACHE["training/token_cache.py<br/>内存映射 token 缓存"]
        CACHE --> SFT["training/sft.py<br/>单卡或 DDP 的 LoRA SFT"]
        SFT --> EXP["training/export.py<br/>合并导出并确定 policy_version"]
        GRPO["training/grpo.py<br/>GRPO 更新"] --> EXP
    end
    subgraph SAMPLE ["采样与评测"]
        VLLM["runtime/vllm_server.py<br/>vLLM 服务"]
        RUN["runtime/async_runner.py<br/>并发运行 episode"]
        EP["episode.py<br/>单个任务"]
        EVAL["eval/<br/>固定数据上的指标"]
    end
    CONV --> TOK
    EXP --> VLLM
    VLLM <-->|"token 请求"| RUN
    RUN --> EP
    FIX --> EP
    EP --> EVAL
    RUN -->|"token 轮次、奖励、优势"| GRPO
```

## 模块分工

| 模块 | 职责 | 边界 |
| --- | --- | --- |
| [data/build.py](../src/pa_rl/data/build.py) | 构建本地夹具用户，记录用户切分、种子范围和内容哈希 | 在 CPU 上运行；输出目录必须是新建目录或空目录 |
| [data/sft.py](../src/pa_rl/data/sft.py) | 转换公开对话、schema 以及工具名和参数，配对调用与返回，并按组切分 | 原始文件按来源版本只读保存；过滤原因和原始行号都会记录 |
| [training/sft_data.py](../src/pa_rl/training/sft_data.py) | 用官方模板构建逐条助手目标、token 前缀和 mask，并按长度筛选 | 同一对话的所有目标留在同一个 split |
| [training/sft.py](../src/pa_rl/training/sft.py)、[distributed.py](../src/pa_rl/training/distributed.py) | 单卡或 DDP 训练 LoRA，按全局 token 数归一化，负责评估、保存和重载 | 不同布局下全局批量保持一致；CPU 双进程与单进程结果完全一致 |
| [training/token_cache.py](../src/pa_rl/training/token_cache.py)、[export.py](../src/pa_rl/training/export.py) | 内存映射 token 缓存、按长度分桶，并导出合并后的模型 | 校验数据集哈希；导出文件决定 policy_version |
| [training/grpo.py](../src/pa_rl/training/grpo.py) | 用 rollout 的 token 轮次对 LoRA 策略做 GRPO 更新 | 拒绝来自其他 policy_version 或修改过采样设置的轮次 |
| [harness/async_llm.py](../src/pa_rl/harness/async_llm.py) | 发送异步 chat 请求和 vLLM token 请求 | 保留真实的 prompt 与 response ID、logprob、结束原因和版本 |
| [runtime/async_runner.py](../src/pa_rl/runtime/async_runner.py)、[concurrency.py](../src/pa_rl/runtime/concurrency.py) | 以有界并发运行任务，桥接模型调用，并处理取消 | 每个 SQLite 快照的整个生命周期都在同一个线程内完成 |
| [runtime/vllm_server.py](../src/pa_rl/runtime/vllm_server.py) | 为导出的模型启动 vLLM 服务 | 服务的模型名必须与导出身份一致 |
| [env/tasks.py](../src/pa_rl/env/tasks.py) | 定义和序列化任务 | 旧的 verify 导入仍然可用；实现位于 verification.py |
| [env/verification.py](../src/pa_rl/env/verification.py) | 检查精确答案、目标状态、允许改动的终态字段和失败原因 | 使用确定性规则和固定的目标状态 |
| [env/store.py](../src/pa_rl/env/store.py)、[synth.py](../src/pa_rl/env/synth.py)、[tools.py](../src/pa_rl/env/tools.py) | 提供夹具世界、快照、工具，以及执行前注入的故障 | 没有通用的预算与权限事务层 |
| [harness/trajectory.py](../src/pa_rl/harness/trajectory.py) | 记录消息、可训练标记、工具事件、原始生成和故障 | 保留每次生成时的真实上下文 |
| [harness/loop.py](../src/pa_rl/harness/loop.py) | 运行模型与工具之间的循环，处理重试和停止规则 | 任务是否成功由 verifier 判定，奖励由 rl/ 计算 |
| [agents/](../src/pa_rl/agents) | 定义 Router 和 Worker 的角色与提示词 | 每个角色只接收任务请求、工具定义和自己有权看到的观察 |
| [episode.py](../src/pa_rl/episode.py) | 隔离快照、组合角色、执行校验并汇总结果 | 参数更新由训练适配器负责 |
| [rl/](../src/pa_rl/rl) | 计算奖励、组采样、优势和参考损失 | 使用固定的任务版本和校验器版本 |
| [eval/](../src/pa_rl/eval) | 在固定数据上执行任务并计算指标 | prompt 选择使用 validation 集 |
| [runtime/resources.py](../src/pa_rl/runtime/resources.py) | 静态检查 GPU 分配、并行度、批量大小和拓扑 | 只检查配置方案，不启动进程 |

脚本层保持轻薄：只解析命令行参数，再把工作交给这些模块。

## 一个任务的完整流程

每个任务都在独立的 Store 快照里跑，并发任务之间绝不会踩到彼此的写入。episode.py 每次都先叫 Router 上场：要是 Router 选择 ignore 或 self，流程直接进校验；要是它决定 escalate，Worker 就会在同一份快照上启动自己的 Harness，接过 Router 整理好的任务简报和证据包继续干活。执行收尾后，verifier 检查答案和终态，reward 模块再把判定结果变成训练信号。

作为对照基线，all_cloud 和 oracle 会跳过 Router，把任务直接交给 Worker——前者把全部工具摊开给它，后者把标准参考证据直接递到手里。

```mermaid
flowchart TD
    TASK["任务"] --> SNAP["Store.fork<br/>独立快照"]
    SNAP --> ROUTER["Router Harness"]
    ROUTER -->|"ignore、self 或无效输出"| VERIFY["verify<br/>答案、目标状态、字段范围"]
    ROUTER -->|"escalate<br/>附任务简报和证据"| WORKER["Worker Harness<br/>同一快照"]
    WORKER --> VERIFY
    VERIFY --> RESULT["EpisodeResult"]
    RESULT --> REWARD["rl/reward.py<br/>为有奖励资格的 episode<br/>计算奖励"]
```

## Harness 与 Agent Loop

Harness 管工具、管观察、管停止规则——简单说，每一步怎么走由模型拿主意，Python 负责执行并把护栏立住。每一轮分成四步：

1. llm.chat 拿着历史消息和工具 schema，生成一条助手回复。
2. 如果回复里带了工具调用，Harness 就按顺序校验工具名、JSON 参数和函数签名，实际执行调用并记录耗时与报错，再把结果作为观察拼回历史。
3. 下一轮模型读到这些观察，再决定是接着调工具还是给出最终答复。
4. 吐出合法的最终 JSON 时，该角色的循环就自然结束；要是调用预算花光、同一调用撞上重复上限，或者格式重试次数耗尽，循环也会及时刹住。

```mermaid
flowchart TD
    START["历史消息和工具 schema"] --> GEN["llm.chat 生成助手消息"]
    GEN --> KIND{"模型返回了什么？"}
    KIND -->|"最终 JSON"| FINAL["停止：final"]
    KIND -->|"没有有效的最终 JSON"| FORMAT{"还有格式重试次数吗？"}
    FORMAT -->|"有，追加格式提示"| BUDGET{"还有模型调用次数吗？"}
    FORMAT -->|"没有"| FORMATERR["停止：format_error"]
    KIND -->|"工具调用"| REPEAT{"相同调用超过重复上限？"}
    REPEAT -->|"是"| CANCEL["取消本批次剩余调用<br/>停止：loop_detected"]
    REPEAT -->|"否"| EXEC["检查工具名、JSON 参数和函数签名<br/>执行并记录耗时和错误"]
    EXEC --> OBS["追加观察"]
    OBS --> MORE{"本批次还有调用吗？"}
    MORE -->|"有"| REPEAT
    MORE -->|"没有"| BUDGET
    BUDGET -->|"有"| GEN
    BUDGET -->|"没有"| MAXSTEPS["停止：max_steps"]
```

默认配置下，Router 和 Worker 各有 10 次模型调用额度，工具和参数完全相同的调用最多重复 3 次，格式错误最多重试 2 次。单个任务内部按依赖顺序串行执行，run_async 则负责在不同任务之间并发重叠模型请求和工具执行。

PersonalEnv 在工具入口就会校验字符串、整数、分页和时间戳参数。非法入参抛出 ToolError，算在模型头上，因此这条 episode 依然有奖励资格。与此同时，Harness 仍会把参数绑定到 Python 函数签名，把意料之外的内部异常记作环境故障。read_record 的 schema 把 max_chars 限制在 1 到 1200，要求 offset 非负。直接调用和 MCP 调用共用这道工具入口；Harness 层本身不做通用的 JSON Schema 校验。

一旦重复调用上限打断了轨迹，同批次里还没来得及跑的调用都会收到一条 cancelled 回复和对应事件。取消既不增加已执行调用数，也不算环境故障，原始助手输出也原封不动留着。已知在执行前发生的超时不会消耗重复预算——所以后续重试只受 max_steps 约束；而结果未知的故障仍会正常计入重复次数。

公开 SFT 用的是发布方原始对话加官方模型模板，本地 Harness 则跑我们自己的个人助理协议和回归夹具。τ²-bench 适配器严格对齐官方的交互、评分和终止语义，由 CPU 测试覆盖，[RESULTS.md](RESULTS.md) 中的官方评测也通过它运行。个人助理的最终 JSON、公开环境的回复动作以及终止状态，各自走独立的协议适配器。

## 任务结果与校验

日期类答案固定写成单个 YYYY-MM-DD 字符串，日程集合类答案写成去重后的 ID 数组（为空时必须显式写 []）。旧的 answer_contains 校验方式已经下线，再遇到会直接报错；历史任务如果想继续用，需要在新数据版本里显式迁成 answer_exact 或 answer_date。历史评测结果会保留当时打分所用的 verifier_version。

每个任务都会过终态校验。只读任务和路由标签任务不能动库里任何数据；状态修改任务只能碰 expect 里点名的记录和字段，如果目标状态原本就已经满足，也算幂等完成。校验检查的是 Store.dump 暴露的结构化状态，所以写入工具只修改结构化状态，Markdown 记忆文件对模型只读。每次工具调用也会作为事件记录下来。

校验输出包含 success、decision_ok、check_ok、state_ok、scope_ok、failure_reasons、check_type 和 verifier_version，评测报告里会把 wrong_answer、target_not_met、unauthorized_state_change 和 invalid_decision 逐项拆开统计。

decision_only 任务检查路由标签是否对上，同时要求零写入。因为 allowed_decisions 和 missed 目前仍来自任务标注，实验报告都会把这份监督来源交代清楚。

## 工具故障与奖励有效性

每次工具调用都会记下 call_id、工具名、原始参数、状态、耗时、错误类型以及结果是否未知。关键一点是：env_failures 忠实记录历史故障次数，就算模型后面成功恢复了，这个计数也不会清零。

```mermaid
flowchart TD
    CALL["工具调用失败"] --> WHERE{"故障类型"}
    WHERE -->|"未知工具、JSON 无效、<br/>签名不匹配、ToolError"| MODEL["模型错误<br/>计入 tool_errors<br/>episode 仍有奖励资格"]
    WHERE -->|"执行前注入的超时"| KNOWN["确认未执行<br/>计入 env_failures<br/>episode 仍有奖励资格"]
    WHERE -->|"普通超时或内部异常"| UNKNOWN["结果未知<br/>计入 env_failures<br/>reward_valid 变为 false"]
    KNOWN --> RETRY{"同一角色轨迹中，<br/>相同工具和参数<br/>后来是否调用成功？"}
    RETRY -->|"是"| RECOVERED["已恢复"]
    RETRY -->|"否"| UNRECOVERED["计入 unrecovered_env_failures"]
```

- 执行前注入的超时能明明白白确认调用压根没落下去，所以不管模型后面怎么应对，这条 episode 的结果都是确定的、照样有奖励资格。unrecovered_env_failures 则单独统计这类故障里，在同角色轨迹中没被相同工具、相同参数的后续成功调用救回来的次数。
- 普通超时的结果默认按未知处理。只要前面可能发生过写入，未解决标记就会一直挂着，直到幂等键或状态回查把真实结果确认下来。
- 未知的内部异常会一直记在账上；哪怕模型绕路把任务做完了，前面那笔悬而未决的故障也不会自动销账。
- Router 和 Worker 之间的跨角色恢复需要显式关联，我们不做拍脑袋推断。

EpisodeResult.reward_valid 才决定这条 episode 能不能拿训练奖励，env_failure 只是记一笔“曾经出过错”——只有结果未知的故障才会把 reward_valid 置为 false。没有 reward_valid 字段的旧日志退回“只要有环境故障就排除”的保守规则；筛 SFT 成功轨迹时同样会去掉奖励无效的记录。

夹具不模拟以下情况：提交成功但回执丢失、出错后通过状态查询确认结果，以及幂等键机制。

## 数据与运行产物

本地夹具生成器会写出 manifest.json，把 split、seed、模板变体和每个用户文件的哈希记清。文件只要动过就必须生成新清单，评测产物也跟着校验器版本归档。每个夹具用户同时带 SQLite 和 Markdown 状态，用来测快照隔离。正式训练的数据全部来自公开发布版本，导入清单会锁死来源 revision、原始切分、许可证和文件哈希，具体步骤见[数据准备](../.agents/skills/run-personal-agent-rl/references/data-preparation.md)。

每次实验独占一个 runs/<run-id>/ 目录，里面打包放着配置、版本信息、资源预检、逐条 episode 记录、指标和 checkpoint。SFT 会自动落盘 run_manifest.json、metrics.jsonl 和 result.json；并发采样会留存原始生成与策略版本，服务启动和模型导出也各自配有清单。

RL 训练适配器负责把原始采样 token、工具观察、mask 和 policy_version 递给训练器，让 episode.py 专心做好任务执行。每个模型只能看到自己角色获准访问的消息和工具返回，标准答案和校验逻辑始终留在评测一侧。

## 证据引用

引用审计盯着的是 Router 亲眼见过的东西，而不是数据库里客观存在的东西。被引用的 ID 必须真实存在，并且完整出现在 Router 可见的工具返回前缀里——id 字段、source_id 这类关联字段和 Markdown 链接都算数；但被截断吃掉的 ID、只出现在工具入参里的 ID，以及只有 Worker 看到过的观察统统不算。Oracle 证据直接算作可信的底层存储证据，没过这道关的引用全记在 n_fake 里。

对于已经落地的 ID，非空 quote 必须原字摘自源字段、记录的规范渲染，或当时亮出这个 ID 的那段可见工具结果片段（状态取初始态或 Router 结束态均可）。列表返回里的每一项各自算独立片段，防止模型把隔壁搜索结果的话安到这个 ID 头上。比对时会折叠空白并剥掉首尾省略号，但大小写和用词必须一字不差。不合格的摘录单独记在 n_bad_quotes 里，空摘录允许放行。这套检查只核对原文出处，不判断语义相关性，也不追踪记录的中间版本。

## 指标解读

为了跟早期结果对齐，我们保留了总指标 success_rate，同时把 execution_success_rate（带答案或状态校验的任务）和 routing_label_success_rate（纯路由标签任务）拆开看。在路由部分，两类仲裁失误也分得清清楚楚：unwarranted_intervention_rate 看“本来该忽略，Router 却动手或升级了”的比例，miss_rate 看“本来该处理，却被忽略了”的比例，各自的分母由 should_ignore_episodes 和 should_act_episodes 给出。scope_violation_rate 则记录所有经校验 episode 中越界改了无关字段的比例。

可靠性这边，env_failure_rate 统计踩到过环境故障的 episode 占比，recovered_env_failure_rate 统计仍有奖励资格、且所有故障都被相同调用救回来的 episode 占比，两者的分母都是全部 episode。eligible_success_rate 只看结果可判定的 episode 的成功率，汇报时始终和覆盖全部尝试的端到端成功率并排呈现。

证据质量指标里，fake_id_rate 仍是 n_fake 大于 0 的 episode 占比。因为引用口径更新过，reward_versions 会标明一批日志用的到底是哪一版评分规则，bad_quote_rate 也只统计开启了摘录审计的记录。evidence_recall 和 evidence_precision 按模型声明的 ID 算重合度，grounded_evidence_recall 和 grounded_evidence_precision 则要求这些 ID 真在可见上下文里出现过。历史日志里的 answer_contains 记录在统计中仍归入执行任务，尽管新版校验器已经拒绝这类任务。

成本按配置的 token 单价估算，价格填 0 表示这部分未计价或不计入，GPU 小时和工具调用费不包含在内。pass^k 看多次尝试是不是次次都成，pass@k 看至少成一次的概率。旧的同步 run_eval 里，--seeds 只切换环境故障种子；run_async 会顺带传入模型采样种子，并把每条 episode 钉到固定副本上。这些指标都是点估计，GPU 对比实验的区间见 [RESULTS.md](RESULTS.md)。
