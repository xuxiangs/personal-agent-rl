[English](REVIEW_FINDINGS.md) | [中文](REVIEW_FINDINGS.zh-CN.md)

# 缺陷复核与设计决策

## 范围与证据

这份复核使用离线 CPU 夹具、脚本策略、本地 HTTP 夹具、微型随机模型和双进程 Gloo 运行。完整模型训练和 GPU 服务的实测见 [RESULTS.md](RESULTS.md) 与 [PERFORMANCE.md](PERFORMANCE.md)，真实 MCP 传输没有测试。复核过程没有改动现有的 data、results 和独立 vLLM 运行环境；验证命令见[验证技能](../.agents/skills/verify-personal-agent-rl/SKILL.md)。

## B1：故障资格与策略选择

为了看清奖励资格规则会不会暗中偏袒某种恢复策略，我们用 generate_user 做了一组受控 CPU 实测（世界种子 3、第一条 lookup 任务、fault_rate=0.5、回合种子 0 到 99）。两种脚本策略一开始都去读目标日程；撞上超时后，一种原样重试 read_record，另一种改用日程完整标题去搜 search_events。两种策略都最多重试一次，最后返回同一个已知正确的夹具答案——这样就能把“资格筛选偏差”干干净净地剥离出来，不掺杂模型能力因素。

| 策略 | 尝试数 | 正确答案 | 发生环境故障 | 奖励有效 | 已恢复故障 |
| --- | --- | --- | --- | --- | --- |
| 相同调用重试 | 100 | 100 | 58 | 76 | 34 |
| 替代查询 | 100 | 100 | 58 | 42 | 0 |

这 34 个回合的差距暴露了一个隐蔽的坑：复核当时的架构文档和测试只认“相同调用再试一次成功”才算恢复，于是哪怕替代查询干脆利落地把问题解决了，第一次超时的未解决标记还一直挂在那里。在独立故障概率为 p、最多重试一次的设定下，这套脚本策略的期望奖励有效率在相同重试下是 1-p*p，换成替代查询就跌成了 1-p——相当于悄悄诱导 RL 只学死磕重试。

我们在 reward_version=4 里彻底改掉了这条规则：只要执行阶段证据能确认调用压根没落下去，底层状态就没有被污染，整个回合依然是可判定的，后续不管采取哪种策略都按实际任务结果拿奖励（读操作和写操作一视同仁）。至于真正结果未知的故障（比如普通超时和内部异常），依然保持奖励无效，直到显式状态确认或幂等协议查清真相——毕竟最终答案蒙对了并不能证明一次未知写入有没有落盘。与此同时，unrecovered_env_failures 继续把相同调用恢复率单独记在旁边，和奖励资格解耦。改完后再跑一遍完全相同的测试，两种策略各自都有 100 个回合拿到了奖励资格，而恢复故障数依然清清楚楚地保持在 34 和 0。工具没有标注副作用，所以结果未知的只读调用也按未知写入处理。

## B2：收集路径与合并方案

| 属性 | 同步路径 | 异步路径 |
| --- | --- | --- |
| 入口 | eval/run_eval.py；scripts/collect_rollouts.py；rl/rollout.py | scripts/run_async.py；runtime/async_runner.py |
| 主要用途 | 旧夹具评测、分组消息诊断，以及可选的成功轨迹 SFT | 有界并发夹具评测与冻结策略 token 收集（客户端也供 inference_bench.py 共用） |
| 客户端 | OpenAICompatLLM | 经 ModelBridge 接入的 AsyncOpenAICompatLLM |
| 采样 | 仅传环境种子、不传模型种子，默认 temperature=0.0 | 同时传环境种子和模型种子，默认 temperature=1.0，会话副本粘性带随机 UUID |
| 训练记录 | 带 trainable 标记的 messages_v1 | 带真实 prompt/response ID、logprob、mask 和 policy_version 的 token_turns_v1 |
| 请求重试 | 已安装 OpenAI SDK 默认 max_retries=2，无应用层重试循环 | SDK max_retries=0，失败请求直接记作失败尝试 |
| 故障 | 未捕获异常会直接打断收集 | 逐任务记错；冻结策略版本一旦变化就立刻中止并排空其余任务 |
| 输出 | 可能覆盖已有文件；记录现已逐条 flush | 排他创建输出、回合轨迹与汇总；评测记录现已逐条 flush |
| 分组 | 默认 group_size=8；可选成功轨迹 SFT 保留退化组 | 默认 group_size=4；rollout 丢弃退化组和无效样本 |

两条路径现在已经共用同一套核心组件——回合执行、校验器、奖励、指标和 AdvantageConfig，所以分组统计都会排除无效样本并采用完全相同的分辨率与下限。两种样本格式都保留了评分溯源，token turn 还会补全完整的采样溯源。tests/test_pipeline.py 覆住了同步逐条落盘可见性，tests/test_async_runtime.py 则覆住了异步预检、取消、策略版本变化、逐任务故障和可配置的退化判定。运行技能和 TRAINING 文档都写清了两条路径，vLLM 参考文档也把 token 采集明确指向 run_async。runtime/tau2_collect.py 中的 τ²-bench 采集器同样写出 token_turns_v1，由 training/grpo.py 中的 GRPO 训练器读取。

两条路径保持分开。messages_v1 是诊断格式，token_turns_v1 是可训练格式，两者各有自己的序列化器。重试、文件覆盖和模型种子的差别见上表，可选的成功轨迹 SFT 通道属于同步路径。

## B3：SFT 数值与生命周期复核

我们修掉了一个生命周期遗漏：原先跑到 max_steps 不会立刻跳出外层 epoch 循环——配 3 次更新、5 个 epoch 再开持久 worker 时，老代码一口气拉起了 [0,1,2,3,4] 五轮 sampler epoch，修完后只跑 [0,1] 就干脆停住，省掉了优化器预算花光后的白白预取。因为 sampler 跑在父进程里，更新 sampler.epoch 对持久 worker 依然生效，这和 [PyTorch DataLoader 文档](https://docs.pytorch.org/docs/2.15/data.html) 的行为一致。

我们还核对了学习率调度器的边界行为：在本地微型 LoRA 运行里设 warmup_ratio=0.67、总更新 3 次，实际生效的系数序列是 [0.5,1,1]，紧接着汇报的下一步学习率才是 0。也就是说首末两次优化器更新的学习率都是正的，调度器是在最后一次更新之后才归零，边界峰值会重复一次。这是一条明确的离散约定，真想改应该当成正式实验来测，别把末尾打印出的 next_learning_rate 误解成白跑了一步。

可选的 eval_steps（默认 0）用来开启周期验证：设为正数后所有 rank 一起参与，沿用原有的按 token 加权归约，把 validation_ce 写进逐步指标。在微型 CPU 对照里，eval_steps=2 和 eval_steps=0 跑出的 adapter 张量逐位一致；原先的不等 token 累积和真实双进程 Gloo 梯度测试继续作为硬验收标准。

另一个隐蔽坑出在 RankBatchSampler 补齐不完整全局 batch 的方式上。复核当时它是靠重复真实窗口凑够 world size 的整数倍：比如 19 个窗口配 4 个 rank 会吐出 20 个窗口（其中一条被多算了一遍），全局 token 归一化算的其实是这个补齐多重集的目标，而不是原始数据集的目标。我们干脆改成了零损失补齐行：补齐位置照常填输入，但 loss mask 全置零，这样每个 rank 走的步数依然对齐，而在任意数据规模下优化的目标函数都和单卡一模一样（各 rank 仍把局部损失分子乘以 world_size 再除以全局归约目标 token 数，用来抵消 DDP 的梯度平均）。拿 3 个目标数不等的窗口在 2 个 CPU Gloo 进程上实测（micro-batch 2、2 次更新）：重复补齐监督了 22 个 token，而单进程只有 16 个，adapter 最大偏差高达 0.0597；换成零损失补齐后，两边都正好监督 16 个 token，adapter 最大偏差压到了 0.000001 以下。即便某个 rank 的最后一个 micro-batch 全是补齐行，它也会照常同步梯度，同时 run_manifest.json 会记下 zero_loss_tail_windows_per_epoch。

最后，早期周期 checkpoint 只存了 adapter 权重。后来我们把落盘时机定在没有未完成累积的更新边界，顺带把优化器、学习率调度器、epoch、采样游标、进度计数和各 rank 的 RNG 状态统统存下来。这里藏着一个很刁钻的细节：续训时必须等 DataLoader 迭代器建好*之后*再恢复 RNG，因为建迭代器本身就会从 CPU dropout 共用的随机数生成器里抽数。实测在 LoRA dropout 为 0.1 时，6 次更新的单进程运行分别从第 1、2、5 次更新续训，8 次更新的双进程 Gloo 运行从第 3 次更新续训，得到的 adapter 张量和后续指标都和不中断运行完全一致。单张 A800 上，4 次更新从第 2 次更新续训后的最大差异为 7.0e-5，比两次完全相同的不中断运行之间的 4.0e-4 波动还要小（evidence/sft/a800-resume-smoke/comparison.json）。另外，周期验证只负责记录观察，不会自动挑模型或回滚 checkpoint。

## B4：边界缺陷

| 区域 | 缺陷与修正 | 边界 |
| --- | --- | --- |
| data/sft.py | ToolACE 里以未回复工具调用收尾的对话曾被放行；现在两种来源一律拒收悬空调用，同时拦下非有限字面量和重复字典键。 | 近重复分组属于启发式，独立的 benchmark 重叠审计单走一道工序。 |
| data/public_inventory.py | APIGen 里的 NaN、溢出数值和重复参数键曾被接受；严格调用解码现在会干脆拒绝。 | 原始盘点的可解析性仍和最终 SFT 资格分开算账。 |
| training/sft_data.py 与 sft.py | 2.5 或 True 这类 JSON token ID 曾被悄悄强转成整数；共用入口校验器现在直接拦截非法 ID 和 label，并在分词前挡掉失败或格式错误的源数据集。 | 超出 uint32 范围的词表边界检查，还得结合实际 tokenizer 与模型契约。 |
| training/token_cache.py | 文件哈希对得上，里面仍可能藏着非二进制 mask、错位 EOS 或不一致的目标数；现在每读一条内存映射记录都会当场验 mask 语义。 | 哈希只担保文件相对清单没坏，不证明上游发布方真伪。 |
| training/export.py | 相对 tokenizer 路径一换工作目录就失效；现在统一写绝对路径，保存中途断掉也会留着 FAILED 标记，直到导出完整结束才清掉。 | 挪动导出目录后仍需更新 client.json；合并探针只是有界数值核对，不等同于完整生成验收。 |
| runtime/vllm_server.py | 配置里直接填本地模型路径曾绕过身份核对；现在所有本地导出都必须过哈希、文件清单、策略身份和服务名检查，同时拦下非法标量和非十六进制远端 revision。 | GPU 上的服务实测见 [PERFORMANCE.md](PERFORMANCE.md)。 |
| runtime/resources.py | 缺行、不对称、重复列或非法链路的拓扑矩阵曾蒙混过关；预检现在会在报 topology_checked 之前把它们全部挡下来。 | 拓扑文件属于外部输入，真实带宽还要靠宿主机实测。 |
| harness/template.py | 重复 XML 参数会默默盖掉前值，嵌套或畸形批次甚至能吐出半截调用；现在整批拒收畸形输出，保留原文交给格式重试处理。 | 只面向本项目约定的工具模板语法，不是通用 XML 解析器。 |
| env/mcp_server.py | 服务抛异常时 Store 句柄没关；现已套上上下文管理器确保释放。 | 注册和生命周期由夹具测试覆盖，当前环境未安装可选 MCP extra。 |

这一轮还顺手补上了一个关键的数值修复：GRPO 的旧策略/参考策略 logprob 与 advantage、DIS 的 advantage，以及 value loss 的 target 现在都显式 detach，并用反向传播回归确认梯度只流向当前策略或价值张量，补上了数学参考函数和训练验收契约之间的缺口。

## B5：依赖解析与检查

uv.lock 为所有 extra 维护同一份解析。train 和 sft 共用 torch 2.15.0，template 和 sft 共用 transformers 5.22.2，data 和 sft 共用 jsonschema 4.26.0。选择某个 extra，就是从这份锁文件里选取一个子集。sft extra 直接引用 train、template 和 data，因此每个固定版本在 pyproject.toml 里只写一次；pytest、pytest-cov 和 ty 组成 uv run 默认使用的 dev 依赖组。基础依赖保持为空，因为 PersonalEnv 在工具入口校验参数；模板工具则保留一个只含 tokenizer 的 extra。

源码、脚本和测试用 Ruff 0.17.4 统一格式和检查，pyproject.toml 通过 required-version 固定这个版本。默认规则之外加了 B905 和 PT011，有意保留的边界处理例外按文件列在同一处，因为源码不写行内注释。ty 0.0.103 面向 Python 3.11 检查 src/ 和 tools/，只放行可选 mcp 和 fla extra 的缺失导入，并把警告当作失败。分词器、异步客户端、重叠报告和内存映射的显式类型契约保留了全部运行时校验，脚本里的 AssistantTurn 实例优先于回调。

.github/workflows/ci.yml 中的 CI 检查锁文件、格式、lint、类型和文档，并在 Windows 和 Ubuntu 上运行 CPU 测试集。另有一个作业在固定版本的官方源码上运行 τ²-bench 适配器、采集、预算和训练循环测试。文档检查放在安装包之外的 tools/verify_docs.py，要求每个 Markdown 文件要么双语成对，要么列入仅英文清单。

## 优势设计决策

训练器把分辨率死区和标准差下限组合使用，因为这样最平衡：既守住了平移不变性，又在组内结果真正拉开差距时保留了原有的归一化信号。单用下限，微小噪声还是会漏出梯度；单用死区，刚迈过门槛的小差距依然会被放大；只做均值中心化虽不放大方差，却会把每组的梯度尺度搅乱。[Dr. GRPO](https://arxiv.org/abs/2503.20783) 给了我们把归一化当成算法选项来评估的动机，但它的结论没法直接替本项目的近似证据 token 成本标定参数——所以这组阈值是工程默认值。
