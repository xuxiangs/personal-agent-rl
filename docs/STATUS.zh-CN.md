[English](STATUS.md) | [中文](STATUS.zh-CN.md)

# 实现状态

下表中的组件都已实现。第二列说明检查方式，第三列给出结果和对应记录。实验数字见 [RESULTS.md](RESULTS.md)。

## 组件

| 组件 | 检查方式 | 结果 |
| --- | --- | --- |
| 本地夹具、快照、多轮工具与 Router/Worker 循环 | CPU 测试 | tests/ 用脚本模型跑完整的 episode |
| 精确答案、终态检查与故障记录 | CPU 测试 | 校验器比对答案、目标状态和每一个被改动的字段 |
| 公开数据转换、schema 检查、任务分组与哈希 | 完整数据集 | 16,300 条原始对话保留 14,878 条，train 与 validation 按任务组隔离 |
| 评测集重叠审计 | 完整数据集 | 40 道零售测试题中的 10 道、20 道航空测试题中的 2 道，在 SFT 数据里有完全相同的状态修改调用（[报告](../evidence/data/benchmark-overlap-tau2-5bfa7e3-public-sft-v2.json)） |
| 按用户轮次打包与 token 缓存 | CPU 审计 | 助手目标全部保留，输入 token 减少 43.04%（[等价审计](../evidence/optimization/userturn-equivalence.json)、[padding 审计](../evidence/optimization/userturn-cache-audit.json)） |
| 单卡 LoRA SFT | 一张 A800 | 分别用 1,500、5,000、13,390 和 13,272 条对话训练（[主机记录](../evidence/sft/a800-host.json)） |
| DDP LoRA SFT | 2 张 RTX PRO 6000 | 8 次 NCCL 更新，重载差异为零（[GPU 记录](../evidence/sft/pro6000-ddp-2gpu-20261211-v1/result.json)）；两个 Gloo 进程与单进程结果完全一致（[CPU 记录](../evidence/sft/cpu-ddp-v1/acceptance.json)） |
| checkpoint 精确续训 | CPU 与一张 A800 | CPU 续训逐位复现 adapter。A800 上最大差异为 7.0e-5，小于两次相同运行之间的 4.0e-4（[记录](../evidence/sft/a800-resume-smoke/comparison.json)） |
| adapter 合并与导出 | 一张 A800 | 合并差异为 6.2e-6 和 6.7e-6，容差为 1e-4 |
| vLLM 服务与并发执行 | 一张 A800 与 2 张 RTX PRO 6000 | 请求速率与延迟见 [PERFORMANCE.md](PERFORMANCE.md) |
| 采样端与训练端的一致性 | 一张 A800 与 RTX PRO 6000 | 对数概率差见 [PERFORMANCE.md](PERFORMANCE.md) |
| 成功率、路由、成本与延迟指标 | CPU 测试 | 执行任务与路由任务分开统计 |
| GRPO、GAE、DIS 与 value loss | CPU 测试 | 覆盖优势缩放和 detach 目标；训练器直接使用其中的 GRPO loss |
| τ²-bench 执行与官方评分 | CPU 测试与真实 API 调用 | 固定版本任务、独立状态、官方奖励，用户模拟器和裁判调用都计费入账（[记录](../evidence/verification/20261113-grpo-integration-v1/summary.json)） |
| 同步 GRPO | RTX PRO 6000 | 4 轮、32 次更新、发布 4 份策略（[记录](../evidence/evaluation/pro6000-tau2-retail-20261211-v2/grpo.json)） |
| 配对评测与离线回放 | 官方环境 | 用脚本回调运行 150 个 episode，所得 75 对记录回放结果一致（[记录](../evidence/evaluation/pro6000-tau2-retail-20261211-v2/offline-validation.json)） |
| 1、2、4、8 卡资源配置 | 静态检查 | 设备分配、批量换算与拓扑解析 |

## 软件检查

CPU 测试集有 300 多条测试。CI 在 Windows 和 Ubuntu 上运行这套测试，同时执行类型检查、lint、格式检查、锁文件检查和文档检查。另有一个独立的 CI 作业安装固定版本的 τ²-bench 源码，用脚本模型回调在官方环境里运行适配器、采集、预算和训练循环测试。

早先的验证运行记录在 evidence/verification/ 下：

- [Windows 与 Linux 测试运行](../evidence/verification/20261113-local-followup-v1/summary.json)
- [类型检查器迁移](../evidence/verification/20261113-ty-migration-v1/summary.json)
- [τ²-bench 接入](../evidence/verification/20261113-grpo-integration-v1/summary.json)
- [本机推理与产物核对](../evidence/verification/20261113-local-consolidation-v1/summary.json)

证据记录中的提交编号和 CI 链接对应本次发布之前的开发历史。

## 本机推理

在 RTX 5060 Laptop GPU 上，SFT 和 GRPO 的 adapter 都能在本地聊天环境中加载，并给出预期的查单调用。四次短探测的速度为 4.11 到 4.78 token/s，占用约 4.25 GiB 显存。命令见[本地测试流程](../.agents/skills/run-personal-agent-rl/references/local-testing.md)。
