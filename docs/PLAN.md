[English](PLAN.md) | [Chinese](PLAN.zh-CN.md)

# Project scope and stages

## Objective

The project trains a small model to complete multi-turn tool tasks and measures how SFT and GRPO change its behavior. Training data, tasks, and scoring come from published sources, so every number can be traced to a pinned version.

The core scenario is a request that needs several dependent tool calls. The model looks up the facts, makes only the needed edits, recovers when a tool fails, and leaves the records in the expected final state. In the local personal-assistant environment it also decides whether to ignore a request, handle it, or escalate it to a stronger frozen Worker.

## Stages

| ID | Stage | What was done |
| --- | --- | --- |
| M0 | Environment and evaluation | Exact answer and final-state verification, tool-fault attribution, and separate reporting for execution and routing tasks |
| M1 | Data and baselines | Pinned public releases, grouped train and validation splits, a benchmark overlap audit, and base-model scores on held-out dialogues and official tasks |
| M2 | SFT | Mask checks, LoRA training on one and two GPUs, exact resume, versioned export, and held-out evaluation |
| M3 | Synchronous GRPO | Raw sampled tokens and log-probabilities, a frozen sampling policy in each round, 4 rounds of sampling and updates, and an imitation control on successful rollouts |
| M4 | Diagnostics and efficiency | Group and learner coverage, KL and clip tracking, paired repeated evaluation, failure replay, and throughput on one and two GPUs |

[STATUS.md](STATUS.md) lists the components behind these stages, and [RESULTS.md](RESULTS.md) has the numbers. The project does not cover multi-day reminders, learning from user feedback, model merging, or multimodal input.

## Data design

Training uses published tasks, demonstrations, and executable environments: APIGen-MT-5k for multi-turn SFT, ToolACE for tool selection and argument coverage, and the official τ²-bench Retail training split for online RL.

Every downloaded release records its dataset name, revision, file hashes, source ids, license, and original split. SFT validation is grouped by task entities, initial requests, and near-duplicate clusters. RL keeps the upstream train and test splits intact and takes its validation tasks out of train. APIGen-MT shares domains with τ²-bench, so the overlap between SFT demonstrations and test tasks is audited, and the overlapping training conversations are removed. The data.build and bootstrap data are local regression fixtures. Details are in [data preparation](../.agents/skills/run-personal-agent-rl/references/data-preparation.md).

Repeated comparisons and training controls use the 15 reserved validation tasks. The 40 official test tasks were run once for each of the base, SFT, and GRPO policies.

## Reward and task quality

τ²-bench runs use the official task reward without changes.

In the local environment, the reward starts from task success and subtracts penalties for escalation, evidence length, unobserved or invalid ids, ungrounded quotes, and missed handling. Reward versions keep older runs separate. The success and missed-task terms partly use the allowed_decisions and gold_decision labels, and decision_only is purely a routing-label check, so execution_success_rate and routing_label_success_rate are always reported separately.

Final-state verification catches wrong outcomes and out-of-scope edits. It cannot see an invalid write that is later undone, so every tool call is also logged as an event.

## Fair comparisons

Inside a comparison, the data, base model, tools, stopping rules, and sampling budget are fixed. [EXPERIMENTS.md](EXPERIMENTS.md) lists every comparison with its controls. Training tokens, API spend, repeated evaluations, and training seeds are counted separately. Each experiment keeps its configuration, dependency versions, data manifests, per-task outcomes, and checksums, and results are reported together with the scope in which they hold.

## Compute

Single-GPU and multi-GPU runs share the same data, trajectory, loss, and evaluation contracts. On one GPU, sampling and training alternate. With several GPUs, SFT uses DDP and serving uses independent replicas. Layouts are in [DISTRIBUTED.md](DISTRIBUTED.md), and [GPU_COMPARISON.md](GPU_COMPARISON.md) compares the hardware.

## Design references

- The Router/Worker split draws on [DeepSeek Super-agent](https://github.com/deepseek-ai/dsh-superagent-prototype).
- Evidence packaging draws on [s3](https://arxiv.org/abs/2505.14146).
- The single-trajectory actor-critic reference draws on [SAO](https://arxiv.org/abs/2607.07508).
- Reporting unwarranted intervention and missed handling as two separate rates follows the arbitration question in [Proactive AI for Superintelligent Agents](https://empathyang.github.io/Proactive-AI-for-Superintelligent-Agents/).
