[English](README.md) | [Chinese](README.zh-CN.md)

# Personal Agent RL: constrained multi-turn tool execution

This project post-trains Qwen3.5-2B to complete multi-turn tool tasks. It covers the full path: cleaning public dialogues, LoRA SFT, synchronous GRPO on vLLM rollouts, and official τ²-bench scoring. The GRPO trainer is plain PyTorch and uses no RL framework.

The trained model is called the Router. It looks up information, calls tools, recovers from failed calls, and answers within step and call limits. In a local environment with email, calendar, orders, and memory, it can also escalate a task to a stronger frozen model, the Worker. The τ²-bench runs use the Router alone.

SFT uses two published datasets, APIGen-MT-5k and ToolACE. RL and evaluation use τ²-bench Retail. Source revisions are pinned, and official splits and scoring are unchanged; see [data preparation](.agents/skills/run-personal-agent-rl/references/data-preparation.md).

## Results

| Measurement | Base model | After SFT |
| --- | ---: | ---: |
| Exact tool-call match on 1,488 held-out conversations | 71.3% | 82.1% |
| Official τ²-bench Retail test tasks completed | 0/40 | 18/40 |

- **Data:** 16,300 public conversations were cleaned to 14,878, and 118 training conversations that write to the same target as a test task were removed. On the 1,500-conversation set, packing by user turn cut input tokens by 43.04% with the same supervised tokens.
- **GRPO:** 4 synchronous rounds sampled 256 rollouts over 59 public training tasks and made 32 updates. Each round published a new policy that reloaded with zero difference.
- **Numerical agreement:** token log-probabilities from vLLM and the trainer differed by 0.0093 on average over 64 prompts.
- **Hardware:** SFT ran on one A800. DDP SFT, serving, and GRPO ran on RTX PRO 6000 GPUs, up to 2 at a time.

[Results](docs/RESULTS.md) lists the success rate of every policy, repeated runs, training controls, failure analysis, and the raw records.

## How it works

| Stage | What it does | Code |
| --- | --- | --- |
| Data | Converts dialogues, checks schemas, groups related tasks before splitting, and audits benchmark overlap | [data/](src/pa_rl/data) |
| SFT | Trains LoRA on one GPU or with DDP on packed user-turn windows, with exact checkpoint resume | [training/sft.py](src/pa_rl/training/sft.py) |
| Export and serving | Merges the adapter, checks the merge numerically, and serves a versioned policy with vLLM | [training/export.py](src/pa_rl/training/export.py), [runtime/vllm_server.py](src/pa_rl/runtime/vllm_server.py) |
| GRPO | Samples 4 rollouts per task, computes group advantages, updates the adapter, and publishes the next policy | [training/grpo.py](src/pa_rl/training/grpo.py), [runtime/grpo_loop.py](src/pa_rl/runtime/grpo_loop.py) |
| Evaluation | Runs official τ²-bench tasks and rewards, with paired seeds and offline replay | [env/tau2.py](src/pa_rl/env/tau2.py), [runtime/tau2_repeat.py](src/pa_rl/runtime/tau2_repeat.py) |

## Quick start

~~~bash
uv sync --frozen --extra sft --extra llm
uv run --frozen --extra sft --extra llm pytest -q
~~~

These commands install the training environment and run the CPU tests. The [run skill](.agents/skills/run-personal-agent-rl/SKILL.md) has the commands for data preparation, SFT, serving, GRPO, and evaluation.

## Documentation

| Document | Contents |
| --- | --- |
| [Results](docs/RESULTS.md) | Measurements, hardware, scope, and links to the raw records |
| [Experiments](docs/EXPERIMENTS.md) | The question, controls, and measure of every experiment |
| [Implementation status](docs/STATUS.md) | Every component and how it was checked |
| [Scope and stages](docs/PLAN.md) | What the project covers, stage by stage |
| [Architecture](docs/ARCHITECTURE.md) | Module layout, trajectory contracts, verification, and rewards |
| [Training design](docs/TRAINING.md) | SFT and GRPO objectives, loss masks, raw tokens, and diagnostics |
| [Single and multiple GPUs](docs/DISTRIBUTED.md) | DDP and serving profiles, resource checks, and checks for a new host |
| [Efficiency measurements](docs/PERFORMANCE.md) | Async execution, data-side savings, DDP numerical checks, and GPU throughput |
| [GPU comparison](docs/GPU_COMPARISON.md) | How A800, H20, H800, H100, and H200 specifications map to this project's workloads |
| [Data scale and engineering decisions](docs/KNOWHOW.md) | Public-data counts, design decisions with their code, and lessons from the runs |
| [Template contract](docs/TEMPLATE.md) | How chat templates stay aligned with training masks and sampled contexts |
| [Reviewed defects](docs/REVIEW_FINDINGS.md) | Defects that were reproduced and fixed, with the reasoning behind each change |
| [File guide](docs/FILE_GUIDE.md) | English map of every maintained source file, config, and artifact |
| [SFT workflow](.agents/skills/run-personal-agent-rl/references/sft-h800.md) | Token caching, CPU acceptance, training on one or more GPUs, and adapter export |
| [vLLM workflow](.agents/skills/run-personal-agent-rl/references/vllm.md) | Isolated inference runtime, replica serving, concurrency benchmarks, and rollout sampling |
| [GRPO workflow](.agents/skills/run-personal-agent-rl/references/grpo-tau2.md) | Public task setup, API budget, the synchronous loop, and paired evaluation |
| [Data preparation](.agents/skills/run-personal-agent-rl/references/data-preparation.md) | Public datasets, SFT conversion, the RL environment, and overlap checks |
| [Verification skill](.agents/skills/verify-personal-agent-rl/SKILL.md) | Local regression checks and GPU host checks |

## Structure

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
