[English](STATUS.md) | [Chinese](STATUS.zh-CN.md)

# Implementation status

Every component below is implemented. The second column says how it was checked, and the third gives the outcome with its record. Experiment numbers are in [RESULTS.md](RESULTS.md).

## Components

| Component | Checked with | Outcome |
| --- | --- | --- |
| Local fixtures, snapshots, multi-turn tools, and the Router/Worker loop | CPU tests | Scripted models drive complete episodes in tests/ |
| Exact answers, final-state checks, and failure records | CPU tests | The verifier compares the answer, the target state, and every changed field |
| Public data conversion, schema checks, task grouping, and hashes | Full datasets | 16,300 raw conversations became 14,878, with train and validation separated by task group |
| Benchmark overlap audit | Full datasets | 10 of 40 retail and 2 of 20 airline test tasks had an identical state-changing call in the SFT data ([report](../evidence/data/benchmark-overlap-tau2-5bfa7e3-public-sft-v2.json)) |
| User-turn packing and token cache | CPU audit | Every assistant target was kept and input tokens fell by 43.04% ([equivalence](../evidence/optimization/userturn-equivalence.json), [padding](../evidence/optimization/userturn-cache-audit.json)) |
| Single-GPU LoRA SFT | One A800 | Runs on 1,500, 5,000, 13,390, and 13,272 conversations ([host record](../evidence/sft/a800-host.json)) |
| DDP LoRA SFT | 2 RTX PRO 6000 GPUs | 8 NCCL updates with zero reload difference ([GPU record](../evidence/sft/pro6000-ddp-2gpu-20261211-v1/result.json)); two Gloo processes match one process exactly ([CPU record](../evidence/sft/cpu-ddp-v1/acceptance.json)) |
| Exact checkpoint resume | CPU and one A800 | CPU resumes reproduce the adapter bit for bit. On the A800, the largest difference was 7.0e-5, below the 4.0e-4 between two identical runs ([record](../evidence/sft/a800-resume-smoke/comparison.json)) |
| Adapter merge and export | One A800 | Merge differences of 6.2e-6 and 6.7e-6 against a 1e-4 tolerance |
| vLLM serving and concurrent execution | One A800 and 2 RTX PRO 6000 GPUs | Request rates and latency are in [PERFORMANCE.md](PERFORMANCE.md) |
| Sampler and learner agreement | One A800 and RTX PRO 6000 | Log-probability gaps are in [PERFORMANCE.md](PERFORMANCE.md) |
| Success, routing, cost, and latency metrics | CPU tests | Execution and routing tasks are reported separately |
| GRPO, GAE, DIS, and value losses | CPU tests | Advantage scaling and detached targets are covered; the trainer uses the GRPO loss directly |
| τ²-bench execution and official scoring | CPU tests and live API calls | Pinned tasks, isolated state, official rewards, and metered user and judge calls ([record](../evidence/verification/20261113-grpo-integration-v1/summary.json)) |
| Synchronous GRPO | RTX PRO 6000 | 4 rounds, 32 updates, and 4 published policies ([record](../evidence/evaluation/pro6000-tau2-retail-20261211-v2/grpo.json)) |
| Paired evaluation and offline replay | Official environment | 150 scripted episodes ran and the resulting 75 pairs replayed identically ([record](../evidence/evaluation/pro6000-tau2-retail-20261211-v2/offline-validation.json)) |
| Resource profiles for 1, 2, 4, and 8 GPUs | Static checks | Placement, batch math, and topology parsing |

## Software checks

The CPU suite has more than 300 tests. CI runs it on Windows and Ubuntu together with type checks, lint, formatting, lockfile checks, and the documentation check. A separate CI job installs the pinned τ²-bench source and runs the adapter, collection, budget, and loop tests against the official environment with scripted model callbacks.

Earlier verification runs are recorded under evidence/verification/:

- [Windows and Linux test runs](../evidence/verification/20261113-local-followup-v1/summary.json)
- [Type-checker migration](../evidence/verification/20261113-ty-migration-v1/summary.json)
- [τ²-bench integration](../evidence/verification/20261113-grpo-integration-v1/summary.json)
- [Local inference and artifact checks](../evidence/verification/20261113-local-consolidation-v1/summary.json)

Commit ids and CI links inside the evidence records refer to the development history before this release.

## Local inference

On an RTX 5060 Laptop GPU, the SFT and GRPO adapters both load in the local chat runtime and produce the expected order-lookup call. Four short probes ran at 4.11 to 4.78 tokens/s with about 4.25 GiB of GPU memory. The [local testing workflow](../.agents/skills/run-personal-agent-rl/references/local-testing.md) has the commands.
