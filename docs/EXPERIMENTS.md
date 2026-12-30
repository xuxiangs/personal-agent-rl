[English](EXPERIMENTS.md) | [Chinese](EXPERIMENTS.zh-CN.md)

# Experiments

Each row describes one experiment that was run. "Fixed" lists what the compared runs share, and "Varied" is what differs between them. Results and raw records are in [RESULTS.md](RESULTS.md) and [PERFORMANCE.md](PERFORMANCE.md).

## Data and SFT

| ID | Question | Fixed | Varied | Measure |
| --- | --- | --- | --- | --- |
| E01 | Does more SFT data help? | Model, LoRA settings, held-out conversations, and greedy decoding | 1,500, 5,000, and 13,390 conversations | Decision accuracy and exact tool-call match, with conversation-level intervals |
| E02 | Does removing test overlap change SFT quality? | Full-data settings and validation set | 118 overlapping conversations removed | Same measures as E01 |
| E03 | Is user-turn packing lossless? | 1,500 conversations and every assistant target | One window per target or per user turn | Target and context equality, loss, gradients, and input tokens |
| E04 | Does distributed training keep the objective? | Global batch and supervised tokens | One process or two | Adapter difference and reload difference |

## Sampling and GRPO

| ID | Question | Fixed | Varied | Measure |
| --- | --- | --- | --- | --- |
| E05 | Do the sampler and the learner assign the same probabilities? | Sampled token ids and policy weights | vLLM in BF16, the learner in BF16, and an FP32 reference | Log-probability gaps, ratio range, and KL |
| E06 | How do SFT and GRPO change task success? | Official tasks, seeds, simulator, and judge | Base, SFT, and GRPO policies | Official success, paired by task |
| E07 | Does it matter how much of each batch the learner sees? | SFT starting point, frozen rollouts, and 8 updates | Bounded selection or a full pass | Success over 5 seeds and learner coverage |
| E08 | How does GRPO compare with imitating successful rollouts? | SFT starting point, frozen rollouts, and 8 updates | Learning objective | Success over 5 seeds |
| E09 | Do extra samples help tasks that always fail? | SFT starting point, training tasks, and 8 updates | Up to 2 more rollouts for each failed task | Groups with mixed rewards and success over 5 seeds |
| E10 | Why do the hardest tasks fail? | 19 recorded tool-call sequences | Corrected arguments, added writes, and removed extra writes | Final states repaired |

## Serving

| ID | Question | Fixed | Varied | Measure |
| --- | --- | --- | --- | --- |
| E11 | How does throughput change with load and replicas? | Export, prompts, and generation cap | Concurrency of 1, 4, 8, and 16, with one or two replicas | Requests per second and p95 latency |

## Method

- Task comparisons fix the tasks, seeds, simulator, and judge, and pair outcomes by task or turn.
- Interaction seeds, environment-fault seeds, and training seeds are kept apart. The policies here share one training seed, so conclusions about training are exploratory.
- Intervals resample whole conversations or users, because turns from the same conversation are correlated.
- Invalid and truncated attempts are reported next to the success rate.
- When a provider error breaks an interaction, only that attempt is repeated, and the original record is kept.
- Test tasks are not used for training, sampling, or diagnosis. The replay in E10 uses training tasks.

The commands are in the [run skill](../.agents/skills/run-personal-agent-rl/SKILL.md).
