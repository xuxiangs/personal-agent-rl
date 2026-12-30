[English](RESULTS.md) | [Chinese](RESULTS.zh-CN.md)

# Results

This page reports what was measured, on which hardware, and where the raw records are. [EXPERIMENTS.md](EXPERIMENTS.md) describes the controls of each experiment, and [STATUS.md](STATUS.md) lists the components and how they were checked.

## SFT on held-out conversations

Every assistant turn of the 1,488 held-out conversations is generated greedily from its published history. That gives 4,698 turns. Of these, 9 exceed the context limit for every policy, and 2,462 of the rest call tools. An exact match needs the same tool names and arguments as the demonstration.

| Policy | Updates | Decision accuracy | Exact tool-call match |
| --- | ---: | ---: | ---: |
| Base | 0 | 87.4% | 71.3% |
| SFT, 1,500 conversations | 334 | 93.1% | 78.6% |
| SFT, 5,000 conversations | 1,099 | 94.6% | 80.8% |
| SFT, 13,390 conversations | 1,787 | 94.6% | 81.3% |
| SFT, 13,272 conversations after overlap removal | 1,748 | 94.9% | 82.1% |

The last row is the SFT policy used in the rest of this page. It leaves out 118 training conversations that write to the same target as an official test task. It was trained from the original base model on 27,967 windows in 18,694.76 seconds on one A800. Validation cross-entropy fell from 0.31832 to 0.18494, all 372 adapter tensors changed, frozen weights stayed fixed, and the checkpoint reloaded with zero difference ([result](../evidence/sft/a800-full-no-test-overlap-v1/result.json), [metrics](../evidence/sft/a800-full-no-test-overlap-v1/metrics.jsonl)).

Its exact match was 0.81 percentage points higher than with 13,390 conversations, with a conversation-level 95% interval of +0.17 to +1.48 ([summary](../evidence/evaluation/a800-next-action-sft-full-no-test-overlap-v1.summary.json), [paired comparison](../evidence/evaluation/a800-next-action-full-control-paired.json)). [TRAINING.md](TRAINING.md) has the breakdown by data source.

## τ²-bench Retail

The three policies ran the same task ids and seeds in the pinned official environment, with official rewards and `deepseek-flash` as user simulator and judge. The policy calls the Retail tools directly. Every evaluation episode was valid ([base and SFT record](../evidence/evaluation/pro6000-tau2-retail-20261211-v2/baselines.json), [GRPO record](../evidence/evaluation/pro6000-tau2-retail-20261211-v2/grpo.json)).

| Policy | Validation tasks | Official test tasks |
| --- | ---: | ---: |
| Base | 0/15 | 0/40 |
| SFT | 7/15 | 18/40 |
| GRPO, 4 rounds | 8/15 | 15/40 |

SFT and GRPO differ on 13 of the 40 test tasks: 5 were completed only by GRPO and 8 only by SFT (exact McNemar p = 0.581).

## GRPO run

Training starts from the SFT policy above. Each of the 4 rounds samples 16 training tasks with 4 rollouts each, makes 8 LoRA updates, and publishes a new policy for the next round. The rounds cover all 59 public training tasks.

| Quantity | Value |
| --- | ---: |
| Rollouts attempted | 256 |
| Valid rollouts | 253 |
| Rollouts in groups with mixed rewards | 139 |
| Updates, all with nonzero gradients | 32 |
| Published policies | 4 |
| Adapter reload difference | 0 |

The mean absolute log-probability gap between vLLM and the BF16 learner over 64 prompts was 0.0093 for SFT and 0.0095 after GRPO.

A cap of 8 updates per round limited how much of each batch the learner saw: 256 of 2,190 trainable assistant turns, or 10.52% of action tokens ([coverage audit](../evidence/evaluation/pro6000-tau2-retail-20261211-v2/training-coverage.json)). The [trainer](../src/pa_rl/training/grpo.py) now records turn, token, task, and episode coverage, and the [full-pass profile](../configs/grpo/pro6000_tau2_full_pass.json) spreads every selected turn over the same number of updates.

## Repeated runs and training controls

Single runs vary, so a second study gave each policy 5 seeds on the same 15 validation tasks ([record](../evidence/evaluation/pro6000-tau2-paired-20261211-v1/experiment.json)). The last two columns follow the reliability measures in [Meta PSIVal](https://research.meta.ai/blog/psival).

| Policy | Successful attempts | At least 1 of 5 | All 5 |
| --- | ---: | ---: | ---: |
| SFT | 28/75 | 10/15 | 1/15 |
| GRPO, round 4 | 21/75 | 9/15 | 0/15 |
| GRPO, round 1, bounded | 26/75 | 11/15 | 0/15 |
| GRPO, round 1, full pass | 26/75 | 10/15 | 1/15 |
| Imitation of successful rollouts | 28/75 | 9/15 | 2/15 |

The last three rows are controls. They start from the same SFT policy, use the same batch of frozen rollouts, and make 8 updates each. The bounded learner consumes 64 of 422 assistant turns. The full pass consumes all of them, with larger batches in each update. Imitation trains on the 11 successful rollouts in groups with mixed rewards.

| Comparison | Gains | Losses | Change in percentage points [95% interval] |
| --- | ---: | ---: | --- |
| GRPO round 4 and SFT | 6 | 13 | −9.33 [−18.57, −1.25] |
| Full pass and bounded | 10 | 10 | 0.00 [−10.00, +10.67] |
| Imitation and SFT | 8 | 8 | 0.00 [−8.57, +8.57] |

Intervals come from 50,000 bootstrap draws over 14 user clusters. One missing interaction, caused by an HTTP 522 error, was repeated before scoring.

## Extra samples for failed tasks

Of the 16 tasks in the shared batch, 6 had mixed rewards, 8 always failed, and 2 always succeeded. A group with equal rewards has zero advantage, so only the 6 mixed groups train the policy. A follow-up drew up to 2 more rollouts for each task that had always failed. It made 15 attempts, of which 14 were valid. One task succeeded on attempt 6, which raised the number of mixed groups to 7 ([training audit](../evidence/evaluation/pro6000-tau2-adaptive-20261212-v1/training.json)).

The evaluation of these policies shares the first simulator reply across all 4 policies, so each set of episodes starts from identical input tokens ([validation record](../evidence/evaluation/pro6000-tau2-adaptive-20261212-v1/validation.json)).

| Objective | Before → after extra samples | Change [95% interval] | Gains | Losses |
| --- | --- | --- | ---: | ---: |
| Full-pass GRPO | 27/75 → 28/75 | +1.33 [−8.89, +12.86] | 11 | 10 |
| Imitation | 28/75 → 27/75 | −1.33 [−14.29, +8.75] | 10 | 11 |

Sharing the opening matters. With only a shared seed, the first prompt differed in 49 of 75 pairs. On fixed histories, a different user opening changed 47 of 75 sampled replies, while switching from SFT to GRPO changed 18.

## Where rollouts fail

Tasks 59, 76, 103, and 110 each need several writes and a language check. None of their 24 attempts succeeded. Of these, 4 hit the context limit, 1 ended with an agent error, and 19 reached database scoring with a wrong final state. Among those 19, 11 passed every language check.

We replayed the 19 tool-call sequences in fresh official environments to find the cause. Correcting the arguments of matching writes repaired 11 final states. Adding omitted writes brought the total to 18, and removing extra writes brought it to 19. The main gaps are write arguments and missing writes. Reference answers were used only for this diagnosis and never for training or reward.

## Scope

- Retail success rates come from one training seed and one user-simulator and judge configuration. The 40-task comparison uses one interaction seed, and the repeated runs use 5.
- GPU runs used one A800 and up to 2 RTX PRO 6000 GPUs. Profiles for 4 and 8 GPUs were checked statically.
- Serving results use one GPU per replica. A run with TP=2 stopped during engine initialization.
- τ²-bench results cover the Router alone. Escalation to the Worker runs in the local environment.
- Exact match compares with one published demonstration, so a valid alternative call counts as a miss.
- The overlap filter covers matching entities and actions. It does not detect broader semantic similarity.
