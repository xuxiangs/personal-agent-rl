[English](KNOWHOW.md) | [Chinese](KNOWHOW.zh-CN.md)

# Data scale and engineering decisions

This page records the size of the public data, the task counts behind RL, the main design decisions with their code, and what the runs taught us.

## Measured public-data inventory

On 2026-11-08, we downloaded two pinned releases from their official Hugging Face repositories. They hold 164,915,991 raw bytes in total, about 157.28 MiB, and their SHA-256 digests match our local source manifests. The counts below cover complete conversations, and message totals include user, assistant, and tool turns.

| Dataset | Raw conversations | Source-level exact deduplication | Multiple user turns | Tool observations | Median messages / p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [APIGen-MT-5k](https://huggingface.co/datasets/Salesforce/APIGen-MT-5k) | 5,000 | 5,000 | 4,995 | 4,977 | 18 / 28 |
| [ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE) | 11,300 | 11,297 | 509 | 797 | 2 / 6 |
| Total | 16,300 | 16,297 | 5,504 | 5,774 | Reported by source |

APIGen-MT is pinned to revision `abc4a517d67c541f85f6470cbd8fd3186b36830e` and ToolACE to `6bda777c88d21e5a204703c1ee45597a8fa4f734`. Exact deduplication normalizes the outer JSON across system, tools, and conversations and leaves raw string payloads untouched.

The raw files have several quirks that the converter has to handle. APIGen-MT spans 3,411 retail conversations, 1,589 airline conversations, and 21,955 explicit tool calls. Of these calls, 16,929 encode their arguments as JSON objects and 5,026 as JSON strings, and the converter parses both. It also has 849 empty tool observations, which are checked against tool semantics during conversion. ToolACE includes 3 exact duplicate conversations, 5 empty assistant messages, and function names that contain spaces.

The two sources play complementary roles. APIGen-MT teaches multi-turn behavior, and ToolACE covers tool selection, argument formatting, and clarification turns. Both were synthesized and published upstream, and we use the official releases as they are. SFT learns from these demonstrations, while online RL samples fresh trajectories from the current policy in a public environment. Licensing terms and download commands are in [data preparation](../.agents/skills/run-personal-agent-rl/references/data-preparation.md).

The full inventory is generated as `results/data/public-inventory-2026-11-08.json`, with sources, hashes, duplicate row indices, roles, and message-length distributions. Raw lengths there count Unicode characters. Training sequence lengths are measured with the target tokenizer.

After schema checks, call-response pairing, empty-message removal, and format checks, 14,878 conversations remain. They split by task entities and near-duplicate requests into 13,390 train and 1,488 validation conversations. The first run used 1,500 train and 150 validation conversations, which give 9,327 and 832 assistant targets packed into 5,336 and 496 user-turn windows. The median training window has 5,068.5 tokens and the p95 has 7,699.5. Packing cuts training input tokens from 47,953,274 to 27,315,268, with every supervised target and causal context audited. Another 213 train and 30 validation targets exceed 8,192 tokens and are logged separately. Scripts and artifacts are in the [SFT workflow](../.agents/skills/run-personal-agent-rl/references/sft-h800.md).

## Task counts for online RL

We inspected the τ²-bench split files at commit `5bfa7e37b36656b37dc6d022156be6563c1007f3` and verified that train and test ids are disjoint within each domain.

| Domain | Train | Test | Use in this project |
| --- | ---: | ---: | --- |
| [τ² retail](https://github.com/sierra-research/tau2-bench/blob/5bfa7e37b36656b37dc6d022156be6563c1007f3/data/tau2/domains/retail/split_tasks.json) | 74 | 40 | GRPO training, validation, and official test |
| [τ² airline](https://github.com/sierra-research/tau2-bench/blob/5bfa7e37b36656b37dc6d022156be6563c1007f3/data/tau2/domains/airline/split_tasks.json) | 30 | 20 | Overlap audit against the SFT data |
| [τ² telecom](https://github.com/sierra-research/tau2-bench/blob/5bfa7e37b36656b37dc6d022156be6563c1007f3/data/tau2/domains/telecom/split_tasks.json) | 74 | 40 | Split check only |

Of the 74 retail training tasks, 15 are reserved for validation and 59 are used for GRPO. At 4 samples per task, one full pass over the training tasks yields 236 rollouts. Every report separates the number of tasks, attempted rollouts, valid rollouts, and groups with a nonzero advantage.

## Decisions and implementation

| Topic | Decision | Implementation |
| --- | --- | --- |
| Actions and loss masks | The environment sees one tool call, while the policy probability factors across its tool-name and argument tokens. Observations stay visible as context, and direct loss applies only to model actions | [SFT targets](../src/pa_rl/training/sft_data.py), [training](../src/pa_rl/training/sft.py), [GRPO loss](../src/pa_rl/rl/grpo.py) |
| Task correctness and rewards | Check answers, target states, and allowed fields independently, then apply costs and missed-task penalties in the reward | [Verifier](../src/pa_rl/env/verification.py), [reward](../src/pa_rl/rl/reward.py) |
| Tool-failure attribution | Separate argument errors, pre-execution timeouts, and unknown outcomes. Faults that are known not to have run stay scoreable, and unknown outcomes receive no reward | [ToolEvent and recovery](../src/pa_rl/harness/trajectory.py), [episode assembly](../src/pa_rl/episode.py) |
| Escalation and evidence budgets | The Router decides whether to handle or escalate while the Worker stays fixed. Evidence size, missed tasks, and costs are recorded | [Router](../src/pa_rl/agents/router.py), [evidence package](../src/pa_rl/harness/evidence.py) |
| Useful GRPO signal | A group with equal rewards has zero advantage, so all-success, all-failure, and fault-depleted groups are counted separately and resampling is capped | [Group advantages](../src/pa_rl/rl/grpo.py), [public-task collection](../src/pa_rl/runtime/tau2_collect.py) |
| One policy per update | The learner trains on the exact tokens that were sampled and rejects turns from any other policy version or sampling setting | [Token client](../src/pa_rl/harness/async_llm.py), [GRPO trainer](../src/pa_rl/training/grpo.py) |
| GPU scaling | Data, global batch, and effective-token normalization stay the same across GPU counts | [DDP training](../src/pa_rl/training/distributed.py), [resource preflight](../src/pa_rl/runtime/resources.py) |
| Paired evaluation | Policies share task ids, seeds, and the user's opening message, and archived traces can be scored again offline | [Paired evaluator](../src/pa_rl/runtime/tau2_repeat.py) |

## Lessons from the runs

1. **Check how much data the learner uses.** In the 4-round GRPO run, the update cap left most turns unused, and only 10.52% of action tokens reached the optimizer. Coverage is now logged for turns, tokens, tasks, and episodes.
2. **Count the groups that carry signal.** In one batch, 10 of 16 tasks gave the same reward in all 4 samples and added no gradient. Task difficulty decides how much a rollout budget teaches.
3. **Fix the opening message when comparing policies.** A shared seed does not fix the simulated user's wording. The first prompt differed in 49 of 75 pairs until the opening was shared.
4. **Replay failures against the database.** Correcting recorded writes showed that the hardest tasks fail on wrong write arguments and missing writes, even when the language checks pass.
5. **Audit overlap before SFT.** APIGen-MT and τ²-bench share users and orders, and 10 of 40 retail test tasks had an identical write in the SFT data. The SFT policy used for GRPO was retrained without the overlapping conversations.

The numbers behind these points are in [RESULTS.md](RESULTS.md).
