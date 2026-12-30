[English](TRAINING.md) | [Chinese](TRAINING.zh-CN.md)

# Training design

## Pipeline

The repository contains the full SFT and GRPO pipeline: public data conversion, official-template SFT samples, single-device and DDP LoRA training with adapter reload, versioned export, the public environment, rewards, group advantages, and the GRPO trainer. On the collection side, run_async and the τ²-bench collector write token_turns_v1, which keeps the exact sampled tokens, logprobs, per-turn prompts, and policy_version, while collect_rollouts keeps the legacy messages_v1 path for diagnostics. Commands are in the [SFT workflow](../.agents/skills/run-personal-agent-rl/references/sft-h800.md) and the [GRPO workflow](../.agents/skills/run-personal-agent-rl/references/grpo-tau2.md).

Training runs in this order: model baselines, LoRA SFT, synchronous GRPO, and diagnostics. SFT runs on PyTorch, Transformers, and PEFT pinned by uv.lock, and the GRPO trainer in training/grpo.py uses the same packages without an RL framework.

## T0: trajectory contract before training

| Field | Purpose | Implementation |
| --- | --- | --- |
| task_id, check_type, verifier_version | Ties every rollout back to its exact task and scoring rules | Recorded |
| messages, trainable, tool_events | Supports debugging, tool latency tracking, and failure attribution | Recorded |
| Original prompt/response token IDs and token masks | Keeps training context identical to what inference saw | vLLM token client, covered by HTTP protocol tests |
| Sampled logprobs, sampling settings, and policy_version | Supplies the old-policy denominator and catches lag or sampler/learner drift | Frozen-policy sampling with version-change checks |
| Model/tokenizer/template revision and data-manifest hash | Makes every run reproducible | SFT, export, and server-launch manifests |
| Normal completion, truncation, tool failures, and turn boundaries | Drives reward assignment and clean truncation handling | Token turns, finish_reason, and tool events recorded |

Saving the raw tokens produced at inference is what keeps the training actions lined up token for token with what the model actually sampled. After template-example checks pass, we carry the same validation—masks, stop tokens, and truncation boundaries—across complete trajectories; see [TEMPLATE.md](TEMPLATE.md) for the contract.

Rollout preflight runs before any client or episode starts. It requires backend=vllm_tokens, temperature=1.0, top_p=1.0, and a frozen policy_version, while per-turn eligibility and version checks stay active throughout collection. Evaluation stays flexible and still allows chat endpoints and alternative sampling settings.

The fixture reward, reward_version=5, is reward = success - lam * evidence_tokens - mu * n_fake - quote_mu * n_bad_quotes - c * escalated - kappa * missed, with defaults lam=0.00025, mu=0.5, quote_mu=0.5, c=0.2, and kappa=1.0. Evidence provenance and quote checks follow [the architecture contract](ARCHITECTURE.md). Both model argument errors and confirmed non-executed tool failures remain reward-eligible, letting the actual task outcome decide the score. The reward adds no direct penalty for tool errors. Any historical comparison under an updated scoring contract requires recomputing past rewards.

## T1: SFT initialization

SFT uses APIGen-MT-5k multi-turn demonstrations and ToolACE, keeping original messages, tool definitions, source IDs, and revisions intact while running format checks, near-duplicate grouping, and benchmark-overlap audits. The division of labor is straightforward: SFT learns from publisher demonstrations, whereas online RL samples fresh trajectories from the live Router on public training tasks (details in [data preparation](../.agents/skills/run-personal-agent-rl/references/data-preparation.md)).

SFT maximizes the conditional log-likelihood of the demonstrated actions:

L_SFT = - sum(m_t * log πθ(y_t | context_t)) / sum(m_t)

To avoid redundant prefix computation without breaking chat-template semantics, we first validate every assistant target on its own and then pack all assistant outputs following the same user message into a single window. Because Qwen3.5 treats historical reasoning prefixes relative to the final user turn, packing stops cleanly at user-turn boundaries and verifies every target's exact token prefix. Each retained tool name, argument, answer, and EOS token is supervised exactly once, while assistant messages from earlier user turns stay strictly as context. Targets that exceed the max length are dropped whole with provenance logged, and train/validation splits keep entire source conversations and task groups together.

| Position | Loss mask | Attention visibility |
| --- | --- | --- |
| System prompt, user message, and template generation prefix | 0 | Visible as valid context |
| Assistant tool names, arguments, answers, and EOS in the current user turn | 1 | Causal order |
| Assistant messages from earlier user turns | 0 | Causal order |
| Tool observations, Worker responses, and Harness hints | 0 | Visible as valid context |
| Padding | 0 | Masked by padding rules |

In short, the loss mask picks which tokens receive direct supervision, while the attention mask controls what stays visible. Tool observations carry no direct loss of their own, yet their representations still receive gradient through the actions conditioned on them—and our tests check both the mask positions and those causal dependencies.

SFT uses 2B LoRA with rank 16, BF16, and micro-batch 2. Before fixing the 8K window, we measured tokenized p50/p95 lengths across policies, tool schemas, and full dialogues. Memory budgets follow real tokenized lengths, successful demonstrations stay whole, and over-length targets are skipped and logged; raw character and message counts are in [data scale](KNOWHOW.md).

Before trusting an SFT run, acceptance checks confirm shift alignment, valid token counts, finite gradients, actual movement in trainable weights, zero drift in frozen weights, and exact save/reload parity. SFT is then compared with the base model on held-out turns, and with runs on more data.

Both single-device and DDP trainers update language-layer LoRA weights while keeping vision and base parameters frozen. Losses normalize by total supervised tokens across the accumulation group, and the vocabulary head projects only supervised positions. Every run writes model/data versions, package versions, step metrics, and adapters, with weight recovery and exact optimizer-state resume accepted separately. The implementation lives in training/sft_data.py, training/sft.py, and training/distributed.py, and memory-map/bucketing savings are measured in [PERFORMANCE.md](PERFORMANCE.md).

On one A800, we ran held-out next-turn evaluation across all 1,488 validation conversations (evidence/evaluation/a800-next-action-*.summary.json). Each of the 4,698 assistant turns uses greedy decoding on its published history; 9 APIGen-MT turns exceed the 16K context once the 512-token generation budget is added, failing identically across every policy and dropping out of the paired rows. Decision accuracy checks whether reply-vs.-call matches the demonstration, while exact accuracy demands the exact same multiset of tool names and arguments.

| Policy | Decision accuracy | Tool-turn name accuracy | Tool-turn exact accuracy | APIGen-MT exact | ToolACE exact | Text-turn recall |
| --- | --- | --- | --- | --- | --- | --- |
| Base | 87.4% | 82.1% | 71.3% | 76.6% | 63.1% | 83.6% |
| SFT, 1,500 conversations | 93.1% | 88.5% | 78.6% | 86.9% | 65.8% | 90.5% |
| SFT, 5,000 conversations | 94.6% | 90.6% | 80.8% | 88.6% | 68.8% | 92.6% |
| SFT, 13,390 conversations | 94.6% | 90.6% | 81.3% | 87.8% | 71.2% | 93.3% |
| SFT, 13,272 conversations after overlap removal | 94.9% | 91.0% | 82.1% | 88.7% | 71.9% | 93.7% |

Comparing the exact same turns from 1,500 to 5,000 conversations adds 85 exact tool turns and loses 30; a conversation-level bootstrap puts the 95% confidence interval at +1.5 to +3.1 points for exact accuracy and +0.9 to +2.1 points for decision accuracy (evidence/evaluation/a800-next-action-paired.txt). Because exact matching treats the single demonstration as ground truth, some ToolACE misses reflect benign casing or formatting variations that a real tool would accept. Task success in the live environment is measured on τ²-bench; see [RESULTS.md](RESULTS.md).

Scaling further from 5,000 to 13,390 conversations shows clear diminishing returns on next-turn matching: exact tool-turn accuracy gains 58 turns and loses 47—a net +0.45 percentage points—while decision accuracy stays flat. With 10,000 conversation-level bootstrap replicates (seed 42), the 95% intervals span -0.36 to +1.27 points for exact accuracy and -0.45 to +0.46 points for decision accuracy, both straddling zero. All policies hit the same 9 context-limit errors, leaving 4,689 paired turns including 2,462 tool turns. Keep in mind this measures single-seed demonstration matching rather than live environment success or seed-to-seed variance; see the [full-data summary](../evidence/evaluation/a800-next-action-sft-full-v1.summary.json) and [paired comparison](../evidence/evaluation/a800-next-action-5k-full-paired.json).

Training supports periodic validation and exact resume. eval_steps defaults to 0; setting a positive interval logs validation_ce into metrics.jsonl using the same distributed evaluation pass as the start/end checks, and hitting max_steps cleanly halts epoch iteration and prefetch. Each periodic checkpoint captures the optimizer, scheduler, sampler position, progress counters, and per-rank RNG state so --resume-from can continue into a fresh output directory once settings, step budget, process count, and dataset hash check out. On CPU, both single-process and two-process resumes match an uninterrupted adapter bit-for-bit. On one A800, resuming at update 2 of 4 stayed within 7.0e-5 of an uninterrupted run—tighter than the 4.0e-4 gap between two identical uninterrupted runs (evidence/sft/a800-resume-smoke/comparison.json). Related CPU reproductions, tail-batch weighting, scheduler boundary details, and collector differences are documented in [the review](REVIEW_FINDINGS.md).

## T2: synchronous GRPO

Online RL runs on the pinned official τ²-bench Retail training split with official rewards. For each task, we sample G independent trajectories from the exact same starting state while holding the user simulator, judge, and any Worker version fixed. Each round uses G=4 and a frozen sampling policy, applies a bounded number of updates, and then resamples with the new policy.

A_i = (r_i - mean(r)) / max(std(r), std_floor, ε)

Any trajectory with an indeterminate environment outcome stays out of the group statistics. If fewer than two valid samples survive—or if the reward spread stays within reward_resolution—all valid advantages drop to zero and the group is skipped. AdvantageConfig currently defaults to reward_resolution=0.001 and std_floor=0.01 across both collection paths, recording the configuration alongside the data. They are engineering tolerances set around approximate evidence-token costs. The formula preserves translation invariance and keeps scale invariance once gaps exceed the floor and resolution, while damping tiny cost noise near the floor. Pure mean-centering would shift gradient scale on every group, whereas a resolution cutoff alone would still blow up gaps just above the cutoff. Collection summaries count mixed, all-success, all-failure, and insufficient-sample groups separately, and an optional capped pass draws extra rollouts for tasks whose group failed entirely. The reference uses the population standard deviation.

rl/grpo.py provides a GRPO-family reference using token-average aggregation, asymmetric clipping, and optional KL—which differs from the original per-sequence normalization convention ([GRPO source](https://arxiv.org/html/2402.03300v3)). Whatever aggregation an experiment chooses is logged explicitly and held steady across ablations.

From the environment's perspective, an action is usually one complete tool call, while the policy's probability factors across the tool-name and argument tokens. When comparing call-level against token-level advantages, we keep the exact same trajectories and spell out both how call logprob sums the conditional token logprobs and how length normalization shifts weight on long calls.

GRPO acceptance verifies four invariants: policy loss touches action tokens only, old/reference logprobs and advantages are detached from backprop, empty masks are skipped and counted, and inference actually loads the freshly published policy after an update. Every update logs old-policy KL, mean ratio, entropy, clip fraction, and gradient norm, and collection logs the official success rate and group categories.

training/grpo.py updates the LoRA policy directly from token_turns_v1 rollouts. It pulls the adapter recorded in the sampling policy's export manifest, rejects turns from any other policy_version or altered sampling settings, supervises only the sampled response tokens, and reuses SFT's accumulation, gradient clipping, and acceptance checks—averaging the clipped surrogate over action tokens. On a tiny CPU model, the first step starts right at old-policy KL 0 with mean ratio 1; after 8 updates, the opening response token climbs in logprob for every positive-advantage episode and drops for every negative-advantage one, and exporting produces a new policy_version. The same trainer made the 32 updates of the 4-round GPU run in [RESULTS.md](RESULTS.md).

### Synchronous public-task loop

The [public tau2 workflow](../.agents/skills/run-personal-agent-rl/references/grpo-tau2.md) fixes official tools, splits, policies, simulator guidelines, and scoring. The loop trains the direct tool-action policy on the official task reward only; evidence costs and Worker escalation apply to the local fixtures. In retail, 15 of the 74 official train tasks are held out for validation, 59 are used for training, and the 40 official test tasks stay out of training and sampling. Any earlier SFT exposure to the reserved validation tasks is tracked separately.

The A800 loop configuration rolls out 8 tasks per round at G=4 (temperature=1, top_p=1) and runs 1 epoch of at most 8 LoRA updates with learning rate 5e-6, dropout 0, token-average clipping at 0.2/0.28, and kl_beta=0. The RTX PRO 6000 run used 4 rounds of 16 tasks with learning rate 2e-6 and kl_beta=0.01. Between rounds, the loop carries over the Adam state tied to the sampling adapter, exports a new policy_version, and samples under the updated weights, restarting the learning-rate schedule in each bounded round. The KL term uses the sampling policy as its reference. Before publishing, a gate checks that the first update's absolute old-policy KL and clip fraction both stay below 0.05.

The controller evaluates the same 15 reserved validation tasks before and after training. Simulator and judge calls share a persistent budget ledger with a spending limit, which conservatively holds reservations whenever usage is unclear. Official NL scoring must evaluate every expected assertion exactly once. API and simulator errors receive no training reward, and identical-reward or fault-depleted groups are skipped; model action mistakes and context-limit hits remain valid failed outcomes. Original sampled tokens, logprobs, and full traces are saved untouched.

Local CPU acceptance exercises real official tasks with scripted model callbacks alongside tiny-model updates on synthetic token sequences. Live provider probes also verified user-simulator replies and controlled positive/negative judge verdicts—and because the dated judge endpoint returned HTTP 500, the configured gpt-4.1 alias is logged explicitly. The [integration record](../evidence/verification/20261113-grpo-integration-v1/summary.json) covers these local checks, and [RESULTS.md](RESULTS.md) reports the full-model GPU runs.

## T3: diagnostic sequence

- **Reward climbing while quality drops:** lock an independent verifier first, then inspect individual reward components, task-type mix, response lengths, and failed traces—and re-run the reward-hacking suite.
- **Too many identical-reward groups:** separate trivial tasks, impossible tasks, and environment-invalid failures, then inspect task coverage before touching exploration or curricula as independent variables.
- **KL too high or too low:** read old-policy KL to judge per-step update size, and always interpret coefficients alongside task quality and execution constraints.
- **Entropy collapsing:** look at task success and action diversity together; if you test an entropy bonus, pair it with controlled exploration/quality checks.
- **NaN during updates:** trace cleanly in order—pinpoint the first bad batch → inspect inputs and masks → verify finite logits/logprobs → check ratio overflow and precision → check clipping → inspect optimizer state—and keep a minimal repro.
- **PPO data reuse:** cap both update passes and policy drift, resampling as soon as either threshold hits.
- **Repeated tool calls:** distinguish legitimate recovery retries, fresh reads after state changes, pointless repeats, and duplicate writes, and price each case separately.

## T4: actor-critic reference

rl/actor_critic.py provides reference implementations of action-token GAE, DIS, and value loss, covered by CPU tests. The GRPO runs do not use them. GAE assumes complete terminal episodes. It refuses nonzero rewards on non-action tokens, so callers must map rewards onto explicit action tokens rather than leave the helper to guess which earlier action earned an observation reward.

## Shared single/multiple-GPU acceptance

Scaling across GPUs should never silently change the optimization problem: global sample budgets, effective-token normalization, accumulation semantics, and Worker conditions stay identical from one card to eight. We allow tiny bounded floating-point drift while verifying weight synchronization, clean checkpoint reloads, identical loss masks, and numerical tolerances; see [DISTRIBUTED.md](DISTRIBUTED.md) for the exact profiles.

In the end, training loss only tells you optimization is moving—held-out execution is what proves the Agent actually got better. A complete result reports success, cost, and latency together with full reproduction records.

## Scoring and training input contracts

The scoring and training code enforces the following input guards. In public evaluation, `valid_episodes` counts tasks with a determinate reward and forms the denominator of `task_success_rate`, whereas `end_to_end_success_rate` divides by every attempted task. If zero tasks come back valid, the evaluator records a null task score and halts the loop instead of letting a bad round slip through.

Before starting a public GRPO update, the trainer verifies the completed collection manifest, summary, sample count, policy version, and—when present—the rollout digest. Any failed collection or overlength turn blocks the update outright. On the export side, digests of both the adapter weights and configuration are saved; the learner checks both, loads the exported tokenizer, and forces LoRA dropout to zero. Older exports without those digests need a fresh export from the original adapter before training.

Token preparation stamps both splits' per-source limits and the selection seed right into the dataset metadata, and the learner enforces them for JSONL and cached datasets alike. On older public datasets with explicit limits, the learner verifies the available per-source conversation counts; if the selection cannot be confirmed cleanly, the data has to be re-tokenized.

Finally, fixture verifier version 4 requires a valid Worker decision, and reward version 5 charges the full serialized evidence package—including the task brief—against the configured budget (an empty package costs zero tokens). Malformed Router evidence is scored as a model format error, and date-only upper bounds on calendar queries now include the final minute of that day.
