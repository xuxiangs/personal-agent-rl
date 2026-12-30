[English](REVIEW_FINDINGS.md) | [Chinese](REVIEW_FINDINGS.zh-CN.md)

# Reviewed defects and design decisions

## Scope and evidence

This review uses offline CPU fixtures, scripted policies, a local HTTP fixture, tiny random models, and two-process Gloo runs. Full-model training and GPU serving are measured in [RESULTS.md](RESULTS.md) and [PERFORMANCE.md](PERFORMANCE.md). Live MCP transport was not tested. The audit left the existing data, results, and separate vLLM runtime unchanged; the verification commands are in [the verification skill](../.agents/skills/verify-personal-agent-rl/SKILL.md).

## B1: failure eligibility and policy selection

To isolate how reward eligibility interacts with recovery strategies, we ran a controlled CPU measurement using generate_user (world seed 3, the first lookup task, fault_rate=0.5, episode seeds 0 through 99). Both scripted policies first tried reading the target event; if that timed out, one retried read_record directly while the other fell back to search_events using the event's full title. Each made at most one retry and returned the same known-correct fixture answer—isolating eligibility bias cleanly without mixing in model quality.

| Policy | Attempts | Correct answers | Any environment failure | Reward eligible | Recovered failures |
| --- | --- | --- | --- | --- | --- |
| Identical retry | 100 | 100 | 58 | 76 | 34 |
| Alternative query | 100 | 100 | 58 | 42 | 0 |

That 34-episode gap exposed a subtle trap: because the architecture and tests at review time required an identical-call retry to clear a fault, a perfectly valid fallback query still left the first timeout flagged as unresolved. Under independent fault probability p and one retry, expected reward eligibility worked out to 1-p*p for identical retry versus only 1-p for an alternative query—silently biasing RL toward one recovery style.

We fixed this in reward_version=4: when execution-phase evidence proves a call never ran, the underlying state is untouched and the episode stays determinate, so any follow-up strategy gets scored on its real task outcome (covering both reads and writes). Failures with genuinely unknown outcomes—such as general timeouts or internal exceptions—still stay reward-invalid until an explicit state check or idempotency protocol resolves them, because getting the final answer right does not prove what happened to an unknown write. Meanwhile, unrecovered_env_failures continues to track identical-call recovery separately from eligibility. Re-running the exact same benchmark after the fix gave both policies 100 reward-eligible episodes, with recovered-failure counts staying distinct at 34 and 0. The tools carry no side-effect metadata, so a read with an unknown outcome is treated like an unknown write.

## B2: collection paths and consolidation

| Property | Synchronous path | Asynchronous path |
| --- | --- | --- |
| Entry points | eval/run_eval.py; scripts/collect_rollouts.py; rl/rollout.py | scripts/run_async.py; runtime/async_runner.py |
| Main uses | Legacy fixture evaluation, grouped message diagnostics, and optional success-only SFT | Bounded fixture evaluation and frozen-policy token collection (client also shared with inference_bench.py) |
| Client | OpenAICompatLLM | AsyncOpenAICompatLLM via ModelBridge |
| Sampling | Environment seeds only, no model seed, default temperature=0.0 | Both environment and model seeds, default temperature=1.0, session affinity keyed by a random UUID |
| Training records | messages_v1 with trainable flags | token_turns_v1 with exact prompt/response IDs, logprobs, masks, and policy_version |
| Request retry | Installed OpenAI SDK default max_retries=2; no app-level retry loop | SDK max_retries=0; failed requests log as failed attempts |
| Failures | Unhandled exception aborts the run | Per-job errors logged; any frozen-policy version change aborts and drains active jobs |
| Output | May overwrite existing files; records now flush per row | Exclusive file creation for output, episode traces, and summaries; eval rows now flush per row |
| Groups | Default group_size=8; optional success-only SFT keeps degenerate groups | Default group_size=4; rollout drops degenerate groups and invalid samples |

Both paths now share the same core pieces—episode execution, verifier, reward, metrics, and AdvantageConfig—so group statistics exclude invalid samples and apply identical resolution/floor rules across the board. Both formats preserve scoring provenance, with token turns adding full sampling provenance. tests/test_pipeline.py covers synchronous row flushing, while tests/test_async_runtime.py covers async preflight, cancellation, policy-version changes, per-job faults, and configurable degeneracy rules. The run skill and TRAINING document both paths, and the vLLM workflow points token collection to run_async. The τ²-bench collector in runtime/tau2_collect.py writes token_turns_v1 as well, and the GRPO trainer in training/grpo.py reads that format.

The two paths stay separate. messages_v1 is a diagnostic format and token_turns_v1 is the trainable one, and each has its own serializer. Retries, overwrite rules, and model seeding differ as the table shows, and the optional success-only SFT route belongs to the synchronous path.

## B3: SFT numerical and lifecycle review

We fixed a lifecycle leak where hitting max_steps did not exit the outer epoch loop: with 3 updates, 5 configured epochs, and a persistent worker, the old runner kicked off sampler epochs [0,1,2,3,4], whereas the fixed runner stops cleanly at [0,1] and avoids wasted prefetching once the optimizer budget is spent. Because the sampler runs in the parent process, updating sampler.epoch still propagates cleanly to persistent workers, matching the [PyTorch DataLoader documentation](https://docs.pytorch.org/docs/2.15/data.html).

We also checked scheduler boundary behavior on a tiny local LoRA run with warmup_ratio=0.67 and 3 updates: the actual per-update learning-rate factors were [0.5,1,1], followed by a reported next rate of 0. Both the first and final optimizer updates run at positive learning rates, and the scheduler only hits zero afterward—meaning the discrete peak repeats at the boundary. That is an explicit convention rather than a skipped final update; changing it should be treated as a proper experiment rather than misreading next_learning_rate.

Optional eval_steps (default 0) turns on periodic validation: when positive, every rank joins in and appends validation_ce to per-step metrics using the same token-weighted reduction. On a tiny CPU control, running with eval_steps=2 versus eval_steps=0 yielded bit-identical adapter tensors, while existing unequal-token accumulation and two-process Gloo gradient tests remain our acceptance bar.

Another subtle bug turned up in RankBatchSampler when padding a partial global batch up to a multiple of world size. At review time, the sampler repeated real windows—so a 19-window, 4-rank fixture produced 20 windows with one duplicate, subtly shifting global-token normalization onto the padded multiset instead of the true dataset. We switched to zero-loss padding rows: padded slots keep valid inputs but carry an all-zero loss mask, so every rank executes the exact same step count while optimizing the identical single-device objective at any dataset size (each rank still scales its local numerator by world_size and divides by globally reduced target tokens to offset DDP's gradient averaging). On a 3-window fixture with unequal target counts across 2 CPU Gloo processes (micro-batch 2, 2 updates), repeated padding supervised 22 tokens against 16 on one process and drifted the adapter by up to 0.0597; zero-loss padding supervised 16 tokens on both sides and drove max adapter drift below 0.000001. Even a rank whose final micro-batch holds only padding still enters gradient sync, and run_manifest.json logs zero_loss_tail_windows_per_epoch.

Finally, periodic checkpoints originally stored only adapter weights. We later extended them to save right at update boundaries (with zero pending accumulation) alongside the optimizer, scheduler, epoch, sampler cursor, progress counters, and per-rank RNG states. One sneaky catch: a resumed run has to restore RNG *after* creating the DataLoader iterator, because iterator creation pulls from the same CPU RNG stream used by dropout. Measured with LoRA dropout 0.1, resuming a 6-update single-process run at updates 1, 2, or 5—and an 8-update two-process Gloo run at update 3—reproduced every uninterrupted adapter tensor and remaining metric bit-for-bit. On one A800, resuming at update 2 of 4 stayed within 7.0e-5 of an uninterrupted run, tighter than the 4.0e-4 variance between two identical uninterrupted runs (evidence/sft/a800-resume-smoke/comparison.json). Note that periodic validation is strictly observational and never auto-selects or swaps checkpoints.

## B4: boundary findings

| Area | Defect and correction | Boundary |
| --- | --- | --- |
| data/sft.py | ToolACE conversations ending on an unanswered tool call slipped through; both sources now reject dangling calls, nonfinite literals, and duplicate JSON keys. | Near-duplicate grouping is heuristic; independent benchmark-overlap auditing stays a separate pass. |
| data/public_inventory.py | APIGen NaN values, overflowing numbers, and duplicate argument keys were accepted; strict call decoding now rejects them cleanly. | Inventory parseability stays distinct from full SFT eligibility. |
| training/sft_data.py and sft.py | JSON token IDs like 2.5 or True were silently cast to ints; a shared boundary validator now rejects invalid IDs and labels, and malformed or failed source datasets are stopped before tokenization. | Vocabulary bounds beyond uint32 range checks still depend on the actual tokenizer/model contract. |
| training/token_cache.py | Valid file hashes could still hide nonbinary masks, bad EOS placement, or mismatched target counts; reading each memory-mapped row now checks mask semantics directly. | Hashes prove integrity against the local manifest, not upstream publisher authenticity. |
| training/export.py | Relative tokenizer paths broke whenever a consumer ran from another working directory; exports now write absolute paths, and interrupted saves leave a FAILED marker until completion. | Moving an export folder still requires updating client.json; merge probes are bounded numerical checks rather than full generation acceptance. |
| runtime/vllm_server.py | Pointing a config straight at a local model bypassed identity validation; every local export now verifies hashes, file inventory, policy identity, and served name, while rejecting bad scalar types and non-hex remote revisions. | Serving on GPUs is measured in [PERFORMANCE.md](PERFORMANCE.md). |
| runtime/resources.py | Incomplete, asymmetric, duplicate-column, or invalid-link topology matrices slipped past parsing; preflight now rejects them before reporting topology_checked. | Topology files are supplied inputs; real hardware bandwidth needs host measurements. |
| harness/template.py | Duplicate XML parameters silently overwrote earlier ones, and nested or broken batches could leak partial calls; malformed batches are now rejected whole while preserving raw text for format recovery. | Covers our reserved tool-template grammar rather than arbitrary general-purpose XML. |
| env/mcp_server.py | Server exceptions left Store handles open; a context manager now guarantees clean teardown. | Registration and lifecycle are fixture-tested; the optional MCP extra is not installed locally. |

One more numerical fix landed alongside this sweep: GRPO old/reference logprobs and advantages, DIS advantages, and value-loss targets are now explicitly detached, with backprop regressions proving gradients flow only into active policy or value tensors—closing the gap between the reference math helpers and our training acceptance contract.

## B5: package resolution and checks

uv.lock keeps one resolution for every extra. train and sft share torch 2.15.0, template and sft share transformers 5.22.2, and data and sft share jsonschema 4.26.0. Choosing an extra selects a subset of that lockfile. The sft extra composes train, template, and data, so every pinned version appears once in pyproject.toml, and pytest, pytest-cov, and ty form the default dev group used by uv run. Base dependencies stay empty because PersonalEnv validates arguments at the tool boundary, and the template helpers keep a tokenizer-only extra.

Sources, scripts, and tests are formatted and linted with Ruff 0.17.4, which pyproject.toml fixes through required-version. B905 and PT011 extend the default rules, and intentional boundary-handler exceptions are listed per file there, because source files carry no inline comments. ty 0.0.103 type-checks src/ and tools/ for Python 3.11. It allows unresolved imports only for the optional mcp and fla extras and treats warnings as failures. Explicit contracts for tokenizers, async clients, overlap reports, and memory maps keep every runtime validation, and scripted AssistantTurn instances take precedence over callbacks.

CI in .github/workflows/ci.yml checks lockfiles, formatting, lint, types, and documentation and runs the CPU suite on Windows and Ubuntu. A separate job runs the τ²-bench adapter, collection, budget, and loop tests against the pinned official source. Documentation checks live outside the installed package in tools/verify_docs.py, which requires every Markdown file to be paired in both languages or listed as English-only.

## Advantage design decision

The trainer combines a resolution dead zone with a standard-deviation floor, because the pair strikes the cleanest balance: it preserves translation invariance and keeps standard normalization intact whenever outcomes genuinely separate. A floor on its own still passes tiny noise gradients through; a dead zone on its own still magnifies gaps sitting right above the cutoff; and plain mean-centering avoids variance blow-up only by rescaling every group differently. [Dr. GRPO](https://arxiv.org/abs/2503.20783) makes a strong case for treating advantage normalization as an explicit algorithmic choice, though its benchmarks cannot calibrate our approximate evidence-token costs directly—so our thresholds are engineering defaults.
