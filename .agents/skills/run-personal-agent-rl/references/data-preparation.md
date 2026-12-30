[English](data-preparation.md) | [Chinese](data-preparation.zh-CN.md)

# Public data and environment preparation

Formal training uses published releases. Preparation checks sources, pins versions, filters and deduplicates records, converts formats, and adapts environments. RL executes the current policy on public tasks and records interactions. Single/multiple GPUs use the same data version and evaluation protocol.

Official dataset cards and repositories below were reviewed on 2026-11-08. APIGen-MT-5k and ToolACE raw files are downloaded, revision-pinned, converted, and tokenized for SFT. The τ²-bench Retail environment runs from a pinned commit. See [data scale](../../../../docs/KNOWHOW.md) for measured distributions and engineering knowledge.

## Source selection

| Source | Published content | Project use | Release terms |
| --- | --- | --- | --- |
| [APIGen-MT-5k](https://huggingface.co/datasets/Salesforce/APIGen-MT-5k) | 5,000 multi-turn retail/airline trajectories with policies and tools | Multi-turn SFT | CC-BY-NC-4.0; dataset card includes additional model-use terms |
| [ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE) | 11,300 tool-use conversations | SFT supplement for tool choice, arguments, clarification, and declining calls | Apache-2.0 |
| [τ²-bench](https://github.com/sierra-research/tau2-bench) | User interaction, policies, executable tools, rewards, Gym interface | Online RL and evaluation on retail | MIT; pin release/commit and task splits |

APIGen-MT-5k and ToolACE were generated and published by their providers. The project uses the released versions with provenance, and τ²-bench provides publisher-built task environments and scoring.

## Sequence

1. Combine APIGen-MT-5k for multi-turn behavior with ToolACE for tool choice, argument filling, and declining calls when no tool fits.
2. Check conversion and LoRA SFT on 1,500 conversations, then train on 5,000 and on the full set.
3. Retrain on the full set without the conversations that overlap official test tasks.
4. Run synchronous GRPO on the official τ²-bench Retail train tasks, with validation tasks taken from train and the official test kept for final evaluation.

APIGen-MT comes from the τ²-bench retail and airline domains, so the overlap audit below compares target entities and tool arguments with every official task. The SFT policy used for τ²-bench was trained after the overlapping conversations were removed.

## Acquisition and versions

Use official release pages and licenses; complete account-gated access through their documented flow. At download, record source URL, revision/commit, download date, raw SHA-256, license, original split, and filtering rules.

Layout:

~~~text
data/public/
  apigen-mt-5k/<revision>/raw/
  toolace/<revision>/raw/
  processed/<version>/sft_train.jsonl
  processed/<version>/sft_validation.jsonl
  processed/<version>/manifest.json
data/environments/
  tau2-bench/<commit>/
~~~

Keep raw files by version, write converted records to data/processed, and tokens to data/tokenized. data.build supplies local fixtures; data.sft and training.sft_data prepare public data. Raw inventory uses scripts/profile_public_data.py; see [SFT](sft-h800.md) for conversion and training.

Pinned revisions are APIGen-MT `abc4a517d67c541f85f6470cbd8fd3186b36830e` and ToolACE `6bda777c88d21e5a204703c1ee45597a8fa4f734`. Raw conversation counts are 5,000 and 11,300; source-level exact deduplication retains 16,297. Inventory is `results/data/public-inventory-2026-11-08.json`. Conversion/schema filtering retains 14,878; details are in `data/processed/public-sft-v2/manifest.json`.

## SFT conversion

APIGen-MT supplies conversations, system, and tools. Preserve original messages and schemas while mapping roles:

| Source role | Training role | Treatment |
| --- | --- | --- |
| human | user | Preserve user input; loss mask 0 |
| gpt | assistant | Preserve response; supervise output positions |
| function_call | assistant.tool_calls | Preserve tool name/complete arguments; generate stable call ID |
| observation | tool | Associate with the call; preserve response; loss mask 0 |

APIGen-MT tools is a JSON string. Of 21,955 explicit calls, 16,929 arguments are objects and 5,026 are JSON strings; inventory parsing covers both. There are 849 empty observations; retention follows tool definitions and result semantics.

ToolACE uses its published call encoding and can include spaces in function names. Conversion implements aliases, literal-only parameter parsing, and schema checks. Source revision, row number, and record hash preserve provenance. Inventory finds 3 exact duplicate conversations and 5 empty assistant messages. Responses retain source semantics and pair with call IDs. Quality filtering records original row IDs and rejection reasons.

The train/validation splits group task entities, initial requests, and near duplicates, yielding 13,390 and 1,488 conversations. Held-out tool schemas form a separate transfer evaluation. The initial 1,500/150 source-conversation selection uses the official tokenizer, generation-prefix/complete-call/EOS/padding checks, and overlength records.

## Benchmark overlap audit

APIGen-MT conversations use the τ²-bench retail and airline databases, so the same users, orders, and reservations appear on both sides. The audit resolves users and records through the pinned databases and compares each official task with every APIGen-MT conversation of its domain:

~~~powershell
uv run python scripts/audit_benchmark_overlap.py --benchmark-root data/environments/tau2-bench/5bfa7e37b36656b37dc6d022156be6563c1007f3 --sft data/processed/public-sft-v2 --output results/data/benchmark-overlap.json
~~~

Measured result for public-sft-v2 against τ²-bench commit 5bfa7e37b36656b37dc6d022156be6563c1007f3. Each cell counts official tasks with at least one SFT training conversation at or above that level:

| Benchmark split | Domain | Tasks | Same user | Same record | Write on the same target | Identical write call | Full solution |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Test | Retail | 40 | 37 | 37 | 27 | 10 | 5 |
| Test | Airline | 20 | 13 | 6 | 2 | 2 | 1 |
| Train | Retail | 74 | 71 | 68 | 43 | 9 | 4 |
| Train | Airline | 30 | 20 | 9 | 6 | 3 | 0 |

An identical write call is a state-changing tool call with the same arguments. A full solution means every expected state-changing action of the task appears in one conversation. Across the SFT train and validation splits, 115 retail and 4 airline conversations apply a state-changing tool to the same target as an official test task, and 19 and 4 of them contain an identical call. The report lists these conversation IDs as exclusion candidates per level. The SFT policy used for τ²-bench was trained with the same-target level excluded, which removed 118 training conversations. Set benchmark_exclusion in the SFT configuration to the report path, the benchmark splits, and a level; tokenization then removes the listed training conversations and records the report hash and removed count in its manifest, and training rejects a dataset whose exclusion differs from the configuration. The audit compares entity and action identity; paraphrased goals on other records are outside its scope. The tracked report is evidence/data/benchmark-overlap-tau2-5bfa7e3-public-sft-v2.json.

## RL environment

τ²-bench provides a [Gym interface](https://github.com/sierra-research/tau2-bench/blob/main/src/tau2/gym/README.md); OpenEnv provides [τ²-bench integration documentation](https://huggingface.co/docs/openenv/main/environments/tau2).

The OpenEnv documentation pins upstream data commit 5bfa7e37b36656b37dc6d022156be6563c1007f3. Its split_tasks.json files contain retail 74 train / 40 test, airline 30 / 20, telecom 74 / 40, totaling 178 / 100; IDs are disjoint within each domain. This project uses the same commit for tasks, tools, simulator guidelines, and scoring.

The adapter provides:

- reset: load public training task, initial state, policy, and tool definitions.
- step: execute calls or user-facing replies and return observations, user messages, terminal state, and official reward.
- trace: retain original tokens, action masks, sampled logprobs, policy_version, tool events, and environment version.
- evaluation: fix user simulator/judge and preserve official success; record calls and latency separately.
- isolation: independent state per concurrent episode with upstream task IDs and splits.

Configure and account for simulator, judge, and optional Worker separately. run_eval / collect_rollouts consume local fixtures; public environments run through their adapters.

## Status

| Item | Status |
| --- | --- |
| Public sources, purposes, licenses, version policy | Documented |
| Raw downloads and pinned revisions | APIGen-MT-5k and ToolACE complete, approximately 157.28 MiB |
| Raw counts, roles, turns, exact duplicates, hashes | Complete; 16,300 raw and 16,297 source-deduplicated conversations |
| SFT conversion, schema checks, grouping, source splits | Implemented; 14,878 conversations; cross-split group, content-hash, and key-entity intersections are 0 |
| Official tokenizer, assistant targets, masks, lengths | Implemented; initial train/validation retain 9,327 / 832 targets |
| Independent benchmark overlap audit | Measured against τ²-bench retail and airline tasks; exclusion candidates recorded; SFT tokenization applies a selected exclusion level; the SFT policy for τ²-bench was trained without the overlapping conversations |
| τ²-bench adapter | Implemented; official sampling and evaluation run through it |
| Local bootstrap data | Protocol debugging and unit-test fixtures |

See [code/data boundaries](../../../../docs/ARCHITECTURE.md) and [training acceptance](../../../../docs/TRAINING.md).
