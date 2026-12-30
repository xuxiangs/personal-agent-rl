# Repository File Guide

This guide describes the purpose of each maintained source, script, test, configuration, and project documentation file. Operational commands are maintained in the project skills. Dataset records, model weights, checkpoints, caches, and generated reports are described by their accompanying manifests.

## Project files

| File | Purpose |
| --- | --- |
| [README.md](../README.md) | Introduces the project, its main results, and its workflow, and lists the documents and directory structure. |
| [AGENTS.md](../AGENTS.md) | Defines project conventions for documentation, public data, encoding, and verification. |
| [pyproject.toml](../pyproject.toml) | Declares the Python package, supported Python version, optional dependencies, console entry points, the dev dependency group, pytest paths and markers, coverage and ty settings, the pinned Ruff version with its added rules, and the per-file exceptions to Ruff's default rules. |
| [uv.lock](../uv.lock) | Locks resolved dependency versions and package artifacts for reproducible environment installation. |
| [.gitignore](../.gitignore) | Excludes local environments, generated datasets, model runs, and temporary artifacts from Git. |
| [.gitattributes](../.gitattributes) | Defines Git text-file normalization settings. |
| [.python-version](../.python-version) | Selects the Python version that uv uses for the project environment locally and in CI. |
| [.pre-commit-config.yaml](../.pre-commit-config.yaml) | Runs Ruff lint and format, ty, and the documentation check as local pre-commit hooks with the versions CI uses. |
| [.github/workflows/ci.yml](../.github/workflows/ci.yml) | Runs ty in independent Windows and Ubuntu jobs alongside lockfile consistency, Ruff, documentation, and CPU regression jobs for pushes to main and pull requests. |

## Core package

| File | Purpose |
| --- | --- |
| [src/pa_rl/__init__.py](../src/pa_rl/__init__.py) | Establishes the main Python package. |
| [src/pa_rl/config.py](../src/pa_rl/config.py) | Loads JSON configuration, creates model clients, assembles pipeline settings, and iterates local tasks. |
| [src/pa_rl/episode.py](../src/pa_rl/episode.py) | Runs an isolated Router, all-cloud, or oracle-evidence episode and assembles verification, cost, timing, and trajectory results. |
| [src/pa_rl/errors.py](../src/pa_rl/errors.py) | Defines tool input errors and timeouts, including whether execution outcome remains unknown. |
| [src/pa_rl/utils.py](../src/pa_rl/utils.py) | Provides approximate token accounting and extraction of final JSON objects from model text. |

## Agent roles

| File | Purpose |
| --- | --- |
| [src/pa_rl/agents/__init__.py](../src/pa_rl/agents/__init__.py) | Establishes the agent-role package. |
| [src/pa_rl/agents/router.py](../src/pa_rl/agents/router.py) | Defines the small-model Router prompt, tool access, evidence budget, and ignore/self/escalate decisions. |
| [src/pa_rl/agents/worker.py](../src/pa_rl/agents/worker.py) | Defines the fixed Worker and all-cloud baseline, including evidence-limited input and permitted tools. |

## Data preparation

| File | Purpose |
| --- | --- |
| [src/pa_rl/data/__init__.py](../src/pa_rl/data/__init__.py) | Establishes the data-processing package. |
| [src/pa_rl/data/build.py](../src/pa_rl/data/build.py) | Builds deterministic local test fixtures with separate user/seed ranges and file-hash manifests. |
| [src/pa_rl/data/public_inventory.py](../src/pa_rl/data/public_inventory.py) | Verifies pinned public files and reports conversation counts, duplicates, role distributions, and APIGen argument encodings. |
| [src/pa_rl/data/benchmark_overlap.py](../src/pa_rl/data/benchmark_overlap.py) | Audits APIGen-MT SFT conversations against pinned benchmark tasks: resolves users, orders, and reservations through the shared databases, grades each task-conversation pair from same user to full solution, and lists exclusion candidates per benchmark split. |
| [src/pa_rl/data/sft.py](../src/pa_rl/data/sft.py) | Converts APIGen-MT and ToolACE demonstrations into canonical tool conversations, validates calls, records rejected rows, and assigns related task groups to train or validation. |

## Local execution environment

| File | Purpose |
| --- | --- |
| [src/pa_rl/env/__init__.py](../src/pa_rl/env/__init__.py) | Establishes the local environment package. |
| [src/pa_rl/env/schema.sql](../src/pa_rl/env/schema.sql) | Defines SQLite tables for contacts, email, calendar events, notes, orders, and messages. |
| [src/pa_rl/env/store.py](../src/pa_rl/env/store.py) | Manages records and memory files, creates independent state snapshots, and compares state changes. |
| [src/pa_rl/env/synth.py](../src/pa_rl/env/synth.py) | Generates seeded English personal-data worlds and tasks for local regression fixtures. |
| [src/pa_rl/env/tasks.py](../src/pa_rl/env/tasks.py) | Defines the task data model, allowed decisions, expected results, and task-file loading. |
| [src/pa_rl/env/tools.py](../src/pa_rl/env/tools.py) | Implements retrieval and calendar-editing tools, publishes explicit tool schemas, and supports controlled timeout injection. |
| [src/pa_rl/env/verification.py](../src/pa_rl/env/verification.py) | Checks canonical answers, target state, permitted field changes, and decision constraints with a versioned verifier. |
| [src/pa_rl/env/mcp_server.py](../src/pa_rl/env/mcp_server.py) | Exposes a local fixture user's tools through the optional MCP server interface and closes the store when the server stops. |

## Harness and model interfaces

| File | Purpose |
| --- | --- |
| [src/pa_rl/harness/__init__.py](../src/pa_rl/harness/__init__.py) | Establishes the execution-harness package. |
| [src/pa_rl/harness/llm.py](../src/pa_rl/harness/llm.py) | Defines model responses and tool calls, implements the OpenAI-compatible client, and supplies scripted model fixtures that preserve AssistantTurn objects before dispatching callbacks. |
| [src/pa_rl/harness/loop.py](../src/pa_rl/harness/loop.py) | Caches tool signatures at registration and repeats generation, argument validation, execution, and observation insertion until a final answer or configured stop. |
| [src/pa_rl/harness/trajectory.py](../src/pa_rl/harness/trajectory.py) | Records message-level training flags, tool events, and the visible tool-result span that showed each record ID, normalizes call identity, and separates unknown-outcome failures, which invalidate reward, from confirmed non-executed failures and their identical-call recovery. |
| [src/pa_rl/harness/context.py](../src/pa_rl/harness/context.py) | Renders bounded tool observations, retains continuation pointers, and maps each visible result fragment to the complete record IDs it shows. |
| [src/pa_rl/harness/evidence.py](../src/pa_rl/harness/evidence.py) | Builds and clips Router evidence packages, formats Worker input, and audits observed record IDs and whitespace-normalized excerpts of source or visible text separately. |
| [src/pa_rl/harness/template.py](../src/pa_rl/harness/template.py) | Checks text/token prefix stability and generation boundaries, locates assistant spans, and parses schema-aware XML tool calls. |
| [src/pa_rl/harness/tokenizer.py](../src/pa_rl/harness/tokenizer.py) | Defines the inference tokenizer protocol and validates the Transformers tokenizer factory result at the loading boundary while preserving lazy optional imports. |
| [src/pa_rl/harness/template_check.py](../src/pa_rl/harness/template_check.py) | Inspects the actual model tokenizer for multi-turn text/token prefix stability and assistant boundaries. |

## SFT training

| File | Purpose |
| --- | --- |
| [src/pa_rl/training/__init__.py](../src/pa_rl/training/__init__.py) | Establishes the supervised-training package. |
| [src/pa_rl/training/sft_data.py](../src/pa_rl/training/sft_data.py) | Builds and verifies assistant targets, validates token-row boundaries and integer IDs, groups stable user-turn targets, masks context and zero-loss padding rows, and records manifests. It also removes training conversations that a benchmark overlap audit lists at the configured level and records the report hash and removed count. |
| [src/pa_rl/training/sft.py](../src/pa_rl/training/sft.py) | Runs single-device or DDP LoRA SFT: checks the dataset contract, builds the length-bucketed loader, records the run manifest, and drives global-token-normalized updates with bounded epoch iteration, optional periodic validation, resumable checkpoints, adapter saving and reload verification. |
| [src/pa_rl/training/grpo.py](../src/pa_rl/training/grpo.py) | Updates the LoRA policy from frozen-policy token rollouts: validates turns against the sampling policy's export, builds action-token sequences with sampled logprobs and group advantages, applies the clipped GRPO surrogate through the shared accumulated update, and records KL, ratio, clip-fraction, and entropy diagnostics with adapter acceptance. Counts unique visits across ranks and supports one full pass within the update cap. The success-only control reuses verified sampled trajectories and minimizes masked cross-entropy. |
| [src/pa_rl/training/lora.py](../src/pa_rl/training/lora.py) | Supplies the trainer-independent LoRA steps: pinned base-model loading, precision selection, adapter attachment, the optimizer and warmup schedule, one accumulated update with deferred DDP synchronization and gradient clipping, the changed-adapter, frozen-parameter, and reload acceptance checks, and checkpoint saving and loading with a settings contract and per-rank RNG state. |
| [src/pa_rl/training/settings.py](../src/pa_rl/training/settings.py) | Defines the required SFT settings and the single table of defaults, rejects unknown keys, and validates a profile once at the training boundary. The optional benchmark_exclusion setting names an overlap report, benchmark splits, and a level. Checks the sampled training objective and the zero KL setting for success-only training. |
| [src/pa_rl/training/acceptance.py](../src/pa_rl/training/acceptance.py) | Selects required tool-call and observation examples and exercises the SFT runner with the official tokenizer and a tiny random Qwen3.5 model for CPU acceptance. The fixture manifest names that tiny base model, so the runner applies its usual model-identity check. |
| [src/pa_rl/training/host.py](../src/pa_rl/training/host.py) | Records host/library information and probes CUDA availability, BF16 backward execution, and an optional FLA CUDA backward probe. |

## Reinforcement learning references

| File | Purpose |
| --- | --- |
| [src/pa_rl/rl/__init__.py](../src/pa_rl/rl/__init__.py) | Establishes the reinforcement-learning package. |
| [src/pa_rl/rl/reward.py](../src/pa_rl/rl/reward.py) | Versions reward semantics and combines success, evidence size, ungrounded IDs, unsupported quotes, escalation, and missed tasks under reward-validity rules. |
| [src/pa_rl/rl/rollout.py](../src/pa_rl/rl/rollout.py) | Samples independent episodes for each task group and exports message trajectories with rewards and group-relative advantages. |
| [src/pa_rl/rl/collect.py](../src/pa_rl/rl/collect.py) | Collects grouped Router trajectories and optionally retains valid successful demonstrations. |
| [src/pa_rl/rl/grpo.py](../src/pa_rl/rl/grpo.py) | Shares configurable reward resolution and standard-deviation floors across collectors and computes clipped policy loss with frozen reference inputs. |
| [src/pa_rl/rl/actor_critic.py](../src/pa_rl/rl/actor_critic.py) | Supplies action-token GAE with explicit reward-placement rejection and actor/critic losses with detached targets. |

## Evaluation and resource planning

| File | Purpose |
| --- | --- |
| [src/pa_rl/eval/__init__.py](../src/pa_rl/eval/__init__.py) | Establishes the evaluation package. |
| [src/pa_rl/eval/run_eval.py](../src/pa_rl/eval/run_eval.py) | Runs configured evaluation modes over local task splits and writes episode records and aggregate results. |
| [src/pa_rl/eval/routing_curve.py](../src/pa_rl/eval/routing_curve.py) | Reads evaluation summaries and computes quality-constrained cloud-call-rate comparisons. |
| [src/pa_rl/eval/metrics.py](../src/pa_rl/eval/metrics.py) | Aggregates execution success, routing labels, repeated-trial reliability, evidence quality, failure recovery, costs, and latency. The routing report separates unwarranted intervention from missed handling, and the summary reports out-of-scope state changes. |
| [src/pa_rl/runtime/__init__.py](../src/pa_rl/runtime/__init__.py) | Establishes the resource, inference and concurrent-execution package. |
| [src/pa_rl/runtime/resources.py](../src/pa_rl/runtime/resources.py) | Validates GPU-role placement, batch divisibility, policy-lag settings, and supplied NVLink topology. |

## Command-line entry points

| File | Purpose |
| --- | --- |
| [scripts/make_data.py](../scripts/make_data.py) | Invokes the local test-fixture dataset builder. |
| [scripts/profile_public_data.py](../scripts/profile_public_data.py) | Invokes the public-data inventory and file-hash checks. |
| [scripts/audit_benchmark_overlap.py](../scripts/audit_benchmark_overlap.py) | Invokes the benchmark overlap audit. |
| [scripts/prepare_sft.py](../scripts/prepare_sft.py) | Invokes public SFT conversion, quality filtering, and group-based splitting. |
| [scripts/tokenize_sft.py](../scripts/tokenize_sft.py) | Invokes tokenizer-aligned assistant-target preparation. |
| [scripts/train_grpo.py](../scripts/train_grpo.py) | Invokes the GRPO update from frozen-policy rollouts. |
| [scripts/train_sft.py](../scripts/train_sft.py) | Invokes single-device or torchrun DDP LoRA SFT. |
| [scripts/validate_sft_cpu.py](../scripts/validate_sft_cpu.py) | Invokes the CPU SFT update-and-reload acceptance workflow. |
| [scripts/check_sft_host.py](../scripts/check_sft_host.py) | Invokes the intended-host CUDA/BF16 probe. |
| [scripts/check_resources.py](../scripts/check_resources.py) | Invokes resource-profile and supplied-topology validation. |
| [scripts/check_template.py](../scripts/check_template.py) | Invokes the chat-template prefix and assistant-boundary check. |
| [scripts/collect_rollouts.py](../scripts/collect_rollouts.py) | Invokes grouped Router trajectory collection. |
| [scripts/routing_curve.py](../scripts/routing_curve.py) | Invokes the routing-curve comparison over evaluation summaries. |
| [scripts/mcp_server.py](../scripts/mcp_server.py) | Invokes the optional MCP server for a local fixture user. |

## Configuration files

| File | Purpose |
| --- | --- |
| [configs/eval_local.json](../configs/eval_local.json) | Sets Router/Worker endpoints, models, decoding settings, execution limits, reward coefficients, and price inputs. |
| [configs/data/sft_public.json](../configs/data/sft_public.json) | Pins public source revisions and manifests and sets the grouping seed and validation fraction. |
| [configs/sft/h800_1gpu.json](../configs/sft/h800_1gpu.json) | Defines the pinned model, tokenizer settings, source limits, sequence budget, BF16 training settings, and LoRA targets for single-H800 SFT. |
| [configs/sft/a800_1gpu_5k.json](../configs/sft/a800_1gpu_5k.json) | Extends the single-GPU profile to 5,000 training conversations (3,300 APIGen-MT-5k, 1,700 ToolACE) and keeps the single-GPU validation selection, micro-batch 2, accumulation 8, and global batch of 16 windows. It evaluates 256 validation windows every 100 updates, the same interval as checkpoint saves. |
| [configs/sft/a800_1gpu_full.json](../configs/sft/a800_1gpu_full.json) | Extends the 5,000-conversation profile to the complete training split (3,770 APIGen-MT-5k and 9,620 ToolACE conversations) with the same validation selection, batch settings, and periodic validation. |
| [configs/sft/a800_1gpu_full_no_test_overlap.json](../configs/sft/a800_1gpu_full_no_test_overlap.json) | Repeats the full-data SFT control from the pinned base model after excluding training conversations that write to the same target as an audited benchmark test task. Keeps the validation selection and optimization settings unchanged. |
| [configs/grpo/a800_1gpu.json](../configs/grpo/a800_1gpu.json) | Sets the single-GPU GRPO update: the SFT LoRA layout, BF16, micro-batch 2 with accumulation 8, one pass over the rollouts, asymmetric clipping, and a conservative learning rate. |
| [configs/resources/h800_1gpu.json](../configs/resources/h800_1gpu.json) | Plans one shared learner/rollout GPU and an external Worker. |
| [configs/resources/h800_2gpu.json](../configs/resources/h800_2gpu.json) | Plans a two-GPU FSDP learner, colocated rollout replicas, and an external Worker. |
| [configs/resources/h800_4gpu.json](../configs/resources/h800_4gpu.json) | Plans a four-GPU FSDP learner, colocated rollout replicas, and an external Worker. |
| [configs/resources/h800_8gpu.json](../configs/resources/h800_8gpu.json) | Plans an eight-GPU FSDP learner, colocated rollout replicas, and an external Worker. |
| [configs/resources/h800_8gpu_split.json](../configs/resources/h800_8gpu_split.json) | Plans separate learner, rollout, and local Worker GPU pools on one eight-GPU host. |

## Regression tests

| File | Purpose |
| --- | --- |
| [tests/conftest.py](../tests/conftest.py) | Provides a deterministic local-user fixture and the tiny training-files fixture shared by pipeline and SFT tests. |
| [tests/support.py](../tests/support.py) | Builds the tiny tokenizer, model, and token dataset that the fixture and the two-process tests import directly. |
| [tests/test_env.py](../tests/test_env.py) | Checks fixture reproducibility, task construction, retrieval, tool errors, and snapshot isolation. |
| [tests/test_data.py](../tests/test_data.py) | Checks fixture split isolation, content hashes, deterministic rebuilds, and output-directory handling. |
| [tests/test_public_inventory.py](../tests/test_public_inventory.py) | Checks published argument encodings, duplicate provenance, empty observations, literal call handling, and source-file integrity. |
| [tests/test_benchmark_overlap.py](../tests/test_benchmark_overlap.py) | Checks write-tool classification, user resolution through records, emails, and names, the overlap level ladder, per-split exclusion candidates, source-hash checks, and report overwrite refusal. It also checks exclusion selection by level and its binding to the audited dataset. |
| [tests/test_sft_conversion.py](../tests/test_sft_conversion.py) | Checks source conversion, schema rejection, safe literal parsing, tool aliases, observation identity, empty tool lists, and related-task grouping. |
| [tests/test_grpo_training.py](../tests/test_grpo_training.py) | Checks turn-to-sequence conversion, sampled-logprob alignment, the objective at the sampling policy, the advantage-sign effect of tiny CPU updates, policy republication, and rejected rollouts. Checks success-only selection, split rejection, masked cross-entropy and consumed targets. |
| [tests/test_sft_training.py](../tests/test_sft_training.py) | Checks token/mask boundaries, numerical loss equivalence, real tiny CPU LoRA updates, persistent-worker step caps, periodic-validation neutrality, exact checkpoint resume with rejected setting changes, and complete versioned exports. |
| [tests/test_harness.py](../tests/test_harness.py) | Checks loop stopping, format repair, observation masking, truncation, tool errors, timeout recovery, and callable response subclasses in scripted clients. |
| [tests/test_template.py](../tests/test_template.py) | Checks template-prefix invariants, schema-aware XML tool-call parsing, and invalid tokenizer factory results. |
| [tests/test_pipeline.py](../tests/test_pipeline.py) | Checks Router/Worker execution, evidence provenance and quotes, model-error reward eligibility, failure recovery, metric separation, and synchronous per-record flushing. |
| [tests/test_verification.py](../tests/test_verification.py) | Checks exact dates, explicit ID sets, read-only tasks, authorized field changes, and idempotent target state. |
| [tests/test_reward_metrics.py](../tests/test_reward_metrics.py) | Checks rewards, group advantages, reliability estimates, routing summaries, evidence budgets, and aggregate metric helpers. |
| [tests/test_actor_critic.py](../tests/test_actor_critic.py) | Checks action-token GAE, observation skipping, terminal rewards, adaptive lambda, and value targets. |
| [tests/test_resources.py](../tests/test_resources.py) | Checks resource-role separation, fixed global batch, policy-lag constraints, and supplied topology parsing. |

## Design documentation and project skills

| File | Purpose |
| --- | --- |
| [docs/FILE_GUIDE.md](FILE_GUIDE.md) | Centralizes the purpose of maintained repository files. |
| [docs/STATUS.md](STATUS.md) | Lists every component with how it was checked and the outcome, plus the software checks and local inference. |
| [docs/RESULTS.md](RESULTS.md) | Reports SFT and GRPO measurements, repeated runs, training controls, failure analysis, and their scope, each linked to its record. |
| [docs/PLAN.md](PLAN.md) | Describes the objective, stages, data design, rewards, comparison rules, compute, and design references. |
| [docs/ARCHITECTURE.md](ARCHITECTURE.md) | Describes module responsibilities, interfaces, state isolation, and trajectory contracts. |
| [docs/TRAINING.md](TRAINING.md) | Describes SFT/RL objectives, masking rules, diagnostics, and training acceptance criteria. |
| [docs/TEMPLATE.md](TEMPLATE.md) | Describes chat-template consistency and sampled-token preservation. |
| [docs/DISTRIBUTED.md](DISTRIBUTED.md) | Describes single/multi-GPU execution, SFT and serving profiles, resource placements, static checks, and checks for a new host. |
| [docs/GPU_COMPARISON.md](GPU_COMPARISON.md) | Compares H20, H800, H100, and H200 specifications against the measured A800 and explains their effect on Router training, rollout sampling, Worker serving, and multi-GPU communication. |
| [docs/EXPERIMENTS.md](EXPERIMENTS.md) | Lists every experiment with its question, fixed and varied conditions, and measure, plus the comparison method. |
| [docs/KNOWHOW.md](KNOWHOW.md) | Records public-data scale, RL task counts, design decisions with their implementation, and lessons from the runs. |
| [.agents/skills/run-personal-agent-rl/SKILL.md](../.agents/skills/run-personal-agent-rl/SKILL.md) | Provides project execution entry points and the sequence for data, model, and hardware workflows. |
| [.agents/skills/run-personal-agent-rl/references/data-preparation.md](../.agents/skills/run-personal-agent-rl/references/data-preparation.md) | Documents public sources, licenses, revisions, conversion rules, and environment-adapter requirements. |
| [.agents/skills/run-personal-agent-rl/references/sft-h800.md](../.agents/skills/run-personal-agent-rl/references/sft-h800.md) | Provides local preparation, CPU acceptance, host checks, and single-H800 SFT execution steps. |
| [.agents/skills/verify-personal-agent-rl/SKILL.md](../.agents/skills/verify-personal-agent-rl/SKILL.md) | Provides change-specific regression commands and separates local, model, and hardware acceptance work. |

## Generated data and run artifacts

Each run uses its own output directory. The following names describe the artifacts produced by the maintained entry points. Transfer archives include a BUNDLE_MANIFEST.json with file hashes, prepared-data scope and outstanding GPU acceptance checks.

| File or directory | Purpose |
| --- | --- |
| `data/public/<source>/<revision>/raw/` | Stores the unchanged published source files selected for the project. |
| `data/public/<source>/<revision>/source-manifest.json` | Records the source URL, revision, license, file size, and original SHA-256. |
| `data/environments/tau2-bench/<commit>/raw/` | Stores the unchanged τ²-bench task, split, database, and policy files for the pinned commit, with source-manifest.json beside it. |
| `data/processed/<version>/train.jsonl` | Stores canonical training conversations with tool schemas, source provenance, and task-group assignments. |
| `data/processed/<version>/validation.jsonl` | Stores canonical validation conversations assigned to separate task groups. |
| `data/processed/<version>/rejected.jsonl` | Records filtered source rows, rejection reasons, and duplicate references. |
| `data/processed/<version>/manifest.json` | Records source versions, quality-filter counts, split composition, grouping rules, and output hashes. |
| `data/tokenized/<version>/train.jsonl` | Stores complete assistant-target token sequences and labels for SFT updates. |
| `data/tokenized/<version>/validation.jsonl` | Stores held-out assistant-target sequences used for validation cross-entropy. |
| `data/tokenized/<version>/skipped.jsonl` | Records targets excluded by the configured sequence-length limit. |
| `data/tokenized/<version>/tokenizer/` | Saves the exact tokenizer and chat template used to build the training sequences. |
| `data/tokenized/<version>/manifest.json` | Records the model revision, tokenizer fingerprint, mask mode, token distributions, source provenance, and split hashes. |
| `data/tokenized/<version>/FAILED` | Marks an interrupted or rejected token-preparation output for inspection. |
| `<training-output>/run_manifest.json` | Records the effective training configuration, model revision, data hashes, dependency versions, device information, and parameter counts. |
| `<training-output>/metrics.jsonl` | Records per-update cross-entropy, supervised token count, gradient norm, and learning rate. |
| `<training-output>/checkpoint-<step>/` | Saves the periodic LoRA adapter with training_state.pt (optimizer, scheduler, progress, and the settings contract) and one rank-<rank>.pt per process (RNG state and local token counters) for exact resume. |
| `<training-output>/adapter/` | Saves the final LoRA adapter and tokenizer for subsequent loading or serving integration. |
| `<training-output>/result.json` | Records completed updates, validation losses, parameter-update checks, checkpoint-reload comparison, token totals, elapsed time, and available GPU-memory measurements. |
| `<cpu-acceptance-output>/fixture/` | Stores the selected public examples and tokenizer used by the CPU acceptance run. |
| `<cpu-acceptance-output>/tiny-base/` | Stores the small randomly initialized Qwen3.5 model used for training-path verification. |
| `<cpu-acceptance-output>/config.json` | Records the CPU acceptance settings passed to the standard SFT runner. |
| `<cpu-acceptance-output>/run/` | Contains the standard training-run artifacts produced during CPU acceptance. |
| `<cpu-acceptance-output>/acceptance.json` | Summarizes CPU update/reload checks and identifies the selected public examples and verification scope. |
| `<host-check-output>.json` | Records library versions, CUDA visibility, device properties, BF16 probe results, and an optional FLA CUDA backward probe. |
| `results/h20-sft-ready-<date>.zip` | Packages maintained code, documentation, and prepared tokenized data for transfer to the H20 host. |

## Serving and performance additions

| File | Purpose |
| --- | --- |
| [src/pa_rl/harness/async_llm.py](../src/pa_rl/harness/async_llm.py) | Sends bounded async chat or token-level vLLM requests, pins sessions to replicas, preserves sampled IDs and logprobs, and checks frozen policy metadata. |
| [src/pa_rl/runtime/concurrency.py](../src/pa_rl/runtime/concurrency.py) | Runs a bounded async job pool with structured failure results and cancellation cleanup. |
| [src/pa_rl/runtime/async_runner.py](../src/pa_rl/runtime/async_runner.py) | Bridges the synchronous harness to async model clients while keeping each SQLite snapshot on one worker thread; collects evaluation and grouped token rollouts. |
| [src/pa_rl/runtime/vllm_server.py](../src/pa_rl/runtime/vllm_server.py) | Validates GPU and TP settings, selects versioned exports, records launch manifests, and starts the pinned Linux vLLM server with its runtime tools on PATH. |
| [src/pa_rl/runtime/inference_bench.py](../src/pa_rl/runtime/inference_bench.py) | Measures concurrency, request throughput, generated-token throughput, latency, queue time and errors using published conversation prefixes. |
| [src/pa_rl/training/token_cache.py](../src/pa_rl/training/token_cache.py) | Builds hash-checked token and mask binaries, reads them with process-safe memory maps, and constructs reproducible length buckets that can skip the batches a resumed epoch already consumed. |
| [src/pa_rl/training/distributed.py](../src/pa_rl/training/distributed.py) | Creates CPU Gloo or CUDA NCCL training contexts, partitions global batches across ranks with zero-loss tail padding, and controls DDP gradient synchronization. |
| [src/pa_rl/training/distributed_acceptance.py](../src/pa_rl/training/distributed_acceptance.py) | Compares full two-process CPU SFT against single-process training with equal global batches and checks saved adapter equality; its worker can also resume from one of its own checkpoints in the same process group. |
| [src/pa_rl/training/audit.py](../src/pa_rl/training/audit.py) | Checks every retained assistant target for identical causal context, source group, supervision boundaries and token content after window grouping. |
| [src/pa_rl/training/export.py](../src/pa_rl/training/export.py) | Merges a trained LoRA adapter, checks numerical agreement with IEEE FP32 arithmetic for float32 exports, saves a standalone model and creates content-hashed policy and client manifests. |
| [src/pa_rl/training/logprob_alignment.py](../src/pa_rl/training/logprob_alignment.py) | Samples raw token IDs and logprobs from a served export, recomputes them with Transformers for the served weights, the BF16 learner adapter and an IEEE FP32 reference, and reports token, sequence and importance-ratio gaps. |
| [src/pa_rl/eval/next_action.py](../src/pa_rl/eval/next_action.py) | Replays each assistant turn of published held-out conversations as a teacher-forced prompt, generates greedily through the token client, and scores reply-or-call decisions, tool names and exact arguments against the demonstration expressed in the serving tool-call format. |
| [scripts/eval_next_action.py](../scripts/eval_next_action.py) | Invokes the next-turn decision and tool-call evaluation. |
| [scripts/check_logprob_alignment.py](../scripts/check_logprob_alignment.py) | Invokes sampler/learner logprob alignment sampling and scoring. |
| [scripts/cache_sft.py](../scripts/cache_sft.py) | Invokes binary token-cache preparation. |
| [scripts/audit_sft_windows.py](../scripts/audit_sft_windows.py) | Invokes the exact assistant-target and causal-context equivalence audit. |
| [scripts/validate_sft_distributed.py](../scripts/validate_sft_distributed.py) | Invokes the complete single-process versus two-process CPU SFT comparison. |
| [scripts/export_sft.py](../scripts/export_sft.py) | Invokes versioned adapter merging and vLLM client-spec generation. |
| [scripts/serve_vllm.py](../scripts/serve_vllm.py) | Invokes the version-pinned serving launcher or its dry-run mode. |
| [scripts/run_async.py](../scripts/run_async.py) | Invokes concurrent agent evaluation or frozen-policy grouped rollout collection. |
| [scripts/benchmark_inference.py](../scripts/benchmark_inference.py) | Invokes the published-prefix inference concurrency benchmark. |
| [tests/test_token_cache.py](../tests/test_token_cache.py) | Checks binary token/mask identity, memory-map reopening after serialization, tamper detection, sampler coverage and padding reduction. |
| [tests/test_async_runtime.py](../tests/test_async_runtime.py) | Checks bounded overlap, snapshot isolation, cancellation, timeouts, rollout validity, failed-attempt accounting and serving profiles. |
| [tests/test_async_transport.py](../tests/test_async_transport.py) | Uses a real local HTTP fixture with the async SDK to verify raw token metadata, XML tools, EOS, sampling seeds and server version changes. |
| [tests/test_inference_bench.py](../tests/test_inference_bench.py) | Checks benchmark attempt counts, transport failures, latency statistics, token accounting and client closure. |
| [tests/test_next_action_eval.py](../tests/test_next_action_eval.py) | Checks turn extraction, schema-typed reference calls, decision/name/argument scoring, per-source summaries and failure records. |
| [tests/test_logprob_alignment.py](../tests/test_logprob_alignment.py) | Checks alignment statistics, prefix-conditioned recomputation of sampled tokens, sample ordering and the unmodified-sampling requirement. |
| [tests/test_distributed_sft.py](../tests/test_distributed_sft.py) | Checks real two-process global-token gradient equivalence, deferred synchronization, zero-loss tail padding, single-process adapter equality on a non-divisible dataset, and exact two-process checkpoint resume. |
| [configs/eval_vllm.json](../configs/eval_vllm.json) | Configures Router token sampling, the fixed Worker endpoint, bounded episode concurrency and pipeline budgets. |
| [configs/inference/h800_vllm_1gpu.json](../configs/inference/h800_vllm_1gpu.json) | Pins the base model and vLLM version and sets BF16, context limits, prefix caching, chunked prefill, async scheduling and device memory. |
| [configs/sft/h800_2gpu.json](../configs/sft/h800_2gpu.json) | Sets two-process DDP SFT with the same global window budget as the single-device profile. |
| [configs/sft/h800_4gpu.json](../configs/sft/h800_4gpu.json) | Sets four-process DDP SFT with adjusted accumulation and per-rank data workers. |
| [configs/sft/h800_8gpu.json](../configs/sft/h800_8gpu.json) | Sets eight-process DDP SFT with one accumulation step and a fixed global window budget. |
| [runtime/vllm/pyproject.toml](../runtime/vllm/pyproject.toml) | Declares the isolated Linux vLLM runtime and its editable dependency on the project. |
| [runtime/vllm/uv.lock](../runtime/vllm/uv.lock) | Locks the serving environment separately from SFT to preserve compatible Torch and Transformers versions. |
| [docs/PERFORMANCE.md](PERFORMANCE.md) | Explains async execution, data-side reductions, distributed numerical checks and GPU performance measurements. |
| [.agents/skills/run-personal-agent-rl/references/vllm.md](../.agents/skills/run-personal-agent-rl/references/vllm.md) | Provides Linux runtime installation, export serving, TP and replica launch, inference benchmarks and concurrent collection procedures. |

## Additional generated artifacts

| File or directory | Purpose |
| --- | --- |
| data/cached/<version>/ | Stores token/mask binaries, row indices, a checked manifest and the pinned tokenizer for memory-mapped SFT. |
| `<export>/export_manifest.json` | Records merged model and tokenizer hashes, numerical merge checks and the frozen policy identity. |
| `<export>/client.json` | Configures the token client for the exported served name and tokenizer path. |
| `<rollout>.episodes.jsonl` | Preserves completed episode traces and failed request attempts. |
| `<rollout>.summary.json` | Reports completed-episode metrics, all-attempt success, group validity and client timing. |
| results/optimization/ | Stores exact target/context audits and deterministic data-volume or padding measurements. |
| results/h20-vllm-sft-ready-<date>.zip | Packages maintained code, both runtime lockfiles, prepared cache, public benchmark prefixes and local acceptance evidence. |

## Tracked evidence

Small records cited by the documentation are committed under evidence/. Weights, checkpoints, tokenizers, and large per-request traces stay in the untracked results/ and runs/ directories.

| File or directory | Purpose |
| --- | --- |
| `evidence/sft/<run-name>/run_manifest.json` | Records the configuration, data hashes, package versions, and device of a cited training run. |
| `evidence/sft/<run-name>/result.json` | Records the update count, validation losses, throughput, padding, peak memory, and reload check of a cited training run. |
| `evidence/sft/<run-name>/acceptance.json` | Records a cited CPU single-process or two-process SFT acceptance result. |
| `evidence/verification/<run-name>/` | Records local regression, type, lint, lockfile, documentation, installed-command, and pre-commit results, with the environment and acceptance scope. |
| [evidence/sft/a800-resume-smoke/comparison.json](../evidence/sft/a800-resume-smoke/comparison.json) | Records adapter differences and per-step metrics for an uninterrupted A800 run, its identical repeat, and a run resumed from its checkpoint. |
| [evidence/sft/a800-host.json](../evidence/sft/a800-host.json) | Records the A800 host's library versions, GPU properties, and BF16 and FLA backward probes. |
| `evidence/evaluation/a800-next-action-<policy>.summary.json` | Records next-turn decision, tool-name, and exact-argument accuracy per source for one served policy. |
| [evidence/evaluation/a800-next-action-paired.txt](../evidence/evaluation/a800-next-action-paired.txt) | Records paired gains and losses and conversation-level bootstrap intervals between policies. |
| `evidence/inference/a800-align-<export>.json` | Records sampler/learner logprob gaps for one frozen export. |
| `evidence/inference/a800-<policy>-throughput.json` | Records vLLM request rates, latency, and completion tokens at each concurrency for one served policy. |
| [evidence/inference/a800-export-inproc-check.json](../evidence/inference/a800-export-inproc-check.json) | Records the in-process check of an exported model on the A800 host. |
| `evidence/export/<export>/export_manifest.json` | Records the merge-probe result, file hashes, and policy identity of a cited export. |
| [evidence/data/benchmark-overlap-tau2-5bfa7e3-public-sft-v2.json](../evidence/data/benchmark-overlap-tau2-5bfa7e3-public-sft-v2.json) | Records, for public-sft-v2 and the pinned τ²-bench commit, per-task overlap levels with matching conversations and the exclusion-candidate conversation IDs per level. |
| [evidence/data/tau2-bench-5bfa7e3-source-manifest.json](../evidence/data/tau2-bench-5bfa7e3-source-manifest.json) | Records the URL, commit, license, sizes, and SHA-256 of the downloaded τ²-bench retail and airline files. |
| [evidence/optimization/userturn-equivalence.json](../evidence/optimization/userturn-equivalence.json) | Records the exact target and causal-context audit of user-turn window grouping and its input-token reduction. |
| [evidence/optimization/userturn-cache-audit.json](../evidence/optimization/userturn-cache-audit.json) | Records padding tokens for random and length-bucketed batches and the cache's binary size. |

## Bilingual documentation and verification

| File | Purpose |
| --- | --- |
| [tools/verify_docs.py](../tools/verify_docs.py) | Checks that every Markdown file is paired or declared English-only, then checks reviewed bilingual hashes, technical-content alignment, English source text, and the comment/docstring convention. Mermaid blocks are compared with quoted label text masked, so paired diagrams share node IDs, shapes, and edges while their labels are translated. It stays outside the installed package. |
| [tests/test_documentation.py](../tests/test_documentation.py) | Checks the repository text contract and detects unlisted Markdown files, prose drift, changed commands, numeric mismatches, link divergence, and Mermaid structure changes behind translated labels. |
| [docs/bilingual-manifest.json](bilingual-manifest.json) | Lists paired English/Chinese documents with their reviewed content hashes and the documents maintained in English only. |
| [README.zh-CN.md](../README.zh-CN.md) | Provides the reviewed Chinese companion to README.md. |
| [docs/STATUS.zh-CN.md](STATUS.zh-CN.md) | Provides the reviewed Chinese companion to docs/STATUS.md. |
| [docs/RESULTS.zh-CN.md](RESULTS.zh-CN.md) | Provides the reviewed Chinese companion to docs/RESULTS.md. |
| [docs/ARCHITECTURE.zh-CN.md](ARCHITECTURE.zh-CN.md) | Provides the reviewed Chinese companion to docs/ARCHITECTURE.md. |
| [docs/DISTRIBUTED.zh-CN.md](DISTRIBUTED.zh-CN.md) | Provides the reviewed Chinese companion to docs/DISTRIBUTED.md. |
| [docs/GPU_COMPARISON.zh-CN.md](GPU_COMPARISON.zh-CN.md) | Provides the reviewed Chinese companion to docs/GPU_COMPARISON.md. |
| [docs/EXPERIMENTS.zh-CN.md](EXPERIMENTS.zh-CN.md) | Provides the reviewed Chinese companion to docs/EXPERIMENTS.md. |
| [docs/KNOWHOW.zh-CN.md](KNOWHOW.zh-CN.md) | Provides the reviewed Chinese companion to docs/KNOWHOW.md. |
| [docs/PERFORMANCE.zh-CN.md](PERFORMANCE.zh-CN.md) | Provides the reviewed Chinese companion to docs/PERFORMANCE.md. |
| [docs/PLAN.zh-CN.md](PLAN.zh-CN.md) | Provides the reviewed Chinese companion to docs/PLAN.md. |
| [docs/TEMPLATE.zh-CN.md](TEMPLATE.zh-CN.md) | Provides the reviewed Chinese companion to docs/TEMPLATE.md. |
| [docs/TRAINING.zh-CN.md](TRAINING.zh-CN.md) | Provides the reviewed Chinese companion to docs/TRAINING.md. |
| [.agents/skills/run-personal-agent-rl/references/data-preparation.zh-CN.md](../.agents/skills/run-personal-agent-rl/references/data-preparation.zh-CN.md) | Provides the reviewed Chinese companion to .agents/skills/run-personal-agent-rl/references/data-preparation.md. |
| [.agents/skills/run-personal-agent-rl/references/sft-h800.zh-CN.md](../.agents/skills/run-personal-agent-rl/references/sft-h800.zh-CN.md) | Provides the reviewed Chinese companion to .agents/skills/run-personal-agent-rl/references/sft-h800.md. |
| [.agents/skills/run-personal-agent-rl/references/vllm.zh-CN.md](../.agents/skills/run-personal-agent-rl/references/vllm.zh-CN.md) | Provides the reviewed Chinese companion to .agents/skills/run-personal-agent-rl/references/vllm.md. |

## Review evidence

| File | Purpose |
| --- | --- |
| [docs/REVIEW_FINDINGS.md](REVIEW_FINDINGS.md) | Records reproduced defect boundaries, retry-selection measurements, collection-path mapping, SFT numerical review, package resolution, and the advantage design decision. |
| [docs/REVIEW_FINDINGS.zh-CN.md](REVIEW_FINDINGS.zh-CN.md) | Provides the reviewed Chinese translation of the defect and design report. |

## Public environment and synchronous GRPO

| File | Purpose |
| --- | --- |
| [src/pa_rl/data/tau2.py](../src/pa_rl/data/tau2.py) | Prepares pinned official task data and user guidelines, reserves validation from train, and checks official split membership. |
| [src/pa_rl/env/tau2.py](../src/pa_rl/env/tau2.py) | Adapts the pinned official orchestrator, tools, user simulator, and scoring to raw-token policy callbacks; validates complete judge assertions and separates model failures from infrastructure faults. |
| [src/pa_rl/runtime/api_budget.py](../src/pa_rl/runtime/api_budget.py) | Reserves and reconciles user/judge API costs, persists a shared spending limit, meters each bounded retry separately, supports explicit non-thinking requests, rejects concurrent writers, and freezes a ledger before host transfer. |
| [src/pa_rl/runtime/tau2_repeat.py](../src/pa_rl/runtime/tau2_repeat.py) | Plans five paired validation seeds, alternates frozen policies and checks archived traces for offline scoring, reliability, failure analysis and the earliest prompt or response mismatch. Optionally requires identical first prompts in all valid pairs. |
| [tests/test_tau2_repeat.py](../tests/test_tau2_repeat.py) | Exercises the paired schedule, complete-task denominators, usage, provider failures, trace identity, prompt drift and offline replay. Tests cache separation and fail-closed shared prompt checks. |
| [configs/grpo/pro6000_tau2_full_pass.json](../configs/grpo/pro6000_tau2_full_pass.json) | Uses the December PRO 6000 learner settings with balanced accumulation across all selected turns. |
| [evidence/evaluation/pro6000-tau2-retail-20261211-v2/offline-validation.json](../evidence/evaluation/pro6000-tau2-retail-20261211-v2/offline-validation.json) | Separates scripted official-environment verification from local teacher-forced adapter measurements, with cache and model hashes. |
| [evidence/evaluation/pro6000-tau2-retail-20261211-v2/validation-probe.jsonl](../evidence/evaluation/pro6000-tau2-retail-20261211-v2/validation-probe.jsonl) | Records target counts, per-adapter summed negative log likelihood and top-choice hits for each of the 32 sampled validation turns. |
| [evidence/evaluation/pro6000-tau2-retail-20261211-v2/training-coverage.json](../evidence/evaluation/pro6000-tau2-retail-20261211-v2/training-coverage.json) | Reconciles candidate and consumed targets, step budgets and adapter hashes against four archived training rounds. |
| [evidence/evaluation/pro6000-tau2-paired-20261211-v1/heldout.json](../evidence/evaluation/pro6000-tau2-paired-20261211-v1/heldout.json) | Compares fixed-prefix predictions on the full public validation cache, including assistant and tool spans, adapter identities and a conversation bootstrap. |
| [evidence/evaluation/pro6000-tau2-paired-20261211-v1/experiment.json](../evidence/evaluation/pro6000-tau2-paired-20261211-v1/experiment.json) | Records repeated Retail results, paired task outcomes, training coverage on shared rollouts, the provider budget and archive checksums for both comparisons. |
| [evidence/evaluation/pro6000-tau2-adaptive-20261212-v1/training.json](../evidence/evaluation/pro6000-tau2-adaptive-20261212-v1/training.json) | Records capped all-failure resampling, exact training membership and advantages, two adapter updates, fixed-context probes, and training-only counterfactual DB replay. |
| [evidence/evaluation/pro6000-tau2-adaptive-20261212-v1/validation.json](../evidence/evaluation/pro6000-tau2-adaptive-20261212-v1/validation.json) | Records the repeated before and after comparisons with shared initial prompts, first-pass and retry outcomes, paired intervals and cumulative metered costs. |
| [src/pa_rl/runtime/tau2_collect.py](../src/pa_rl/runtime/tau2_collect.py) | Collects bounded public-task evaluation or frozen-policy rollout groups with versioned original tokens, official rewards, fault exclusion, and complete-trajectory checks. Records reward-group categories, trace hashes and incremental provider costs. Extends validated all-failure training groups in capped waves and shares the initial simulator response during paired validation. |
| [src/pa_rl/runtime/grpo_loop.py](../src/pa_rl/runtime/grpo_loop.py) | Alternates one-GPU serving, public collection, bounded updates, and verified publication; preserves optimizer continuity and committed round state, and compares reserved validation tasks. |
| [scripts/prepare_tau2.py](../scripts/prepare_tau2.py) | Forwards to the public task preparation command. |
| [scripts/collect_tau2.py](../scripts/collect_tau2.py) | Forwards to public task evaluation and rollout collection. |
| [scripts/run_grpo_loop.py](../scripts/run_grpo_loop.py) | Forwards to the synchronous one-GPU public GRPO controller. |
| [configs/grpo/a800_tau2_pilot.json](../configs/grpo/a800_tau2_pilot.json) | Defines the bounded BF16 LoRA pilot with zero dropout, optional update cap, and the declared clipped objective. |
| [configs/grpo/tau2_retail_pilot.json](../configs/grpo/tau2_retail_pilot.json) | Fixes public training tasks, group size, user/judge endpoints and models, API cost accounting, and the shared approved budget. |
| [configs/grpo/tau2_retail_validation.json](../configs/grpo/tau2_retail_validation.json) | Selects the reserved validation tasks with the same user, judge, and API budget. |
| [configs/grpo/a800_tau2_loop.json](../configs/grpo/a800_tau2_loop.json) | Defines completion gates, isolated interpreters, two synchronous pilot rounds, and initial alignment limits. |
| [configs/inference/a800_grpo_1gpu.json](../configs/inference/a800_grpo_1gpu.json) | Restricts the pilot inference context and concurrency to match the learner. |
| [runtime/tau2/pyproject.toml](../runtime/tau2/pyproject.toml) | Pins the public environment source and isolates its dependencies from the learner and vLLM. |
| [runtime/tau2/uv.lock](../runtime/tau2/uv.lock) | Locks the public environment runtime across supported platforms. |
| [runtime/tau2/.python-version](../runtime/tau2/.python-version) | Selects the exercised Python 3.12 runtime. |
| [tests/test_api_budget.py](../tests/test_api_budget.py) | Checks concurrent reservations, persistence, unknown usage, secret-safe errors, overspend blocking, and single-owner host handoff. |
| [tests/test_tau2_official.py](../tests/test_tau2_official.py) | Runs published training-task tools and official positive/negative reward checks with explicitly scripted callbacks, including state isolation and judge completeness. Verifies identical initial user messages and independent follow-ups against the official environment. |
| [tests/test_tau2_collection.py](../tests/test_tau2_collection.py) | Checks group advantages with simulator faults, policy-version rejection, and refusal of partial overlength trajectory training. Tests bounded resampling, verified input reuse and group advantage recalculation. |
| [tests/test_grpo_loop.py](../tests/test_grpo_loop.py) | Checks stage ordering, fresh-policy resampling, optimizer handoff, occupied-GPU refusal, failure cleanup, and safe attempt recovery. |
| [.agents/skills/run-personal-agent-rl/references/grpo-tau2.md](../.agents/skills/run-personal-agent-rl/references/grpo-tau2.md) | Records the public runtime, source preparation, budget handoff, bounded pilot protocol, acceptance commands, and GPU execution boundary. |
| [.agents/skills/run-personal-agent-rl/references/grpo-tau2.zh-CN.md](../.agents/skills/run-personal-agent-rl/references/grpo-tau2.zh-CN.md) | Provides the reviewed Chinese companion to the public tau2 GRPO workflow. |

| File | Purpose |
| --- | --- |
| [configs/grpo/a800_tau2_pilot_16k.json](../configs/grpo/a800_tau2_pilot_16k.json) | Extends learner context to 16384 for multi-turn public trajectories. |
| [configs/grpo/tau2_retail_pilot_16k.json](../configs/grpo/tau2_retail_pilot_16k.json) | Repeats the same training sampling protocol with 16384-token context and the existing shared budget. |
| [configs/grpo/tau2_retail_validation_16k.json](../configs/grpo/tau2_retail_validation_16k.json) | Repeats the reserved validation protocol with the matched 16384-token context. |
| [configs/grpo/a800_tau2_loop_16k.json](../configs/grpo/a800_tau2_loop_16k.json) | Selects the context-adjusted pilot without modifying the first experiment configuration. |
| [configs/inference/a800_grpo_1gpu_16k.json](../configs/inference/a800_grpo_1gpu_16k.json) | Matches the longer learner context while retaining bounded inference concurrency and chunked prefill. |
| [configs/grpo/tau2_retail_pilot_16k_retry.json](../configs/grpo/tau2_retail_pilot_16k_retry.json) | Collects the full training pilot serially with separately budgeted transient retries. |
| [configs/grpo/tau2_retail_validation_16k_retry.json](../configs/grpo/tau2_retail_validation_16k_retry.json) | Uses the same serial retry protocol for reserved validation. |
| [configs/grpo/a800_tau2_loop_16k_retry.json](../configs/grpo/a800_tau2_loop_16k_retry.json) | Selects the full bounded retry pilot starting from the accepted SFT control. |
| [configs/grpo/tau2_retail_validation_deepseek.json](../configs/grpo/tau2_retail_validation_deepseek.json) | Fixes the official DeepSeek user/judge settings for matched SFT and GRPO validation under the shared API budget. |

| File | Purpose |
| --- | --- |
| [src/pa_rl/runtime/local_chat.py](../src/pa_rl/runtime/local_chat.py) | Loads verified imported adapters on a local Transformers runtime, enforces context limits, and records frozen inference outputs without executing tools. |
| [scripts/chat_local.py](../scripts/chat_local.py) | Forwards the local adapter chat command to its package entry point. |
| [tests/test_local_chat.py](../tests/test_local_chat.py) | Checks request boundaries, adapter integrity, and context overflow before local model generation. |
| [configs/local/imported_models.json](../configs/local/imported_models.json) | Maps SFT and GRPO names to verified local adapter paths, hashes, and the pinned base revision. |
| [configs/local/tool_smoke.json](../configs/local/tool_smoke.json) | Supplies a read-only order lookup schema for local tool-call inspection. |
| [runtime/local/pyproject.toml](../runtime/local/pyproject.toml) | Defines the isolated CUDA 12.8 inference environment for the local Windows GPU. |
| [runtime/local/uv.lock](../runtime/local/uv.lock) | Locks local inference dependencies independently from training and CPU tests. |
| [runtime/local/.python-version](../runtime/local/.python-version) | Selects Python 3.12 for the local inference environment. |
| [.agents/skills/run-personal-agent-rl/references/local-testing.md](../.agents/skills/run-personal-agent-rl/references/local-testing.md) | Records local artifact locations, CPU regressions, GPU setup, interactive chat, and the inference evidence boundary. |
| [.agents/skills/run-personal-agent-rl/references/local-testing.zh-CN.md](../.agents/skills/run-personal-agent-rl/references/local-testing.zh-CN.md) | Provides the reviewed Chinese local testing workflow. |
