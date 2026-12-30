---
name: run-personal-agent-rl
description: Prepare public datasets and environments, run SFT, vLLM serving and GRPO, and check GPU resource profiles for personal-agent-rl. Use for this project's data and execution commands.
---

# Run personal-agent-rl

Run from the repository root in PowerShell 7 on Windows. Read docs/STATUS.md for the components, docs/RESULTS.md for measured results, docs/EXPERIMENTS.md for experiment controls, and docs/DISTRIBUTED.md for GPU layout. Preserve existing user edits and use a fresh output directory for each dataset/run.

## Installed commands

pyproject.toml registers 26 pa-rl-* console commands. Each command calls the same package entry point as its scripts/ wrapper, with the same arguments. Replace the wrapper's underscores with hyphens and add the pa-rl- prefix: scripts/check_resources.py becomes pa-rl-check-resources, scripts/train_sft.py becomes pa-rl-train-sft, and scripts/validate_sft_cpu.py becomes pa-rl-validate-sft-cpu. Existing script paths remain supported, including torchrun launches.

Use uv run with the extras needed by the operation; it installs the project and exposes the commands. Run --help to inspect arguments before execution:

~~~powershell
uv run --frozen --extra sft --extra llm pa-rl-train-sft --help
uv run --frozen --extra sft --extra llm pa-rl-validate-sft-cpu --help
uv run --frozen --extra sft --extra llm pa-rl-check-resources --profile configs/resources/h800_1gpu.json --available-gpus 1
~~~

SFT uses the sft extra, remote-model clients use llm, and pa-rl-mcp-server uses mcp. GPU serving follows the separate runtime/vllm environment in the vLLM reference. tools/verify_docs.py is a repository maintenance command and runs directly with Python.

## Public data route

Use published datasets and tasks for the training project. Read [data preparation](references/data-preparation.md) for official sources, licenses, splits and adaptation requirements.

The route is SFT on APIGen-MT-5k and ToolACE, then online RL on the pinned τ²-bench Retail training split. Preserve publisher provenance, raw records and evaluation boundaries. The existing synthetic builder serves local test fixtures.

Pinned APIGen-MT-5k and ToolACE raw files have been downloaded, converted and tokenized in this workspace. Source manifests record revisions, licenses, sizes and SHA-256. Follow [single-device and DDP SFT](references/sft-h800.md) for the exercised conversion/tokenization commands, CPU acceptance and H800 startup sequence. The exercised data path includes user-turn grouping, an exact causal-context audit, and a memory-mapped cache. Two real CPU Gloo processes passed the same-global-batch SFT comparison. The pinned tau2 adapter, official reward checks, metered user/judge clients, and synchronous GRPO loop are covered in [public tau2 GRPO](references/grpo-tau2.md). Existing run_eval and collect_rollouts consume the local fixture format.

The following offline inventory command was exercised on the downloaded raw files:

~~~powershell
uv run python scripts/profile_public_data.py --data-root data/public --checked-on 2026-11-08 --output results/data/public-inventory-2026-11-08.json
~~~

The command checks each file against its source manifest before counting records, duplicates, message roles and published call encodings. Keep one selected revision per source under the input root. Choose a fresh dated report path for a new audit; rerunning with the same output path refreshes that report. The SFT preparation manifest separately reports schema filtering and task-group isolation. The benchmark overlap audit, its command, and its measured counts are in [data preparation](references/data-preparation.md).

## Proven resource entry points

These static checks were exercised in the Windows workspace:

~~~powershell
uv run python scripts/check_resources.py --profile configs/resources/h800_1gpu.json --available-gpus 1
uv run python scripts/check_resources.py --profile configs/resources/h800_8gpu_split.json --available-gpus 8
~~~

The supplied GPU count is a planning input; inventory comes from the intended GPU host. Other profiles cover 2/4/8 colocated GPUs. Report configuration_valid, topology_checked and nvlink_verified separately. The check reads inputs only and starts no process. SFT uses configs/sft/h800_{1,2,4,8}gpu.json with torchrun DDP; serving uses configs/inference/h800_vllm_1gpu.json and explicit TP/GPU overrides.

CPU regression guidance is maintained in [verify-personal-agent-rl](../verify-personal-agent-rl/SKILL.md).

## Real-server prerequisites

On the Linux GPU host, record nvidia-smi inventory and nvidia-smi topo -m output, device UUIDs, CUDA/driver and library versions. Pass the saved UTF-8 topology file through --topology-file. Record the mapping between host indices, CUDA_VISIBLE_DEVICES and Ray-local indices.

On a new host, follow docs/DISTRIBUTED.md for collective smoke tests, real model updates, checkpoint reload and weight-version checks before reporting results from it.

## Evidence records

results/ and runs/ stay untracked. When a document cites a run, copy its small records into evidence/<area>/<run-name>/ and commit them with the documentation change: run_manifest.json, result.json and metrics.jsonl for training, acceptance.json for CPU acceptance, and summary or manifest JSON for serving and collection. Keep weights, checkpoints, tokenizers and large per-request traces in the untracked run directory. Inspect each record for host-specific absolute paths before committing it. Update docs/RESULTS.md or docs/PERFORMANCE.md in the same change so every measured number links to its record.

## Model and trajectory workflow

1. Pin model, tokenizer, template, environment, user simulator and judge revisions. Use environment variables for credentials and log configuration with secrets removed.
2. Run scripts/check_template.py with the actual model/revision and explicit template kwargs, then check masks, end tokens and truncation on real trajectories.
3. Prepare public SFT records using the source-specific role mapping and tool parser. Record dropped rows and train/validation group assignments.
4. Execute online RL on the official environment training split through the adapter. Keep raw sampled token IDs/logprobs and policy versions.
5. Compare base/prompt/SFT/RL with the same task IDs, tools, simulator, judge and resource accounting. Complete cost accounting includes GPU hours, tool fees and simulator/judge calls.

Legacy messages_v1 samples contain messages and trainable flags. The async vLLM token client records raw prompt/response IDs, logprobs, sampling settings and frozen policy versions. Follow [vLLM serving and concurrency](references/vllm.md) for the separate Linux runtime, model export, TP/replica launch, benchmark and task collector. The same reference gives the GRPO update command for collected rollouts. The [public tau2 workflow](references/grpo-tau2.md) supplies official-environment collection and repeated collect/update publication. CPU and provider checks are separate from full-model GPU acceptance. Complete docs/TRAINING.md acceptance checks before reporting SFT/RL training results.

## Local adapter testing

Follow [local testing and adapter chat](references/local-testing.md) for the isolated RTX 5060 inference runtime, imported SFT/GRPO adapters, CPU checks, and interactive tool-call inspection.
