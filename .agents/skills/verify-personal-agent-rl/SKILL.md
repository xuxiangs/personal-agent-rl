---
name: verify-personal-agent-rl
description: Verify changes to the personal-agent-rl environment, tool harness, reward functions, trajectory handling, and evaluation code. Use for this repository's regression checks and distinguish scripted CPU checks from real model training evidence.
---

# Verify personal-agent-rl

Run commands from the repository root. On Windows use PowerShell 7 and read source as UTF-8. Inspect the working tree before editing and preserve unrelated changes.

## Verified CPU check

Run the documentation check for every change before regression tests. Use the environment prepared by the run skill; --no-sync preserves its selected dependencies.

~~~powershell
uv run --no-sync python tools/verify_docs.py
~~~

It first requires every Markdown file in the repository to belong to a pair in docs/bilingual-manifest.json or to appear in its english_only list. It then checks the paired files for matching heading structure, commands/code blocks, inline parameters, numeric values, links, and table dimensions. Mermaid blocks are compared after masking double-quoted text, so put every translatable diagram label in double quotes and keep node IDs, shapes, and edges identical in both languages. Reviewed hashes detect any prose change in either language. Review both meanings and update the corresponding hashes together after a deliberate edit; semantic equivalence is established by that review. The same command checks English source/test text and the no-comment/no-docstring convention. tests/test_documentation.py also runs these checks during pytest.

Check formatting and the selected lint rules with the Ruff version pinned in CI:

~~~powershell
uvx ruff@0.17.4 format --check .
uvx ruff@0.17.4 check .
~~~

Both commands were exercised on the Windows workspace. They use Ruff's default rules and formatter, matching the editor's Ruff format-on-save, plus B905 and PT011, with per-file exceptions in pyproject.toml, which also pins the Ruff version through required-version. Run `uvx ruff@0.17.4 check --fix .` and `uvx ruff@0.17.4 format .` to apply what saving a file applies.

Recorded result on 2026-11-13: Windows and WSL Ubuntu 22.04 passed ty on 62 source files and all 270 CPU tests with 76% coverage, and Windows passed all four pre-commit hooks. Logs and source hashes are in evidence/verification/20261113-ty-migration-v1/.

Check types with ty 0.0.103, pinned in the dev dependency group. The command reads its src/ and tools/ scope and Python 3.11 target from pyproject.toml. Only unresolved imports from the optional mcp and fla extras are allowed; warnings fail the check:

~~~powershell
uv run --no-sync ty check
~~~

.pre-commit-config.yaml runs the Ruff, ty, and documentation commands as local hooks after `uvx pre-commit install`. Verify all four hooks with `uvx pre-commit run --all-files`; the ty hook also runs when pyproject.toml or uv.lock changes. This command selects tracked files; explicitly pass new files with --files before adding them to Git, or run the repository-wide commands above.

```powershell
uv run pytest -q
```

uv run selects the dev dependency group by default. Add `-m "not slow"` to skip the four multi-process and long-running training checks, and `--cov` for a coverage report of the pa_rl package.

This command has been exercised on the Windows workspace, and the complete suite also passed on the Linux A800 host. Rerun it for relevant code changes and report the current result; acceptance uses the current test results and the behavior covered.

The base suite exercises synthetic data and snapshots, exact verification, scripted Router/Worker episodes, recovered and unknown tool failures, dataset manifests, resource profiles, synthetic topology parsing, reward and metric helpers, GAE, and mock chat templates. The public SFT checks below add real-tokenizer and CPU parameter-update acceptance. Full-size GPU runs, NCCL and model quality are recorded in docs/RESULTS.md and docs/PERFORMANCE.md. The `train` extra is not required by the base CPU command.

## Public SFT acceptance

Use `uv run --frozen --extra sft --extra llm pytest -q` for the complete suite. It covers public conversion, safe parsing, split groups, assistant-span masks, grouped-window loss/gradient equivalence, checked memory-mapped caches, padding, global token normalization, real two-process Gloo gradients, bounded async execution, cancellation, HTTP token transport and frozen policy checks. Report the current full-suite count from the executed result.

Run `uv run --frozen --extra sft python scripts/validate_sft_cpu.py --config configs/sft/h800_1gpu.json --dataset data/cached/qwen35-userturn-v1 --output results/sft/cpu-userturn-v1` with a fresh output path. The exercised acceptance used a tiny random Qwen3.5 model, its official tokenizer, and published tool-call/observation examples through the production SFT runner: two optimizer steps, 30 changed adapter tensors, frozen parameters preserved, and reload-logit maximum difference 0. Full-size weights, BF16/CUDA kernels, peak VRAM, throughput and vLLM serving are measured on GPU hosts and recorded in docs/PERFORMANCE.md. The distributed acceptance entry point compares two real CPU Gloo processes with a single-process update at the same global batch; the exercised adapter maximum difference was 0. See the sibling run skill's SFT reference for preparation, exact context auditing, distributed acceptance and CUDA/FLA checks.

Recorded result on 2026-11-13: the 249-test Windows suite passed. Fresh acceptance roots results/sft/cpu-manifest-20261113-v1 and results/sft/cpu-ddp-manifest-20261113-v1 passed through the installed pa-rl-validate-sft-cpu and pa-rl-validate-sft-distributed commands. The fixture manifest and training configuration identify the same local tiny model. The CPU run changed 30 adapter tensors in two updates, preserved frozen parameters, and reloaded with maximum difference 0. The two-process comparison used 142 supervised tokens and two updates in both runs, with adapter maximum difference 0. Small acceptance records are in the corresponding evidence/sft/ directories. The 21 pa-rl-* commands installed at that time passed --help, and pa-rl-check-resources accepted the single-device and eight-device split profiles. Help checks establish command registration and argument parsing; live service and GPU behavior require their own acceptance.

## Choose checks from the changed behavior

- Inspect `tests/test_env.py` and `tests/test_pipeline.py` for environment and final-state behavior. For verifier changes, check wrong and contradictory answers, writes during read-only tasks, and changes to unauthorized fields within an otherwise permitted record.
- Inspect `tests/test_verification.py` for exact answer and field-scope invariants. Keep routing-label metrics separate from execution-task metrics; verifier changes require rerunning historical evaluations.
- Inspect `tests/test_data.py` for split isolation, file hashes, deterministic generation, and refusing to overwrite an existing dataset. Structural generalization is evaluated with held-out task graphs and generator rules.
- For public-data inventory changes, run `uv run pytest -q tests/test_public_inventory.py` and the sibling run skill's inventory command on pinned raw files. These commands were exercised locally. Checks cover object/string argument encodings, duplicate row provenance, empty observations, literal tool-call text and raw-file hash mismatches. Report raw, exact-deduplicated and training-eligible counts separately.
- Inspect `tests/test_async_runtime.py`, `tests/test_async_transport.py` and `tests/test_inference_bench.py` for request overlap, bounded concurrency, cancellation cleanup, transport errors, raw token/logprob preservation, malformed tool markup, version changes and benchmark accounting. HTTP tests use an actual local server fixture and the installed async SDK. GPU model execution is recorded separately.
- Inspect `tests/test_benchmark_overlap.py` for write-tool classification, user resolution through records, emails and names, the overlap level ladder, per-split exclusion candidates and source-hash checks. Counts for the pinned sources come from the run skill's data-preparation reference.
- Inspect `tests/test_grpo_training.py` for action-token masks aligned with sampled logprobs, the objective at the sampling policy, the advantage-sign effect of real tiny CPU updates, a changed policy_version after re-export, and rejection of rollouts from another policy or with modified sampling. GPU updates and public-environment rollouts are recorded in docs/RESULTS.md.
- Inspect `tests/test_next_action_eval.py` for teacher-forced turn extraction, reference calls parsed with the serving schema types, separate decision/name/argument scores and request-failure accounting.
- Inspect `tests/test_logprob_alignment.py` for sampler/learner alignment statistics, prefix-conditioned token recomputation, sample ordering and the temperature-1/top_p-1 requirement. GPU alignment numbers come from the run skill's vLLM reference on the target host.
- Inspect `tests/test_distributed_sft.py` and `tests/test_token_cache.py` for two-process gradient equivalence, unequal token counts, accumulation, rank tail coverage, memory-mapped masks and file integrity. `tests/test_sft_training.py` and `tests/test_distributed_sft.py` also resume single-process and two-process runs from saved checkpoints and require adapter tensors and remaining metrics identical to the uninterrupted run; CUDA resume was measured once on an A800 (evidence/sft/a800-resume-smoke/comparison.json).
- Inspect `tests/test_resources.py` for GPU pool overlap, TP divisibility, fixed global batch, policy lag, and supplied topology. Synthetic topology fixtures validate parsing; hardware measurements come from the target server. Use the sibling run-personal-agent-rl skill for resource CLI and real-server prerequisites.
- Inspect `tests/test_harness.py` and `tests/test_template.py` for tool errors, retries, and message/template handling. Verify message-level trainable flags against the actual sampled token IDs. Tool observations must remain visible as context while having no direct policy-loss target.
- For input-boundary simplification, verify registered tool signatures still distinguish argument errors from internal tool failures. Search limits reject invalid values instead of silently clamping them. Token sampling rejects unsupported modifiers at client construction. CPU SFT acceptance requires both a supervised tool call and a distinct observation-context example; missing coverage raises an error.
- Inspect `tests/test_reward_metrics.py` and `tests/test_actor_critic.py` for reward and advantage behavior. PyTorch policy-loss backpropagation has a separate acceptance step. For trainer changes, verify loss masking, finite gradients, parameter updates, checkpoint reload, and policy-version bookkeeping on the real training code.

Keep synthetic verification separate from live model calls. For a real-model run, inspect the current `README.md`, `docs/TRAINING.md`, configuration, and installed dependencies first. Record model/tokenizer revisions, dataset split, sampler settings, Worker version, and resource measurements. Report reference functions, executed updates and measured model quality separately.

.github/workflows/ci.yml runs ty in independent Windows and Ubuntu jobs, in parallel with the jobs for `uv lock --check` on the root, runtime/vllm, runtime/tau2 and runtime/local lockfiles, the two Ruff commands, the documentation check, and the complete suite with coverage. A separate Ubuntu job installs the pinned tau2 source and runs the official-environment tests. When running Linux checks from WSL, use UV_PROJECT_ENVIRONMENT to keep the Linux virtual environment outside the Windows checkout, and keep CUDA_VISIBLE_DEVICES empty. Earlier Windows and Linux runs are recorded in evidence/verification/20261113-local-followup-v1/summary.json.

Report the executed command, its result, and any material untested boundary. Add behavior checks when a change or a demonstrated coverage gap warrants them, rather than repeating unrelated checks.

## Public environment and synchronous GRPO

Follow the [public tau2 workflow](../run-personal-agent-rl/references/grpo-tau2.md) for the isolated Python 3.12 runtime and pinned source preparation. Run tests/test_tau2_official.py with PA_RL_TAU2_SOURCE set to the prepared source root. It exercises actual published training tasks, database mutations, official reward composition, isolated task state, and complete typed judge outputs using explicitly scripted callbacks. It makes no paid API calls. The main suite skips these tests when the optional runtime/source is absent; the dedicated Ubuntu CI job installs and exercises them.

Run tests/test_api_budget.py, tests/test_tau2_collection.py, tests/test_grpo_loop.py, and tests/test_grpo_training.py for budget concurrency/persistence, fault-aware group advantages, original policy tokens, phase ordering, cancellation, publication identity, and real tiny-model Adam-state continuation. The controller tests use process doubles; the full-model collect/update/publish run is recorded in docs/RESULTS.md. Provider user/judge checks are separate metered evidence and share the approved budget ledger.
