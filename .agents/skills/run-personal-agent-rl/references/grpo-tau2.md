[English](grpo-tau2.md) | [Chinese](grpo-tau2.zh-CN.md)

# Public tau2 GRPO workflow

## Scope and prerequisites

This workflow covers pinned public-task preparation, official environment execution and scoring, budgeted user/judge clients, frozen-policy collection, bounded LoRA updates, Adam-state continuation, and synchronous policy publication. CPU verification exercises real public tools and scoring with scripted callbacks, and two real tiny-model update/publication rounds with synthetic token sequences. The full-model GPU run is reported in [RESULTS.md](../../../../docs/RESULTS.md). The loop trains the direct tool-action policy; Worker routing and its cost reward belong to the local environment.

The loop requires the accepted SFT result, its completed next-turn evaluation, the corresponding exported adapter, and an unoccupied GPU. It stops only inference processes that it started.

## Isolated public environment runtime

The environment pins tau2 source commit 5bfa7e37b36656b37dc6d022156be6563c1007f3 in runtime/tau2/uv.lock. This revision imports audio helpers during text-runtime initialization; Python 3.12 and the listed import dependencies preserve the exercised surface. The main learner and vLLM environments remain separate.

~~~bash
sudo apt-get update -qq
sudo apt-get install -y --no-install-recommends portaudio19-dev
uv sync --frozen --project runtime/tau2 --python 3.12
git clone --filter=blob:none --no-checkout https://github.com/sierra-research/tau2-bench.git runtime/tau2-upstream
git -C runtime/tau2-upstream checkout --detach 5bfa7e37b36656b37dc6d022156be6563c1007f3
runtime/tau2/.venv/bin/python scripts/prepare_tau2.py --upstream runtime/tau2-upstream --output data/environments/tau2-execution-v1
~~~

Preparation reads files directly from the pinned Git revision, hashes the 8 domain files and 2 user-simulator guideline files, and reserves validation deterministically from official train. Retail becomes 59 train / 15 validation / 40 test; airline becomes 15 / 15 / 20. The loop uses retail. Official test remains reserved for final evaluation. The validation reservation establishes RL split isolation; it does not remove earlier SFT exposure to those validation tasks. Use fresh output directories when rebuilding.

## API roles and budget

configs/grpo/tau2_retail_pilot.json sets the user simulator to gpt-4.1-mini-2025-04-14 and the judge to gpt-4.1 at the domestic provider endpoint. The dated gpt-4.1-2025-04-14 endpoint returned HTTP 500 during acceptance, while the gpt-4.1 alias passed controlled positive/negative assertions. Record requested and returned model names per request; the provider alias does not establish an immutable model revision. Keep both role configurations fixed within a comparison.

The pinned retail tasks include 112 tasks whose reward basis contains DB and NL_ASSERTION, and 2 with DB alone. The adapter preserves official reward composition and checks that the judge returns every expected assertion exactly once with a boolean result. Empty, missing, duplicate, or malformed assertion scores are indeterminate. API/user-simulator failures are excluded from advantages; model action errors and the declared context limit yield failure rewards. Logs retain the termination reason and original generations.

The A800 configuration sets a shared budget of 30 CNY across validation, sampling, and repeated rounds. Both role clients use results/grpo/api-budget-20261113-v1.json. They reserve a conservative request cost before sending, use bounded output tokens with SDK retries disabled, retain reservations when usage is unknown, and block further calls if reported usage exceeds its reservation. The configured public prices are 0.4/1.6 USD per million input/output tokens for the user and 2/8 for the judge, multiplied by 7.3 CNY/USD and a conservative billing multiplier of 2. This ledger is a configured-rate budget, not a provider settlement receipt; verify account pricing before changing the rates.

Optional transient-error recovery: max_attempts defaults to 1 and is capped at 3; retry_delay_seconds defaults to 10 with exponential backoff. Only HTTP 429, 500, 502, 503, and 504 are retried. Each attempt reserves its own budget and retains unknown usage from prior failures. Numeric Retry-After delays are respected up to 60 seconds; longer or invalid delays end the request. Authentication and other permanent errors fail immediately. Provider response bodies and credentials stay out of error records.

The optional disable_thinking boolean sends the provider thinking.type=disabled parameter only when true; absent or false preserves existing request behavior. configs/grpo/tau2_retail_validation_deepseek.json selects deepseek-flash at https://api.deepseek.com for both user and judge, with DEEPSEEK_API_KEY supplied in the process environment. It uses the published peak cache-miss prices of 0.3/1.2 USD per million input/output tokens, multiplied by 7.3 and 2 for conservative budgeting, and retains the existing shared 30 CNY ledger. The model name is a provider alias. Verify provider compatibility and controlled judge assertions before public evaluation. Compare SFT and GRPO on the same 15 validation tasks with both role configurations fixed; keep provider failures separate from model failures. Scores obtained with a different simulator or judge are separate experiments. Official pricing: https://api-docs.deepseek.com/quick_start/pricing/.

SHUBIAOBIAO_API_KEY supplies authentication through the process environment. Keep its value out of configuration, manifests, logs, and Git. Before moving the existing budget to the server, call freeze_for_transfer from pa_rl.runtime.api_budget on the local ledger. Copy that exact ledger to the remote configured path and verify its SHA-256; retain the local handoff marker so the two hosts cannot spend independent copies of the budget. A stale RUNNING or budget lock after a hard process termination requires checking its owner before recovery.

## Sampling and update protocol

The A800 configuration samples 8 tasks per round, 4 independent trajectories per task, at temperature=1 and top_p=1. It records original prompt/response token IDs, sampled logprobs, action masks, and policy_version. User and tool observations are context. The learner uses sampled response tokens directly. Public collection rejects official validation/test for training and refuses partial overlength trajectory training.

Reward is the official task reward. The evidence and routing penalties of the local fixtures are not part of it. Groups use population-standard-deviation advantages with reward_resolution=0.001 and std_floor=0.01; fault-insufficient and equal-reward groups are skipped. Failed collection outputs are marked FAILED and never passed to the learner.

configs/grpo/a800_tau2_pilot.json specifies BF16 LoRA, dropout 0, learning rate 5e-6, micro-batch 1, accumulation 4, 1 epoch, and at most 8 optimizer updates per round. The objective is the repository's token-average GRPO-family clipped surrogate with clip_low=0.2, clip_high=0.28, and kl_beta=0. Adam moments continue across rounds with adapter/settings identity checks; the learning-rate schedule restarts within each bounded round. The optional KL term references the sampling policy.

The loop checks the first update's absolute old-policy KL and clip fraction against 0.05 limits before publishing. These are gross-mismatch guards. The loop saves update/freeze/reload acceptance, merges the new adapter, requires a new policy_version, then starts the next sampling phase. Sampling and learning alternate on the same GPU.

configs/grpo/a800_tau2_loop_16k.json selects configs/grpo/a800_tau2_pilot_16k.json, configs/grpo/tau2_retail_pilot_16k.json, configs/grpo/tau2_retail_validation_16k.json, and configs/inference/a800_grpo_1gpu_16k.json. They match sampler and learner context at 16384, preserve the task selection and reward protocol, and continue the same 30 CNY ledger.

The bounded retry configuration uses configs/grpo/a800_tau2_loop_16k_retry.json, configs/grpo/tau2_retail_pilot_16k_retry.json, and configs/grpo/tau2_retail_validation_16k_retry.json: serial collection, max_attempts=3, and retry_delay_seconds=10. It starts from the accepted SFT baseline.

## Launch and recovery

Run from the repository root after the SFT completion and evaluation gates pass. Use a fresh loop root for a new experiment. The A800 configuration executes 2 rounds, plus paired evaluations on the 15 reserved validation tasks before and after updates. These API calls share the 30 CNY budget. Model quality is measured through official task outcomes, not the training loss alone.

~~~bash
export HF_HOME=/root/autodl-tmp/hf
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
.venv/bin/python scripts/run_grpo_loop.py --config configs/grpo/a800_tau2_loop_16k_retry.json --initial-export runs/export/router-sft-full-no-test-overlap-v1 --output runs/grpo/a800-tau2-retry-pilot-v1
~~~

The loop records immutable input-file hashes, each attempt's logs, collection summaries, updates, exports, and state.json. Rerunning the same command after a handled failure keeps completed rounds and creates a fresh attempt directory. Existing GPU processes and simultaneous loop/budget writers block startup. Changed configuration or policy identity requires a new declared experiment. GPU failure, budget exhaustion, or a failed publication leaves the last committed policy as the current policy.

## Paired validation and offline replay

Run the planner from the project root. It checks validation membership and writes a fresh plan without creating model clients. Change the output path on reruns.

~~~powershell
uv run --no-sync python -m pa_rl.runtime.tau2_repeat --config configs/grpo/tau2_retail_validation_deepseek.json --output results/evaluation/pro6000-repeat-plan-20261211-v1
uv run --no-sync pytest -q tests/test_tau2_repeat.py tests/test_tau2_collection.py tests/test_grpo_training.py
~~~

The schedule alternates policy order across seeds 101 through 105. Each policy runs all 15 reserved tasks once per seed. The planner reads the split and task count from the configuration. The seed schedule overrides its single seed. For offline verification, add `--replay` with the completed run directory and use a fresh output directory. Replay verifies task and seed identities, policy versions, manifest conditions, episode hashes and counts. It regenerates `comparison.json` and per-seed `diagnostics.json` from raw traces. Scripted inputs carry `scripted_acceptance_only` in their configuration. A failed collection or missing leg blocks replay. An invalid attempt within a leg is recorded separately. Both policies must have all 5 valid attempts for a task to enter the common reliability denominator.

Metered execution is a separate mode. Use the isolated runtime with `--execute`, `--sft-router` and `--grpo-router` pointing to distinct frozen router specifications. Both services must be available. Set the shared ledger path and authorized cumulative cap in the run configuration before execution. Use the same user, judge, sampler settings and tool environment for both policies. The target experiment uses temperature 1, top-p 1, context 16384, response cap 512 and disabled thinking. Count unresolved API reservations separately. The provider cost excludes GPU charges. Exact repeated calls and attempted writes flag cases for review. These counts cannot establish a permission violation.

For the coverage ablation use [the learner profile](../../../../configs/grpo/pro6000_tau2_full_pass.json) and a matching control with `cover_all_turns` set to `false`. Hold the initial export, frozen rollout file and optimizer state fixed. With `true`, one epoch uses at most 8 updates and distributes all microbatches evenly across them. Compare `coverage` in the training result, step metrics and validation performance. Match additional controls by tokens or compute before attributing differences to the objective.

For a success-only control, set `objective` to `success_sft`, `kl_beta` to `0` and `cover_all_turns` to `true` in a copy of the same profile. The learner checks the entire frozen training input before selecting binary reward 1 episodes. It optimizes masked action cross-entropy without advantage weighting or clipping. Read the input counts and `selected_successes`, `selected_turns` and `selected_tokens` in the run manifest. Compare coverage against the selected subset. The default `grpo` objective retains its optimizer contract. Use a fresh optimizer for the control.

Use `first_difference` to locate the first mismatch in the recorded prompt and response token IDs of each valid pair. `first_difference_in_outcome_flips` restricts the same counts to pairs with opposite results. Records without prompt IDs are `unavailable`. Equal seeds can produce different simulated user messages. Keep the full paired denominator when reporting performance.

Use `--extra-per-failure 2` on the training collector for at most 2 additional attempts per task. After the initial group, only groups with all attempts valid and all rewards zero receive another sample. A success, invalid attempt or the cap stops that group. Recompute advantages on all valid attempts in the final group. Preserve the sampling cap across rounds to keep the seed stride fixed. Add `--extend-from` to reuse a complete all-valid initial rollout at matching settings and policy version. Verify the input hashes, seeds and task membership before spending. The extended summary counts replayed attempts and new attempts together, with incremental provider cost and separate `resampling` counts. Its success fraction is conditional on the sampling rule.

For a shared opening diagnostic set `share_opening` to `true` in the repeated validation configuration. The first policy saves the first simulator response per task and seed. The second policy reuses a copy only when the simulator model, messages and tool schemas match. Later calls remain live. The comparison rejects a valid pair with a different or unrecorded first tokenized prompt. Leave the option absent for independent simulations. The first policy pays for the shared call, so compare costs after accounting for shared work.

## Acceptance commands

~~~bash
runtime/tau2/.venv/bin/python tools/verify_docs.py
PA_RL_TAU2_SOURCE=data/environments/tau2-execution-v1 runtime/tau2/.venv/bin/python -m pytest -q tests/test_tau2_official.py tests/test_tau2_collection.py tests/test_api_budget.py tests/test_grpo_loop.py
uv run --frozen --extra sft --extra llm pytest -q tests/test_grpo_training.py
~~~

Windows uses runtime/tau2/.venv/Scripts/python.exe and a process-level PA_RL_TAU2_SOURCE environment variable. The official-tool acceptance uses published training tasks with explicitly scripted actor/user/judge callbacks. Provider acceptance tests user generation and controlled judge decisions separately. Full-model GPU runs are reported in [RESULTS.md](../../../../docs/RESULTS.md).
