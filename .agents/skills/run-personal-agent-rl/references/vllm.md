[English](vllm.md) | [Chinese](vllm.zh-CN.md)

# vLLM inference and concurrent agent execution

Run from the repository root on a Linux NVIDIA host. The main environment runs SFT and the client. The dedicated runtime runs vLLM 0.33.0 with its own lockfile: this release requires torch 2.14.0 and Transformers below 5.21.0; SFT uses torch 2.15.0 and Transformers 5.22.2. Keep both environments intact. Sources: [vLLM release metadata](https://pypi.org/project/vllm/0.33.0/), [serving API](https://docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/).

## Install and launch

~~~bash
uv sync --frozen --extra sft --extra llm --extra kernels
uv sync --project runtime/vllm --frozen
uv run --project runtime/vllm --frozen python scripts/serve_vllm.py --config configs/inference/h800_vllm_1gpu.json --manifest results/inference/base-server.json
~~~

The profile pins the Qwen3.5-2B revision, BF16, TP=1, a 16K context, prefix caching, chunked prefill, asynchronous scheduling, 16 active sequences and an 80% device-memory budget. The language-model-only flag serves text requests. Generation defaults come from vLLM; the token client explicitly controls sampling. The launch manifest records the command and GPU mapping. CPU checks exercise --dry-run, and GPU serving runs are in [PERFORMANCE.md](../../../../docs/PERFORMANCE.md).

The launcher sets CUDA_VISIBLE_DEVICES and prepends its interpreter directory to PATH. FlashInfer compiles its sampling module on first start with the runtime's ninja and nvcc, so a launch through runtime/vllm/.venv/bin/python without uv run finds those tools. On one A800, the base and the float32 SFT exports started with this profile and served 32 public validation prefixes at concurrency 1, 4 and 8 without request errors. With the FlashInfer cache removed and no ninja on the system PATH, a direct launch through the runtime interpreter rebuilt the sampling module and served requests (results/inference/a800-align-sft1500-v1-server.json).

For an exported adapter from the SFT workflow:

~~~bash
uv run --project runtime/vllm --frozen python scripts/serve_vllm.py --config configs/inference/h800_vllm_1gpu.json --model-path runs/export/router-sft-v1 --manifest results/inference/sft-server.json
~~~

The launcher reads the export's policy-specific served name and checks file hashes, inventory, policy identity, and completion for local exports supplied through either configuration or --model-path. Client commands accept --router-spec runs/export/router-sft-v1/client.json. The tokenizer path in client.json is absolute; if moved, update it. The server stays frozen throughout one collection run. Finish active requests before switching exports and start a fresh output file for the new policy.

On one H800, complete training and export first, then run inference. Release the serving process before a subsequent training phase. The GRPO loop alternates the two phases in the same way.

## Multiple GPUs

Use separate terminals for independent TP=1 replicas. Each replica loads the same export and served name:

~~~bash
uv run --project runtime/vllm --frozen python scripts/serve_vllm.py --config configs/inference/h800_vllm_1gpu.json --model-path runs/export/router-sft-v1 --gpu-ids 0 --port 8001 --manifest results/inference/replica-0.json
uv run --project runtime/vllm --frozen python scripts/serve_vllm.py --config configs/inference/h800_vllm_1gpu.json --model-path runs/export/router-sft-v1 --gpu-ids 1 --port 8002 --manifest results/inference/replica-1.json
~~~

Set router.base_urls or the exported client.json base_urls to both endpoints. A stable session hash keeps an episode on one replica. To test model parallelism, use --gpu-ids 0 1 --tensor-parallel-size 2 for one server. Verify NVLink topology and NCCL on the assigned device group. Compare TP and replicas with the same model, task list and generation budget; select the layout from measured throughput and latency.

The Worker uses its own endpoint and frozen version. configs/eval_vllm.json contains a localhost:8000 Worker example; configure the actual service before task execution. Public-conversation inference benchmarks only use the Router.

## Inference benchmark

Run the client in the main environment while the server is active:

~~~bash
uv run --frozen --extra sft --extra llm python scripts/benchmark_inference.py --config configs/eval_vllm.json --router-spec runs/export/router-sft-v1/client.json --data data/processed/public-sft-v2/validation.jsonl --requests 32 --max-tokens 128 --concurrency 1 4 8 --out results/inference/sft-throughput.json
~~~

Omit router-spec for the pinned base server. Each concurrency case warms every selected public prefix, then measures requests/s, completion tokens/s, p50/p95 latency, queue time and failures. The run performs one generation per prefix. Tool execution and end-to-end task quality are measured by the agent runner. --cold skips client warmup; restart the server separately when a fresh server-cache experiment is required. Keep base/SFT request IDs, token budgets, warmup procedure and hardware equal.

## Next-turn tool-call evaluation

Run the client in the main environment while the server is active:

~~~bash
uv run --frozen --extra sft --extra llm python scripts/eval_next_action.py --config configs/eval_vllm.json --router-spec runs/export/router-sft-v1/client.json --data data/processed/public-sft-v2/validation.jsonl --max-tokens 512 --concurrency 16 --out results/eval/next-action-sft.jsonl
~~~

Omit router-spec for the pinned base server. Each assistant turn of every held-out conversation becomes one prompt with the published history before it; generation is greedy. The reference call is rendered in the serving XML format and parsed with the same schema types as model output, so a demonstrated call is reproducible exactly. The per-turn JSONL keeps predicted and reference calls; the .summary.json file reports, per source and overall, decision accuracy, tool-turn name and exact-argument accuracy, text-turn recall, malformed output, length stops and request failures. Prompts whose history plus generation budget exceeds max_model_len are recorded as failures for every policy. The score uses publisher demonstrations as the single reference, so a valid alternative action counts as a miss; environment success is measured by the agent runner.

## Sampler and learner logprob alignment

Sample from a running export in the main environment, stop the server, then recompute the same token IDs on the freed GPU:

~~~bash
uv run --frozen --extra sft --extra llm python scripts/check_logprob_alignment.py sample --router-spec runs/export/router-sft-v1/client.json --data data/processed/public-sft-v2/validation.jsonl --requests 64 --max-tokens 256 --out results/inference/align-sft-samples.jsonl
uv run --frozen --extra sft --extra llm python scripts/check_logprob_alignment.py score --export runs/export/router-sft-v1 --samples results/inference/align-sft-samples.jsonl --out results/inference/align-sft.json
~~~

Sampling requires the token backend with temperature 1 and top_p 1, so vLLM returns raw policy logprobs for each sampled token. Scoring reads the export manifest, rejects samples from another policy_version, and evaluates three Transformers variants on identical prompt and response IDs: the served merged weights in BF16, the BF16 base with the unmerged adapter under BF16 autocast as in SFT, and the same adapter in IEEE FP32 with TF32 disabled. The report gives signed, absolute and per-sequence gaps, the fraction of importance ratios outside the PPO clip range, and a k3 KL estimate, for each variant against the sampler and against the FP32 reference. Measured A800 results are summarized in [PERFORMANCE.md](../../../../docs/PERFORMANCE.md).

## Agent evaluation and grouped rollout

The current task loader consumes the repository's local fixture format. Use an existing fixture split to verify execution infrastructure:

~~~bash
uv run --frozen --extra sft --extra llm python scripts/run_async.py --kind eval --mode router --data data/fixtures/validation --config configs/eval_vllm.json --router-spec runs/export/router-sft-v1/client.json --concurrency 8 --seeds 3 --out results/inference/agent-eval.jsonl
uv run --frozen --extra sft --extra llm python scripts/run_async.py --kind rollout --mode router --data data/fixtures/train --config configs/eval_vllm.json --router-spec runs/export/router-sft-v1/client.json --concurrency 8 --group-size 4 --out results/inference/router-rollouts.jsonl
~~~

Replace the fixture paths with an existing dataset. Official τ²-bench tasks run through the [public tau2 workflow](grpo-tau2.md).

The runner bounds concurrent episodes, preserves each SQLite snapshot on one worker thread, and sends model requests through a shared native async client. Tool calls within an episode preserve dependency order. Transport failures are written to the episode trace and included in end-to-end attempt counts. Rewards use the existing validity rules. Degenerate groups are counted and omitted from policy samples. Consumer cancellation drains outstanding requests and closes snapshots.

Token-mode calls use /v1/completions with locally rendered prompt IDs. Responses retain raw sampled token IDs, logprobs, EOS, per-turn prompts, masks, model alias, sampling settings and policy_version. Structured tool calls are derived separately for execution. On-policy export requires complete turn coverage, temperature=1 and top_p=1; truncation remains explicit in finish_reason. Server weight-version spans are checked whenever returned, and a version change aborts frozen-policy collection. Sources: [completion protocol](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/entrypoints/openai/completion/protocol.py), [tool calling](https://docs.vllm.ai/en/latest/features/tool_calling/).

Outputs include the requested JSONL, .episodes.jsonl, and .summary.json. The summary separates completed-episode metrics from success over all attempts and includes queue/inference time. Collect model/tokenizer hashes, the server launch manifest, worker revision, GPU inventory and per-process memory alongside those artifacts.

## GRPO update from frozen-policy rollouts

Stop the server after collection, then update the adapter of the policy that sampled the rollouts:

~~~bash
uv run --frozen --extra sft --extra kernels python scripts/train_grpo.py --config configs/grpo/a800_1gpu.json --rollouts results/inference/router-rollouts.jsonl --export runs/export/router-sft-v1 --output runs/grpo/router-grpo-v1
~~~

The trainer reads the export manifest, starts from the adapter recorded there, and accepts only token turns that carry that policy_version with unmodified sampling. Each turn becomes one sequence whose sampled response tokens are the action positions, and the episode's group advantage applies to all of them. The clipped surrogate is averaged over action tokens in each accumulation group; metrics.jsonl records the loss, old-policy KL estimate, mean ratio, clip fraction, entropy, and gradient norm per update. Export the resulting adapter with the SFT export command to obtain a new policy_version for the next collection. CPU tests cover the update and the advantage-sign effect on a tiny model, and [RESULTS.md](../../../../docs/RESULTS.md) reports the full-model GRPO run.
