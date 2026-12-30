[English](PERFORMANCE.md) | [Chinese](PERFORMANCE.zh-CN.md)

# Inference and training efficiency

## Execution structure

Inference runs on vLLM 0.33.0 inside its own isolated environment, while our Agent client layers AsyncOpenAI over a bounded concurrent task scheduler. Every episode keeps its own SQLite snapshot and runs all state reads and writes on one worker thread, handing model requests off to a shared event loop. That way, while one episode is waiting on token generation, other episodes keep generating or executing tools—without ever breaking sequential tool dependencies inside a single task.

Our vLLM profile turns on prefix caching, chunked prefill, and async scheduling. Multiple TP=1 replicas serve independent episodes in parallel, whereas a TP group spans multiple GPUs for a single larger model instance. The client pins each session to one replica and records queue wait, request duration, and raw tokens ([vLLM serving configuration](https://docs.vllm.ai/en/latest/cli/serve/)).

SFT runs on PyTorch 2.15.0, Transformers 5.22.2, and PEFT 0.21.2, advancing on explicit optimizer steps with DataLoader prefetching and pinned CUDA transfers feeding the GPU. Under DDP, ranks synchronize gradients only at accumulation boundaries. On a single GPU, training and inference run in separate phases so they never fight over VRAM. Each GRPO round samples from one frozen exported policy, and the next round samples from the newly published one.

## Verified data-side optimization

Holding the same 1,500 public training conversations, official tokenizer, 8K length cap, and exact assistant targets fixed, packing multiple assistant turns within the same user turn cuts out nearly half of the redundant prefix tokens:

| Metric | Per-assistant windows | Grouped user-turn windows |
| --- | --- | --- |
| Training windows | 9,327 | 5,336 |
| Assistant targets | 9,327 | 9,327 |
| Supervised tokens | 834,272 | 834,272 |
| Input tokens | 47,953,274 | 27,315,268 |
| Input-token reduction | Baseline | 43.04% |

Before packing, we verify every target's historical prefix so its causal context, supervised tokens, and EOS marker stay untouched. With fixed weights and dropout disabled, tests confirm identical loss and gradients between the two layouts. Because optimizer step count and stochastic dropout still shift full training trajectories, comparisons always log window mode, update count, and supervised-token budget together.

Storage and padding shrink dramatically too: the original per-assistant JSONL files add up to 594,352,489 bytes across both splits, whereas the packed binary token/mask files take 148,771,140 bytes (excluding index and tokenizer files) and stream on demand through memory maps. At batch=2 and seed=42, random batching wastes 5,169,306 tokens on padding, while 128-sized length buckets slash that down to 160,304. These numbers come from data audits, not GPU timing.

Along the way, we also enabled vocab-head projection strictly on supervised tokens, effective-token accumulation, BF16, gradient checkpointing, SDPA, CUDA fused AdamW, pinned-memory transfers, and DataLoader prefetching. On Linux, the kernels extra pins FLA 0.6.0, and the host check runs a live Gated Delta Rule backward probe.

## Single-device and distributed consistency

All four 1/2/4/8-GPU SFT profiles preserve the exact same 16 windows per optimizer step—micro-batch 2 per GPU paired with accumulation counts of 8/4/2/1. To cancel out DDP's built-in gradient averaging, each rank multiplies its local loss sum by world size and divides by the globally reduced supervised-token count, synchronizing only on the last micro-batch ([PyTorch DDP](https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html)).

Local acceptance puts two real Gloo processes up against a single-process run using a tiny Qwen3.5 model and public examples. Both process the exact same 142 supervised tokens across two updates and finish with a maximum adapter difference of 0 and reload difference of 0. The next section reports full-model runs over NCCL.

## RTX PRO 6000 measurements on 2026-12-11

We ran Qwen3.5-2B BF16 LoRA SFT on one and two RTX PRO 6000 Blackwell Server Edition GPUs. Both runs used 16 windows per optimizer step. The 2-GPU run used NCCL across the host's SYS topology. Both runs updated 372 LoRA tensors, preserved frozen parameters, and reloaded with zero difference. See the [host record](../evidence/sft/pro6000-host.json), [single-GPU result](../evidence/sft/pro6000-ddp-1gpu-20261211-v1/result.json), and [two-GPU result](../evidence/sft/pro6000-ddp-2gpu-20261211-v1/result.json).

| GPUs | Updates | Input tokens | Supervised tokens | Train time (s) | Input tokens/s | Peak allocated (GiB) | Validation CE |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 8 | 639,392 | 20,946 | 149.22 | 4,285 | 10.10 | 0.23436 → 0.21860 |
| 2 | 8 | 698,798 | 22,139 | 42.96 | 16,268 | 10.55 | 0.23436 → 0.21932 |

The runs processed different token counts and used different accumulation schedules. The rates describe these runs. A scaling comparison requires identical windows and supervised tokens at each update.

We also served the same clean-base SFT export with vLLM 0.33.0. Each case used 32 validation prompts, a 128-token generation cap, and a warmup. All requests completed in the [single-replica run](../evidence/inference/pro6000-20261211-v1/sft_1gpu_throughput.json) and [dual-replica run](../evidence/inference/pro6000-20261211-v1/sft_2replicas_throughput.json).

| Concurrency | Single replica requests/s | Two replicas requests/s | Single replica p95 (s) | Two replicas p95 (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4.08 | 4.59 | 0.547 | 0.346 |
| 4 | 12.01 | 14.27 | 0.575 | 0.383 |
| 8 | 17.73 | 20.05 | 0.732 | 0.507 |
| 16 | 22.80 | 23.46 | 0.906 | 0.863 |

These measurements cover single-generation requests against a warmed server. The TP=2 run stopped during engine initialization and has no throughput result.

Sampler/learner alignment used 64 prompts per frozen policy. The mean absolute logprob gap against the BF16 learner was 0.00928 for SFT and 0.00952 after GRPO, with k3 KL of 0.000335 and 0.000368 respectively. The requests produced 2,777 and 2,685 response tokens. See the [alignment records](../evidence/evaluation/pro6000-tau2-retail-20261211-v2/grpo.json).

## Single-A800 measurements

We measured full-model SFT on one NVIDIA A800-SXM4-80GB across three dataset sizes: configs/sft/h800_1gpu.json (1,500 conversations), configs/sft/a800_1gpu_5k.json (5,000 conversations), and configs/sft/a800_1gpu_full.json (13,390 conversations). (The first run logged the single-GPU profile under its old filename, configs/sft/h20_1gpu.json; renaming it to h800_1gpu.json did not alter its contents.) Every run shares the same 150-conversation validation pool, BF16 LoRA r=16, micro-batch 2, and accumulation 8. Note that the earlier two runs evaluated 32 validation windows while the full-data run evaluated 256, so validation CE should only be compared across matching window sets. Run artifacts live in evidence/sft/a800-public-v1, evidence/sft/a800-5k-v2, and [the full-data record](../evidence/sft/a800-full-v1/result.json), alongside the host check in evidence/sft/a800-host.json.

| Run | Updates | Input tokens | Supervised tokens | Train wall time | Input tokens/s | Peak allocated | Validation CE before → after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1,500 conversations | 334 | 27,315,268 | 834,272 | 4,309 s | 6,339 | 11.9 GB | 0.2336 → 0.1708 |
| 5,000 conversations | 1,099 | 89,812,070 | 2,736,999 | 14,218 s | 6,317 | 19.1 GB | 0.2336 → 0.1542 |
| 13,390 conversations | 1,787 | 111,181,006 | 4,168,502 | 18,563 s | 5,989 | 18.5 GB | 0.3183 → 0.1837 |

In every run, all 372 adapter tensors updated, frozen base weights stayed completely unchanged, and reloading a checkpoint matched logits with zero difference. Float32 merged exports also passed the merged-vs.-unmerged probe around 1e-5 under IEEE FP32 math (evidence/export).

For serving throughput, vLLM loaded each export in BF16 and ran 32 public validation prefixes with a 128-token generation cap at temperature 1 (evidence/inference/a800-*-throughput.json), completing every request without error:

| Policy | Requests/s at concurrency 1 / 4 / 8 | p50 latency at 1 / 4 / 8 | Mean completion tokens |
| --- | --- | --- | --- |
| Base | 2.26 / 7.22 / 10.44 | 0.48 / 0.56 / 0.68 s | 77 |
| SFT, 1,500 conversations | 3.20 / 8.99 / 12.65 | 0.28 / 0.36 / 0.46 s | 45 |
| SFT, 5,000 conversations | 3.16 / 9.91 / 12.69 | 0.28 / 0.33 / 0.47 s | 44 |

Look at the last column before reading too much into the throughput jump: SFT writes much shorter replies (44–45 tokens vs. 77), which explains most of the higher request rate, so raw completion tokens/s should not be compared blindly across policies.

To check sampler/learner numerical alignment, we drew 64 temperature-1 samples per export (evidence/inference/a800-align-*.json) and compared vLLM's raw logprobs against Transformers recomputation on those exact sampled tokens—with the learner row running the BF16 base plus unmerged adapter under BF16 autocast, matching SFT exactly:

| Export | Response tokens | Comparison | Mean signed gap | Mean absolute gap | p99 absolute gap | Ratios outside 1±0.2 | k3 KL |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5,000 conversations | 2,565 | Learner vs sampler | −0.0008 | 0.0108 | 0.126 | 0.27% | 4.6e-4 |
| 5,000 conversations | 2,565 | FP32 reference vs sampler | −0.0010 | 0.0088 | 0.097 | 0 | 2.3e-4 |
| 1,500 conversations | 2,770 | Learner vs sampler | −0.0010 | 0.0129 | 0.130 | 0.14% | 5.2e-4 |
| 1,500 conversations | 2,770 | FP32 reference vs sampler | −0.0009 | 0.0098 | 0.091 | 0 | 2.4e-4 |

Because the BF16 learner and the BF16 sampler sit roughly the same distance from the IEEE FP32 reference—and their mean signed gaps hover right around zero—the mismatch looks like ordinary BF16 rounding noise rather than systematic drift. This check covers one frozen policy per export on short single-turn validation replies that all ended with EOS. The RTX PRO 6000 section above repeats it after GRPO. Multi-turn agent trajectories were not measured.

## Measurement definitions

To keep reports comparable across runs, inference logs requests/s, completion tokens/s, queue wait, p50/p95 latency, and failure rate; Agent runs log all-attempt success, completed-episode throughput, tool wait time, and spend; and SFT logs training-interval input/supervised tokens/s, padding ratio, peak memory, updates, and validation loss. GPU hours multiply actual GPU count by runtime, with model downloads and initialization reported separately.

The CPU records are in evidence/optimization/userturn-equivalence.json, userturn-cache-audit.json, evidence/sft/cpu-userturn-v1, and cpu-ddp-v1. To rerun serving and training on a GPU host, follow the [SFT workflow](../.agents/skills/run-personal-agent-rl/references/sft-h800.md) and [vLLM workflow](../.agents/skills/run-personal-agent-rl/references/vllm.md).
