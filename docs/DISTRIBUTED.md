[English](DISTRIBUTED.md) | [Chinese](DISTRIBUTED.zh-CN.md)

# Single-GPU and multi-GPU execution

## Shared pipeline

The pipeline is the same on every GPU count: task → Harness → raw-token adapter → SFT or GRPO → verifier and evaluation. Data splits, rewards, and success criteria do not change. SFT scales with PyTorch DDP, inference runs on vLLM with independent replicas, and tasks execute concurrently through the async client.

Full-model runs used one A800 and up to 2 RTX PRO 6000 GPUs. Their throughput and memory are in [PERFORMANCE.md](PERFORMANCE.md). Profiles for 4 and 8 GPUs pass the static checks below.

## SFT and inference

| GPUs | SFT profile | Per-GPU micro-batch | Accumulation | Global windows |
| --- | --- | --- | --- | --- |
| 1 | configs/sft/h800_1gpu.json | 2 | 8 | 16 |
| 2 | configs/sft/h800_2gpu.json | 2 | 4 | 16 |
| 4 | configs/sft/h800_4gpu.json | 2 | 2 | 16 |
| 8 | configs/sft/h800_8gpu.json | 2 | 1 | 16 |

A single GPU runs the training script directly, and torchrun sets up the process group for several GPUs. Under DDP, every GPU holds the full base model, skips synchronization during accumulation with no_sync, and synchronizes only LoRA gradients on the last micro-batch. The loss is normalized by global supervised tokens. A partial last batch is padded with zero-loss rows, so all ranks take the same number of steps and optimize the single-device objective. Numerical checks and data-side savings are in [PERFORMANCE.md](PERFORMANCE.md).

On the serving side, the vLLM launcher sets GPU indices, tensor-parallel size, ports, and the exported model identity. The 2B Router uses several TP=1 replicas, and the async client pins each episode to one replica so that prefix caches stay warm. On one GPU, the GRPO loop alternates between serving and training, and the served weights stay frozen during each collection pass.

Commands are in the [SFT workflow](../.agents/skills/run-personal-agent-rl/references/sft-h800.md) and the [vLLM workflow](../.agents/skills/run-personal-agent-rl/references/vllm.md). Inference uses runtime/vllm/uv.lock, and training uses the root uv.lock.

## Resource profiles

Each profile describes a placement that the static check can validate for one host. The GRPO loop in this repository runs on one GPU, so the FSDP2 learners below are placements only.

| File | Learner | Rollout | Worker | Schedule |
| --- | --- | --- | --- | --- |
| h800_1gpu.json | GPU 0, single device | Same GPU, TP=1 | API | Alternate sampling and updates |
| h800_2gpu.json | GPU 0–1, FSDP2 | Same pool, 2 TP=1 replicas | API | Synchronous colocation |
| h800_4gpu.json | GPU 0–3, FSDP2 | Same pool, 4 TP=1 replicas | API | Synchronous colocation |
| h800_8gpu.json | GPU 0–7, FSDP2 | Same pool, 8 TP=1 replicas | API | Synchronous colocation |
| h800_8gpu_split.json | GPU 0–3, FSDP2 | GPU 4–5, 2 TP=1 replicas | GPU 6–7, TP=2 | Synchronous separate pools |

Every profile fixes a round at 8 prompts × 4 samples = 32 sequences with micro-batch=1 per GPU, so the amount of work stays constant as GPUs are added.

## Kinds of parallelism

- **DDP** is the data-parallel path for SFT. Every GPU keeps full weights, and only trainable LoRA gradients are synchronized, at accumulation boundaries.
- **Replicas** serve independent episodes in parallel. For a 2B model, several TP=1 replicas suit this better than one sharded instance.
- **Tensor parallelism** splits one inference instance across GPUs. The split profile assigns it to a larger local Worker.
- **Async execution** overlaps model requests and tool calls from different episodes. It never overlaps sampling with training, so all rollouts in a round come from one policy version.

NVLink or PCIe carries traffic between GPUs, and placement decides memory use per GPU. An H800 SXM GPU caps NVLink at 400 GB/s, less than half of an H100, H200, or H20. [GPU_COMPARISON.md](GPU_COMPARISON.md) explains which parts of the pipeline depend on that limit.

## What the static check covers

runtime.resources validates GPU indices, pool overlaps, tensor-parallel divisibility, global batch math, schedule constraints, and a captured nvidia-smi topo -m matrix. A profile that requires NVLink must have direct NV links inside the learner pool and inside every tensor-parallel group. If the host groups its GPUs differently, adjust the device assignment or use a profile without that requirement.

The check reports configuration_valid, topology_checked, and nvlink_verified from its inputs alone. It starts no process and measures no bandwidth. Config indices are host GPU indices, so record how they map to CUDA_VISIBLE_DEVICES. Usage is in the [run skill](../.agents/skills/run-personal-agent-rl/SKILL.md).

## Checks for a new host

1. Record the GPU model, memory, driver, CUDA version, and nvidia-smi topo -m output, and confirm that the visible devices match the request.
2. Run the SFT host check, which executes a BF16 backward pass and the Gated Delta Rule kernel.
3. Run a 2-step SFT job. Check finite loss, changed adapter tensors, unchanged frozen weights, and zero reload difference.
4. Compare sampler and learner log-probabilities on one frozen export.
5. Run the serving benchmark at several concurrency levels, then compare GPU counts under identical data, supervised tokens, and global batch.

Hardware reports record throughput, wall time per update, GPU hours, peak memory, p95 latency, and task quality together, because a speedup only counts at equal quality and cost.
