[English](GPU_COMPARISON.md) | [Chinese](GPU_COMPARISON.zh-CN.md)

# H20, H800, H100, and H200 for this project

This note puts the H800 next to the H20, H100, and H200 and spells out what each spec difference means for our four workloads: LoRA SFT and GRPO updates on the 2B Router, vLLM rollout sampling, local serving of the 27B Worker, and multi-GPU communication. The A800, which ran the full-data SFT, is the baseline in the tables. All hardware specs are published figures with sources listed below, and what they imply for the Hopper cards is an estimate. Measured numbers for the A800 and RTX PRO 6000 are in [PERFORMANCE.md](PERFORMANCE.md).

## Specifications

The figures below are per-GPU specs for the SXM modules. Tensor Core rates are dense; NVIDIA's product sheets usually headline sparse numbers, which are simply double the dense rate.

| Item | A800 SXM4 (reference) | H20 | H800 SXM | H100 SXM | H200 SXM |
| --- | --- | --- | --- | --- | --- |
| Architecture | Ampere | Hopper | Hopper | Hopper | Hopper |
| Memory | 80 GB HBM2e | 96 GB HBM3 | 80 GB HBM3 | 80 GB HBM3 | 141 GB HBM3e |
| Memory bandwidth | 2.0 TB/s | 4.0 TB/s | 3.35 TB/s | 3.35 TB/s | 4.8 TB/s |
| BF16 Tensor Core, dense | 312 TFLOPS | 148 TFLOPS | 989 TFLOPS | 989 TFLOPS | 989 TFLOPS |
| FP8 Tensor Core, dense | Not supported | 296 TFLOPS | 1,979 TFLOPS | 1,979 TFLOPS | 1,979 TFLOPS |
| NVLink per GPU | 400 GB/s | 900 GB/s | 400 GB/s | 900 GB/s | 900 GB/s |

Sources and caveats worth keeping in mind:

- H100 and H200 numbers come directly from NVIDIA's [H100](https://www.nvidia.com/en-us/data-center/h100/) and [H200](https://www.nvidia.com/en-us/data-center/h200/) pages (NVIDIA flags the H200 specs as preliminary).
- NVIDIA does not publish a dedicated H800 SXM sheet. In describing its H800 cluster, DeepSeek notes that the H800 shares the H100's Hopper silicon while trimming FP64 and cutting NVLink from 900 GB/s down to 400 GB/s; in its communication benchmarks, a nominal 200 GB/s link delivered roughly 160 GB/s ([arXiv 2505.09343](https://arxiv.org/abs/2505.09343), Sections 4.1 and 4.3). We therefore carry over H100 SXM Tensor Core and memory numbers for the H800.
- Watch out for the PCIe H800, which is a completely different beast: 80 GB HBM2e at 2 TB/s and 1,513 TFLOPS BF16 with sparsity ([Lenovo Press](https://lenovopress.lenovo.com/lp1814-thinksystem-nvidia-h800-pcie-gen5-gpu)). Its memory bandwidth is closer to an A800 than an H100, so always verify which variant sits in the machine before applying these notes.
- NVIDIA publishes no H20 spec sheet either; the figures above agree across public reports such as [TweakTown](https://www.tweaktown.com/news/95224/nvidia-tweaked-h20-ai-gpu-enters-mass-production-in-q2-2024-destined-for-china/index.html) and should be read as reported values.
- The A800 is essentially an A100 with NVLink dialed down from 600 GB/s to 400 GB/s ([Lenovo Press](https://lenovopress.lenovo.com/lp1813-thinksystem-nvidia-a800-80gb-pcie-gen4-gpu)); its other numbers come from the [A100 80GB SXM](https://www.nvidia.com/en-us/data-center/a100/) page (624 TFLOPS BF16 with sparsity, 2,039 GB/s).

Both the H800 and H20 also trim FP64 throughput, which does not touch us at all since we train and serve strictly in BF16 and FP32.

## Ratios against the measured A800

| Item | H20 | H800 | H100 | H200 |
| --- | --- | --- | --- | --- |
| BF16 dense compute | 0.47× | 3.2× | 3.2× | 3.2× |
| Memory bandwidth | 2.0× | 1.6× | 1.6× | 2.4× |
| Memory capacity | 1.2× | 1.0× | 1.0× | 1.8× |
| NVLink bandwidth | 2.25× | 1.0× | 2.25× | 2.25× |

Treat these ratios as upper ceilings, not guaranteed speedups—kernels, sequence lengths, and fixed overheads decide how much of the theoretical peak a real job actually converts into wall-clock gains.

## Workloads in this project

| Workload | Limiting resource | Measured basis |
| --- | --- | --- |
| Router LoRA SFT and GRPO updates | BF16 compute | One A800: 5,989–6,339 input tokens/s, peak 11.9–19.1 GB |
| Router rollout sampling | Prefill compute for long contexts, memory bandwidth for decode, fixed overhead at low concurrency | One A800: 2.26–12.69 requests/s at concurrency 1–8 |
| Local Worker serving | Memory capacity | Not measured; the Worker runs via an API by default |
| Multi-GPU LoRA SFT | Per-GPU compute; gradient synchronization is tiny | Two RTX PRO 6000 GPUs over NCCL; two CPU processes match one exactly |
| Sharded training and weight publishing | NVLink bandwidth | Not measured |

Full A800 numbers live in [PERFORMANCE.md](PERFORMANCE.md).

### Router SFT and GRPO updates

The Router totals 2,230,060,864 parameters, of which LoRA trains 16,819,200 ([run manifest](../evidence/sft/a800-full-v1/run_manifest.json)). On one A800, full-data SFT finished 1,787 updates in 18,563 s at 5,989 input tokens/s and peaked at 18.5 GB. Because windows stretch up to 8,192 tokens with gradient checkpointing enabled, update speed should stay solidly BF16 compute-bound.

- H800, H100, and H200 share the exact same BF16 ceiling (3.2× the A800), so they should train the Router at roughly the same pace. When peak memory sits under 20 GB, the H200's extra capacity and memory bandwidth barely move the needle.
- The H20 carries less than half the A800's BF16 peak and roughly 15% of the H800's, putting it far behind the other three for training—its wider memory bandwidth cannot rescue a compute-bound backward pass.
- Every card has plenty of VRAM headroom. If profiling shows the GPU underutilized, bump micro_batch_size up and drop gradient_accumulation_steps proportionally so the global batch stays fixed, just as our SFT profiles already do across GPU counts.

### Rollout sampling with vLLM

Every Router turn ingests a long prompt—conversation history, tool schemas, and tool outputs—and emits a short reply (our SFT exports averaged 44–45 completion tokens on validation prefixes). Prefix caching saves us from recomputing shared history, yet every fresh tool observation still demands a prefill pass. Prefill is compute-bound, giving the H800, H100, and H200 a 6.7× edge over the H20. Once enough sequences batch together, decode turns bandwidth-bound, where the H200 (4.8 TB/s) and H20 (4.0 TB/s) pull ahead of the H800 and H100 (3.35 TB/s). At low concurrency, fixed per-step overhead dominates anyway: at concurrency 1, our A800 produced roughly 174 tokens/s on the base model even though its memory bandwidth could theoretically push around 450 decode steps/s over at most 4.46 GB of BF16 weights (since the vLLM profile loads only the language model, the served weights are smaller than the full 2,230,060,864 parameters).

Because agent turns lean heavily on prefill, the H800 should still beat the H20 on our rollouts despite lower memory bandwidth, while the H200 should take the lead at high concurrency. Rollout replicas run at TP=1, so NVLink stays idle. And since the A800 numbers used the exact same vLLM profile on an 80 GB card, those memory settings carry straight over to the H800.

### Worker serving

Our configured Worker is Qwen3.8-27B, whose BF16 weights take roughly 54 GB—so VRAM capacity decides where it fits. By default we call the Worker via an external API; local serving only comes up in the split-pool layout.

| GPU | Memory | Placement for a 27B BF16 Worker |
| --- | --- | --- |
| H800, H100 | 80 GB | Fits on one GPU with roughly 18 GB left at 0.90 utilization; our split profile uses TP=2 across two GPUs to leave comfortable room for long contexts and concurrency |
| H20 | 96 GB | Fits on one GPU with roughly 32 GB left at 0.90 utilization |
| H200 | 141 GB | Fits easily on one GPU with roughly 73 GB left at 0.90 utilization—freeing up an entire GPU in the split profile |

With TP=2, the two GPUs exchange activations on every layer. At our batch sizes those transfers are tiny and latency-bound, so the H800's NVLink cap is unlikely to hold it back, although this was not measured.

### Multi-GPU communication

NVLink is the one place where the H800 trails the H100 and H200: 400 GB/s per GPU instead of 900 GB/s. Whether that actually hurts comes down to what we push across the link:

- Our active multi-GPU path—DDP LoRA SFT—syncs only the 16,819,200 trainable parameters once per update, at most 67 MB of FP32 gradients. At roughly 160 GB/s achievable on H800, that transfer takes about a millisecond next to roughly 10 s per update on A800, so NVLink bandwidth is a complete non-factor here.
- Rollout replicas run independently at TP=1 and never talk to each other.
- FSDP2, which the RL resource profiles sketch out for the learner, all-gathers 4.46 GB of BF16 base weights on every forward pass and again on the backward pass—the exact kind of traffic that feels the H800's NVLink ceiling. Since a 2B model fits comfortably inside one 80 GB card, replicating it DDP-style avoids that traffic altogether, which makes DDP the better fit for the Router.
- Publishing refreshed weights to rollout replicas moves at most 4.46 GB in BF16. Today we export to disk and restart vLLM, which dwarfs the raw wire transfer time anyway.

Keep in mind that resource preflight checks nvidia-smi topo -m only for direct NV links—not bandwidth—so an H800 node clears the exact same static check as an H100 node. Always record actual NCCL bandwidth separately.

### Kernels and numerics

All four Hopper cards share compute capability 9.0 and dispatch the same kernels, so results on one Hopper card should transfer to the others aside from raw speed. Moving from the A800 (compute capability 8.0) to a Hopper card swaps out the kernels chosen by PyTorch, FLA's Triton code, and vLLM, so the numerical checks (learner/sampler logprob alignment, the float32 export probe, and resume variance) should be repeated on the new card. Hopper also supports FP8, which the A800 lacks; this project trains and serves in BF16.

## Conclusion for H800

- For our workloads, an H800 acts essentially like an H100: Router training and rollouts should hit H100 speeds, and the 400 GB/s NVLink ceiling only shows up if we shard learner weights with FSDP2 or push the Worker to wider tensor parallelism.
- The H800 is a much better fit than the H20, bringing roughly 6.7× the BF16 compute for SFT, GRPO updates, and rollout prefill. The H20 only wins on VRAM capacity and decode bandwidth, which mainly help if you want to squeeze the 27B Worker onto a single card.
- Compared with the H200, the H800 trades away memory capacity (80 vs 141 GB) and bandwidth (3.35 vs 4.8 TB/s)—assets that help Worker serving and high-concurrency rollouts, not Router training.
- Stick with our current layouts: alternate training, export, and serving on one GPU; scale the Router with TP=1 replicas; run multi-GPU LoRA SFT with DDP; and keep the Worker behind an API or on TP=2 in the split profile.
