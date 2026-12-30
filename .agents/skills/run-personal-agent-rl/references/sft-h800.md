[English](sft-h800.md) | [Chinese](sft-h800.zh-CN.md)

# Public-data SFT on H800

Training uses pinned Qwen3.5-2B, its official tokenizer/template, language-layer LoRA, and PyTorch + Transformers + PEFT. Single-device and torchrun DDP share the training function. Online RL on the public environment is in the [GRPO workflow](grpo-tau2.md).

## Data preparation

Run from the repository root. The version directories below already exist in the development workspace; use new output names when rebuilding.

~~~powershell
uv sync --frozen --extra sft --extra llm
uv run --frozen --extra sft python scripts/prepare_sft.py --config configs/data/sft_public.json --output data/processed/public-sft-v2
uv run --frozen --extra sft python scripts/tokenize_sft.py --config configs/sft/h800_1gpu.json --input data/processed/public-sft-v2 --output data/tokenized/qwen35-userturn-v1
uv run --frozen --extra sft python scripts/cache_sft.py --dataset data/tokenized/qwen35-userturn-v1 --output data/cached/qwen35-userturn-v1
~~~

configs/data/sft_public.json specifies raw files and revisions; source manifests are one level above raw. See [data preparation](data-preparation.md). For a cached official tokenizer, pass --tokenizer-path data/tokenizers/qwen3.5-2b-15852e8.

Conversion checks raw hashes, schemas, call-response pairing, and task groups. ToolACE arguments use a literal-only parser and stable tool aliases. Artifacts retain source rows, rejection reasons, near-duplicate groups, and hashes.

sample_mode=user_turn first constructs assistant targets, then groups outputs following the same user message. Every complete token prefix is checked before grouping. Observations/template prefixes use labels=-100; assistant outputs and EOS are supervised. Overlength targets are recorded separately. The memory-mapped cache uses uint32 tokens, uint8 masks, and indices.

| Current artifact | Train | Validation |
| --- | --- | --- |
| public-sft-v2 source conversations | 13,390 | 1,488 |
| Initial selected conversations | 1,500 | 150 |
| userturn-v1 windows | 5,336 | 496 |
| Retained assistant targets | 9,327 | 832 |
| Supervised tokens | 834,272 | 77,945 |
| Input tokens | 27,315,268 | 2,438,960 |
| Targets exceeding 8,192 tokens | 213 | 30 |

Training-window median is 5,068.5 and p95 is 7,699.5. Token/mask binaries across both splits total 148,771,140 bytes; indices/tokenizer are additional. The τ²-bench overlap audit in [data preparation](data-preparation.md) lists the conversations to exclude before a combined public-environment experiment.

The per-assistant baseline stays at data/tokenized/qwen35-sft-v1. The following audit checked context prefixes, masks, source groups, and supervised tokens for every retained target:

~~~powershell
uv run --frozen --extra sft python scripts/audit_sft_windows.py --baseline data/tokenized/qwen35-sft-v1 --optimized data/tokenized/qwen35-userturn-v1 --output results/optimization/userturn-equivalence.json
~~~

## CPU acceptance

~~~powershell
uv run --frozen --extra sft --extra llm pytest -q
uv run --frozen --extra sft python scripts/validate_sft_cpu.py --config configs/sft/h800_1gpu.json --dataset data/cached/qwen35-userturn-v1 --output results/sft/cpu-userturn-v1
uv run --frozen --extra sft python scripts/validate_sft_distributed.py --acceptance-root results/sft/cpu-userturn-v1 --output results/sft/cpu-ddp-v1
~~~

CPU acceptance uses a tiny randomly initialized Qwen3.5, official tokenizer, and public examples. It completed two updates, changed 30 adapter tensors, preserved frozen parameters, and had reload difference 0. Two-process Gloo and single-process training use equal global batches/supervised tokens and have adapter maximum difference 0. Gradient tests also cover unequal target lengths across ranks and multiple accumulation steps. The acceptance fixture manifest names its own tiny base model, so the runner applies the same model-identity check as a full run. Regenerate an acceptance root created before this check under a fresh output name before running the distributed comparison.

## Single H800

Transfer code, the main uv.lock, and the complete data/cached/qwen35-userturn-v1 directory to a Linux GPU host. Download full model weights at the pinned revision. Release inference-service memory during single-device training. The SFT profiles contain no hardware fields, so the a800_* profiles also run unchanged on H800; the single-A800 runs peaked at 11.9–19.1 GB, well within 80 GB. See the [GPU comparison](../../../../docs/GPU_COMPARISON.md) for the expected differences.

~~~bash
uv sync --frozen --extra sft --extra llm --extra kernels
export CUDA_VISIBLE_DEVICES=0
uv run --frozen --extra sft --extra kernels python scripts/check_sft_host.py --require-fla --output results/sft/h800-host.json
uv run --frozen --extra sft --extra kernels python scripts/train_sft.py --config configs/sft/h800_1gpu.json --dataset data/cached/qwen35-userturn-v1 --output runs/sft/h800-smoke --max-steps 2
~~~

Pinned packages are PyTorch 2.15.0, Transformers 5.22.2, PEFT 0.21.2, and Accelerate 1.15.0. The Linux kernels extra pins flash-linear-attention 0.6.0. Host acceptance executes BF16 matrix backward and Gated Delta Rule backward. The driver must support the installed wheel's CUDA runtime. Validate FLA compilation, numerics, and full-model updates on H800. [FLA upstream](https://github.com/fla-org/flash-linear-attention)

Check finite loss, gradients, changed/frozen parameters, reload difference, and peak memory in smoke/result.json before a full epoch:

~~~bash
uv run --frozen --extra sft --extra kernels python scripts/train_sft.py --config configs/sft/h800_1gpu.json --dataset data/cached/qwen35-userturn-v1 --output runs/sft/h800-public-v1
~~~

Defaults are BF16, micro-batch 2, accumulation 8, LoRA rank 16, checkpointing, and SDPA. DataLoader uses 2 workers, prefetch, pinned memory, and length buckets. Normalize loss by accumulation-group supervised tokens and project supervised positions. When adjusting micro-batch size, adjust accumulation and record global batches and total supervised tokens.

## Full-data A800 control after overlap removal

configs/sft/a800_1gpu_full_no_test_overlap.json applies the write_same_target exclusion level to the official benchmark test split. The pinned audit identifies 119 conversations across both SFT splits; 118 occur in the training split, leaving 13,272 training conversations. The validation selection and optimization settings match the full-data baseline. Initialize this control from the pinned base model; an adapter already trained on the excluded conversations retains their influence.

The exercised A800 model cache is /root/autodl-tmp/hf. Set HF_HOME explicitly for non-login SSH launches. The host environment uses Python 3.12; synchronize it with `uv sync --frozen --python .venv/bin/python --extra sft --extra llm --extra kernels` to retain that interpreter and the selected kernel dependencies.

~~~bash
export HF_HOME=/root/autodl-tmp/hf
CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/tokenize_sft.py --config configs/sft/a800_1gpu_full_no_test_overlap.json --input data/processed/public-sft-v2 --output data/tokenized/qwen35-userturn-full-no-test-overlap-v1 --tokenizer-path data/tokenizers/qwen3.5-2b-15852e8
CUDA_VISIBLE_DEVICES= .venv/bin/python scripts/cache_sft.py --dataset data/tokenized/qwen35-userturn-full-no-test-overlap-v1 --output data/cached/qwen35-userturn-full-no-test-overlap-v1
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/train_sft.py --config configs/sft/a800_1gpu_full_no_test_overlap.json --dataset data/cached/qwen35-userturn-full-no-test-overlap-v1 --output runs/sft/a800-full-no-test-overlap-v1
~~~

Use fresh output names for subsequent attempts. Record the exclusion report hash, excluded conversation count, token/cache manifests, and source commit. On a single GPU, finish the baseline export and held-out evaluation before starting the control's trainer. Public-environment GRPO follows the environment adapter, frozen-policy sampling, and official reward checks in the data and vLLM references.

## NVLink multi-GPU SFT

Record GPU UUIDs, driver, and nvidia-smi topo -m output; follow the run skill's topology checks. DDP keeps a complete base model per GPU and synchronizes LoRA gradients at accumulation boundaries. Validate NCCL and memory on the target host.

~~~bash
CUDA_VISIBLE_DEVICES=0,1 uv run --frozen --extra sft --extra kernels torchrun --standalone --nproc-per-node=2 scripts/train_sft.py --config configs/sft/h800_2gpu.json --dataset data/cached/qwen35-userturn-v1 --output runs/sft/h800-2gpu-smoke --max-steps 2
~~~

Use h800_4gpu.json or h800_8gpu.json and the matching process count for 4/8 GPUs. Profiles retain 16 global windows: micro-batch=2 per rank and accumulation 8/4/2/1. The trainer checks process count. Tail padding aligns rank steps with zero-loss windows and records their count; current 5,336 training windows are divisible by 1/2/4/8. Compare equal-epoch wall time, GPU hours, supervised tokens/s, and per-GPU peak memory. Normalize each rank's gradients by global supervised-token counts.

## Export for vLLM

~~~bash
uv run --frozen --extra sft --extra kernels python scripts/export_sft.py --config configs/sft/h800_1gpu.json --adapter runs/sft/h800-public-v1/adapter --output runs/export/router-sft-v1 --device cuda --dtype float32
~~~

Export merges LoRA, compares pre/post-merge logits, and saves the full model, tokenizer, export_manifest.json, and client.json. Model/tokenizer hashes determine policy_version and the served alias. Inference uses a separate environment; see [vLLM workflow](vllm.md).

Float32 export runs the merge probe in IEEE FP32: it disables TF32 for cuBLAS and cuDNN and sets the Triton FP32 default to ieee, and export_manifest.json records merge_probe_float32_precision. Measured on one A800 with the 1,500-conversation adapter: the IEEE probe difference was 6.2e-6 against tolerance 1e-4; the same float32 probe with TF32 kernels measured 1.2e-3; a bfloat16 merge measured 0.18 against tolerance 0.05 and stopped the export. vLLM serves the float32 export at the profile's bfloat16 dtype, so the training/serving logprob gap is measured separately in [PERFORMANCE.md](../../../../docs/PERFORMANCE.md). Run export with `--device cuda` on a Linux host with the kernels extra; CPU export there failed without a visible GPU because FLA dispatches Triton kernels.

run_manifest.json records model/data versions, world size, global batch, and dependencies. metrics.jsonl records loss, supervised tokens, gradients, and learning rate. result.json records training throughput, padding, validation, and reload. Periodic checkpoints store the adapter, optimizer, scheduler, sampler position, and per-rank RNG state.

To continue an interrupted run, pass the same configuration, dataset, and --max-steps value with a new output directory:

~~~bash
uv run --frozen --extra sft --extra kernels python scripts/train_sft.py --config configs/sft/h800_1gpu.json --dataset data/cached/qwen35-userturn-v1 --output runs/sft/h800-public-v1-resumed --resume-from runs/sft/h800-public-v1/checkpoint-000100
~~~

The resumed metrics.jsonl starts after the checkpoint step and run_manifest.json records resumed_from. Settings that change updates must match the checkpoint; eval_steps, eval_samples, save_steps, and DataLoader worker settings may differ. CPU single-process and two-process resumes reproduce the uninterrupted adapter exactly. On one A800, a run resumed at update 2 of 4 differs from the uninterrupted adapter by at most 7.0e-5, below the 4.0e-4 difference between two identical uninterrupted runs (evidence/sft/a800-resume-smoke/comparison.json).

Set eval_steps to a positive update interval in the SFT configuration to add periodic validation_ce to metrics.jsonl. The default 0 retains initial/final validation. Every distributed rank participates. Validation uses the first eval_samples windows, which follow the seeded conversation order across both sources. configs/sft/a800_1gpu_5k.json sets eval_samples to 256 and eval_steps to 100, so each saved checkpoint has a validation_ce; the H800 profiles keep 32 windows with initial/final validation. The review's tiny CPU comparison preserves identical adapter tensors with periodic validation enabled or disabled. Exported client.json uses an absolute tokenizer path; update that path when moving the export. FAILED marks an incomplete export and blocks serving.
