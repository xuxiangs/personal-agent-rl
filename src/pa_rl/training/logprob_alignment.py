from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path

from ..eval.metrics import percentile

SAMPLE_FIELDS = (
    "policy_version",
    "prompt_token_ids",
    "response_token_ids",
    "response_logprobs",
    "finish_reason",
    "sampling",
)


async def collect_samples(spec, rows, client_factory=None):
    from ..harness.async_llm import AsyncOpenAICompatLLM
    from ..runtime.concurrency import bounded_map

    if (
        spec.get("backend") != "vllm_tokens"
        or spec.get("temperature", 1.0) != 1.0
        or spec.get("top_p", 1.0) != 1.0
    ):
        raise ValueError(
            "Alignment sampling requires vllm_tokens with temperature 1 and top_p 1"
        )
    client = (client_factory or AsyncOpenAICompatLLM)(spec)

    async def request(item):
        i, row = item
        turn = await client.bind(i, f"alignment-{i}").achat(
            row["messages"][:2], row.get("tools")
        )
        return {"id": row["id"], **{key: turn.generation[key] for key in SAMPLE_FIELDS}}

    try:
        results = [
            r
            async for r in bounded_map(
                request, list(enumerate(rows)), spec.get("max_inflight", 8)
            )
        ]
    finally:
        await client.close()
    failed = [r.error for r in results if r.error]
    if failed:
        raise RuntimeError(f"Alignment sampling failed: {failed[0]}")
    return [r.value for r in sorted(results, key=lambda r: r.index)]


def response_logprobs(model, prompt_ids, response_ids, device, autocast):
    import torch

    ids = torch.tensor([prompt_ids + response_ids], device=device)
    targets = torch.tensor(response_ids, device=device)
    with torch.no_grad(), autocast():
        logits = model(
            input_ids=ids, use_cache=False, logits_to_keep=len(response_ids) + 1
        ).logits
    logprobs = torch.log_softmax(logits[0, :-1].float(), dim=-1)
    return logprobs.gather(-1, targets[:, None])[:, 0].cpu().tolist()


def alignment_stats(candidate, sampler, clip=0.2):
    if len(candidate) != len(sampler) or any(
        len(a) != len(b) for a, b in zip(candidate, sampler, strict=True)
    ):
        raise ValueError("Compared logprob sequences must align token by token")
    diffs = [
        a - b
        for xs, ys in zip(candidate, sampler, strict=True)
        for a, b in zip(xs, ys, strict=True)
    ]
    if not diffs:
        raise ValueError("No response tokens to compare")
    absolute = [abs(d) for d in diffs]
    sequences = [
        abs(sum(xs) - sum(ys)) for xs, ys in zip(candidate, sampler, strict=True)
    ]
    ratios = [math.exp(min(d, 50.0)) for d in diffs]
    return {
        "tokens": len(diffs),
        "sequences": len(sequences),
        "mean_signed_diff": sum(diffs) / len(diffs),
        "mean_abs_diff": sum(absolute) / len(diffs),
        "p50_abs_diff": percentile(absolute, 0.5),
        "p99_abs_diff": percentile(absolute, 0.99),
        "max_abs_diff": max(absolute),
        "sequence_abs_sum_diff_mean": sum(sequences) / len(sequences),
        "sequence_abs_sum_diff_max": max(sequences),
        "ratio_outside_clip_fraction": sum(abs(r - 1) > clip for r in ratios)
        / len(ratios),
        "ratio_max": max(ratios),
        "ratio_min": min(ratios),
        "clip": clip,
        "k3_kl_mean": sum(r - 1 - d for r, d in zip(ratios, diffs, strict=True))
        / len(diffs),
    }


def scoring_variants(manifest, export):
    import torch

    return [
        {
            "name": "served_weights_bf16",
            "model": {"name": str(export), "revision": None},
            "adapter": None,
            "dtype": torch.bfloat16,
            "autocast": False,
        },
        {
            "name": "learner_bf16_autocast",
            "model": manifest["base_model"],
            "adapter": manifest["adapter"],
            "dtype": torch.bfloat16,
            "autocast": True,
        },
        {
            "name": "reference_fp32_ieee",
            "model": manifest["base_model"],
            "adapter": manifest["adapter"],
            "dtype": torch.float32,
            "autocast": False,
        },
    ]


def score_samples(export: Path, samples, attention="sdpa", clip=0.2, variants=None):
    import torch
    from peft import PeftModel

    from ..runtime.vllm_server import read_export_manifest
    from .export import verify_sampling_adapter
    from .lora import load_base_model

    manifest = read_export_manifest(export)
    if manifest is None:
        raise ValueError("Alignment scoring requires an export manifest")
    if {s["policy_version"] for s in samples} != {manifest["policy_version"]}:
        raise ValueError("Samples were not drawn from the exported policy")
    verify_sampling_adapter(manifest)
    os.environ["TRITON_F32_DEFAULT"] = "ieee"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    sampler = [s["response_logprobs"] for s in samples]
    scored, timings = {}, {}
    for variant in variants or scoring_variants(manifest, export):
        started = time.perf_counter()
        model = load_base_model(variant["model"], variant["dtype"], attention)
        if variant["adapter"]:
            model = PeftModel.from_pretrained(model, variant["adapter"])
        model = model.to(device).eval()
        autocast = (
            (lambda: torch.autocast("cuda", dtype=torch.bfloat16))
            if variant["autocast"]
            else nullcontext
        )
        scored[variant["name"]] = [
            response_logprobs(
                model, s["prompt_token_ids"], s["response_token_ids"], device, autocast
            )
            for s in samples
        ]
        timings[variant["name"]] = time.perf_counter() - started
        del model
        torch.cuda.empty_cache()
    comparisons = {
        f"{name}_vs_sampler": alignment_stats(values, sampler, clip)
        for name, values in scored.items()
    }
    reference = scored.get("reference_fp32_ieee")
    if reference is not None:
        comparisons.update(
            {
                f"{name}_vs_reference_fp32_ieee": alignment_stats(
                    values, reference, clip
                )
                for name, values in scored.items()
                if name != "reference_fp32_ieee"
            }
        )
        comparisons["sampler_vs_reference_fp32_ieee"] = alignment_stats(
            sampler, reference, clip
        )
    return {
        "export": str(export),
        "policy_version": manifest["policy_version"],
        "served_model_name": manifest["served_model_name"],
        "base_model": manifest["base_model"],
        "adapter": manifest["adapter"],
        "attention_implementation": attention,
        "samples": len(samples),
        "response_tokens": sum(len(s) for s in sampler),
        "finish_reasons": {
            r: sum(s["finish_reason"] == r for s in samples)
            for r in sorted({s["finish_reason"] for s in samples})
        },
        "sampling": samples[0]["sampling"],
        "variant_seconds": timings,
        "comparisons": comparisons,
        "scope": "one frozen policy; vLLM raw sampled logprobs versus Transformers recomputation on identical token IDs",
    }


def read_jsonl(path: Path, limit=None):
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare vLLM sampled logprobs with Transformers recomputation."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    sample = commands.add_parser(
        "sample", help="Sample responses and raw logprobs from a running vLLM export"
    )
    sample.add_argument("--router-spec", required=True, type=Path)
    sample.add_argument("--data", required=True, type=Path)
    sample.add_argument("--requests", type=int, default=64)
    sample.add_argument("--max-tokens", type=int, default=256)
    sample.add_argument("--out", required=True, type=Path)
    score = commands.add_parser(
        "score", help="Recompute sampled-token logprobs on the GPU after stopping vLLM"
    )
    score.add_argument("--export", required=True, type=Path)
    score.add_argument("--samples", required=True, type=Path)
    score.add_argument("--attention", default="sdpa")
    score.add_argument("--clip", type=float, default=0.2)
    score.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "sample":
        if args.requests < 1 or args.max_tokens < 1:
            raise ValueError("Use positive request and token limits")
        spec = json.loads(args.router_spec.read_text(encoding="utf-8"))
        spec["max_tokens"] = args.max_tokens
        samples = asyncio.run(
            collect_samples(spec, read_jsonl(args.data, args.requests))
        )
        args.out.write_text(
            "".join(json.dumps(s) + "\n" for s in samples), encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    "samples": len(samples),
                    "response_tokens": sum(
                        len(s["response_token_ids"]) for s in samples
                    ),
                }
            )
        )
        return
    report = score_samples(
        args.export, read_jsonl(args.samples), args.attention, args.clip
    )
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["comparisons"], indent=2))
