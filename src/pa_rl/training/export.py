from __future__ import annotations

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path

from ..harness.tokenizer import load_tokenizer
from .lora import load_base_model
from .token_cache import file_sha256


def adapter_identity(adapter: Path) -> dict[str, str]:
    return {
        name: file_sha256(adapter / name)
        for name in ("adapter_model.safetensors", "adapter_config.json")
    }


def verify_sampling_adapter(report: dict) -> Path:
    if not report.get("adapter_files"):
        raise ValueError(
            "Sampling export lacks adapter hashes; re-export the original adapter"
        )
    adapter = Path(report["adapter"])
    if adapter_identity(adapter) != report["adapter_files"]:
        raise ValueError(
            "Sampling adapter weights or configuration differ from the export"
        )
    return adapter


def export_adapter(
    config: dict, adapter: Path, output: Path, device="cpu", dtype="float32"
):
    import torch
    from peft import PeftModel

    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    if device not in ("cpu", "cuda") or dtype not in ("float32", "bfloat16"):
        raise ValueError("Supported export device/dtype: cpu/cuda, float32/bfloat16")
    if dtype == "float32":
        os.environ["TRITON_F32_DEFAULT"] = "ieee"
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    run_manifest = adapter.parent / "run_manifest.json"
    if (
        run_manifest.exists()
        and json.loads(run_manifest.read_text(encoding="utf-8"))["model"]
        != config["model"]
    ):
        raise ValueError("Export base model differs from the adapter training run")
    adapter = adapter.resolve()
    adapter_files = adapter_identity(adapter)
    base = load_base_model(
        config["model"],
        getattr(torch, dtype),
        config.get("attention_implementation", "sdpa"),
    )
    model = PeftModel.from_pretrained(base, adapter).to(device).eval()
    tokenizer = load_tokenizer(adapter, trust_remote_code=False)
    probe = tokenizer(
        "Model serialization check.", return_tensors="pt", add_special_tokens=False
    ).to(device)
    with torch.no_grad():
        expected = (
            model(**probe, use_cache=False, logits_to_keep=1).logits.float().cpu()
        )
    merged = model.merge_and_unload(safe_merge=True).eval()
    with torch.no_grad():
        observed = (
            merged(**probe, use_cache=False, logits_to_keep=1).logits.float().cpu()
        )
    difference = (expected - observed).abs().max().item()
    tolerance = 0.05 if dtype == "bfloat16" else 1e-4
    if not torch.allclose(expected, observed, atol=tolerance, rtol=1e-4):
        raise RuntimeError(f"Merged adapter numerical check failed: {difference}")
    output.mkdir(parents=True)
    incomplete = output / "FAILED"
    incomplete.write_text("Model export is incomplete.\n", encoding="utf-8")
    merged.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)
    weights = {
        path.name: file_sha256(path) for path in sorted(output.glob("*.safetensors"))
    }
    identity = {
        path.name: file_sha256(path)
        for path in sorted(output.iterdir())
        if path.is_file() and path != incomplete
    }
    policy = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    served_name = "router-sft-" + policy[:12]
    report = {
        "base_model": config["model"],
        "adapter": str(adapter),
        "adapter_files": adapter_files,
        "weights": weights,
        "policy_version": policy,
        "identity_files": identity,
        "served_model_name": served_name,
        "dtype": dtype,
        "merge_probe_max_abs_diff": difference,
        "merge_probe_tolerance": tolerance,
        "merge_probe_float32_precision": "ieee" if dtype == "float32" else None,
        "test_fixture": config.get("test_fixture", False),
    }
    verify_sampling_adapter(report)
    (output / "export_manifest.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    client = {
        "backend": "vllm_tokens",
        "base_urls": ["http://127.0.0.1:8001/v1"],
        "model": served_name,
        "policy_version": policy,
        "tokenizer": {"name": str(output), "revision": None},
        "template_kwargs": config["template_kwargs"],
        "max_inflight": 8,
        "max_model_len": 16384,
        "max_tokens": 1024,
        "temperature": 1.0,
        "top_p": 1.0,
    }
    (output / "client.json").write_text(
        json.dumps(client, indent=2) + "\n", encoding="utf-8"
    )
    incomplete.unlink()
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Merge an SFT adapter into a versioned model for vLLM serving."
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    args = parser.parse_args(argv)
    print(
        json.dumps(
            export_adapter(
                json.loads(args.config.read_text(encoding="utf-8")),
                args.adapter,
                args.output,
                args.device,
                args.dtype,
            ),
            indent=2,
        )
    )
