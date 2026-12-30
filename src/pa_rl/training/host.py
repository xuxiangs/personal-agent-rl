from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import platform
from pathlib import Path


def check_host(require_fla=False) -> dict:
    import torch

    report = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            k: importlib.metadata.version(k)
            for k in ("torch", "transformers", "peft", "accelerate")
        },
        "cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "visible_gpu_count": torch.cuda.device_count(),
        "optional_kernel_modules": {
            k: importlib.util.find_spec(k) is not None for k in ("causal_conv1d", "fla")
        },
        "bf16_backward_ok": False,
        "model_training_verified": False,
        "fla_backward_ok": False,
        "require_fla": require_fla,
    }
    if not report["cuda_available"]:
        report["ready_for_model_smoke"] = False
        return report
    properties = torch.cuda.get_device_properties(0)
    report.update(
        {
            "gpu_name": properties.name,
            "vram_bytes": properties.total_memory,
            "compute_capability": [properties.major, properties.minor],
            "bf16_supported": torch.cuda.is_bf16_supported(),
        }
    )
    if report["bf16_supported"]:
        try:
            x = torch.randn(
                128, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True
            )
            (x @ x).float().square().mean().backward()
            torch.cuda.synchronize()
            gradient = x.grad
            report["bf16_backward_ok"] = bool(
                gradient is not None and torch.isfinite(gradient).all()
            )
        except RuntimeError as exc:
            report["cuda_probe_error"] = str(exc)
    if report["bf16_backward_ok"] and report["optional_kernel_modules"]["fla"]:
        try:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule

            q, k, v = [
                torch.randn(
                    1,
                    128,
                    2,
                    16,
                    device="cuda",
                    dtype=torch.bfloat16,
                    requires_grad=True,
                )
                for _ in range(3)
            ]
            g = torch.full((1, 128, 2), -0.01, device="cuda", requires_grad=True)
            beta = torch.full(
                (1, 128, 2),
                0.5,
                device="cuda",
                dtype=torch.bfloat16,
                requires_grad=True,
            )
            result, _ = chunk_gated_delta_rule(
                q, k, v, g, beta, output_final_state=False, use_qk_l2norm_in_kernel=True
            )
            result.float().square().mean().backward()
            torch.cuda.synchronize()
            report["fla_backward_ok"] = all(
                t.grad is not None and bool(torch.isfinite(t.grad).all())
                for t in (q, k, v, g, beta)
            )
            report["packages"]["flash-linear-attention"] = importlib.metadata.version(
                "flash-linear-attention"
            )
        except Exception as exc:
            report["fla_probe_error"] = f"{type(exc).__name__}: {exc}"
    report["ready_for_model_smoke"] = report["bf16_backward_ok"] and (
        not require_fla or report["fla_backward_ok"]
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Check CUDA and BF16 on the intended SFT host."
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-fla", action="store_true")
    args = parser.parse_args(argv)
    report = check_host(args.require_fla)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["ready_for_model_smoke"]:
        raise SystemExit(2)
