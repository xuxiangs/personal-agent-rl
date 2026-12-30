from __future__ import annotations

import argparse
import json
import os
from copy import deepcopy
from pathlib import Path

from .sft import run_training


def _worker(rank, config, dataset, output, store_path, max_steps=2, resume_step=None):
    import torch
    import torch.distributed as dist

    torch.set_num_threads(2)
    os.environ.update(RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK=str(rank))
    dist.init_process_group(
        "gloo", init_method=Path(store_path).as_uri(), rank=rank, world_size=2
    )
    try:
        run_training(config, Path(dataset), Path(output), max_steps=max_steps)
        if resume_step is not None:
            run_training(
                config,
                Path(dataset),
                Path(f"{output}-resumed"),
                max_steps=max_steps,
                resume_from=Path(output) / f"checkpoint-{resume_step:06d}",
            )
    finally:
        dist.destroy_process_group()


def compare_distributed(acceptance_root: Path, output: Path):
    import torch
    from safetensors.torch import load_file

    if output.exists():
        raise FileExistsError(output)
    config = json.loads((acceptance_root / "config.json").read_text(encoding="utf-8"))
    if not config.get("test_fixture") or config["device"] != "cpu":
        raise ValueError("A completed CPU acceptance fixture is required")
    config.update(
        epochs=2,
        gradient_accumulation_steps=1,
        micro_batch_size=1,
        data_workers=0,
        expected_world_size=2,
    )
    config["lora"]["lora_dropout"] = 0.0
    output.mkdir(parents=True)
    dataset = acceptance_root / "fixture"
    torch.set_num_threads(2)
    single = deepcopy(config)
    single["gradient_accumulation_steps"] = 2
    single["expected_world_size"] = 1
    baseline = run_training(single, dataset, output / "single", max_steps=2)
    torch.multiprocessing.spawn(
        _worker,
        args=(
            config,
            str(dataset.resolve()),
            str((output / "distributed").resolve()),
            str((output / "process-store").resolve()),
        ),
        nprocs=2,
        join=True,
    )
    distributed = json.loads(
        (output / "distributed/result.json").read_text(encoding="utf-8")
    )
    expected = load_file(output / "single/adapter/adapter_model.safetensors")
    observed = load_file(output / "distributed/adapter/adapter_model.safetensors")
    maximum = 0.0
    if expected.keys() != observed.keys():
        raise ValueError("Distributed adapter keys differ from single-process training")
    for name in expected:
        torch.testing.assert_close(expected[name], observed[name], atol=1e-5, rtol=1e-4)
        maximum = max(maximum, (expected[name] - observed[name]).abs().max().item())
    if (
        baseline["supervised_tokens"] != distributed["supervised_tokens"]
        or baseline["steps"] != distributed["steps"]
    ):
        raise ValueError("Distributed and single-process training budgets differ")
    report = {
        "scope": "two real CPU Gloo processes; tiny Qwen3.5; public fixture; same global batch",
        "single": baseline,
        "distributed": distributed,
        "adapter_max_abs_diff": maximum,
        "adapter_comparison_atol": 1e-5,
        "adapter_comparison_rtol": 1e-4,
        "gpu_verified": False,
    }
    (output / "acceptance.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare two-process DDP with single-process SFT on the CPU acceptance fixture."
    )
    parser.add_argument("--acceptance-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(compare_distributed(args.acceptance_root, args.output), indent=2))
