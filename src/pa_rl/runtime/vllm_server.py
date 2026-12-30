from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
from hashlib import file_digest, sha256
from pathlib import Path


def read_export_manifest(directory):
    directory = Path(directory)
    if (directory / "FAILED").exists():
        raise ValueError("Incomplete model export")
    manifest = directory / "export_manifest.json"
    if not manifest.exists():
        return None
    report = json.loads(manifest.read_text(encoding="utf-8"))
    if not report.get("identity_files"):
        raise ValueError("Export requires a model and tokenizer identity manifest")
    for name, expected in report["identity_files"].items():
        if Path(name).name != name:
            raise ValueError("Export identity files must be local file names")
        with (directory / name).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Export identity mismatch: {name}")
    actual = {
        path.name
        for path in directory.iterdir()
        if path.is_file() and path.name not in ("export_manifest.json", "client.json")
    }
    if actual != set(report["identity_files"]):
        raise ValueError("Export identity file inventory differs")
    policy = sha256(
        json.dumps(report["identity_files"], sort_keys=True).encode()
    ).hexdigest()
    if policy != report.get("policy_version"):
        raise ValueError("Export policy identity mismatch")
    return report


def build_command(config: dict, python=None) -> list[str]:
    gpu_ids = config["gpu_ids"]
    if (
        not gpu_ids
        or any(type(i) is not int or i < 0 for i in gpu_ids)
        or len(set(gpu_ids)) != len(gpu_ids)
    ):
        raise ValueError("gpu_ids must contain unique nonnegative device indices")
    if type(config["tensor_parallel_size"]) is not int or config[
        "tensor_parallel_size"
    ] != len(gpu_ids):
        raise ValueError(
            "A server uses one TP group; TP must match its visible GPU count"
        )
    if not 0 < config["gpu_memory_utilization"] < 1:
        raise ValueError("gpu_memory_utilization must be between 0 and 1")
    if type(config["port"]) is not int or not 0 < config["port"] < 65536:
        raise ValueError("Invalid port")
    for key in ("max_model_len", "max_num_seqs", "max_num_batched_tokens"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    command = [
        python or sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        config["model"],
        "--served-model-name",
        config["served_model_name"],
        "--generation-config",
        "vllm",
        "--logprobs-mode",
        "raw_logprobs",
    ]
    model_path = Path(config["model"])
    if model_path.is_dir():
        export = read_export_manifest(model_path)
        if (
            export is not None
            and config["served_model_name"] != export["served_model_name"]
        ):
            raise ValueError("Served model name differs from export identity")
    else:
        if not isinstance(config.get("revision"), str) or not re.fullmatch(
            r"[0-9a-fA-F]{40}", config["revision"]
        ):
            raise ValueError("Remote model requires a pinned revision")
        command += [
            "--revision",
            config["revision"],
            "--tokenizer-revision",
            config["revision"],
        ]
    for key in (
        "host",
        "port",
        "tensor_parallel_size",
        "max_model_len",
        "max_num_seqs",
        "max_num_batched_tokens",
        "gpu_memory_utilization",
        "dtype",
    ):
        command += ["--" + key.replace("_", "-"), str(config[key])]
    for key in (
        "enable_prefix_caching",
        "enable_chunked_prefill",
        "async_scheduling",
        "language_model_only",
    ):
        if config.get(key):
            command.append("--" + key.replace("_", "-"))
    if config.get("tool_call_parser"):
        command += [
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            config["tool_call_parser"],
        ]
    return command


def launch_environment(gpu_ids, base=None, python=None):
    environment = dict(os.environ if base is None else base)
    runtime_bin = str(Path(python or sys.executable).parent)
    environment["PATH"] = os.pathsep.join(
        filter(None, (runtime_bin, environment.get("PATH")))
    )
    environment["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpu_ids))
    return environment


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Launch a pinned vLLM server in its dedicated Linux runtime."
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--served-model-name")
    parser.add_argument("--gpu-ids", type=int, nargs="+")
    parser.add_argument("--tensor-parallel-size", type=int)
    parser.add_argument("--port", type=int)
    parser.add_argument(
        "--manifest", type=Path, default=Path("results/inference/server.json")
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.model_path:
        manifest = args.model_path / "export_manifest.json"
        export = (
            json.loads(manifest.read_text(encoding="utf-8"))
            if manifest.exists()
            else None
        )
        if export is not None and not args.served_model_name:
            args.served_model_name = export["served_model_name"]
        if not args.model_path.is_dir() or not args.served_model_name:
            raise ValueError(
                "A local model directory requires an explicit served-model-name"
            )
        config["model"] = str(args.model_path.resolve())
        config["revision"] = None
    for key in ("served_model_name", "gpu_ids", "tensor_parallel_size", "port"):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    command = build_command(config)
    report = {
        "config": config,
        "command": command,
        "cuda_visible_devices": ",".join(map(str, config["gpu_ids"])),
        "dry_run": args.dry_run,
        "hardware_verified": False,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if args.dry_run:
        return
    if platform.system() != "Linux":
        raise RuntimeError("Launch the vLLM CUDA runtime on Linux")
    if importlib.metadata.version("vllm") != config["vllm_version"]:
        raise RuntimeError("Installed vLLM version differs from the serving profile")
    environment = launch_environment(config["gpu_ids"])
    raise SystemExit(subprocess.call(command, env=environment))
