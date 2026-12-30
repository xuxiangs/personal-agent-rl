from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import time
import urllib.request
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlparse

from ..training.export import verify_sampling_adapter
from .vllm_server import read_export_manifest


def require_training_acceptance(result: dict):
    if not result.get("gpu_training_verified") or result.get("test_fixture"):
        raise ValueError("Production loop requires real GPU training acceptance")
    if (
        not result.get("frozen_parameters_unchanged")
        or result.get("changed_adapter_tensors", 0) <= 0
        or result.get("nonzero_gradient_steps", 0) <= 0
    ):
        raise ValueError("Training update/freeze acceptance failed")
    if any(
        not math.isfinite(value)
        for value in result.values()
        if type(value) in (int, float)
    ):
        raise ValueError("Training result contains non-finite metrics")


def evaluate_public(runner, config, router_path, output):
    runner.run(
        [
            config["sampling_python"],
            "-m",
            "pa_rl.runtime.tau2_collect",
            "--kind",
            "eval",
            "--config",
            config["evaluation_config"],
            "--router-spec",
            str(router_path),
            "--output",
            str(output),
        ],
        output.with_suffix(".log"),
        False,
    )
    if (output / "FAILED").exists():
        raise ValueError("Public evaluation did not complete")
    result = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    router = json.loads(router_path.read_text(encoding="utf-8"))
    if result.get("valid_episodes", 0) < 1:
        raise ValueError("Public evaluation has no valid scored episodes")
    if (
        result["status"] != "complete"
        or result["policy_version"] != router["policy_version"]
    ):
        raise ValueError("Public evaluation differs from the served policy")
    return {"output": str(output), "summary": result}


class ProcessRunner:
    def __init__(self, root: Path):
        self.root = root.resolve()

    def idle_gpu(self):
        active = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()
        if active:
            raise RuntimeError("A GPU process is already active; leave it unchanged")

    def start(self, command, log, gpu):
        environment = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "0" if gpu else "",
            "PYTHONUNBUFFERED": "1",
        }
        with log.open("x", encoding="utf-8") as stream:
            return subprocess.Popen(
                command,
                cwd=self.root,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

    def run(self, command, log, gpu):
        process = self.start(command, log, gpu)
        try:
            code = process.wait()
        except BaseException:
            self.stop(process)
            raise
        if code != 0:
            raise RuntimeError(f"Stage failed; inspect {log}")

    def ready(self, process, base_url, model):
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError("Sampler exited before readiness")
            try:
                with urllib.request.urlopen(
                    base_url.rstrip("/") + "/models", timeout=3
                ) as response:
                    models = json.load(response)
                if any(row.get("id") == model for row in models.get("data", [])):
                    return
            except (OSError, ValueError):
                pass
            time.sleep(2)
        raise TimeoutError("Sampler readiness timed out")

    def live_group(self, process):
        rows = subprocess.check_output(
            ["ps", "-eo", "pid=,pgid=,stat="], text=True
        ).splitlines()
        return {
            int(pid)
            for pid, group, status in (row.split() for row in rows)
            if int(group) == process.pid and not status.startswith("Z")
        }

    def stop(self, process):
        if os.name == "posix":
            for termination, grace in ((signal.SIGTERM, 45), (signal.SIGKILL, 15)):
                if not self.live_group(process):
                    process.poll()
                    return
                try:
                    os.killpg(process.pid, termination)
                except ProcessLookupError:
                    process.poll()
                    return
                deadline = time.monotonic() + grace
                while time.monotonic() < deadline:
                    process.poll()
                    if not self.live_group(process):
                        return
                    time.sleep(0.2)
            raise TimeoutError("Owned sampler process group did not exit")
        if process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=45)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=15)


def run_loop(config: dict, initial_export: Path, output: Path, runner=None):
    if type(config["rounds"]) is not int or config["rounds"] < 1:
        raise ValueError("rounds must be a positive integer")
    for name in ("max_initial_abs_old_policy_kl", "max_initial_clip_fraction"):
        value = config[name]
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or not 0 <= value <= 1
        ):
            raise ValueError(
                "Alignment thresholds must be finite and between zero and one"
            )
    root = Path.cwd()
    runner = runner or ProcessRunner(root)
    prerequisite = json.loads(Path(config["sft_result"]).read_text(encoding="utf-8"))
    require_training_acceptance(prerequisite)
    if not Path(config["sft_evaluation"]).is_file():
        raise ValueError("Queued SFT evaluation must finish before the GRPO loop")
    policy = read_export_manifest(initial_export)
    if not policy or policy.get("test_fixture"):
        raise ValueError("Initial sampling export is missing or a fixture")
    if Path(policy["adapter"]).resolve() != (
        Path(config["sft_result"]).resolve().parent / "adapter"
    ):
        raise ValueError("Initial sampling adapter must come from the accepted SFT run")
    inputs = [
        Path(config[name])
        for name in (
            "collection_config",
            "training_config",
            "serving_config",
            "export_config",
            "evaluation_config",
        )
    ]
    public = json.loads(inputs[0].read_text(encoding="utf-8"))
    inputs.append(Path(public["source_root"]) / "source-manifest.json")
    fingerprints = {str(path): sha256(path.read_bytes()).hexdigest() for path in inputs}
    signature = sha256(
        json.dumps(
            {
                "config": config,
                "input_files": fingerprints,
                "initial_policy_version": policy["policy_version"],
                "evaluation_contract": "valid_episodes_v1",
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    lock_path = output / "RUNNING"
    lock = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(
        lock, json.dumps({"pid": os.getpid(), "output": str(output.resolve())}).encode()
    )
    os.fsync(lock)
    state_path = output / "state.json"

    def save(state):
        temporary = output / "state.json.tmp"
        temporary.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        temporary.replace(state_path)

    try:
        state: dict = (
            json.loads(state_path.read_text(encoding="utf-8"))
            if state_path.exists()
            else {
                "signature": signature,
                "rounds": [],
                "current_export": str(initial_export),
                "optimizer_state": None,
            }
        )
        if state["signature"] != signature:
            raise ValueError(
                "Loop configuration or initial policy differs from recorded state"
            )
        for index in range(len(state["rounds"]), config["rounds"]):
            if any(
                sha256(Path(path).read_bytes()).hexdigest() != digest
                for path, digest in fingerprints.items()
            ):
                raise ValueError("Loop input files changed during execution")
            runner.idle_gpu()
            current = Path(state["current_export"])
            previous = read_export_manifest(current)
            expected = (
                state["rounds"][-1]["new_policy_version"]
                if state["rounds"]
                else policy["policy_version"]
            )
            if not previous or previous["policy_version"] != expected:
                raise ValueError("Published sampling policy changed outside the loop")
            verify_sampling_adapter(previous)
            attempt = 0
            folder = output / f"round-{index:04d}-attempt-{attempt:02d}"
            while folder.exists():
                attempt += 1
                folder = output / f"round-{index:04d}-attempt-{attempt:02d}"
            folder.mkdir()
            state.update(status="sampling", active_attempt=str(folder))
            save(state)
            router = json.loads((current / "client.json").read_text(encoding="utf-8"))
            public = json.loads(
                Path(config["collection_config"]).read_text(encoding="utf-8")
            )
            router.update(
                temperature=1.0,
                top_p=1.0,
                max_model_len=public["max_length"],
                max_tokens=public["max_response_tokens"],
            )
            router_path = folder / "router.json"
            router_path.write_text(
                json.dumps(router, indent=2) + "\n", encoding="utf-8"
            )
            base_url = (router.get("base_urls") or [router["base_url"]])[0]
            port = urlparse(base_url).port or 8001
            server = runner.start(
                [
                    config["server_python"],
                    "scripts/serve_vllm.py",
                    "--config",
                    config["serving_config"],
                    "--model-path",
                    str(current),
                    "--gpu-ids",
                    "0",
                    "--port",
                    str(port),
                    "--manifest",
                    str(folder / "server.json"),
                ],
                folder / "server.log",
                True,
            )
            state["sampler_pid"] = server.pid
            save(state)
            try:
                runner.ready(server, base_url, previous["served_model_name"])
                if "initial_evaluation" not in state:
                    state["initial_evaluation"] = evaluate_public(
                        runner, config, router_path, folder / "initial-evaluation"
                    )
                    save(state)
                runner.run(
                    [
                        config["sampling_python"],
                        "-m",
                        "pa_rl.runtime.tau2_collect",
                        "--config",
                        config["collection_config"],
                        "--router-spec",
                        str(router_path),
                        "--output",
                        str(folder / "collection"),
                        "--round",
                        str(index),
                    ],
                    folder / "collection.log",
                    False,
                )
            finally:
                runner.stop(server)
            collection = folder / "collection"
            if (collection / "FAILED").exists():
                raise ValueError("Partial failed collection cannot enter the learner")
            summary = json.loads(
                (collection / "summary.json").read_text(encoding="utf-8")
            )
            if (
                summary["status"] != "complete"
                or summary["policy_version"] != previous["policy_version"]
            ):
                raise ValueError("Collection summary differs from the frozen policy")
            entry = {
                "round": index,
                "attempt": str(folder),
                "old_policy_version": previous["policy_version"],
                "collection": summary,
            }
            next_export, next_optimizer = (
                state["current_export"],
                state["optimizer_state"],
            )
            if summary["trainable_episodes"]:
                runner.idle_gpu()
                state["status"] = "updating"
                save(state)
                trained = folder / "training"
                command = [
                    config["learner_python"],
                    "scripts/train_grpo.py",
                    "--config",
                    config["training_config"],
                    "--rollouts",
                    str(collection / "rollouts.jsonl"),
                    "--export",
                    str(current),
                    "--output",
                    str(trained),
                ]
                if state["optimizer_state"]:
                    command += ["--optimizer-state", state["optimizer_state"]]
                runner.run(command, folder / "training.log", True)
                result = json.loads(
                    (trained / "result.json").read_text(encoding="utf-8")
                )
                require_training_acceptance(result)
                initial = result["first_update"]
                if (
                    not math.isfinite(initial["old_policy_kl"])
                    or not math.isfinite(initial["clip_fraction"])
                    or initial["clip_fraction"] < 0
                    or abs(initial["old_policy_kl"])
                    > config["max_initial_abs_old_policy_kl"]
                    or initial["clip_fraction"] > config["max_initial_clip_fraction"]
                ):
                    raise ValueError(
                        "Initial sampler/learner alignment failed; updated policy will not be published"
                    )
                state["status"] = "exporting"
                save(state)
                published = folder / "export"
                runner.run(
                    [
                        config["learner_python"],
                        "scripts/export_sft.py",
                        "--config",
                        config["export_config"],
                        "--adapter",
                        str(trained / "adapter"),
                        "--output",
                        str(published),
                        "--device",
                        "cuda",
                        "--dtype",
                        "float32",
                    ],
                    folder / "export.log",
                    True,
                )
                next_policy = read_export_manifest(published)
                if (
                    not next_policy
                    or next_policy["policy_version"] == previous["policy_version"]
                ):
                    raise ValueError(
                        "Updated policy was not republished under a new version"
                    )
                verify_sampling_adapter(next_policy)
                next_export, next_optimizer = (
                    str(published),
                    str(trained / "optimizer_state.pt"),
                )
                entry.update(
                    new_policy_version=next_policy["policy_version"],
                    training=result,
                    skipped=False,
                )
            else:
                entry.update(
                    new_policy_version=previous["policy_version"], skipped=True
                )
            committed: dict = {
                **state,
                "rounds": [*state["rounds"], entry],
                "current_export": next_export,
                "optimizer_state": next_optimizer,
                "status": "round_complete",
            }
            save(committed)
            state = committed
        if "final_evaluation" not in state:
            if any(
                sha256(Path(path).read_bytes()).hexdigest() != digest
                for path, digest in fingerprints.items()
            ):
                raise ValueError("Loop input files changed during execution")
            runner.idle_gpu()
            current = Path(state["current_export"])
            policy = read_export_manifest(current)
            if (
                not policy
                or policy["policy_version"] != state["rounds"][-1]["new_policy_version"]
            ):
                raise ValueError(
                    "Final policy export differs from the committed policy"
                )
            attempt = 0
            folder = output / f"final-evaluation-attempt-{attempt:02d}"
            while folder.exists():
                attempt += 1
                folder = output / f"final-evaluation-attempt-{attempt:02d}"
            folder.mkdir()
            router = json.loads((current / "client.json").read_text(encoding="utf-8"))
            router.update(
                temperature=1.0,
                top_p=1.0,
                max_model_len=public["max_length"],
                max_tokens=public["max_response_tokens"],
            )
            router_path = folder / "router.json"
            router_path.write_text(
                json.dumps(router, indent=2) + "\n", encoding="utf-8"
            )
            base_url = (router.get("base_urls") or [router["base_url"]])[0]
            server = runner.start(
                [
                    config["server_python"],
                    "scripts/serve_vllm.py",
                    "--config",
                    config["serving_config"],
                    "--model-path",
                    str(current),
                    "--gpu-ids",
                    "0",
                    "--port",
                    str(urlparse(base_url).port or 8001),
                    "--manifest",
                    str(folder / "server.json"),
                ],
                folder / "server.log",
                True,
            )
            state.update(status="final_evaluation", sampler_pid=server.pid)
            save(state)
            try:
                runner.ready(server, base_url, policy["served_model_name"])
                state["final_evaluation"] = evaluate_public(
                    runner, config, router_path, folder / "evaluation"
                )
            finally:
                runner.stop(server)
        state["status"] = "complete"
        save(state)
        return state
    except BaseException as exc:
        if "state" in locals() and state.get("signature") == signature:
            recorded = (
                json.loads(state_path.read_text(encoding="utf-8"))
                if state_path.exists()
                else state
            )
            recorded.update(status="failed", error_type=type(exc).__name__)
            save(recorded)
        raise
    finally:
        os.close(lock)
        lock_path.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Alternate frozen-policy public sampling, bounded GRPO updates, and policy publication on one GPU."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--initial-export", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    print(json.dumps(run_loop(config, args.initial_export, args.output), indent=2))


if __name__ == "__main__":
    main()
