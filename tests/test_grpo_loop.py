import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from pa_rl.runtime import grpo_loop
from pa_rl.training.export import adapter_identity


def test_sampler_group_excludes_foreign_and_zombie_processes(tmp_path, monkeypatch):
    monkeypatch.setattr(
        grpo_loop.subprocess,
        "check_output",
        lambda *args, **kwargs: "101 101 S\n102 101 R\n103 101 Z\n999 999 R\n",
    )
    runner = grpo_loop.ProcessRunner(tmp_path)
    assert runner.live_group(SimpleNamespace(pid=101)) == {101, 102}


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups required")
def test_stop_waits_for_sampler_child_after_parent_exit(tmp_path):
    child = (
        "import signal,sys,time\n"
        "def stop(sig,frame):\n"
        " time.sleep(0.5)\n"
        " sys.exit(0)\n"
        "signal.signal(signal.SIGTERM,stop)\n"
        "print('ready',flush=True)\n"
        "time.sleep(60)\n"
    )
    parent = (
        "import subprocess,sys\n"
        f"subprocess.Popen([sys.executable,'-u','-c',{child!r}])\n"
    )
    process = subprocess.Popen(
        [sys.executable, "-u", "-c", parent],
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    runner = grpo_loop.ProcessRunner(tmp_path)
    try:
        assert process.stdout.readline().strip() == "ready"
        process.wait(timeout=10)
        assert runner.live_group(process)
        started = time.monotonic()
        runner.stop(process)
        assert time.monotonic() - started >= 0.4
        assert not runner.live_group(process)
    finally:
        runner.stop(process)
        process.stdout.close()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def accepted():
    return {
        "gpu_training_verified": True,
        "test_fixture": False,
        "steps": 2,
        "nonzero_gradient_steps": 2,
        "frozen_parameters_unchanged": True,
        "changed_adapter_tensors": 1,
        "first_update": {"old_policy_kl": 0, "clip_fraction": 0},
    }


class Runner:
    def __init__(self, fail_collection=False, occupied=False, valid_episodes=4):
        self.commands, self.models = [], []
        self.stops = 0
        self.fail_collection, self.occupied = fail_collection, occupied
        self.valid_episodes = valid_episodes

    def idle_gpu(self):
        if self.occupied:
            raise RuntimeError("GPU occupied")

    def start(self, command, log, gpu):
        self.commands.append(command)
        return SimpleNamespace(pid=123)

    def ready(self, process, url, model):
        self.models.append(model)

    def stop(self, process):
        self.stops += 1

    def run(self, command, log, gpu):
        self.commands.append(command)
        output = Path(command[command.index("--output") + 1])
        if "pa_rl.runtime.tau2_collect" in command:
            if self.fail_collection:
                raise RuntimeError("Collection failed")
            router = json.loads(
                Path(command[command.index("--router-spec") + 1]).read_text()
            )
            write(
                output / "summary.json",
                {
                    "status": "complete",
                    "policy_version": router["policy_version"],
                    "trainable_episodes": 4,
                    "valid_episodes": self.valid_episodes,
                },
            )
        elif "scripts/train_grpo.py" in command:
            write(output / "result.json", accepted())
            write(output / "optimizer_state.pt", {})
        else:
            index = len(self.models)
            version = f"policy-{index}"
            adapter = output.parent / "training/adapter"
            for name in ("adapter_model.safetensors", "adapter_config.json"):
                write(adapter / name, version)
            write(
                output / "export_manifest.json",
                {
                    "policy_version": version,
                    "served_model_name": version,
                    "adapter": str(adapter),
                    "adapter_files": adapter_identity(adapter),
                },
            )
            write(
                output / "client.json",
                {"policy_version": version, "base_urls": ["http://127.0.0.1:8001/v1"]},
            )


@pytest.fixture
def loop_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        grpo_loop,
        "read_export_manifest",
        lambda p: json.loads((p / "export_manifest.json").read_text()),
    )
    write(tmp_path / "sft/result.json", accepted())
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        write(tmp_path / "sft/adapter" / name, "initial")
    write(tmp_path / "evaluation.json", {})
    write(
        tmp_path / "initial/export_manifest.json",
        {
            "policy_version": "initial",
            "served_model_name": "initial",
            "adapter": str(tmp_path / "sft/adapter"),
            "adapter_files": adapter_identity(tmp_path / "sft/adapter"),
        },
    )
    write(
        tmp_path / "initial/client.json",
        {"policy_version": "initial", "base_urls": ["http://127.0.0.1:8001/v1"]},
    )
    write(
        tmp_path / "collection.json",
        {"max_length": 8192, "max_response_tokens": 512, "source_root": "public"},
    )
    for name in (
        "serving.json",
        "training.json",
        "sft.json",
        "public/source-manifest.json",
    ):
        write(tmp_path / name, {})
    config = {
        "rounds": 2,
        "sft_result": "sft/result.json",
        "sft_evaluation": "evaluation.json",
        "collection_config": "collection.json",
        "evaluation_config": "collection.json",
        "serving_config": "serving.json",
        "training_config": "training.json",
        "export_config": "sft.json",
        "server_python": "server-python",
        "sampling_python": "sampling-python",
        "learner_python": "learner-python",
        "max_initial_abs_old_policy_kl": 0.05,
        "max_initial_clip_fraction": 0.05,
    }
    return config, tmp_path / "initial", tmp_path / "loop"


def test_loop_republishes_resamples_and_carries_optimizer(loop_files):
    runner = Runner()
    state = grpo_loop.run_loop(*loop_files, runner=runner)
    assert state["status"] == "complete"
    assert runner.models == ["initial", "policy-1", "policy-2"]
    assert runner.stops == 3
    learning = [
        command for command in runner.commands if "scripts/train_grpo.py" in command
    ]
    assert "--optimizer-state" not in learning[0]
    assert learning[1][-2:] == [
        "--optimizer-state",
        str(loop_files[2] / "round-0000-attempt-00/training/optimizer_state.pt"),
    ]
    count = len(runner.commands)
    grpo_loop.run_loop(*loop_files, runner=runner)
    assert len(runner.commands) == count


def test_loop_rejects_evaluation_without_valid_episodes(loop_files):
    runner = Runner(valid_episodes=0)
    with pytest.raises(ValueError, match="no valid scored episodes"):
        grpo_loop.run_loop(*loop_files, runner=runner)
    assert not any("scripts/train_grpo.py" in command for command in runner.commands)


def test_loop_stops_own_sampler_on_failure_and_resumes_fresh_attempt(loop_files):
    failed = Runner(fail_collection=True)
    with pytest.raises(RuntimeError, match="Collection failed"):
        grpo_loop.run_loop(*loop_files, runner=failed)
    assert failed.stops == 1
    assert not any("scripts/train_grpo.py" in command for command in failed.commands)
    resumed = grpo_loop.run_loop(*loop_files, runner=Runner())
    assert resumed["rounds"][0]["attempt"].endswith("attempt-01")


def test_loop_refuses_occupied_gpu_without_starting_processes(loop_files):
    runner = Runner(occupied=True)
    with pytest.raises(RuntimeError, match="GPU occupied"):
        grpo_loop.run_loop(*loop_files, runner=runner)
    assert runner.commands == []


def test_loop_rejects_changed_resume_configuration(loop_files):
    config, initial, output = loop_files
    grpo_loop.run_loop(config, initial, output, runner=Runner())
    with pytest.raises(ValueError, match="configuration or initial policy differs"):
        grpo_loop.run_loop({**config, "rounds": 3}, initial, output, runner=Runner())


@pytest.mark.parametrize("kl,clip", [(0.2, 0.0), (0.0, 0.2), (float("nan"), 0.0)])
def test_alignment_failure_preserves_last_committed_policy(
    loop_files, monkeypatch, kl, clip
):
    result = accepted()
    result["first_update"] = {"old_policy_kl": kl, "clip_fraction": clip}
    monkeypatch.setattr(
        __import__(__name__, fromlist=["accepted"]), "accepted", lambda: result
    )
    runner = Runner()
    with pytest.raises(ValueError, match="alignment failed"):
        grpo_loop.run_loop(*loop_files, runner=runner)
    state = json.loads((loop_files[2] / "state.json").read_text(encoding="utf-8"))
    assert state["current_export"] == str(loop_files[1])
    assert state["rounds"] == [] and state["optimizer_state"] is None
    assert not any("scripts/export_sft.py" in command for command in runner.commands)
