import json
from contextlib import nullcontext
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from pa_rl.training.grpo import (
    GrpoObjective,
    collate_turns,
    full_pass_groups,
    load_rollouts,
    run_grpo,
    turn_rows,
)
from pa_rl.training.settings import grpo_settings
from support import write_tiny_training_files

PROMPT = [1, 2, 4]
EPISODES = (
    ("t1", 0, 1.0, [(PROMPT, [3, 9])]),
    ("t1", 1, -1.0, [(PROMPT, [5, 9])]),
    ("t2", 0, 0.5, [([1, 6], [7, 9]), ([1, 6, 7, 9, 8], [3, 3, 9])]),
    ("t2", 1, -0.5, [([1, 6], [10, 9])]),
)


def test_two_publication_rounds_keep_adam_state_and_bound_updates(sampled_policy):
    from pa_rl.training.export import export_adapter

    p = sampled_policy
    config = {**p["grpo"], "epochs": 1, "max_updates": 1}
    first = p["root"] / "first-round"
    result = run_grpo(config, p["rollouts"], p["export"], first)
    assert result["steps"] == 1
    coverage = result["coverage"]
    assert coverage["candidate_turns"] == 5
    assert coverage["turn_visits"] == coverage["unique_turns"] == 4
    assert coverage["episodes_fully_used"] == 3
    assert coverage["candidate_action_tokens"] == 11
    assert coverage["unique_action_tokens"] == result["action_tokens"]
    exported = p["root"] / "first-published"
    policy = export_adapter(p["sft"], first / "adapter", exported)
    assert policy["policy_version"] != p["policy_version"]
    model = policy_model(p["sft"], first / "adapter")
    fresh = [sample(model, policy["policy_version"], *episode) for episode in EPISODES]
    rollouts = p["root"] / "fresh-rollouts.jsonl"
    rollouts.write_text(
        "".join(json.dumps(row) + "\n" for row in fresh), encoding="utf-8"
    )
    second = p["root"] / "second-round"
    updated = run_grpo(config, rollouts, exported, second, first / "optimizer_state.pt")
    assert updated["steps"] == 1
    assert updated["first_update"]["old_policy_kl"] == pytest.approx(0, abs=1e-4)
    checkpoint = torch.load(second / "optimizer_state.pt", weights_only=True)
    assert all(
        state["step"].item() == 2 for state in checkpoint["optimizer"]["state"].values()
    )
    with pytest.raises(ValueError, match="Optimizer state does not belong"):
        run_grpo(
            config,
            p["rollouts"],
            p["export"],
            p["root"] / "wrong-state",
            first / "optimizer_state.pt",
        )


def test_success_sft_filters_episodes_and_uses_masked_cross_entropy(sampled_policy):
    p = sampled_policy
    config = {
        **p["grpo"],
        "objective": "success_sft",
        "epochs": 1,
        "max_updates": 1,
        "cover_all_turns": True,
    }
    with pytest.raises(ValueError, match="objective"):
        grpo_settings({**config, "objective": "unknown"})
    with pytest.raises(ValueError, match="kl_beta"):
        grpo_settings({**config, "kl_beta": 0.01})
    path, version = p["rollouts"], p["policy_version"]
    with pytest.raises(ValueError, match="binary"):
        load_rollouts(path, version, 128, success_only=True)
    samples: list[dict] = [{**s, "reward": 0} for s in p["samples"]]

    def save():
        path.write_text(
            "".join(json.dumps(s) + "\n" for s in samples), encoding="utf-8"
        )

    save()
    with pytest.raises(ValueError, match="No successful"):
        load_rollouts(path, version, 128, success_only=True)
    samples[2]["reward"] = 1
    samples[2]["turns"][1]["response_loss_mask"][0] = 0
    save()
    rows, meta = load_rollouts(path, version, 128, success_only=True)
    assert [row["row_index"] for row in rows] == [0, 1]
    assert {row["episode_index"] for row in rows} == {2}
    assert meta["episodes"] == 4 and meta["selected_successes"] == 1
    assert meta["selected_tokens"] == 4
    objective = GrpoObjective(grpo_settings(config))
    batch = collate_turns(rows, 1)
    batch["advantages"].fill_(-9)
    loss, count = objective(p["model"], batch)
    assert count == 4
    mask = batch["labels"][:, 1:][:, batch["logit_positions"]] != -100
    expected = -batch["old_logprobs"][mask].sum()
    assert loss.item() == pytest.approx(expected.item(), abs=1e-4)
    out = p["root"] / "success-control"
    result = run_grpo(config, path, p["export"], out)
    assert result["action_tokens"] == 4
    assert result["coverage"]["episodes_fully_used"] == 1
    manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["objective"]["reference_policy"] is None
    public = p["root"] / "public"
    public.mkdir()
    versioned = {"kind": "rollout", "policy_version": version}
    (public / "manifest.json").write_text(
        json.dumps({**versioned, "config": {"split": "validation"}}),
        encoding="utf-8",
    )
    (public / "summary.json").write_text(
        json.dumps({**versioned, "status": "complete", "trainable_episodes": 4}),
        encoding="utf-8",
    )
    trace = public / "rollouts.jsonl"
    trace.write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="training split"):
        load_rollouts(trace, version, 128, success_only=True)


def test_full_pass_preserves_step_cap_and_covers_all_targets(sampled_policy):
    p = sampled_policy
    config = {
        **p["grpo"],
        "epochs": 1,
        "micro_batch_size": 1,
        "gradient_accumulation_steps": 2,
        "max_updates": 2,
        "cover_all_turns": True,
    }
    result = run_grpo(config, p["rollouts"], p["export"], p["root"] / "full-pass")
    assert result["steps"] == 2 and result["action_tokens"] == 11
    assert result["coverage"]["episodes_fully_used"] == 4
    assert result["coverage"]["turn_visits"] == result["coverage"]["unique_turns"] == 5
    assert result["first_update"]["microbatches"] == 3
    assert result["last_update"]["microbatches"] == 2
    for change in [{"epochs": 2}, {"max_updates": None}, {"cover_all_turns": "yes"}]:
        with pytest.raises(ValueError, match="cover_all_turns"):
            grpo_settings({**config, **change})


@pytest.mark.parametrize("turns", [350, 640, 616, 584])
def test_full_pass_replays_archived_turn_counts(turns):
    sizes = full_pass_groups(turns, 8)
    assert len(sizes) == 8 and sum(sizes) == turns
    assert max(sizes) - min(sizes) <= 1


@pytest.mark.parametrize(
    "key,value",
    [
        ("clip_low", None),
        ("clip_high", "0.2"),
        ("kl_beta", True),
        ("clip_low", float("nan")),
        ("clip_high", float("inf")),
    ],
)
def test_grpo_rejects_invalid_numeric_settings_before_model_loading(key, value):
    path = Path(__file__).resolve().parents[1] / "configs/grpo/a800_1gpu.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match=f"{key} must be a finite number"):
        grpo_settings({**config, key: value})


def policy_model(config, adapter):
    from peft import PeftModel

    from pa_rl.training.lora import load_base_model

    base = load_base_model(config["model"], torch.float32, "eager")
    return PeftModel.from_pretrained(base, adapter).eval()


def response_scores(model, prompt, response):
    from pa_rl.training.logprob_alignment import response_logprobs

    return response_logprobs(model, prompt, response, torch.device("cpu"), nullcontext)


def sample(model, policy_version, task_id, seed, advantage, turns):
    return {
        "sample_format": "token_turns_v1",
        "task_id": task_id,
        "seed": seed,
        "policy_version": policy_version,
        "reward": advantage,
        "advantage": advantage,
        "turns": [
            {
                "format": "token_turn_v1",
                "policy_version": policy_version,
                "on_policy_eligible": True,
                "prompt_token_ids": prompt,
                "response_token_ids": response,
                "response_logprobs": response_scores(model, prompt, response),
                "response_loss_mask": [1] * len(response),
            }
            for prompt, response in turns
        ],
    }


@pytest.fixture
def sampled_policy(tmp_path):
    from pa_rl.training.export import export_adapter
    from pa_rl.training.sft import run_training

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    config, dataset = write_tiny_training_files(tmp_path)
    run_training(config, dataset, tmp_path / "sft", max_steps=2)
    adapter = tmp_path / "sft/adapter"
    export = tmp_path / "export"
    policy_version = export_adapter(config, adapter, export)["policy_version"]
    model = policy_model(config, adapter)
    samples = [sample(model, policy_version, *episode) for episode in EPISODES]
    rollouts = tmp_path / "rollouts.jsonl"
    rollouts.write_text(
        "".join(json.dumps(row) + "\n" for row in samples), encoding="utf-8"
    )
    grpo = {
        **{
            key: config[key]
            for key in (
                "model",
                "device",
                "dtype",
                "attention_implementation",
                "gradient_checkpointing",
                "lora",
                "max_length",
                "weight_decay",
                "max_grad_norm",
                "test_fixture",
            )
        },
        "micro_batch_size": 2,
        "gradient_accumulation_steps": 2,
        "epochs": 4,
        "learning_rate": 0.05,
        "warmup_ratio": 0.0,
    }
    yield {
        "sft": config,
        "grpo": grpo,
        "adapter": adapter,
        "export": export,
        "policy_version": policy_version,
        "model": model,
        "samples": samples,
        "rollouts": rollouts,
        "root": tmp_path,
    }
    torch.set_num_threads(previous_threads)


def test_turn_rows_supervise_sampled_tokens_and_keep_their_logprobs(sampled_policy):
    version = sampled_policy["policy_version"]
    rows = [row for s in sampled_policy["samples"] for row in turn_rows(s, version)]
    assert [row["id"] for row in rows] == [
        "t1:0:0",
        "t1:1:0",
        "t2:0:0",
        "t2:0:1",
        "t2:1:0",
    ]
    first = rows[0]
    assert first["input_ids"] == [*PROMPT, 3, 9]
    assert first["labels"] == [-100, -100, -100, 3, 9]
    assert first["old_logprobs"][:3] == [0.0, 0.0, 0.0] and first["advantage"] == 1.0
    batch = collate_turns([rows[0], rows[3]], 1)
    mask = batch["labels"][:, 1:][:, batch["logit_positions"]] != -100
    assert mask.sum().item() == batch["num_target_tokens"] == 5
    for index, row in enumerate((rows[0], rows[3])):
        expected = torch.tensor(row["old_logprobs"][-row["action_tokens"] :])
        torch.testing.assert_close(batch["old_logprobs"][index][mask[index]], expected)
    assert batch["advantages"].tolist() == [1.0, 0.5]
    padding = collate_turns([rows[0], {**rows[1], "zero_loss": True}], 1)
    assert padding["num_target_tokens"] == 2


def test_objective_at_the_sampling_policy_is_the_advantage_weighted_gradient(
    sampled_policy,
):
    version = sampled_policy["policy_version"]
    rows = [row for s in sampled_policy["samples"] for row in turn_rows(s, version)]
    settings = grpo_settings(sampled_policy["grpo"])
    objective = GrpoObjective(settings)
    model = sampled_policy["model"]
    batch = collate_turns(rows, 1)
    numerator, count = objective(model, batch)
    expected = -sum(row["advantage"] * row["action_tokens"] for row in rows)
    assert count.item() == sum(row["action_tokens"] for row in rows) == 11
    assert numerator.item() == pytest.approx(expected, abs=1e-4)
    totals = objective.totals
    assert totals["tokens"] == 11 and totals["clipped"] == 0
    assert totals["old_minus_new"] == pytest.approx(0, abs=1e-4)
    assert totals["ratio"] == pytest.approx(11, abs=1e-4)
    assert totals["entropy"] > 0
    objective.reset()
    assert set(objective.totals.values()) == {0.0}


def test_grpo_update_moves_logprobs_with_the_advantage_sign(sampled_policy):
    from pa_rl.training.export import export_adapter

    root = sampled_policy["root"]
    result = run_grpo(
        sampled_policy["grpo"],
        sampled_policy["rollouts"],
        sampled_policy["export"],
        root / "grpo",
    )
    metrics = [
        json.loads(line)
        for line in (root / "grpo/metrics.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    manifest = json.loads((root / "grpo/run_manifest.json").read_text(encoding="utf-8"))
    assert result["steps"] == len(metrics) == 8
    assert result["nonzero_gradient_steps"] == 8 and result["skipped_empty_groups"] == 0
    assert (
        result["changed_adapter_tensors"] > 0 and result["frozen_parameters_unchanged"]
    )
    assert result["adapter_reload_max_abs_diff"] <= 1e-5
    assert metrics[0]["old_policy_kl"] == pytest.approx(0, abs=1e-4)
    assert metrics[0]["mean_ratio"] == pytest.approx(1, abs=1e-4)
    assert metrics[0]["clip_fraction"] == 0 and metrics[0]["entropy"] > 0
    assert sum(m["action_tokens"] for m in metrics) == result["action_tokens"] == 44
    coverage = result["coverage"]
    assert coverage["episodes_fully_used"] == coverage["episodes_touched"] == 4
    assert coverage["unique_turns"] == 5 and coverage["turn_visits"] == 20
    assert coverage["unique_turns_by_task"] == {"t1": 2, "t2": 3}
    assert coverage["action_token_visits"] == 44
    assert coverage["unique_action_tokens"] == 11
    assert manifest["rollouts"] == {
        "episodes": 4,
        "tasks": 2,
        "turns": 5,
        "action_tokens": 11,
        "input_tokens": 26,
        "mean_advantage": 0.0,
        "positive_advantage_episodes": 2,
        "negative_advantage_episodes": 2,
        "mean_reward": 0.0,
        "skipped_overlength_turns": 0,
        "skipped_empty_mask_turns": 0,
    }
    assert (
        manifest["sampling_policy"]["policy_version"]
        == sampled_policy["policy_version"]
    )
    updated = policy_model(sampled_policy["sft"], root / "grpo/adapter")
    before, after = sampled_policy["model"], updated
    for task_id, _, advantage, turns in EPISODES:
        prompt, response = turns[0]
        change = (
            response_scores(after, prompt, response)[0]
            - (response_scores(before, prompt, response)[0])
        )
        assert change * advantage > 0, (task_id, advantage, change)
    republished = export_adapter(
        sampled_policy["sft"], root / "grpo/adapter", root / "export-updated"
    )
    assert republished["policy_version"] != sampled_policy["policy_version"]
    with pytest.raises(FileExistsError):
        run_grpo(
            sampled_policy["grpo"],
            sampled_policy["rollouts"],
            sampled_policy["export"],
            root / "grpo",
        )


def test_rollouts_from_another_policy_or_modified_sampling_are_rejected(
    sampled_policy,
):
    version = sampled_policy["policy_version"]
    good = sampled_policy["samples"][0]
    turn = good["turns"][0]

    def rows(sample):
        return list(turn_rows(sample, version))

    assert len(rows(good)) == 1
    with pytest.raises(ValueError, match="exported policy"):
        list(turn_rows(good, "another-policy"))
    with pytest.raises(ValueError, match="unmodified sample"):
        rows({**good, "turns": [{**turn, "on_policy_eligible": False}]})
    with pytest.raises(ValueError, match="unmodified sample"):
        rows({**good, "turns": [{**turn, "policy_version": "stale"}]})
    with pytest.raises(ValueError, match="must align"):
        rows({**good, "turns": [{**turn, "response_logprobs": [-0.1]}]})
    with pytest.raises(ValueError, match="finite and nonpositive"):
        rows({**good, "turns": [{**turn, "response_logprobs": [0.5, -0.1]}]})
    with pytest.raises(ValueError, match="finite number"):
        rows({**good, "advantage": None})
    with pytest.raises(ValueError, match="no generated turns"):
        rows({**good, "turns": []})
    masked = {**good, "turns": [{**turn, "response_loss_mask": [0, 0]}]}
    path = sampled_policy["root"] / "edge.jsonl"
    path.write_text(
        json.dumps(good) + "\n" + json.dumps(masked) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="refuse partial trajectory"):
        load_rollouts(path, version, 4)
    kept, summary = load_rollouts(path, version, 16)
    assert len(kept) == 1 and summary["skipped_empty_mask_turns"] == 1
    mixed = {**good, "turns": [turn, {**turn, "prompt_token_ids": [1] * 16}]}
    path.write_text(json.dumps(mixed), encoding="utf-8")
    with pytest.raises(ValueError, match="refuse partial trajectory"):
        run_grpo(
            {**sampled_policy["grpo"], "max_length": 16},
            path,
            sampled_policy["export"],
            sampled_policy["root"] / "empty",
        )
    with pytest.raises(ValueError, match="Unknown GRPO settings"):
        grpo_settings({**sampled_policy["grpo"], "eval_steps": 1})


@pytest.mark.parametrize("name", ["adapter_model.safetensors", "adapter_config.json"])
def test_grpo_refuses_changed_sampling_inputs(sampled_policy, name):
    p = sampled_policy
    (p["adapter"] / name).write_bytes(b"changed")
    with pytest.raises(ValueError, match="weights or configuration differ"):
        run_grpo(p["grpo"], p["rollouts"], p["export"], p["root"] / "updated")


def test_grpo_refuses_failed_collection_and_inconsistent_scaling(sampled_policy):
    p = sampled_policy
    cfg = p["grpo"]
    (p["root"] / "FAILED").touch()
    with pytest.raises(ValueError, match="Partial failed collection"):
        run_grpo(cfg, p["rollouts"], p["export"], p["root"] / "updated")
    (p["root"] / "FAILED").unlink()
    with pytest.raises(ValueError, match="lora_alpha differs"):
        run_grpo(
            {**cfg, "lora": {**cfg["lora"], "lora_alpha": 99}},
            p["rollouts"],
            p["export"],
            p["root"] / "updated",
        )
    with pytest.raises(ValueError, match="zero LoRA dropout"):
        grpo_settings({**cfg, "lora": {**cfg["lora"], "lora_dropout": 0.05}})
