from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import time
from functools import partial
from hashlib import sha256
from itertools import islice
from pathlib import Path
from typing import Any

from ..harness.tokenizer import load_tokenizer
from ..rl.grpo import grpo_token_terms
from ..runtime.vllm_server import read_export_manifest
from .distributed import RankBatchSampler, TrainingContext, ZeroLossPadding
from .export import verify_sampling_adapter
from .lora import (
    UpdateAcceptance,
    accumulated_update,
    adapter_reload_difference,
    build_lora_model,
    build_optimizer,
    load_adapter_weights,
    lora_parameters,
    to_device,
    training_precision,
)
from .settings import grpo_settings
from .sft_data import collate_targets
from .token_cache import LengthBucketSampler

TURN_FIELDS = (
    "prompt_token_ids",
    "response_token_ids",
    "response_logprobs",
    "response_loss_mask",
)


def turn_rows(sample: dict, policy_version: str):
    if (
        sample.get("sample_format") != "token_turns_v1"
        or sample.get("policy_version") != policy_version
    ):
        raise ValueError("Rollout samples must be token turns from the exported policy")
    advantage = sample.get("advantage")
    if (
        isinstance(advantage, bool)
        or not isinstance(advantage, (int, float))
        or not math.isfinite(advantage)
    ):
        raise ValueError("Rollout advantage must be a finite number")
    if not sample.get("turns"):
        raise ValueError("Rollout sample has no generated turns")
    for index, turn in enumerate(sample["turns"]):
        if (
            turn.get("format") != "token_turn_v1"
            or turn.get("policy_version") != policy_version
            or not turn.get("on_policy_eligible")
        ):
            raise ValueError(
                "Every turn must be an unmodified sample from the exported policy"
            )
        prompt, response, logprobs, mask = (turn.get(key) for key in TURN_FIELDS)
        if (
            not prompt
            or not response
            or not isinstance(logprobs, list)
            or not isinstance(mask, list)
            or not len(response) == len(logprobs) == len(mask)
        ):
            raise ValueError("Turn tokens, logprobs, and loss mask must align")
        if any(type(token) is not int or token < 0 for token in prompt + response):
            raise ValueError("Turn token IDs must be nonnegative integers")
        if any(flag not in (0, 1) for flag in mask):
            raise ValueError("Turn loss mask must be binary")
        if any(
            type(value) not in (int, float) or not math.isfinite(value) or value > 1e-6
            for value in logprobs
        ):
            raise ValueError("Sampled logprobs must be finite and nonpositive")
        yield {
            "id": f"{sample['task_id']}:{sample['seed']}:{index}",
            "input_ids": prompt + response,
            "labels": [-100] * len(prompt)
            + [
                token if flag else -100
                for token, flag in zip(response, mask, strict=True)
            ],
            "old_logprobs": [0.0] * len(prompt) + [float(value) for value in logprobs],
            "advantage": float(advantage),
            "action_tokens": sum(mask),
        }


def load_rollouts(
    path: Path, policy_version: str, max_length: int, *, success_only: bool = False
):
    if (path.parent / "FAILED").exists():
        raise ValueError("Partial failed collection cannot enter the learner")
    manifest_path = path.parent / "manifest.json"
    manifest = {}
    if path.name == "rollouts.jsonl" and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    public = manifest.get("kind") in ("rollout", "eval")
    rows, advantages, rewards, tasks = [], [], [], set()
    selected = set()
    counts = {"skipped_overlength_turns": 0, "skipped_empty_mask_turns": 0}
    raw = path.read_bytes()
    for line in raw.splitlines():
        if not line.strip():
            continue
        sample = json.loads(line.decode("utf-8"))
        public = public or sample.get("check_type") == "tau2_official"
        candidates = list(turn_rows(sample, policy_version))
        advantages.append(float(sample["advantage"]))
        tasks.add(sample["task_id"])
        reward = sample.get("reward")
        if success_only:
            if type(reward) not in (int, float) or reward not in (0, 1):
                raise ValueError("Success filtering requires binary episode rewards")
            if reward == 1:
                selected.add(len(advantages) - 1)
        if type(reward) in (int, float):
            rewards.append(float(reward))
        for row in candidates:
            if len(row["input_ids"]) > max_length:
                raise ValueError(
                    "Sampled trajectory exceeds learner context; refuse partial trajectory training"
                )
            elif not row["action_tokens"]:
                counts["skipped_empty_mask_turns"] += 1
            else:
                row["episode_index"] = len(advantages) - 1
                row["row_index"] = len(rows)
                rows.append(row)
    if public:
        summary_path = path.parent / "summary.json"
        if not summary_path.is_file() or not manifest_path.is_file():
            raise ValueError(
                "Public rollouts require a completed collection summary and manifest"
            )
        collection = json.loads(summary_path.read_text(encoding="utf-8"))
        if not manifest:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            any(
                record.get("kind") != "rollout"
                or record.get("policy_version") != policy_version
                for record in (manifest, collection)
            )
            or collection.get("status") != "complete"
            or collection.get("trainable_episodes") != len(advantages)
            or (
                "rollouts_sha256" in collection
                and collection["rollouts_sha256"] != sha256(raw).hexdigest()
            )
        ):
            raise ValueError("Public rollouts differ from the completed collection")
        if success_only and manifest.get("config", {}).get("split") != "train":
            raise ValueError("Success filtering requires the public training split")
    elif path.with_suffix(".episodes.jsonl").is_file():
        summary_path = path.with_suffix(".summary.json")
        if not summary_path.is_file():
            raise ValueError("Async rollouts require a completed collection summary")
        collection = json.loads(summary_path.read_text(encoding="utf-8"))
        if (
            collection.get("kind") != "rollout"
            or collection.get("policy_version") != policy_version
            or collection.get("training_samples") != len(advantages)
        ):
            raise ValueError("Async rollouts differ from the completed collection")
    summary = {
        "episodes": len(advantages),
        "tasks": len(tasks),
        "turns": len(rows),
        "action_tokens": sum(row["action_tokens"] for row in rows),
        "input_tokens": sum(len(row["input_ids"]) for row in rows),
        "mean_advantage": sum(advantages) / len(advantages) if advantages else None,
        "positive_advantage_episodes": sum(value > 0 for value in advantages),
        "negative_advantage_episodes": sum(value < 0 for value in advantages),
        "mean_reward": sum(rewards) / len(rewards) if rewards else None,
        **counts,
    }
    if success_only:
        rows = [row for row in rows if row["episode_index"] in selected]
        if not rows:
            raise ValueError("No successful episodes with training targets")
        for index, row in enumerate(rows):
            row["row_index"] = index
        summary["selected_successes"] = len(selected)
        summary["selected_turns"] = len(rows)
        summary["selected_tokens"] = sum(row["action_tokens"] for row in rows)
    return rows, summary


def full_pass_groups(microbatches, steps):
    base, extra = divmod(microbatches, steps)
    return [base + int(i < extra) for i in range(steps)]


def update_coverage(rows, visits):
    episodes = {}
    task_counts = {}
    for row, count in zip(rows, visits, strict=True):
        task = row["id"].rsplit(":", 2)[0]
        used = count > 0
        task_counts[task] = task_counts.get(task, 0) + int(used)
        episode = episodes.setdefault(row["episode_index"], [0, 0])
        episode[0] += 1
        episode[1] += int(used)
    return {
        "tasks": len(task_counts),
        "tasks_touched": sum(n > 0 for n in task_counts.values()),
        "unique_turns_by_task": task_counts,
        "episodes_with_targets": len(episodes),
        "episodes_touched": sum(n > 0 for _, n in episodes.values()),
        "episodes_fully_used": sum(n == total for total, n in episodes.values()),
        "candidate_turns": len(rows),
        "turn_visits": sum(visits),
        "unique_turns": sum(n > 0 for n in visits),
        "candidate_action_tokens": sum(row["action_tokens"] for row in rows),
        "unique_action_tokens": sum(
            row["action_tokens"] for row, n in zip(rows, visits, strict=True) if n
        ),
        "action_token_visits": sum(
            row["action_tokens"] * n for row, n in zip(rows, visits, strict=True)
        ),
    }


def collate_turns(rows: list[dict], pad_token_id: int):
    import torch
    from torch.nn.utils.rnn import pad_sequence

    batch = collate_targets(rows, pad_token_id)
    batch["row_indices"] = [
        row["row_index"]
        for row in rows
        if "row_index" in row and not row.get("zero_loss")
    ]
    old = pad_sequence(
        [torch.tensor(row["old_logprobs"], dtype=torch.float32) for row in rows],
        batch_first=True,
    )
    batch["old_logprobs"] = old[:, 1:][:, batch["logit_positions"]]
    batch["advantages"] = torch.tensor(
        [row["advantage"] for row in rows], dtype=torch.float32
    )
    return batch


class GrpoObjective:
    DIAGNOSTICS = ("tokens", "old_minus_new", "ratio", "clipped", "entropy")

    def __init__(self, settings: dict):
        self.clip_low = settings["clip_low"]
        self.clip_high = settings["clip_high"]
        self.beta = settings["kl_beta"]
        self.success_sft = settings["objective"] == "success_sft"
        self.totals = dict.fromkeys(self.DIAGNOSTICS, 0.0)

    def reset(self) -> None:
        self.totals = dict.fromkeys(self.DIAGNOSTICS, 0.0)

    def __call__(self, model, batch):
        import torch

        positions = batch["logit_positions"]
        logits = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            use_cache=False,
            logits_to_keep=positions,
        ).logits.float()
        targets = batch["labels"][:, 1:][:, positions]
        mask = targets != -100
        log_probs = torch.log_softmax(logits, dim=-1)
        logp = log_probs.gather(-1, targets.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        old = batch["old_logprobs"]
        terms = (
            -logp
            if self.success_sft
            else grpo_token_terms(
                logp,
                old,
                old,
                batch["advantages"],
                self.clip_low,
                self.clip_high,
                self.beta,
            )
        )
        weights = mask.to(terms.dtype)
        with torch.no_grad():
            ratio = torch.exp(logp - old)
            outside = (ratio < 1 - self.clip_low) | (ratio > 1 + self.clip_high)
            entropy = -(log_probs.exp() * log_probs).sum(-1)
            for key, value in zip(
                self.DIAGNOSTICS,
                (
                    weights,
                    (old - logp) * weights,
                    ratio * weights,
                    (outside & mask).to(terms.dtype),
                    entropy * weights,
                ),
                strict=True,
            ):
                self.totals[key] += value.sum().item()
        return (terms * weights).sum(), mask.sum()


def run_grpo(
    config: dict,
    rollouts: Path,
    export: Path,
    output: Path,
    optimizer_state: Path | None = None,
) -> dict:
    settings = grpo_settings(config)
    context = TrainingContext(settings["device"])
    try:
        return _run_grpo(settings, rollouts, export, output, context, optimizer_state)
    finally:
        context.close()


def _run_grpo(settings, rollouts, export, output, context, optimizer_state=None):
    import torch
    from peft import LoraConfig
    from transformers import set_seed

    expected_world_size = settings["expected_world_size"]
    if expected_world_size is not None and expected_world_size != context.world_size:
        raise ValueError("Launched process count differs from the GRPO profile")
    if output.exists():
        raise FileExistsError(output)
    policy = read_export_manifest(export)
    if policy is None:
        raise ValueError("GRPO requires the export manifest of the sampling policy")
    if policy["base_model"] != settings["model"]:
        raise ValueError("Base model differs from the exported sampling policy")
    adapter = verify_sampling_adapter(policy)
    weights = adapter / "adapter_model.safetensors"
    rows, summary = load_rollouts(
        rollouts,
        policy["policy_version"],
        settings["max_length"],
        success_only=settings["objective"] == "success_sft",
    )
    if not rows:
        raise ValueError("Rollouts contain no trainable turns")
    tokenizer = load_tokenizer(export, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        raise ValueError("The sampling policy tokenizer requires a padding token")
    device = context.device
    dtype, autocast = training_precision(settings["dtype"], device)
    set_seed(settings["seed"])
    adapter_config = LoraConfig.from_pretrained(str(adapter))
    requested = LoraConfig(task_type="CAUSAL_LM", **settings["lora"]).to_dict()
    saved = adapter_config.to_dict()
    for name in settings["lora"]:
        if name != "lora_dropout" and requested[name] != saved[name]:
            raise ValueError(
                f"GRPO LoRA setting {name} differs from the sampling adapter"
            )
    adapter_config.inference_mode = False
    adapter_config.lora_dropout = 0.0
    model = build_lora_model(settings, device, dtype, adapter_config=adapter_config)
    load_adapter_weights(model, weights)
    verify_sampling_adapter(policy)
    training_model = context.wrap(model)
    trainable = lora_parameters(model)
    acceptance = UpdateAcceptance(model, trainable)
    micro, accumulation = (
        settings["micro_batch_size"],
        settings["gradient_accumulation_steps"],
    )
    microbatches = math.ceil(len(rows) / (micro * context.world_size))
    steps = settings["epochs"] * math.ceil(microbatches / accumulation)
    if settings["max_updates"] is not None:
        steps = min(steps, settings["max_updates"])
    full_pass = (
        full_pass_groups(microbatches, steps) if settings["cover_all_turns"] else None
    )
    optimizer, scheduler = build_optimizer(settings, trainable, device, steps)
    optimizer_contract = {
        key: settings[key] for key in ("model", "lora", "learning_rate", "weight_decay")
    }
    if settings["objective"] == "success_sft":
        optimizer_contract["objective"] = "success_sft"
    optimizer_contract["parameters"] = [name for name, _ in trainable]
    if optimizer_state is not None:
        state = torch.load(optimizer_state, map_location=device, weights_only=True)
        if (
            state["contract"] != optimizer_contract
            or state["adapter_sha256"]
            != policy["adapter_files"]["adapter_model.safetensors"]
        ):
            raise ValueError(
                "Optimizer state does not belong to the sampling adapter and settings"
            )
        initial_lrs = scheduler.get_last_lr()
        optimizer.load_state_dict(state["optimizer"])
        for group, lr in zip(optimizer.param_groups, initial_lrs, strict=True):
            group["lr"] = lr
    sampler = LengthBucketSampler(
        [len(row["input_ids"]) for row in rows],
        micro * context.world_size,
        settings["seed"],
        settings["length_bucket_size"],
    )
    padded: Any = ZeroLossPadding(rows)
    loader: Any = torch.utils.data.DataLoader(
        padded,
        batch_sampler=RankBatchSampler(sampler, context.rank, context.world_size),
        collate_fn=partial(collate_turns, pad_token_id=tokenizer.pad_token_id),
    )
    objective = GrpoObjective(settings)
    run = {
        "config": settings,
        "max_steps": steps,
        "full_pass_microbatches_per_update": full_pass,
        "test_fixture": settings["test_fixture"],
        "model": settings["model"],
        "rollouts_sha256": sha256(rollouts.read_bytes()).hexdigest(),
        "rollouts": summary,
        "sampling_policy": {
            "policy_version": policy["policy_version"],
            "served_model_name": policy["served_model_name"],
            "adapter_sha256": policy["adapter_files"]["adapter_model.safetensors"],
        },
        "objective": {
            "family": "Cross-entropy on successful sampled episodes"
            if objective.success_sft
            else "GRPO clipped surrogate with asymmetric clipping",
            "aggregation": "token average over each accumulation group",
            "reference_policy": None if objective.success_sft else "sampling policy",
        },
        "optimizer_state_from": str(optimizer_state)
        if optimizer_state is not None
        else None,
        "trainable_parameters": sum(p.numel() for _, p in trainable),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "peft", "accelerate")
        },
        "device": str(device),
        "world_size": context.world_size,
        "gpu_name": torch.cuda.get_device_name() if device.type == "cuda" else None,
    }
    if context.primary:
        output.mkdir(parents=True)
    context.barrier()
    if context.primary:
        (output / "run_manifest.json").write_text(
            json.dumps(run, indent=2) + "\n", encoding="utf-8"
        )
    start = time.perf_counter()
    update, action_tokens, nonzero_gradient_steps, skipped_groups = 0, 0, 0, 0
    metrics = []
    visits = [0] * len(rows)
    for epoch in range(settings["epochs"]):
        sampler.epoch = epoch
        iterator = iter(loader)
        while update < steps:
            size = full_pass[update] if full_pass is not None else accumulation
            group = list(islice(iterator, size))
            if not group:
                break
            token_count = sum(batch["num_target_tokens"] for batch in group)
            token_count = int(context.reduce([token_count])[0])
            if not token_count:
                skipped_groups += 1
                continue
            objective.reset()
            loss_total, gradient_norm = accumulated_update(
                context,
                training_model,
                optimizer,
                scheduler,
                trainable,
                group,
                token_count,
                objective,
                autocast,
                settings["max_grad_norm"],
                update + 1,
            )
            update += 1
            for batch in group:
                for index in batch["row_indices"]:
                    visits[index] += 1
            action_tokens += token_count
            nonzero_gradient_steps += int(gradient_norm > 0)
            totals = dict(
                zip(
                    objective.DIAGNOSTICS,
                    context.reduce(list(objective.totals.values())),
                    strict=True,
                )
            )
            metrics.append(
                {
                    "step": update,
                    "epoch": epoch,
                    "loss": context.reduce([loss_total.item()])[0] / token_count,
                    "action_tokens": token_count,
                    "microbatches": len(group),
                    "grad_norm": float(gradient_norm),
                    "old_policy_kl": totals["old_minus_new"] / totals["tokens"],
                    "mean_ratio": totals["ratio"] / totals["tokens"],
                    "clip_fraction": totals["clipped"] / totals["tokens"],
                    "entropy": totals["entropy"] / totals["tokens"],
                    "next_learning_rate": scheduler.get_last_lr()[0],
                }
            )
            if context.primary:
                print(json.dumps(metrics[-1]), flush=True)
        if update >= steps:
            break
    coverage = update_coverage(rows, [int(n) for n in context.reduce(visits)])
    if coverage["action_token_visits"] != action_tokens:
        raise RuntimeError("Consumed GRPO targets differ from optimizer token counts")
    if full_pass is not None and (
        coverage["unique_turns"] != len(rows) or coverage["turn_visits"] != len(rows)
    ):
        raise RuntimeError(
            "Full GRPO pass must consume each trainable turn exactly once"
        )
    changed, frozen_unchanged = acceptance.check()
    if not changed or not frozen_unchanged or not nonzero_gradient_steps:
        raise RuntimeError("Parameter update/freeze acceptance failed")
    updated = output / "adapter"
    if context.primary:
        (output / "metrics.jsonl").write_text(
            "".join(json.dumps(metric) + "\n" for metric in metrics),
            encoding="utf-8",
            newline="\n",
        )
        model.save_pretrained(updated)
        tokenizer.save_pretrained(updated)
        torch.save(
            {
                "contract": optimizer_contract,
                "adapter_sha256": sha256(
                    (updated / "adapter_model.safetensors").read_bytes()
                ).hexdigest(),
                "optimizer": optimizer.state_dict(),
            },
            output / "optimizer_state.pt",
        )
    context.barrier()
    probe = to_device(collate_turns([rows[0]], tokenizer.pad_token_id), device)

    def probe_logits(candidate):
        candidate.eval()
        with torch.no_grad(), autocast():
            return (
                candidate(
                    input_ids=probe["input_ids"],
                    attention_mask=probe["attention_mask"],
                    use_cache=False,
                    logits_to_keep=probe["logit_positions"],
                )
                .logits.float()
                .cpu()
            )

    del training_model
    difference = adapter_reload_difference(model, updated, probe_logits, device, dtype)
    result = {
        "steps": update,
        "coverage": coverage,
        "nonzero_gradient_steps": nonzero_gradient_steps,
        "skipped_empty_groups": skipped_groups,
        "action_tokens": action_tokens,
        "changed_adapter_tensors": changed,
        "frozen_parameters_unchanged": frozen_unchanged,
        "adapter_reload_max_abs_diff": difference,
        "first_update": metrics[0],
        "last_update": metrics[-1],
        "sampling_policy_version": policy["policy_version"],
        "elapsed_seconds": time.perf_counter() - start,
        "gpu_training_verified": device.type == "cuda",
        "test_fixture": settings["test_fixture"],
        "world_size": context.world_size,
    }
    if context.primary:
        (output / "result.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Update a LoRA policy with GRPO from frozen-policy token rollouts."
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--rollouts", required=True, type=Path)
    parser.add_argument(
        "--export",
        required=True,
        type=Path,
        help="Export directory of the policy that sampled the rollouts",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--optimizer-state", type=Path)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    result = run_grpo(
        config, args.rollouts, args.export, args.output, args.optimizer_state
    )
    if int(os.environ.get("RANK", "0")) == 0:
        print(json.dumps(result, indent=2))
