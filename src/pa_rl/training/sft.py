from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import time
from collections import Counter
from contextlib import nullcontext
from functools import partial
from hashlib import sha256
from itertools import islice
from pathlib import Path
from typing import Any

from ..harness.tokenizer import load_tokenizer
from .distributed import RankBatchSampler, TrainingContext, ZeroLossPadding
from .lora import (
    UpdateAcceptance,
    accumulated_update,
    adapter_reload_difference,
    build_lora_model,
    build_optimizer,
    load_checkpoint,
    lora_parameters,
    restore_rng,
    resume_contract,
    save_checkpoint,
    to_device,
    training_precision,
)
from .settings import sft_settings
from .sft_data import (
    collate_targets,
    read_verified_split,
    source_selection,
    tokenizer_fingerprint,
    validate_token_row,
)
from .token_cache import LengthBucketSampler, TokenCacheDataset


def masked_causal_loss_sum(logits, labels):
    import torch.nn.functional as F

    targets = labels[:, 1:]
    count = (targets != -100).sum()
    if count.item() == 0:
        raise ValueError("No supervised next tokens")
    return F.cross_entropy(
        logits[:, :-1].float().reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        ignore_index=-100,
        reduction="sum",
    ), count


def model_loss_sum(model, batch):
    import torch.nn.functional as F

    labels = batch["labels"][:, 1:]
    positions = batch["logit_positions"]
    logits = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        use_cache=False,
        logits_to_keep=positions,
    ).logits
    targets = labels[:, positions]
    loss = F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )
    return loss, (targets != -100).sum()


def evaluate(model, rows, pad_token_id: int, device, autocast, context):
    import torch

    model.eval()
    numerator, denominator = 0.0, 0
    with torch.no_grad():
        for row in rows[context.rank :: context.world_size]:
            batch = to_device(collate_targets([row], pad_token_id), device)
            with autocast():
                loss, count = model_loss_sum(model, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite validation loss")
            numerator += loss.item()
            denominator += count.item()
    numerator, denominator = context.reduce([numerator, denominator])
    return numerator / denominator


def load_sft_splits(dataset: Path, manifest: dict):
    rows: dict[str, Any]
    metadata: dict[str, Any]
    if manifest["format"] == "assistant_target_cache_v1":
        rows = {
            s: TokenCacheDataset(dataset, s, manifest) for s in ("train", "validation")
        }
        metadata = {s: rows[s].records for s in rows}
    elif manifest["format"] == "assistant_target_tokens_v1":
        rows = {
            s: read_verified_split(dataset, s, manifest)
            for s in ("train", "validation")
        }
        metadata = rows
        for split in rows.values():
            for row in split:
                validate_token_row(row, manifest)
    else:
        raise ValueError("Unsupported SFT dataset format")
    if not all(len(v) for v in rows.values()) or {
        r["group_id"] for r in metadata["train"]
    } & {r["group_id"] for r in metadata["validation"]}:
        raise ValueError("Train/validation must be nonempty and group-disjoint")
    return rows


def run_training(
    config: dict,
    dataset: Path,
    output: Path,
    max_steps: int | None = None,
    resume_from: Path | None = None,
) -> dict:
    settings = sft_settings(config)
    context = TrainingContext(settings["device"])
    try:
        return _run_training(
            config, settings, dataset, output, max_steps, context, resume_from
        )
    finally:
        context.close()


def verify_source_selection(settings: dict, manifest: dict, dataset: Path):
    if "source_selection" in manifest:
        if manifest["source_selection"] != source_selection(settings):
            raise ValueError("SFT source selection differs from tokenized dataset")
        return
    for split in ("train", "validation"):
        limits = settings[f"{split}_source_limits"]
        if not limits and not manifest.get("source_revisions"):
            continue
        selected = (
            manifest.get("splits", {}).get(split, {}).get("selected_conversations")
        )
        error = f"Legacy {split} source selection cannot confirm configured limits; tokenize into a fresh directory"
        if selected is None or not limits:
            raise ValueError(error)
        if manifest["format"] == "assistant_target_cache_v1":
            records = json.loads(
                (dataset / f"{split}.index.json").read_text(encoding="utf-8")
            )
            conversations = {
                (row.get("source"), row.get("conversation_id")) for row in records
            }
        else:
            with (dataset / f"{split}.jsonl").open(encoding="utf-8") as stream:
                rows = (json.loads(line) for line in stream if line.strip())
                conversations = {
                    (row.get("source"), row.get("conversation_id")) for row in rows
                }
        counts = Counter(source for source, _ in conversations)
        if (
            selected != len(conversations)
            or any(not source or not cid for source, cid in conversations)
            or counts != Counter(limits)
        ):
            raise ValueError(error)


def read_dataset_contract(settings: dict, dataset: Path):
    manifest_path = dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest["format"]
        not in ("assistant_target_tokens_v1", "assistant_target_cache_v1")
        or (dataset / "FAILED").exists()
    ):
        raise ValueError("Token preparation must have completed successfully")
    if manifest["model"] != settings["model"]:
        raise ValueError("Model revision differs from tokenized dataset")
    if (
        settings["template_kwargs"] != manifest["template_kwargs"]
        or settings["max_length"] != manifest["max_length"]
    ):
        raise ValueError("Template/length configuration differs from tokenized dataset")
    if settings["sample_mode"] != manifest.get("sample_mode", "assistant"):
        raise ValueError("SFT sampling mode differs from tokenized dataset")
    verify_source_selection(settings, manifest, dataset)
    expected, applied = (
        settings["benchmark_exclusion"],
        manifest.get("benchmark_overlap_audit"),
    )
    applied = applied if isinstance(applied, dict) else None
    if (expected is None) != (applied is None) or (
        expected
        and applied
        and (expected["level"], sorted(expected["benchmark_splits"]))
        != (applied["level"], applied["benchmark_splits"])
    ):
        raise ValueError("Benchmark exclusion differs from tokenized dataset")
    tokenizer = load_tokenizer(dataset / "tokenizer", trust_remote_code=False)
    if tokenizer_fingerprint(tokenizer) != manifest["tokenizer_sha256"]:
        raise ValueError("Tokenizer fingerprint mismatch")
    return manifest_path, manifest, tokenizer


def build_train_loader(settings: dict, train_rows, manifest: dict, context):
    import torch

    lengths = (
        [r["length"] for r in train_rows.records]
        if isinstance(train_rows, TokenCacheDataset)
        else [len(r["input_ids"]) for r in train_rows]
    )
    sampler = LengthBucketSampler(
        lengths,
        settings["micro_batch_size"] * context.world_size,
        settings["seed"],
        settings["length_bucket_size"],
    )
    workers = settings["data_workers"]
    padded: Any = ZeroLossPadding(train_rows)
    loader: Any = torch.utils.data.DataLoader(
        padded,
        batch_sampler=RankBatchSampler(sampler, context.rank, context.world_size),
        collate_fn=partial(collate_targets, pad_token_id=manifest["pad_token_id"]),
        num_workers=workers,
        pin_memory=context.device.type == "cuda" and settings["pin_memory"],
        prefetch_factor=settings["prefetch_factor"] if workers else None,
        persistent_workers=bool(workers),
    )
    return sampler, loader


def describe_run(
    config,
    settings,
    manifest_path,
    manifest,
    model,
    trainable,
    context,
    steps,
    train_windows,
):
    import torch

    device = context.device
    return {
        "config": config,
        "max_steps": steps,
        "test_fixture": settings["test_fixture"],
        "dataset_manifest_sha256": sha256(manifest_path.read_bytes()).hexdigest(),
        "dataset_files": manifest["files"],
        "tokenizer_sha256": manifest["tokenizer_sha256"],
        "dataset_format": manifest["format"],
        "model": settings["model"],
        "trainable_parameters": sum(p.numel() for _, p in trainable),
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "peft", "accelerate")
        },
        "device": str(device),
        "world_size": context.world_size,
        "distributed_backend": "nccl"
        if device.type == "cuda" and context.world_size > 1
        else "gloo"
        if context.world_size > 1
        else None,
        "global_batch_windows": settings["micro_batch_size"]
        * settings["gradient_accumulation_steps"]
        * context.world_size,
        "zero_loss_tail_windows_per_epoch": (-train_windows) % context.world_size,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "benchmark_overlap_audit": manifest.get("benchmark_overlap_audit", "pending"),
    }


def _run_training(
    config, settings, dataset, output, max_steps, context, resume_from=None
):
    import torch
    from transformers import set_seed

    if settings["expected_world_size"] not in (None, context.world_size):
        raise ValueError("Launched process count differs from the SFT profile")
    if output.exists():
        raise FileExistsError(output)
    if max_steps is not None and max_steps < 1:
        raise ValueError("max_steps must be positive")
    if resume_from is not None and not resume_from.is_dir():
        raise ValueError("resume_from must be a saved checkpoint directory")
    manifest_path, manifest, tokenizer = read_dataset_contract(settings, dataset)
    rows = load_sft_splits(dataset, manifest)
    device = context.device
    dtype, autocast = training_precision(settings["dtype"], device)
    set_seed(settings["seed"])
    model = build_lora_model(settings, device, dtype)
    training_model = context.wrap(model)
    trainable = lora_parameters(model)
    acceptance = UpdateAcceptance(model, trainable)
    micro, accumulation = (
        settings["micro_batch_size"],
        settings["gradient_accumulation_steps"],
    )
    updates_per_epoch = math.ceil(
        math.ceil(len(rows["train"]) / (micro * context.world_size)) / accumulation
    )
    planned_steps = updates_per_epoch * settings["epochs"]
    steps = min(planned_steps, max_steps) if max_steps else planned_steps
    optimizer, scheduler = build_optimizer(settings, trainable, device, steps)
    validation = rows["validation"][: settings["eval_samples"]]
    pad_token_id = manifest["pad_token_id"]
    sampler, loader = build_train_loader(settings, rows["train"], manifest, context)
    run = describe_run(
        config,
        settings,
        manifest_path,
        manifest,
        model,
        trainable,
        context,
        steps,
        len(rows["train"]),
    )
    contract = resume_contract(
        config, steps, context.world_size, run["dataset_manifest_sha256"]
    )
    state, rank_state = (
        load_checkpoint(context, model, optimizer, scheduler, resume_from, contract)
        if resume_from is not None
        else ({}, {})
    )
    run["resumed_from"] = (
        {"checkpoint": resume_from.name, "step": state["update"]}
        if resume_from is not None
        else None
    )
    if context.primary:
        output.mkdir(parents=True)
    context.barrier()
    if context.primary:
        (output / "run_manifest.json").write_text(
            json.dumps(run, indent=2) + "\n", encoding="utf-8"
        )
    start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    before_loss = (
        state["validation_ce_before"]
        if state
        else evaluate(model, validation, pad_token_id, device, autocast, context)
    )
    update = state.get("update", 0)
    supervised_tokens = state.get("supervised_tokens", 0)
    nonzero_gradient_steps = state.get("nonzero_gradient_steps", 0)
    input_tokens = rank_state.get("input_tokens", 0)
    padded_tokens = rank_state.get("padded_tokens", 0)
    first_epoch = state.get("epoch", 0)
    if state:
        sampler.resume = (first_epoch, state["epoch_batches"])
    if device.type == "cuda":
        torch.cuda.synchronize()
    training_started = time.perf_counter() - state.get("train_seconds", 0.0)
    with (
        (output / "metrics.jsonl").open("w", encoding="utf-8", newline="\n")
        if context.primary
        else nullcontext()
    ) as logs:
        for epoch in range(first_epoch, settings["epochs"]):
            sampler.epoch = epoch
            resumed_epoch = bool(state) and epoch == first_epoch
            epoch_batches = state["epoch_batches"] if resumed_epoch else 0
            iterator = iter(loader)
            if resumed_epoch:
                restore_rng(context, rank_state)
            while update < steps:
                group = list(islice(iterator, accumulation))
                if not group:
                    break
                epoch_batches += len(group)
                token_count = sum(batch["num_target_tokens"] for batch in group)
                token_count = int(context.reduce([token_count])[0])
                if not token_count:
                    raise ValueError("Empty accumulation group")
                for batch in group:
                    input_tokens += batch["num_input_tokens"]
                    padded_tokens += (
                        batch["input_ids"].numel() - batch["num_input_tokens"]
                    )
                loss_total, gradient_norm = accumulated_update(
                    context,
                    training_model,
                    optimizer,
                    scheduler,
                    trainable,
                    group,
                    token_count,
                    model_loss_sum,
                    autocast,
                    settings["max_grad_norm"],
                    update + 1,
                )
                nonzero_gradient_steps += int(gradient_norm > 0)
                update += 1
                supervised_tokens += token_count
                global_loss = context.reduce([loss_total.item()])[0]
                metric = {
                    "step": update,
                    "epoch": epoch,
                    "train_ce": global_loss / token_count,
                    "target_tokens": token_count,
                    "grad_norm": float(gradient_norm),
                    "next_learning_rate": scheduler.get_last_lr()[0],
                }
                if settings["eval_steps"] and update % settings["eval_steps"] == 0:
                    metric["validation_ce"] = evaluate(
                        model, validation, pad_token_id, device, autocast, context
                    )
                if logs is not None:
                    logs.write(json.dumps(metric) + "\n")
                    logs.flush()
                    print(json.dumps(metric), flush=True)
                if update % settings["save_steps"] == 0:
                    save_checkpoint(
                        context,
                        model,
                        optimizer,
                        scheduler,
                        output / f"checkpoint-{update:06d}",
                        contract,
                        {
                            "update": update,
                            "epoch": epoch,
                            "epoch_batches": epoch_batches,
                            "supervised_tokens": supervised_tokens,
                            "nonzero_gradient_steps": nonzero_gradient_steps,
                            "validation_ce_before": before_loss,
                            "train_seconds": time.perf_counter() - training_started,
                        },
                        {"input_tokens": input_tokens, "padded_tokens": padded_tokens},
                    )
            if update >= steps:
                break
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_seconds = context.reduce(
        [time.perf_counter() - training_started], maximum=True
    )[0]
    input_tokens, padded_tokens = map(
        int, context.reduce([input_tokens, padded_tokens])
    )
    after_loss = evaluate(model, validation, pad_token_id, device, autocast, context)
    changed, frozen_unchanged = acceptance.check()
    if not changed or not frozen_unchanged or not nonzero_gradient_steps:
        raise RuntimeError("Parameter update/freeze acceptance failed")
    adapter = output / "adapter"
    if context.primary:
        model.save_pretrained(adapter)
        tokenizer.save_pretrained(adapter)
    context.barrier()
    probe = to_device(collate_targets([validation[0]], pad_token_id), device)
    positions = torch.tensor([len(validation[0]["input_ids"]) - 2], device=device)

    def probe_logits(candidate):
        candidate.eval()
        with torch.no_grad(), autocast():
            return (
                candidate(
                    input_ids=probe["input_ids"],
                    attention_mask=probe["attention_mask"],
                    use_cache=False,
                    logits_to_keep=positions,
                )
                .logits.float()
                .cpu()
            )

    del training_model
    difference = adapter_reload_difference(model, adapter, probe_logits, device, dtype)
    elapsed = time.perf_counter() - start
    result = {
        "steps": update,
        "nonzero_gradient_steps": nonzero_gradient_steps,
        "validation_ce_before": before_loss,
        "validation_ce_after": after_loss,
        "changed_adapter_tensors": changed,
        "frozen_parameters_unchanged": frozen_unchanged,
        "checkpoint_reload_max_abs_diff": difference,
        "input_tokens": input_tokens,
        "supervised_tokens": supervised_tokens,
        "elapsed_seconds": elapsed,
        "train_wall_seconds": train_seconds,
        "input_tokens_per_second": input_tokens / train_seconds,
        "supervised_tokens_per_second": supervised_tokens / train_seconds,
        "padding_tokens": padded_tokens,
        "padding_fraction": padded_tokens / max(1, input_tokens + padded_tokens),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated()
        if device.type == "cuda"
        else None,
        "gpu_training_verified": device.type == "cuda",
        "test_fixture": settings["test_fixture"],
        "world_size": context.world_size,
    }
    if device.type == "cuda":
        result["peak_allocated_bytes"] = int(
            context.reduce([result["peak_allocated_bytes"]], maximum=True)[0]
        )
    if context.primary:
        (output / "result.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run single-device or torchrun DDP LoRA SFT and verify the saved adapter."
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument(
        "--resume-from",
        type=Path,
        help="Checkpoint directory from an interrupted run with the same settings",
    )
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    result = run_training(
        config, args.dataset, args.output, args.max_steps, args.resume_from
    )
    if int(os.environ.get("RANK", "0")) == 0:
        print(json.dumps(result, indent=2))
