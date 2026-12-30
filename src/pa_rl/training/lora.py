from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path
from typing import Any


def load_base_model(model_spec: dict, dtype, attention: str):
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        Qwen3_5ForConditionalGeneration,
    )

    name, revision = model_spec["name"], model_spec.get("revision")
    if not Path(name).is_dir() and (not revision or len(revision) != 40):
        raise ValueError("Remote model requires a pinned 40-character revision")
    config = AutoConfig.from_pretrained(
        name, revision=revision, trust_remote_code=False
    )
    cls: Any = (
        Qwen3_5ForConditionalGeneration
        if config.model_type == "qwen3_5"
        else AutoModelForCausalLM
    )
    model, info = cls.from_pretrained(
        name,
        revision=revision,
        trust_remote_code=False,
        dtype=dtype,
        attn_implementation=attention,
        output_loading_info=True,
    )
    if info.get("missing_keys") or info.get("mismatched_keys"):
        raise ValueError(f"Incomplete base model loading: {info}")
    return model


def training_precision(dtype_name: str, device):
    import torch

    if dtype_name == "bfloat16" and (
        device.type != "cuda" or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("BF16 configuration requires a supporting CUDA device")
    dtype = getattr(torch, dtype_name)
    autocast = (
        (lambda: torch.autocast("cuda", dtype=torch.bfloat16))
        if dtype == torch.bfloat16
        else nullcontext
    )
    return dtype, autocast


def build_lora_model(settings: dict, device, dtype, adapter_config=None):
    from peft import LoraConfig, get_peft_model

    base = load_base_model(
        settings["model"], dtype, settings["attention_implementation"]
    )
    if adapter_config is None:
        adapter_config = LoraConfig(task_type="CAUSAL_LM", **settings["lora"])
    model = get_peft_model(base, adapter_config)
    model.to(device)
    model.config.use_cache = False
    if settings["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.enable_input_require_grads()
    return model


def lora_parameters(model):
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if not trainable or any("lora_" not in name for name, _ in trainable):
        raise ValueError("Expected LoRA-only trainable parameters")
    return trainable


def build_optimizer(settings: dict, trainable, device, steps: int):
    import torch

    optimizer = torch.optim.AdamW(
        [p for _, p in trainable],
        lr=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
        fused=bool(device.type == "cuda" and settings["fused_optimizer"]),
    )
    warmup = int(steps * settings["warmup_ratio"])

    def lr_scale(step):
        return (
            (step + 1) / max(1, warmup)
            if step < warmup
            else max(0.0, (steps - step) / max(1, steps - warmup))
        )

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)


def to_device(batch, device):
    import torch

    return {
        k: v.to(device, non_blocking=device.type == "cuda")
        for k, v in batch.items()
        if torch.is_tensor(v)
    }


def accumulated_update(
    context,
    training_model,
    optimizer,
    scheduler,
    trainable,
    group,
    token_count: int,
    loss_sum,
    autocast,
    max_grad_norm: float,
    update_number: int,
):
    import torch

    training_model.train()
    optimizer.zero_grad(set_to_none=True)
    loss_total = torch.zeros((), device=context.device)
    for batch_index, batch in enumerate(group):
        batch = to_device(batch, context.device)
        with context.sync_context(training_model, batch_index == len(group) - 1):
            with autocast():
                numerator, _ = loss_sum(training_model, batch)
                loss = numerator * context.world_size / token_count
            loss.backward()
        loss_total += numerator.detach()
    if not torch.isfinite(loss_total):
        raise FloatingPointError(f"Non-finite loss at update {update_number}")
    gradient_norm = torch.nn.utils.clip_grad_norm_(
        [p for _, p in trainable],
        max_grad_norm,
        error_if_nonfinite=True,
    )
    optimizer.step()
    scheduler.step()
    return loss_total, gradient_norm


class UpdateAcceptance:
    def __init__(self, model, trainable):
        self.model, self.trainable = model, trainable
        self.initial = {n: p.detach().cpu().clone() for n, p in trainable}
        self.frozen_versions = {
            n: p._version for n, p in model.named_parameters() if not p.requires_grad
        }

    def check(self):
        import torch

        changed = [
            n
            for n, p in self.trainable
            if not torch.equal(self.initial[n], p.detach().cpu())
        ]
        frozen_unchanged = all(
            p._version == self.frozen_versions[n] and p.grad is None
            for n, p in self.model.named_parameters()
            if not p.requires_grad
        )
        return len(changed), frozen_unchanged


def adapter_reload_difference(model, adapter: Path, logits, device, dtype):
    import torch
    from peft import PeftModel

    expected = logits(model)
    reloaded = PeftModel.from_pretrained(model.unload(), adapter).to(device)
    observed = logits(reloaded)
    difference = (observed - expected).abs().max().item()
    tolerance = 0.03 if dtype == torch.bfloat16 else 1e-5
    if not torch.allclose(expected, observed, atol=tolerance, rtol=1e-5):
        raise RuntimeError(f"Adapter reload logits differ: {difference}")
    return difference


RESUME_NEUTRAL_KEYS = (
    "eval_steps",
    "eval_samples",
    "save_steps",
    "data_workers",
    "prefetch_factor",
    "pin_memory",
)


def resume_contract(config: dict, steps: int, world_size: int, dataset_sha256: str):
    return json.loads(
        json.dumps(
            {
                "config": {
                    k: v for k, v in config.items() if k not in RESUME_NEUTRAL_KEYS
                },
                "steps": steps,
                "world_size": world_size,
                "dataset_manifest_sha256": dataset_sha256,
            }
        )
    )


def save_checkpoint(
    context,
    model,
    optimizer,
    scheduler,
    checkpoint: Path,
    contract: dict,
    progress: dict,
    rank_progress: dict,
):
    import torch

    if context.primary:
        model.save_pretrained(checkpoint)
    context.barrier()
    rank_state = {"torch_rng": torch.get_rng_state(), **rank_progress}
    if context.device.type == "cuda":
        rank_state["cuda_rng"] = torch.cuda.get_rng_state(context.device)
    torch.save(rank_state, checkpoint / f"rank-{context.rank:03d}.pt")
    context.barrier()
    if context.primary:
        torch.save(
            {
                "contract": json.dumps(contract, sort_keys=True),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                **progress,
            },
            checkpoint / "training_state.pt",
        )


def load_adapter_weights(model, weights_path: Path) -> None:
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    weights = load_file(weights_path)
    set_peft_model_state_dict(model, weights)
    current = get_peft_model_state_dict(model)
    if current.keys() != weights.keys() or any(
        not torch.equal(current[key].cpu().to(weights[key].dtype), weights[key])
        for key in weights
    ):
        raise ValueError("Adapter weights differ from the LoRA configuration")


def load_checkpoint(
    context, model, optimizer, scheduler, checkpoint: Path, contract: dict
):
    import torch

    state_path = checkpoint / "training_state.pt"
    rank_path = checkpoint / f"rank-{context.rank:03d}.pt"
    if not state_path.is_file() or not rank_path.is_file():
        raise ValueError(
            "Checkpoint lacks complete resume state for this process count"
        )
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    saved = json.loads(state["contract"])
    if saved != contract:
        differing = sorted(
            f"config.{key}"
            for key in set(saved["config"]) | set(contract["config"])
            if saved["config"].get(key) != contract["config"].get(key)
        ) + sorted(
            key for key in contract if key != "config" and saved[key] != contract[key]
        )
        raise ValueError(f"Resume settings differ from the checkpoint: {differing}")
    load_adapter_weights(model, checkpoint / "adapter_model.safetensors")
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    return state, torch.load(rank_path, map_location="cpu", weights_only=True)


def restore_rng(context, rank_state: dict):
    import torch

    torch.set_rng_state(rank_state["torch_rng"])
    if context.device.type == "cuda":
        torch.cuda.set_rng_state(rank_state["cuda_rng"], context.device)
