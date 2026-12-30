from __future__ import annotations

import math

SFT_REQUIRED = (
    "model",
    "template_kwargs",
    "max_length",
    "device",
    "dtype",
    "attention_implementation",
    "gradient_checkpointing",
    "micro_batch_size",
    "gradient_accumulation_steps",
    "epochs",
    "eval_samples",
    "save_steps",
    "learning_rate",
    "weight_decay",
    "warmup_ratio",
    "max_grad_norm",
    "lora",
)
SFT_DEFAULTS = {
    "seed": 42,
    "sample_mode": "assistant",
    "train_source_limits": {},
    "validation_source_limits": {},
    "benchmark_exclusion": None,
    "eval_steps": 0,
    "data_workers": 0,
    "prefetch_factor": 2,
    "pin_memory": True,
    "length_bucket_size": 0,
    "fused_optimizer": False,
    "expected_world_size": None,
    "test_fixture": False,
}


def with_sft_defaults(config: dict) -> dict:
    unknown = sorted(set(config) - set(SFT_REQUIRED) - set(SFT_DEFAULTS))
    if unknown:
        raise ValueError(f"Unknown SFT settings: {', '.join(unknown)}")
    return {**SFT_DEFAULTS, **config}


def _integer_at_least(settings: dict, key: str, minimum: int) -> None:
    if type(settings[key]) is not int or settings[key] < minimum:
        raise ValueError(f"{key} must be an integer of at least {minimum}")


def _finite_number(value: object, key: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"{key} must be a finite number")
    return float(value)


def sft_settings(config: dict) -> dict:
    settings = with_sft_defaults(config)
    missing = [key for key in SFT_REQUIRED if key not in settings]
    if missing:
        raise ValueError(f"Missing SFT settings: {', '.join(missing)}")
    for key in ("eval_samples", "save_steps", "prefetch_factor"):
        _integer_at_least(settings, key, 1)
    for key in ("eval_steps", "data_workers"):
        _integer_at_least(settings, key, 0)
    return _optimizer_settings(settings)


GRPO_REQUIRED = (
    "model",
    "max_length",
    "device",
    "dtype",
    "attention_implementation",
    "gradient_checkpointing",
    "micro_batch_size",
    "gradient_accumulation_steps",
    "epochs",
    "learning_rate",
    "weight_decay",
    "warmup_ratio",
    "max_grad_norm",
    "lora",
)
GRPO_DEFAULTS = {
    "objective": "grpo",
    "cover_all_turns": False,
    "seed": 42,
    "clip_low": 0.2,
    "clip_high": 0.28,
    "kl_beta": 0.0,
    "length_bucket_size": 0,
    "fused_optimizer": False,
    "expected_world_size": None,
    "test_fixture": False,
    "max_updates": None,
}


def grpo_settings(config: dict) -> dict:
    unknown = sorted(set(config) - set(GRPO_REQUIRED) - set(GRPO_DEFAULTS))
    if unknown:
        raise ValueError(f"Unknown GRPO settings: {', '.join(unknown)}")
    settings: dict = {**GRPO_DEFAULTS, **config}
    missing = [key for key in GRPO_REQUIRED if key not in settings]
    if missing:
        raise ValueError(f"Missing GRPO settings: {', '.join(missing)}")
    _integer_at_least(settings, "max_length", 2)
    if settings["lora"].get("lora_dropout", 0.0) != 0:
        raise ValueError(
            "GRPO requires zero LoRA dropout for sampling-policy alignment"
        )
    if settings["max_updates"] is not None:
        _integer_at_least(settings, "max_updates", 1)
    if settings["objective"] not in ("grpo", "success_sft"):
        raise ValueError("objective must be grpo or success_sft")
    if settings["objective"] == "success_sft" and settings["kl_beta"] != 0:
        raise ValueError("success_sft requires kl_beta=0")
    if type(settings["cover_all_turns"]) is not bool:
        raise ValueError("cover_all_turns must be a boolean")
    if settings["cover_all_turns"] and (
        settings["epochs"] != 1 or settings["max_updates"] is None
    ):
        raise ValueError("cover_all_turns requires one epoch and max_updates")
    clipping = {
        key: _finite_number(settings[key], key)
        for key in ("clip_low", "clip_high", "kl_beta")
    }
    for key, value in clipping.items():
        if value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if not 0 < clipping["clip_low"] < 1 or clipping["clip_high"] <= 0:
        raise ValueError("clip_low must be in (0, 1) and clip_high positive")
    return _optimizer_settings(settings)


def _optimizer_settings(settings: dict) -> dict:
    for key in ("micro_batch_size", "gradient_accumulation_steps", "epochs"):
        _integer_at_least(settings, key, 1)
    _integer_at_least(settings, "length_bucket_size", 0)
    for key in ("learning_rate", "max_grad_norm"):
        if not math.isfinite(settings[key]) or settings[key] <= 0:
            raise ValueError(f"{key} must be positive and finite")
    if not 0 <= settings["warmup_ratio"] < 1:
        raise ValueError("warmup_ratio must be in [0, 1)")
    if settings["dtype"] not in ("float32", "bfloat16"):
        raise ValueError("Supported training dtypes: float32, bfloat16")
    if settings["device"] not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    if not math.isfinite(settings["weight_decay"]) or settings["weight_decay"] < 0:
        raise ValueError("weight_decay must be finite and nonnegative")
    if settings["expected_world_size"] is not None:
        _integer_at_least(settings, "expected_world_size", 1)
    return settings
