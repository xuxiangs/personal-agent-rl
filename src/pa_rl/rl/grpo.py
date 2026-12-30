from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class AdvantageConfig:
    reward_resolution: float = 0.001
    std_floor: float = 0.01

    def __post_init__(self):
        if not math.isfinite(self.reward_resolution) or self.reward_resolution < 0:
            raise ValueError("reward_resolution must be finite and nonnegative")
        if not math.isfinite(self.std_floor) or self.std_floor <= 0:
            raise ValueError("std_floor must be positive and finite")


def group_advantages(
    rewards: list[float | None],
    eps: float = 1e-6,
    config: AdvantageConfig | None = None,
) -> list[float | None]:
    config = config or AdvantageConfig()
    valid = [r for r in rewards if r is not None]
    if not valid:
        return [None] * len(rewards)
    if is_degenerate(rewards, config):
        return [None if r is None else 0.0 for r in rewards]
    mean = sum(valid) / len(valid)
    std = (sum((r - mean) ** 2 for r in valid) / len(valid)) ** 0.5
    return [
        None if r is None else (r - mean) / max(std, config.std_floor, eps)
        for r in rewards
    ]


def is_degenerate(
    rewards: list[float | None], config: AdvantageConfig | None = None
) -> bool:
    config = config or AdvantageConfig()
    valid = [r for r in rewards if r is not None]
    return len(valid) < 2 or max(valid) - min(valid) <= config.reward_resolution


def grpo_token_terms(
    logp,
    old_logp,
    ref_logp,
    adv,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    beta: float = 0.0,
):
    import torch

    ratio = torch.exp(logp - old_logp.detach())
    a = adv.detach().unsqueeze(1)
    loss = -torch.min(ratio * a, torch.clamp(ratio, 1 - clip_low, 1 + clip_high) * a)
    if beta:
        log_r = ref_logp.detach() - logp
        loss = loss + beta * (torch.exp(log_r) - log_r - 1)
    return loss


def grpo_token_loss(
    logp,
    old_logp,
    ref_logp,
    adv,
    mask,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    beta: float = 0.0,
):
    loss = grpo_token_terms(logp, old_logp, ref_logp, adv, clip_low, clip_high, beta)
    mask = mask.to(loss.dtype)
    return (loss * mask).sum() / mask.sum().clamp(min=1)
