from __future__ import annotations


def adaptive_lambda(n_action_tokens: int, alpha: float = 1.5) -> float:
    return 1.0 - 1.0 / (alpha * n_action_tokens) if n_action_tokens > 0 else 0.0


def gae_skip_observation(
    rewards: list[float],
    values: list[float],
    action_mask: list[bool],
    gamma: float = 1.0,
    lam: float | None = None,
    alpha: float = 1.5,
) -> tuple[list[float], list[float]]:
    if not (len(rewards) == len(values) == len(action_mask)):
        raise ValueError("rewards, values, and action_mask must have equal lengths")
    if any(
        r != 0 for r, action in zip(rewards, action_mask, strict=True) if not action
    ):
        raise ValueError(
            "Rewards on non-action positions require explicit token-reward mapping"
        )
    actions = [t for t, m in enumerate(action_mask) if m]
    if lam is None:
        lam = adaptive_lambda(len(actions), alpha)
    adv = [0.0] * len(rewards)
    ret = [0.0] * len(rewards)
    next_value, next_adv = 0.0, 0.0
    for t in reversed(actions):
        delta = rewards[t] + gamma * next_value - values[t]
        next_adv = delta + gamma * lam * next_adv
        adv[t] = next_adv
        ret[t] = next_adv + values[t]
        next_value = values[t]
    return adv, ret


def value_targets(
    rewards: list[float],
    values: list[float],
    action_mask: list[bool],
    gamma: float = 1.0,
) -> list[float]:
    return gae_skip_observation(rewards, values, action_mask, gamma=gamma, lam=1.0)[1]


def dis_token_loss(
    logp, rollout_logp, adv, mask, eps_low: float = 0.3, eps_high: float = 5.0
):
    import torch

    ratio = torch.exp(logp - rollout_logp)
    keep = (ratio > 1 - eps_low) & (ratio < 1 + eps_high)
    weight = torch.where(keep, ratio, torch.zeros_like(ratio)).detach()
    loss = -(weight * adv.detach() * logp)
    m = mask.to(loss.dtype)
    return (loss * m).sum() / m.sum().clamp(min=1)


def value_loss(values, returns, mask):
    m = mask.to(values.dtype)
    return (((values - returns.detach()) ** 2) * m).sum() / m.sum().clamp(min=1)
