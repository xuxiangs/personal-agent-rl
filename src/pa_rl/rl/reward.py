from __future__ import annotations

from dataclasses import dataclass

REWARD_VERSION = "5"


@dataclass
class RewardConfig:
    lam: float = 0.00025
    mu: float = 0.5
    c: float = 0.2
    kappa: float = 1.0
    quote_mu: float = 0.5


@dataclass
class EpisodeOutcome:
    success: bool
    evidence_tokens: int
    n_fake: int
    escalated: bool
    missed: bool
    env_failure: bool = False
    reward_valid: bool | None = None
    n_bad_quotes: int = 0


def compute_reward(o: EpisodeOutcome, cfg: RewardConfig | None = None) -> float | None:
    cfg = cfg or RewardConfig()
    if o.reward_valid is False or (o.reward_valid is None and o.env_failure):
        return None
    return (
        float(o.success)
        - cfg.lam * o.evidence_tokens
        - cfg.mu * o.n_fake
        - cfg.quote_mu * o.n_bad_quotes
        - cfg.c * float(o.escalated)
        - cfg.kappa * float(o.missed)
    )
