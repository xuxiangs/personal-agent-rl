from __future__ import annotations

from dataclasses import asdict, dataclass, field

from ..env.tasks import Task
from ..episode import EpisodeResult, PipelineConfig, run_episode
from .grpo import AdvantageConfig, group_advantages, is_degenerate
from .reward import RewardConfig, compute_reward


@dataclass
class GroupResult:
    task_id: str
    episodes: list[EpisodeResult]
    rewards: list[float | None]
    advantages: list[float | None]
    advantage_config: AdvantageConfig = field(default_factory=AdvantageConfig)

    @property
    def degenerate(self) -> bool:
        return is_degenerate(self.rewards, self.advantage_config)

    def training_samples(self) -> list[dict]:
        if self.degenerate:
            return []
        out = []
        for ep, reward, adv in zip(
            self.episodes, self.rewards, self.advantages, strict=True
        ):
            if adv is None or ep.router_traj is None:
                continue
            out.append(
                {
                    "sample_format": "messages_v1",
                    "task_id": ep.task_id,
                    "check_type": ep.check_type,
                    "verifier_version": ep.verifier_version,
                    "reward_version": ep.reward_version,
                    "advantage_config": asdict(self.advantage_config),
                    "seed": ep.seed,
                    "reward": reward,
                    "advantage": adv,
                    "messages": ep.router_traj["messages"],
                    "trainable": ep.router_traj["trainable"],
                }
            )
        return out


def rollout_group(
    task: Task,
    user_root,
    router_llm,
    worker_llm,
    group_size: int = 8,
    cfg: PipelineConfig | None = None,
    reward_cfg: RewardConfig | None = None,
    workdir=None,
    seed0: int = 0,
    advantage_cfg: AdvantageConfig | None = None,
) -> GroupResult:
    advantage_cfg = advantage_cfg or AdvantageConfig()
    episodes = [
        run_episode(
            task,
            user_root,
            "router",
            router_llm=router_llm,
            worker_llm=worker_llm,
            cfg=cfg,
            workdir=workdir,
            seed=seed0 + i,
        )
        for i in range(group_size)
    ]
    rewards = [compute_reward(e.outcome(), reward_cfg) for e in episodes]
    return GroupResult(
        task.task_id,
        episodes,
        rewards,
        group_advantages(rewards, config=advantage_cfg),
        advantage_cfg,
    )
