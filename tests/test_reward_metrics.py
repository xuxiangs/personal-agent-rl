import pytest

from pa_rl.eval.metrics import (
    cloud_rate_at_quality,
    evidence_pr,
    pass_hat_k,
    percentile,
    routing_report,
)
from pa_rl.harness.evidence import EvidenceItem, EvidencePackage
from pa_rl.rl.grpo import group_advantages, is_degenerate
from pa_rl.rl.reward import EpisodeOutcome, RewardConfig, compute_reward


@pytest.mark.parametrize("budget", [0, 1, 10, 400])
def test_evidence_budget_covers_brief_and_headers(budget):
    pkg = EvidencePackage([EvidenceItem("id", "quoted text")], "x\u4e00" * 2000)
    clipped = pkg.clip(budget)
    assert clipped.n_tokens() <= budget
    assert pkg.brief.startswith(clipped.brief)
    if budget == 400:
        assert len(clipped.brief) > 0


def test_reward_formula_and_env_failure():
    cfg = RewardConfig(lam=0.001, mu=0.5, c=0.2, kappa=1.0)
    o = EpisodeOutcome(
        success=True, evidence_tokens=100, n_fake=1, escalated=True, missed=False
    )
    assert compute_reward(o, cfg) == pytest.approx(1 - 0.1 - 0.5 - 0.2)
    missed = EpisodeOutcome(
        success=False, evidence_tokens=0, n_fake=0, escalated=False, missed=True
    )
    assert compute_reward(missed, cfg) == pytest.approx(-1.0)
    failed_env = EpisodeOutcome(
        success=False,
        evidence_tokens=0,
        n_fake=0,
        escalated=False,
        missed=False,
        env_failure=True,
    )
    assert compute_reward(failed_env, cfg) is None


def test_group_advantages():
    assert group_advantages([1.0, 1.0, 1.0]) == [0.0, 0.0, 0.0]
    assert is_degenerate([0.0, 0.0, None]) and not is_degenerate([0.0, 1.0])
    adv = group_advantages([1.0, 0.0, None, 1.0])
    assert adv[2] is None and adv[0] > 0 > adv[1]
    shifted = group_advantages([1.0 - 0.3, 0.0 - 0.3, None, 1.0 - 0.3])
    assert shifted[0] == pytest.approx(adv[0]) and shifted[1] == pytest.approx(adv[1])


def test_pass_hat_k():
    trials = {"a": [True, True, False], "b": [True, True, True]}
    assert pass_hat_k(trials, 1) == pytest.approx((2 / 3 + 1) / 2)
    assert pass_hat_k(trials, 2) == pytest.approx((1 / 3 + 1) / 2)
    assert pass_hat_k(trials, 4) is None


def test_routing_report_and_curve():
    rep = routing_report(
        [
            ("escalate", "escalate"),
            ("escalate", "self"),
            ("ignore", "self"),
            ("ignore", "ignore"),
        ]
    )
    assert rep["escalate_precision"] == 0.5 and rep["escalate_recall"] == 1.0
    assert rep["miss_rate"] == pytest.approx(1 / 3)
    assert rep["unnecessary_escalation_rate"] == pytest.approx(1 / 3)
    assert rep["should_act_episodes"] == 3 and rep["should_ignore_episodes"] == 1
    assert rep["unwarranted_intervention_rate"] == 0
    arbitration = routing_report(
        [
            ("self", "ignore"),
            ("escalate", "ignore"),
            ("ignore", "ignore"),
            ("ignore", "self"),
            ("invalid", "ignore"),
        ]
    )
    assert arbitration["unwarranted_intervention_rate"] == pytest.approx(2 / 4)
    assert arbitration["miss_rate"] == 1.0
    assert routing_report([("self", "self")])["unwarranted_intervention_rate"] is None
    assert (
        cloud_rate_at_quality(
            [(0.2, 0.70), (0.4, 0.86), (0.7, 0.9)], all_cloud_success=0.9
        )
        == 0.4
    )
    assert cloud_rate_at_quality([(0.2, 0.5)], all_cloud_success=0.9) is None


def test_evidence_pr_and_percentile():
    assert evidence_pr(["a", "b"], ["a", "c"]) == (0.5, 0.5)
    assert evidence_pr([], ["a"]) == (0.0, None)
    assert percentile([1, 2, 3, 4], 0.5) == 2.5


def test_evidence_clip_and_fake_ids():
    pkg = EvidencePackage(
        items=[
            EvidenceItem("evt_0001", "long text" * 200, confidence=0.9),
            EvidenceItem("evt_0002", "short", confidence=0.1),
        ],
        brief="brief",
    )
    clipped = pkg.clip(budget_tokens=60)
    assert clipped.n_tokens() <= 60 and len(clipped.items[0].quote) <= 200
    assert pkg.fake_ids(lambda i: i == "evt_0001") == ["evt_0002"]


@pytest.mark.parametrize(
    "rewards", [[0.975, 0.9745, 0.975, 0.975], [1.0, 1.0, 1.0, 0.999999]]
)
def test_near_ties_are_degenerate(rewards):
    assert is_degenerate(rewards)
    assert group_advantages(rewards) == [0.0] * 4


def test_advantage_floor_bounds_small_resolved_gaps():
    from pa_rl.rl.grpo import AdvantageConfig

    cfg = AdvantageConfig(reward_resolution=0.0, std_floor=0.01)
    advantage = group_advantages([0.975, 0.9745, 0.975, 0.975], config=cfg)
    assert max(map(abs, advantage)) <= 0.037501
    assert sum(advantage) == pytest.approx(0)
    assert group_advantages([0, 1], config=cfg) == pytest.approx(
        group_advantages([0, 2], config=cfg)
    )
    assert is_degenerate([None, 1], config=cfg)
    with pytest.raises(ValueError, match="std_floor must be positive"):
        AdvantageConfig(std_floor=0)


def test_evidence_visibility_respects_rendered_prefix_and_record_boundaries():
    import json

    from pa_rl.harness.context import observed_record_ids

    rows = [
        {"id": "ord_0001", "item": 'text with "id": "evt_0099"'},
        {"id": "ord_0002"},
    ]
    text = json.dumps(rows, ensure_ascii=False)
    cutoff = text.index("ord_0002") + 7
    assert observed_record_ids(rows, cutoff) == {"ord_0001", "evt_0099"}
    assert observed_record_ids(rows, len(text)) == {"ord_0001", "evt_0099", "ord_0002"}
    assert observed_record_ids(rows, text.index("evt_0099") + 7) == {"ord_0001"}
    memory = "See [[evt_0001]] and [[mail_0007]]"
    assert observed_record_ids(memory, memory.index("mail_0007") + 4) == {"evt_0001"}
    assert observed_record_ids({"note": "revt_0001x evt_0001_2 evt_0002"}, 100) == {
        "evt_0002"
    }


def test_observed_fragments_index_the_rendered_tool_result():
    import json

    from pa_rl.harness.context import observed_fragments, render_tool_result

    rows = [
        {"id": "ord_0001", "item": "keyboard"},
        "entities/ct_0001.md",
        {"id": "ord_0002", "source_id": "mail_0003"},
    ]
    text = render_tool_result(rows, 10_000)
    fragments = observed_fragments(rows, 10_000)
    assert [text[a:b] for a, b, _ in fragments] == [
        json.dumps(row, ensure_ascii=False) for row in rows
    ]
    assert [ids for _, _, ids in fragments] == [
        {"ord_0001"},
        {"ct_0001"},
        {"ord_0002", "mail_0003"},
    ]
    cutoff = text.index("mail_0003") + 3
    clipped = observed_fragments(rows, cutoff)
    assert clipped[-1] == (fragments[-1][0], cutoff, {"ord_0002"})


def test_harness_observation_provenance_survives_truncation():
    from pa_rl.harness.llm import ScriptedLLM, final_turn, tool_turn
    from pa_rl.harness.loop import Harness

    traj = Harness(
        {"search_orders": lambda: [{"id": "ord_0001"}, {"id": "ord_0002"}]},
        [],
        max_tool_chars=25,
    ).run(
        ScriptedLLM([tool_turn("search_orders"), final_turn({"answer": None})]),
        "s",
        "u",
    )
    assert traj.observed_ids == ["ord_0001"]


def test_grpo_keeps_old_policy_reference_and_advantages_constant():
    torch = pytest.importorskip("torch")
    from pa_rl.rl.grpo import grpo_token_loss

    current = torch.tensor([[-0.6, -0.9]], requires_grad=True)
    old = torch.tensor([[-0.7, -0.8]], requires_grad=True)
    reference = torch.tensor([[-0.5, -0.9]], requires_grad=True)
    advantage = torch.tensor([0.4], requires_grad=True)
    grpo_token_loss(
        current, old, reference, advantage, torch.ones_like(current), beta=0.1
    ).backward()
    assert current.grad is not None and current.grad.abs().sum() > 0
    assert old.grad is reference.grad is advantage.grad is None
