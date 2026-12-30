import pytest

from pa_rl.rl.actor_critic import adaptive_lambda, gae_skip_observation, value_targets

MASK = [True, True, False, False, True]


def test_terminal_reward_reaches_all_actions_and_skips_observations():
    rewards = [0, 0, 0, 0, 1.0]
    values = [0.0, 0.0, 9.9, 9.9, 0.0]
    adv, ret = gae_skip_observation(rewards, values, MASK, gamma=1.0, lam=1.0)
    assert adv == [1.0, 1.0, 0.0, 0.0, 1.0]
    assert ret == [1.0, 1.0, 0.0, 0.0, 1.0]


def test_constant_value_baseline():
    rewards = [0, 0, 0, 0, 1.0]
    values = [0.4, 0.4, 0.0, 0.0, 0.4]
    adv, _ = gae_skip_observation(rewards, values, MASK, gamma=1.0, lam=1.0)
    assert adv[0] == pytest.approx(0.6) and adv[4] == pytest.approx(0.6)


def test_lambda_zero_is_one_step_td():
    rewards = [0, 0, 0, 0, 1.0]
    values = [0.2, 0.5, 0.0, 0.0, 0.7]
    adv, _ = gae_skip_observation(rewards, values, MASK, gamma=1.0, lam=0.0)
    assert adv[0] == pytest.approx(0.5 - 0.2)
    assert adv[1] == pytest.approx(0.7 - 0.5)
    assert adv[4] == pytest.approx(1.0 - 0.7)


def test_adaptive_lambda_and_targets():
    assert adaptive_lambda(1) == pytest.approx(1 - 1 / 1.5)
    assert adaptive_lambda(1000) == pytest.approx(1 - 1 / 1500)
    assert value_targets([0, 0, 0, 0, 1.0], [0.3, 0.1, 0, 0, 0.2], MASK) == [
        1.0,
        1.0,
        0.0,
        0.0,
        1.0,
    ]
    with pytest.raises(ValueError, match="equal lengths"):
        gae_skip_observation([0], [0, 0], [True])


@pytest.mark.parametrize(
    "rewards,mask", [([0, 0, 0, 1], [True, False, True, False]), ([1], [False])]
)
def test_observation_rewards_require_explicit_mapping(rewards, mask):
    with pytest.raises(ValueError, match="non-action"):
        gae_skip_observation(rewards, [0] * len(rewards), mask, lam=1.0)


def test_actor_critic_reference_targets_do_not_receive_gradients():
    torch = pytest.importorskip("torch")
    from pa_rl.rl.actor_critic import dis_token_loss, value_loss

    logp = torch.tensor([-0.7], requires_grad=True)
    old = torch.tensor([-0.8], requires_grad=True)
    advantage = torch.tensor([0.5], requires_grad=True)
    dis_token_loss(logp, old, advantage, torch.ones(1)).backward()
    assert logp.grad is not None and advantage.grad is old.grad is None
    values = torch.tensor([0.2], requires_grad=True)
    targets = torch.tensor([0.8], requires_grad=True)
    value_loss(values, targets, torch.ones(1)).backward()
    assert values.grad is not None and targets.grad is None
