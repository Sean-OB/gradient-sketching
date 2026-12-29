"""The positives-only objective: its advantages, its loss normalisation, and its registration."""
import pytest
import torch

from collect import objectives as ob


def rollouts(correct, lengths, T=6):
    """Sequence rewards +-1 on the last response token, as SkyRL's per-token rewards."""
    B = len(correct)
    mask = torch.zeros(B, T)
    rew = torch.zeros(B, T)
    for i, (c, n) in enumerate(zip(correct, lengths)):
        mask[i, T - n:] = 1
        rew[i, -1] = 1.0 if c else -1.0
    return rew, mask


def test_advantage_is_one_on_the_tokens_of_correct_rollouts():
    rew, mask = rollouts([1, 0, 1, 1, 0, 0, 0, 1], [6, 3, 2, 5, 6, 1, 4, 3])
    adv, ret = ob.positives_advantage(rew, mask, index=["a"] * 4 + ["b"] * 4)
    keep = torch.tensor([1, 0, 1, 1, 0, 0, 0, 1.0])[:, None]
    assert torch.equal(adv, keep * mask) and torch.equal(ret, adv)
    # no baseline: a correct rollout gets 1 whatever its group's pass rate (3/4 for a, 1/4 for b)
    assert adv[0].max() == adv[7].max() == 1


def test_a_zero_reward_is_not_a_positive():
    rew, mask = rollouts([1, 0], [3, 3])
    rew[0, -1] = 0.0  # DAPO sets a response past the overlong limit to 0
    adv, _ = ob.positives_advantage(rew, mask)
    assert adv.sum() == 0


@pytest.mark.parametrize("n_correct", [1, 3, 8, 16])
def test_positive_token_mean_does_not_follow_the_pass_rate(n_correct):
    lengths = [2 + i % 5 for i in range(16)]
    rew, mask = rollouts([i < n_correct for i in range(16)], lengths)
    adv, _ = ob.positives_advantage(rew, mask)
    norm = ob.positive_token_mean(adv, mask)
    pos_tokens = sum(lengths[:n_correct])
    assert norm.sum().item() == pytest.approx(1.0)
    assert torch.allclose(norm[adv != 0], torch.full_like(norm[adv != 0], 1 / pos_tokens))
    token_mean = adv / mask.sum()  # SkyRL's token_mean: the rejected tokens count too
    assert token_mean.sum().item() == pytest.approx(pos_tokens / sum(lengths))


def test_positive_token_mean_of_an_all_rejected_batch_is_zero():
    rew, mask = rollouts([0, 0, 0], [3, 2, 4])
    adv, _ = ob.positives_advantage(rew, mask)
    assert torch.equal(ob.positive_token_mean(adv, mask), torch.zeros_like(adv))


def test_estimator_pickles_by_value():
    """The registry cloudpickles estimators; a module-level logger in scope once broke that."""
    cloudpickle = pytest.importorskip("cloudpickle")
    assert "logger" not in ob.positives_advantage.__code__.co_names
    cloudpickle.register_pickle_by_value(ob)
    try:
        f = cloudpickle.loads(cloudpickle.dumps(ob.positives_advantage))
    finally:
        cloudpickle.unregister_pickle_by_value(ob)
    rew, mask = rollouts([1, 0], [2, 3])
    assert torch.equal(f(rew, mask)[0], ob.positives_advantage(rew, mask)[0])


def test_registered_with_skyrl():
    ppo = pytest.importorskip("skyrl.backends.skyrl_train.utils.ppo_utils")
    ob.register()
    ob.register()  # idempotent
    rew, mask = rollouts([1, 0, 1], [2, 3, 4])
    adv, _ = ppo.compute_advantages_and_returns(rew, mask, index=["a", "a", "b"],
                                                adv_estimator="positives", config=None)
    assert torch.equal(adv, ob.positives_advantage(rew, mask)[0])
    try:  # the reduction exists once collect/skyrl.patch is applied
        norm = ppo.apply_loss_reduction_to_advantages_minibatch(adv, mask, "positive_token_mean", 1, 6)
    except ValueError:
        pytest.skip("SkyRL without collect/skyrl.patch")
    assert torch.equal(norm, ob.positive_token_mean(adv, mask))


def test_aime_frac_reads_display_fractions_as_fractions():
    pytest.importorskip("skyrl_gym")
    from collect import envs
    from skyrl_gym.envs.aime.env import AIMEEnv

    extras = {"reward_model": {"ground_truth": "\\dfrac{58}{3}"}}
    for answer, want in (("Answer: \\frac{58}{3}", 1.0), ("Answer: \\tfrac{58}{3}", 1.0),
                         ("Answer: \\frac{57}{3}", -1.0)):
        assert envs.AIMEFracEnv(None, extras).step(answer)["reward"] == want
    assert AIMEEnv(None, extras).step("Answer: \\frac{58}{3}")["reward"] == -1.0
    envs.register()
    envs.register()
    import skyrl_gym
    assert skyrl_gym.make("aime_frac", env_config={}, extras=extras).step("Answer: \\frac{58}{3}")["reward"] == 1.0
