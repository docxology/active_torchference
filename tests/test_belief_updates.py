"""Tests for belief state updates via VFE minimization."""

import pytest
import torch
from active_torchference.config import Config
from active_torchference.agent import ActiveInferenceAgent


def test_belief_updates_with_observation():
    """Test that beliefs actually update when observing data."""
    config = Config(
        hidden_dim=4, obs_dim=2, num_belief_iterations=10, learning_rate_beliefs=0.1, seed=42
    )
    agent = ActiveInferenceAgent(config)

    # Store initial beliefs
    initial_belief_mean = agent.beliefs.mean.detach().clone()

    # Create observation
    observation = torch.tensor([1.0, 2.0])

    # Update beliefs
    info = agent.perceive(observation)

    # Beliefs should have changed
    assert not torch.allclose(agent.beliefs.mean, initial_belief_mean, atol=1e-6)

    # VFE should decrease over iterations
    assert info["vfe_final"] < info["vfe_initial"]


def test_vfe_decreases_with_iterations():
    """Test that VFE decreases with more iterations."""
    config = Config(hidden_dim=4, obs_dim=2, learning_rate_beliefs=0.1, seed=42)
    agent = ActiveInferenceAgent(config)

    observation = torch.tensor([1.0, 2.0])

    # Test with different numbers of iterations
    agent.reset()
    info_few = agent.perceive(observation, num_iterations=2)

    agent.reset()
    info_many = agent.perceive(observation, num_iterations=10)

    # More iterations should lead to lower VFE
    assert info_many["vfe_final"] <= info_few["vfe_final"]


def test_perception_improves_initial_prediction():
    config = Config(num_belief_iterations=5, seed=42)
    agent = ActiveInferenceAgent(config)
    observation = torch.tensor([1.5, 2.5])
    with torch.no_grad():
        initial_error = torch.linalg.vector_norm(
            agent.generative_model(agent.beliefs.mean) - observation
        )

    info = agent.perceive(observation)

    assert torch.linalg.vector_norm(info["predicted_obs"] - observation) < initial_error


def test_belief_updates_with_different_learning_rates():
    """Test that learning rate affects belief updates."""
    observation = torch.tensor([1.0, 2.0])

    # Low learning rate
    config_low = Config(learning_rate_beliefs=0.01, num_belief_iterations=5, seed=42)
    agent_low = ActiveInferenceAgent(config_low)
    initial_beliefs_low = agent_low.beliefs.mean.detach().clone()
    agent_low.perceive(observation)
    change_low = torch.norm(agent_low.beliefs.mean - initial_beliefs_low)

    # High learning rate
    config_high = Config(learning_rate_beliefs=0.2, num_belief_iterations=5, seed=42)
    agent_high = ActiveInferenceAgent(config_high)
    initial_beliefs_high = agent_high.beliefs.mean.detach().clone()
    agent_high.perceive(observation)
    change_high = torch.norm(agent_high.beliefs.mean - initial_beliefs_high)

    # Higher learning rate should cause larger changes
    assert change_high > change_low


def test_vfe_history_records_each_pre_update_objective():
    config = Config(num_belief_iterations=3, seed=42)
    agent = ActiveInferenceAgent(config)
    observation = torch.tensor([1.0, 2.0])
    beliefs = agent.beliefs
    expected = []
    for _ in range(config.num_belief_iterations):
        with torch.no_grad():
            cost, _ = agent.vfe_calculator.compute(
                observation,
                beliefs.mean,
                beliefs.std,
                agent.generative_model(beliefs.mean),
                beliefs.prior_mean,
                beliefs.prior_std,
            )
        expected.append(cost.item())
        agent.perceive(observation, num_iterations=1)

    agent.reset()
    info = agent.perceive(observation)

    assert info["vfe_history"] == expected
    assert info["vfe_initial"] == expected[0]
    assert info["vfe_final"] == info["vfe"].item() == expected[-1]
    torch.testing.assert_close(info["vfe_likelihood"] + info["vfe_complexity"], info["vfe"])


@pytest.mark.parametrize("num_iterations", [0, -1, 1.5, True])
def test_perception_rejects_invalid_iteration_counts(num_iterations):
    agent = ActiveInferenceAgent(Config())
    before = agent.beliefs.to_dict()

    with pytest.raises(ValueError, match="num_iterations must be a positive integer"):
        agent.perceive(torch.tensor([1.0, 2.0]), num_iterations=num_iterations)

    assert agent.beliefs.to_dict() == before


def test_perception_updates_std_toward_a_nondefault_prior():
    config = Config(num_belief_iterations=5)
    agent = ActiveInferenceAgent(config)
    prior_std = torch.tensor([0.5, 0.75, 1.25, 1.5])
    agent.beliefs.set_prior(torch.zeros(config.hidden_dim), prior_std)
    initial_error = torch.linalg.vector_norm(agent.beliefs.std.detach() - prior_std)

    info = agent.perceive(torch.tensor([1.0, 2.0]))

    assert torch.linalg.vector_norm(info["belief_std"] - prior_std) < initial_error


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_perception_widens_exp_before_std_gradient(dtype):
    with torch.random.fork_rng(devices=[]):
        agent = ActiveInferenceAgent(
            Config(
                dtype=dtype,
                precision_prior=300.0,
                learning_rate_beliefs=1e-4,
                num_belief_iterations=1,
                num_policy_iterations=1,
                num_rollouts=2,
                horizon=1,
                seed=42,
            )
        )
        beliefs = agent.beliefs
        beliefs.set_prior(torch.zeros_like(beliefs.mean), torch.full_like(beliefs.mean, 0.03125))
        with torch.no_grad():
            beliefs.log_std.fill_(torch.tensor(0.25).log().item())
            observation = agent.generative_model(beliefs.mean)
            # Evaluate the analytic KL gradient at the stored log spreads,
            # then round the gradient and parameter update to the agent dtype.
            log_variance_ratio = 2.0 * (beliefs.log_std.double() - beliefs.prior_log_std.double())
            gradient = (agent.config.precision_prior * log_variance_ratio.expm1()).to(dtype)
            expected_std = beliefs.log_std.add(
                gradient, alpha=-agent.config.learning_rate_beliefs
            ).exp()

        _, info = agent.step(observation, observation, deterministic=True)

    assert info["belief_std"].dtype == dtype
    torch.testing.assert_close(
        info["belief_std"], expected_std, rtol=torch.finfo(dtype).eps, atol=0
    )
    assert torch.isfinite(info["vfe"])
    if dtype == torch.float16:
        assert info["belief_std"][0].item() == pytest.approx(0.038, abs=0.0003)


def test_nonfinite_belief_gradients_do_not_update_posterior():
    with torch.random.fork_rng(devices=[]):
        agent = ActiveInferenceAgent(
            Config(hidden_dim=1, dtype=torch.float16, precision_prior=300.0, seed=42)
        )
    beliefs = agent.beliefs
    beliefs.set_prior(torch.zeros_like(beliefs.mean), torch.full_like(beliefs.mean, 0.03125))
    with torch.no_grad():
        beliefs.mean.fill_(0.0625)
        beliefs.log_std.fill_(torch.tensor(0.5).log().item())
        observation = agent.generative_model(beliefs.mean)
    before = beliefs.to_dict()

    # The loss and mean gradient fit, but the log-std gradient exceeds float16.
    with pytest.raises(FloatingPointError, match="variational free energy gradients"):
        agent.perceive(observation, num_iterations=1)

    assert beliefs.to_dict() == before


def test_repeated_observations_reduce_vfe():
    """Test that repeated observations of same data reduce VFE."""
    config = Config(num_belief_iterations=5, learning_rate_beliefs=0.1, seed=42)
    agent = ActiveInferenceAgent(config)

    observation = torch.tensor([1.0, 2.0])

    vfes = []
    for _ in range(5):
        info = agent.perceive(observation)
        vfes.append(info["vfe"].item())

    # VFE should decrease with repeated observations
    assert vfes[-1] < vfes[0]
