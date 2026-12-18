"""Tests for belief state management."""

import pytest
import torch
from active_torchference.config import Config
from active_torchference.beliefs import BeliefState, GenerativeModel


def test_belief_state_initialization():
    """Test belief state initialization."""
    config = Config(hidden_dim=4)
    beliefs = BeliefState(config)

    assert beliefs.mean.shape == (4,)
    assert beliefs.log_std.shape == (4,)
    assert beliefs.mean.requires_grad
    assert beliefs.log_std.requires_grad


def test_belief_state_std_property():
    """Test standard deviation property."""
    config = Config()
    beliefs = BeliefState(config)

    expected_std = torch.tensor([0.25, 0.5, 2.0, 4.0])
    with torch.no_grad():
        beliefs.log_std.copy_(expected_std.log())

    torch.testing.assert_close(beliefs.std, expected_std)


def test_belief_state_sample():
    """Test sampling from belief distribution."""
    config = Config(hidden_dim=4, seed=42)
    beliefs = BeliefState(config)

    samples = beliefs.sample(num_samples=10)
    assert samples.shape == (10, 4)


def test_belief_state_rejects_empty_samples():
    beliefs = BeliefState(Config())
    with pytest.raises(ValueError, match="num_samples"):
        beliefs.sample(num_samples=0)


def test_belief_state_update():
    """Test belief state update."""
    config = Config()
    beliefs = BeliefState(config)

    initial_mean = beliefs.mean.detach().clone()

    grad_mean = torch.ones_like(beliefs.mean)
    grad_log_std = torch.zeros_like(beliefs.log_std)

    beliefs.update((grad_mean, grad_log_std), learning_rate=0.1)

    # Mean should have decreased by learning_rate * gradient
    expected_mean = initial_mean - 0.1 * grad_mean
    assert torch.allclose(beliefs.mean, expected_mean)


def test_belief_state_reset():
    """Test belief state reset."""
    config = Config()
    beliefs = BeliefState(config)

    # Modify belief
    with torch.no_grad():
        beliefs.mean.fill_(5.0)

    # Reset
    beliefs.reset()

    # Should match prior
    assert torch.allclose(beliefs.mean, beliefs.prior_mean)


def test_belief_state_copies_prior_inputs():
    config = Config(hidden_dim=3, dtype=torch.float64)
    beliefs = BeliefState(config)
    expected_mean = torch.tensor([1.0, -2.0, 3.0], dtype=config.dtype)
    expected_std = torch.tensor([0.5, 1.5, 2.0], dtype=config.dtype)
    mean = expected_mean.clone().requires_grad_()
    std = expected_std.clone().requires_grad_()

    beliefs.set_prior(mean, std)
    with torch.no_grad():
        mean.zero_()
        std.fill_(1.0)
    beliefs.reset()

    assert not beliefs.prior_mean.requires_grad
    assert not beliefs.prior_log_std.requires_grad
    torch.testing.assert_close(beliefs.mean, expected_mean)
    torch.testing.assert_close(beliefs.std, expected_std)


@pytest.mark.parametrize(
    ("mean", "std", "field"),
    [
        ([1.0], [0.5, 1.5], "prior mean"),
        ([1.0, -2.0], [[0.5, 1.5]], "prior std"),
        ([float("nan"), -2.0], [0.5, 1.5], "prior mean"),
        ([1.0, -2.0], [0.0, 1.5], "prior std"),
        ([1.0, -2.0], [-1.0, 1.5], "prior std"),
        ([1.0, -2.0], [float("nan"), 1.5], "prior std"),
        ([1.0, -2.0], [float("inf"), 1.5], "prior std"),
    ],
)
def test_belief_state_rejects_invalid_priors_without_changing_them(mean, std, field):
    beliefs = BeliefState(Config(hidden_dim=2))
    before = beliefs.to_dict()

    with pytest.raises(ValueError, match=field):
        beliefs.set_prior(torch.tensor(mean), torch.tensor(std))

    assert beliefs.to_dict() == before


def test_belief_state_detach():
    """Test detaching belief state."""
    config = Config()
    beliefs = BeliefState(config)

    mean, std = beliefs.detach()
    with torch.no_grad():
        beliefs.mean.fill_(3.0)
        beliefs.log_std.fill_(1.0)

    assert not mean.requires_grad
    assert not std.requires_grad
    torch.testing.assert_close(mean, torch.zeros_like(beliefs.mean))
    torch.testing.assert_close(std, torch.ones_like(beliefs.mean))


def test_belief_state_to_dict():
    """Test belief state serialization."""
    config = Config()
    beliefs = BeliefState(config)

    state_dict = beliefs.to_dict()

    assert "mean" in state_dict
    assert "log_std" in state_dict
    assert "prior_mean" in state_dict
    assert "prior_log_std" in state_dict


def test_generative_model_forward():
    """Test generative model forward pass."""
    config = Config(hidden_dim=4, obs_dim=2)
    model = GenerativeModel(config)

    hidden_state = torch.randn(4)
    predicted_obs = model(hidden_state)

    assert predicted_obs.shape == (2,)


def test_generative_model_batch():
    """Test generative model with batch input."""
    config = Config(hidden_dim=4, obs_dim=2)
    model = GenerativeModel(config)

    hidden_states = torch.randn(10, 4)
    predicted_obs = model(hidden_states)

    assert predicted_obs.shape == (10, 2)


def test_generative_model_uncertainty_propagation():
    """Test observation prediction with uncertainty."""
    config = Config(hidden_dim=4, obs_dim=2, seed=42)
    model = GenerativeModel(config)

    belief_mean = torch.randn(4)
    belief_std = torch.ones(4) * 0.5

    obs_mean, obs_std = model.predict_with_uncertainty(belief_mean, belief_std, num_samples=100)

    assert obs_mean.shape == (2,)
    assert obs_std.shape == (2,)
    assert torch.all(obs_std > 0)


def test_generative_model_single_sample_uncertainty():
    config = Config(dtype=torch.float64)
    model = GenerativeModel(config)
    mean = torch.zeros(config.hidden_dim, dtype=config.dtype)
    std = torch.ones_like(mean)

    obs_mean, obs_std = model.predict_with_uncertainty(mean, std, num_samples=1)

    assert torch.isfinite(obs_mean).all()
    torch.testing.assert_close(
        obs_std, torch.zeros(config.obs_dim, dtype=config.dtype), rtol=0, atol=0
    )


def test_generative_model_rejects_empty_samples():
    config = Config()
    model = GenerativeModel(config)
    with pytest.raises(ValueError, match="num_samples"):
        model.predict_with_uncertainty(
            torch.zeros(config.hidden_dim), torch.ones(config.hidden_dim), num_samples=0
        )
