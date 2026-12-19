"""Tests for belief state management."""

import pytest
import torch
from active_torchference.agent import ActiveInferenceAgent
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


@pytest.mark.parametrize(
    ("grad_mean", "grad_log_std"),
    [
        pytest.param((65504.0, 1.0), (0.25, 0.5), id="mean-overflow"),
        pytest.param((1.0, 2.0), (65504.0, 1.0), id="log-std-overflow"),
        pytest.param((1.0, 2.0), (-10.0, 1.0), id="std-overflow"),
        pytest.param((1.0, 2.0), (10.0, 1.0), id="std-underflow"),
    ],
)
def test_belief_state_rejects_invalid_updates_and_recovers(grad_mean, grad_log_std):
    dtype = torch.float16
    beliefs = BeliefState(Config(hidden_dim=2, dtype=dtype))
    mean, log_std = beliefs.mean, beliefs.log_std
    (mean.sum() + 3 * log_std.sum()).backward()
    mean_grad, log_std_grad = mean.grad, log_std.grad

    # The inputs are finite float32 gradients, but the candidate parameters or
    # decoded spread cannot be represented as a valid float16 Gaussian.
    gradients = (
        torch.tensor(grad_mean, dtype=torch.float32),
        torch.tensor(grad_log_std, dtype=torch.float32),
    )
    with pytest.raises(FloatingPointError, match="belief update"):
        beliefs.update(gradients, learning_rate=2.0)

    assert beliefs.mean is mean and beliefs.log_std is log_std
    torch.testing.assert_close(mean, torch.zeros(2, dtype=dtype))
    torch.testing.assert_close(log_std, torch.zeros(2, dtype=dtype))

    beliefs.update((torch.tensor([2.0, -4.0]), torch.tensor([-1.0, 2.0])), learning_rate=0.25)

    assert beliefs.mean is mean and beliefs.log_std is log_std
    assert mean.is_leaf and mean.requires_grad
    assert log_std.is_leaf and log_std.requires_grad
    assert mean.grad is mean_grad and log_std.grad is log_std_grad
    torch.testing.assert_close(mean_grad, torch.ones(2, dtype=dtype))
    torch.testing.assert_close(log_std_grad, torch.full((2,), 3.0, dtype=dtype))
    torch.testing.assert_close(mean, torch.tensor([-0.5, 1.0], dtype=dtype))
    torch.testing.assert_close(log_std, torch.tensor([0.25, -0.5], dtype=dtype))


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
        ([1.0 + 2.0j, -2.0], [0.5, 1.5], "prior mean"),
        ([1.0, -2.0], [0.5 + 2.0j, 1.5], "prior std"),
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


def test_belief_prior_log_overflow_preserves_reset_and_checkpoint(tmp_path):
    dtype = torch.float16
    config = Config(hidden_dim=2, dtype=dtype)
    with torch.random.fork_rng(devices=[]):
        agent = ActiveInferenceAgent(config)
        restored = ActiveInferenceAgent(config)
    beliefs = agent.beliefs
    old_mean = torch.tensor([1.0, -2.0], dtype=dtype)
    old_std = torch.tensor([0.5, 2.0], dtype=dtype)
    beliefs.set_prior(old_mean, old_std)

    new_mean = torch.tensor([3.0, 4.0], dtype=dtype)
    overflowing_std = torch.tensor([torch.finfo(dtype).max, 1.0], dtype=dtype)
    with pytest.raises(ValueError, match="prior std"):
        beliefs.set_prior(new_mean, overflowing_std)

    beliefs.reset()
    torch.testing.assert_close(beliefs.mean, old_mean)
    torch.testing.assert_close(beliefs.std, old_std)

    new_std = torch.tensor([1.0, 0.25], dtype=dtype)
    beliefs.set_prior(new_mean, new_std)
    checkpoint = tmp_path / "agent.pt"
    torch.save(agent.save_state(), checkpoint)
    restored.load_state(torch.load(checkpoint, weights_only=True))
    # The checkpoint also contains the old live posterior; reset must use the restored prior.
    torch.testing.assert_close(restored.beliefs.mean, old_mean)
    restored.reset()
    torch.testing.assert_close(restored.beliefs.mean, new_mean)
    torch.testing.assert_close(restored.beliefs.std, new_std)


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
