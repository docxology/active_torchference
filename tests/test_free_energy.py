"""Tests for free energy computations."""

import math

import pytest
import torch

from active_torchference.agent import ActiveInferenceAgent
from active_torchference.config import Config
from active_torchference.free_energy import VariationalFreeEnergy, ExpectedFreeEnergy


def test_vfe_initialization():
    """Test VFE calculator initialization."""
    vfe = VariationalFreeEnergy(precision_obs=1.0, precision_prior=1.0)
    assert vfe.precision_obs == 1.0
    assert vfe.precision_prior == 1.0


def test_vfe_compute():
    """Test VFE computation."""
    vfe = VariationalFreeEnergy()

    observation = torch.tensor([1.0, 2.0])
    belief_mean = torch.tensor([1.1, 2.1])
    belief_std = torch.tensor([0.5, 0.5])
    predicted_obs = torch.tensor([1.1, 2.1])
    prior_mean = torch.tensor([0.0, 0.0])
    prior_std = torch.tensor([1.0, 1.0])

    total_vfe, components = vfe.compute(
        observation, belief_mean, belief_std, predicted_obs, prior_mean, prior_std
    )

    assert total_vfe.shape == ()
    assert total_vfe >= 0  # VFE should be non-negative
    assert "likelihood" in components
    assert "complexity" in components
    assert "vfe" in components


def test_vfe_perfect_prediction():
    """Test VFE with perfect prediction and prior match."""
    vfe = VariationalFreeEnergy()

    observation = torch.tensor([1.0, 2.0])
    belief_mean = torch.tensor([1.0, 2.0])
    belief_std = torch.tensor([1.0, 1.0])
    predicted_obs = torch.tensor([1.0, 2.0])
    prior_mean = torch.tensor([1.0, 2.0])
    prior_std = torch.tensor([1.0, 1.0])

    total_vfe, _ = vfe.compute(
        observation, belief_mean, belief_std, predicted_obs, prior_mean, prior_std
    )

    # VFE should be near zero with perfect prediction and prior match
    assert torch.isclose(total_vfe, torch.tensor(0.0), atol=1e-4)


def test_prior_precision_weights_the_existing_kl_once():
    vfe = VariationalFreeEnergy(precision_obs=2.0, precision_prior=3.0)
    total, components = vfe.compute(
        observation=torch.tensor([0.0]),
        belief_mean=torch.tensor([3.0]),
        belief_std=torch.tensor([1.0]),
        predicted_obs=torch.tensor([2.0]),
        prior_mean=torch.tensor([1.0]),
        prior_std=torch.tensor([2.0]),
    )

    kl = 0.5 * (math.log(4.0) + 5.0 / 4.0 - 1.0)
    torch.testing.assert_close(components["complexity"], torch.tensor(3.0 * kl))
    torch.testing.assert_close(components["likelihood"], torch.tensor(4.0))
    torch.testing.assert_close(total, components["likelihood"] + components["complexity"])
    torch.testing.assert_close(components["vfe"], total)


@pytest.mark.parametrize(
    ("observation_value", "observation_dtype", "belief_value", "belief_dtype"),
    [
        (0.0, torch.float32, 200.0, torch.float16),
        (400.0, torch.float16, 0.0, torch.float32),
    ],
)
def test_vfe_keeps_mixed_precision_contributions_above_float16_range(
    observation_value, observation_dtype, belief_value, belief_dtype
):
    observation = torch.tensor([observation_value], dtype=observation_dtype, requires_grad=True)
    belief_mean = torch.tensor([belief_value], dtype=belief_dtype, requires_grad=True)
    std = torch.ones_like(belief_mean)

    total, components = VariationalFreeEnergy(precision_prior=4.0).compute(
        observation,
        belief_mean,
        std,
        torch.zeros_like(observation),
        torch.zeros_like(belief_mean),
        std,
    )
    grad_observation, grad_belief = torch.autograd.grad(total, (observation, belief_mean))

    torch.testing.assert_close(total, torch.tensor(80000.0, dtype=torch.float32))
    torch.testing.assert_close(
        components["likelihood"], total.new_tensor(0.5 * observation_value**2)
    )
    torch.testing.assert_close(components["complexity"], total.new_tensor(2 * belief_value**2))
    torch.testing.assert_close(components["vfe"], total)
    torch.testing.assert_close(grad_observation, torch.full_like(observation, observation_value))
    torch.testing.assert_close(grad_belief, torch.full_like(belief_mean, 4 * belief_value))


@pytest.mark.parametrize(
    ("std_shape", "log_spread", "prior_weight", "result_dtype"),
    [
        ((1,), -20.0, 3.0, torch.float32),
        ((), 2.0**-10, 2.0**16, torch.float16),
    ],
)
def test_vfe_preserves_mixed_precision_log_std_gradients(
    std_shape, log_spread, prior_weight, result_dtype
):
    mean = torch.zeros(1, dtype=torch.float16)
    log_std = torch.full(std_shape, log_spread, dtype=torch.float16, requires_grad=True)
    std = log_std.float().exp()
    prior_std = torch.ones_like(std)

    total, components = VariationalFreeEnergy(precision_prior=prior_weight).compute(
        mean, mean, std, mean, mean, prior_std
    )
    (gradient,) = torch.autograd.grad(total, log_std)

    expected = prior_weight * (0.5 * math.expm1(2 * log_spread) - log_spread)
    torch.testing.assert_close(total, torch.tensor(expected, dtype=result_dtype))
    torch.testing.assert_close(components["complexity"], total)
    torch.testing.assert_close(components["likelihood"], total.new_zeros(()))
    torch.testing.assert_close(
        gradient, torch.full_like(log_std, prior_weight * math.expm1(2 * log_spread))
    )


def test_prior_precision_pulls_posterior_toward_the_prior():
    prior_mean = torch.tensor([1.0])
    prior_std = torch.tensor([0.5])
    distances = []
    with torch.random.fork_rng(devices=[]):
        for weight in (0.5, 3.0):
            config = Config(
                hidden_dim=1, obs_dim=1, precision_prior=weight, learning_rate_beliefs=0.05, seed=42
            )
            agent = ActiveInferenceAgent(config)
            agent.beliefs.set_prior(prior_mean, prior_std)
            with torch.no_grad():
                agent.beliefs.mean.fill_(2.0)
                # Match the observation so the first update comes only from KL.
                observation = agent.generative_model(agent.beliefs.mean)

            posterior = agent.perceive(observation, num_iterations=1)
            distances.append(
                (
                    (posterior["belief_mean"] - prior_mean).abs().item(),
                    (posterior["belief_std"] - prior_std).abs().item(),
                )
            )

    (weak_mean, weak_std), (strong_mean, strong_std) = distances
    assert strong_mean < weak_mean < 1.0
    assert strong_std < weak_std < 0.5


def test_efe_initialization():
    """Test EFE calculator initialization."""
    efe = ExpectedFreeEnergy(epistemic_weight=1.0, pragmatic_weight=1.0, precision_obs=1.0)
    assert efe.epistemic_weight == 1.0
    assert efe.pragmatic_weight == 1.0


def test_efe_compute_with_explicit_state_entropy_cost():
    efe = ExpectedFreeEnergy(epistemic_weight=2.0, pragmatic_weight=3.0, precision_obs=4.0)
    predicted_obs = torch.tensor([1.0, 2.0])
    predicted_obs_std = torch.tensor([0.1, 0.1])
    preferred_obs = torch.tensor([1.5, 2.5])

    total, components = efe.compute(
        predicted_obs, predicted_obs_std, preferred_obs, torch.tensor(0.5)
    )
    higher_entropy, _ = efe.compute(
        predicted_obs=predicted_obs,
        predicted_obs_std=100.0 * predicted_obs_std,
        preferred_obs=preferred_obs,
        state_entropy=torch.tensor(1.0),
    )

    torch.testing.assert_close(components["epistemic"], torch.tensor(-0.5))
    torch.testing.assert_close(components["pragmatic"], torch.tensor(-1.0))
    torch.testing.assert_close(components["efe"], total)
    torch.testing.assert_close(total, torch.tensor(4.0))
    torch.testing.assert_close(higher_entropy, torch.tensor(5.0))


@pytest.mark.parametrize(
    ("entropy_value", "costs", "result_dtype", "entropy_gradient"),
    [
        ([0.25, 0.5], [6.5, 7.0], torch.float64, 2.0),
        (0.25, [6.5, 6.5], torch.float16, 4.0),
    ],
)
def test_efe_explicit_entropy_ignores_spread_and_preserves_diagnostic_dtypes(
    entropy_value, costs, result_dtype, entropy_gradient
):
    efe = ExpectedFreeEnergy(epistemic_weight=2.0, pragmatic_weight=3.0, precision_obs=4.0)
    predicted = torch.ones((2, 1), dtype=torch.float16)
    std = torch.full_like(predicted, math.nan, requires_grad=True)
    preferred = predicted.new_zeros(1)
    entropy = torch.tensor(entropy_value, dtype=torch.float64, requires_grad=True)

    total, components = efe.compute(predicted, std, preferred, state_entropy=entropy)
    total.sum().backward()

    torch.testing.assert_close(total, torch.tensor(costs, dtype=result_dtype))
    torch.testing.assert_close(components["epistemic"], -entropy.detach())
    torch.testing.assert_close(components["pragmatic"], predicted.new_full((2,), -2.0))
    torch.testing.assert_close(components["efe"], total)
    torch.testing.assert_close(entropy.grad, torch.full_like(entropy, entropy_gradient))
    assert std.grad is None
    assert not any(component.requires_grad for component in components.values())


def test_efe_observation_uncertainty_lowers_cost_at_fixed_mean():
    efe = ExpectedFreeEnergy(epistemic_weight=2.0, pragmatic_weight=3.0, precision_obs=2.0)
    predicted_obs = torch.tensor([[1.0, 2.0], [1.0, 2.0]])
    predicted_obs_std = torch.tensor([[0.0, 0.0], [1.0, 2.0]])
    preferred_obs = torch.tensor([1.5, 2.5])

    total, components = efe.compute(predicted_obs, predicted_obs_std, preferred_obs)

    information = torch.tensor([0.0, 0.5 * math.log(3.0 * 9.0)])
    torch.testing.assert_close(components["epistemic"], information)
    torch.testing.assert_close(components["pragmatic"], torch.full((2,), -0.5))
    torch.testing.assert_close(total, 1.5 - 2.0 * information)
    assert total[1] < total[0]


@pytest.mark.parametrize("epistemic_weight", [0.0, 1.0])
def test_efe_float16_large_spreads_preserve_information(epistemic_weight):
    efe = ExpectedFreeEnergy(epistemic_weight=epistemic_weight)
    spreads = (300.0, 600.0)
    std = torch.tensor(spreads, dtype=torch.float16, requires_grad=True)
    predicted = std.new_full((2, 1), 1.0)
    preferred = std.new_full((1,), 2.0)

    total, components = efe.compute(predicted, std.unsqueeze(-1), preferred)

    information = [0.5 * math.log1p(sigma**2) for sigma in spreads]
    torch.testing.assert_close(components["epistemic"], std.new_tensor(information))
    torch.testing.assert_close(
        total, std.new_tensor([0.5 - epistemic_weight * value for value in information])
    )
    (grad_std,) = torch.autograd.grad(total.sum(), std)
    expected_gradient = std.new_tensor(
        [-epistemic_weight * sigma / (1.0 + sigma**2) for sigma in spreads]
    )
    torch.testing.assert_close(grad_std, expected_gradient)


@pytest.mark.parametrize(
    ("prediction_shape", "preference_dtype", "result_dtype"),
    [
        ((2, 1), torch.float16, torch.float16),
        ((1,), torch.float64, torch.float16),
        ((2, 1), torch.float64, torch.float64),
    ],
)
def test_efe_weights_tiny_float16_information_before_narrowing(
    prediction_shape, preference_dtype, result_dtype
):
    efe = ExpectedFreeEnergy(epistemic_weight=16.0)
    spread = 2.0**-13
    std = torch.tensor([[0.0], [spread]], dtype=torch.float16, requires_grad=True)
    predicted = std.new_zeros(prediction_shape)
    preferred = torch.zeros(1, dtype=preference_dtype)

    total, components = efe.compute(predicted, std, preferred)
    (gradient,) = torch.autograd.grad(total.sum(), std)

    torch.testing.assert_close(
        total, torch.tensor([0.0, -(2.0**-23)], dtype=result_dtype), rtol=1e-7, atol=0.0
    )
    assert total.argmin().item() == 1
    torch.testing.assert_close(components["efe"], total)
    torch.testing.assert_close(components["epistemic"], std.new_zeros(2), rtol=0.0, atol=0.0)
    torch.testing.assert_close(components["pragmatic"], preferred.new_zeros(prediction_shape[:-1]))
    torch.testing.assert_close(
        gradient, std.new_tensor([[0.0], [-16.0 * spread / (1 + spread**2)]])
    )


@pytest.mark.parametrize("spread_dtype", [torch.bfloat16, torch.float32])
def test_efe_promotes_spread_before_squaring(spread_dtype):
    efe = ExpectedFreeEnergy()
    spread = 2.0**-75
    std = torch.tensor([[0.0], [spread]], dtype=spread_dtype, requires_grad=True)
    predicted = torch.zeros((2, 1), dtype=torch.float64)

    total, components = efe.compute(predicted, std, torch.zeros_like(predicted))
    (gradient,) = torch.autograd.grad(total.sum(), std)

    expected = predicted.new_tensor([0.0, -(2.0**-151)])
    torch.testing.assert_close(total, expected, rtol=1e-7, atol=0.0)
    torch.testing.assert_close(components["efe"], expected, rtol=1e-7, atol=0.0)
    torch.testing.assert_close(components["epistemic"], std.new_zeros(2), rtol=0.0, atol=0.0)
    torch.testing.assert_close(components["pragmatic"], predicted.new_zeros(2))
    torch.testing.assert_close(gradient, std.new_tensor([[0.0], [-spread]]), rtol=0.0, atol=0.0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_efe_information_preserves_extreme_and_tiny_spreads(dtype):
    precision = 4.0
    efe = ExpectedFreeEnergy(precision_obs=precision)
    small_spreads = (0.0, 1e-25, 1e-8)
    maximum = torch.finfo(dtype).max
    large_spreads = (maximum / 2.0, maximum)
    std = torch.tensor(small_spreads + large_spreads, dtype=dtype, requires_grad=True)
    predicted = torch.ones_like(std).unsqueeze(-1)

    total, components = efe.compute(predicted, std.unsqueeze(-1), predicted[0])

    # At the largest spreads, the +1 in log1p is below floating-point resolution.
    information = std.new_tensor(
        [0.5 * math.log1p(precision * sigma**2) for sigma in small_spreads]
        + [math.log(sigma) + 0.5 * math.log(precision) for sigma in large_spreads]
    )
    torch.testing.assert_close(components["epistemic"], information, rtol=1e-6, atol=0.0)
    torch.testing.assert_close(total, -information, rtol=1e-6, atol=0.0)
    assert total[-1] < total[-2]

    # Scale the loss so even the gradients of the largest spreads are normal.
    (grad_std,) = torch.autograd.grad(16.0 * total.sum(), std)
    expected_gradient = std.new_tensor(
        [-16.0 * precision * sigma / (1.0 + precision * sigma**2) for sigma in small_spreads]
        + [-16.0 / sigma for sigma in large_spreads]
    )
    torch.testing.assert_close(grad_std, expected_gradient, rtol=1e-6, atol=0.0)


def test_efe_goal_matching():
    """Test EFE with goal-matching predictions."""
    efe = ExpectedFreeEnergy(epistemic_weight=0.0, pragmatic_weight=1.0)

    # Perfect goal match
    predicted_obs = torch.tensor([1.0, 2.0])
    preferred_obs = torch.tensor([1.0, 2.0])

    efe_perfect, _ = efe.compute(predicted_obs, torch.ones_like(predicted_obs) * 0.1, preferred_obs)

    # Poor goal match
    predicted_obs_bad = torch.tensor([5.0, 6.0])
    efe_bad, _ = efe.compute(
        predicted_obs_bad, torch.ones_like(predicted_obs_bad) * 0.1, preferred_obs
    )

    # Perfect match should have lower EFE
    assert efe_perfect < efe_bad


def test_efe_categorical():
    """Test categorical EFE computation."""
    efe = ExpectedFreeEnergy()

    predicted_probs = torch.tensor([0.7, 0.2, 0.1])
    preferred_probs = torch.tensor([0.8, 0.15, 0.05])

    total_efe, components = efe.compute_categorical(predicted_probs, preferred_probs)

    assert total_efe.shape == ()
    assert "epistemic" in components
    assert "pragmatic" in components


def test_efe_epistemic_value():
    """Test epistemic value (exploration) in EFE."""
    efe = ExpectedFreeEnergy(epistemic_weight=1.0, pragmatic_weight=0.0)

    # High uncertainty
    predicted_probs_uncertain = torch.tensor([0.5, 0.5])
    preferred_probs = torch.tensor([1.0, 0.0])

    efe_uncertain, comp_uncertain = efe.compute_categorical(
        predicted_probs_uncertain, preferred_probs
    )

    # Low uncertainty
    predicted_probs_certain = torch.tensor([0.99, 0.01])
    efe_certain, comp_certain = efe.compute_categorical(predicted_probs_certain, preferred_probs)

    # Higher uncertainty should have more epistemic value (lower EFE with pure epistemic)
    assert comp_uncertain["epistemic"] > comp_certain["epistemic"]
    assert efe_uncertain < efe_certain


def test_categorical_epistemic_efe_is_finite_with_float16_zero_mass():
    efe = ExpectedFreeEnergy(epistemic_weight=1.0, pragmatic_weight=0.0)
    predicted = torch.tensor(
        [[0.5, 0.5, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float16, requires_grad=True
    )
    preferred = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float16, requires_grad=True)

    total, components = efe.compute_categorical(predicted, preferred)

    torch.testing.assert_close(total, torch.tensor([-math.log(2.0), 0.0], dtype=torch.float16))
    assert torch.isfinite(components["pragmatic"]).all()
    grad_predicted, grad_preferred = torch.autograd.grad(total.sum(), (predicted, preferred))
    assert torch.isfinite(grad_predicted).all()
    torch.testing.assert_close(grad_preferred, torch.zeros_like(preferred))


def test_categorical_pragmatic_efe_preserves_small_positive_float16_preference():
    efe = ExpectedFreeEnergy(epistemic_weight=0.0, pragmatic_weight=1.0)
    small = 2.0**-15
    predicted = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float16)
    preferred = torch.tensor([small, 0.03125 - small, 0.96875], dtype=torch.float16)

    total, _ = efe.compute_categorical(predicted, preferred)

    torch.testing.assert_close(total, torch.tensor(-math.log(small), dtype=torch.float16))


def test_categorical_pragmatic_efe_ranks_zero_below_smallest_float16_preference():
    efe = ExpectedFreeEnergy(epistemic_weight=0.0, pragmatic_weight=1.0)
    smallest = 2.0**-24
    predicted = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0]],
        dtype=torch.float16,
        requires_grad=True,
    )
    preferred = torch.tensor(
        [0.0, smallest, 2.0**-14 - smallest, 0.03125 - 2.0**-14, 0.96875],
        dtype=torch.float16,
        requires_grad=True,
    )

    total, _ = efe.compute_categorical(predicted, preferred)

    expected = predicted.new_tensor([-math.log(1e-8), -math.log(smallest)])
    torch.testing.assert_close(total, expected)
    assert total[0] > total[1]

    grad_predicted, grad_preferred = torch.autograd.grad(total[0], (predicted, preferred))
    torch.testing.assert_close(grad_predicted[0, :2], expected)
    torch.testing.assert_close(grad_preferred, torch.zeros_like(preferred))
