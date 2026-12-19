"""Tests for EFE computation per policy."""

import math

import pytest
import torch
from active_torchference.config import Config
from active_torchference.agent import ActiveInferenceAgent
from active_torchference.policy import PolicyEvaluator, TransitionModel
from active_torchference.beliefs import GenerativeModel
from active_torchference.free_energy import ExpectedFreeEnergy


def test_efe_returns_per_policy():
    """Test that EFE is computed for each policy separately."""
    config = Config(hidden_dim=4, obs_dim=2, action_dim=2, num_rollouts=5, horizon=3, seed=42)

    transition_model = TransitionModel(config)
    generative_model = GenerativeModel(config)
    efe_calculator = ExpectedFreeEnergy()

    evaluator = PolicyEvaluator(config, transition_model, generative_model, efe_calculator)

    belief_mean = torch.randn(4)
    belief_std = torch.ones(4) * 0.5
    preferred_obs = torch.tensor([1.0, 1.0])

    efe_per_policy, efe_per_timestep, _ = evaluator.evaluate_policy(
        belief_mean, belief_std, preferred_obs
    )

    # Should return EFE for each policy
    assert efe_per_policy.shape == (config.num_rollouts,)

    # Should return EFE per policy per timestep
    assert efe_per_timestep.shape == (config.horizon, config.num_rollouts)


def test_efe_different_policies_different_values():
    """Test that different policies have different EFE values."""
    config = Config(num_rollouts=10, horizon=3, seed=42)

    transition_model = TransitionModel(config)
    generative_model = GenerativeModel(config)
    efe_calculator = ExpectedFreeEnergy()

    evaluator = PolicyEvaluator(config, transition_model, generative_model, efe_calculator)

    belief_mean = torch.randn(config.hidden_dim)
    belief_std = torch.ones(config.hidden_dim) * 0.5
    preferred_obs = torch.randn(config.obs_dim)

    efe_per_policy, _, _ = evaluator.evaluate_policy(belief_mean, belief_std, preferred_obs)

    # Different policies should have different EFE values
    assert efe_per_policy.std() > 0


def test_best_policy_selection():
    """Test that we can identify the best policy (lowest EFE)."""
    config = Config(num_rollouts=10, horizon=3, seed=42)

    transition_model = TransitionModel(config)
    generative_model = GenerativeModel(config)
    efe_calculator = ExpectedFreeEnergy()

    evaluator = PolicyEvaluator(config, transition_model, generative_model, efe_calculator)

    belief_mean = torch.randn(config.hidden_dim)
    belief_std = torch.ones(config.hidden_dim) * 0.5
    preferred_obs = torch.randn(config.obs_dim)

    efe_per_policy, _, info = evaluator.evaluate_policy(belief_mean, belief_std, preferred_obs)

    # Info should contain best policy index
    assert "best_policy_idx" in info
    assert 0 <= info["best_policy_idx"] < config.num_rollouts

    # Best policy should have minimum EFE
    assert efe_per_policy[info["best_policy_idx"]] == efe_per_policy.min()


def test_efe_per_timestep_structure():
    """Test that EFE per timestep has correct structure."""
    config = Config(num_rollouts=5, horizon=4, seed=42)

    transition_model = TransitionModel(config)
    generative_model = GenerativeModel(config)
    efe_calculator = ExpectedFreeEnergy()

    evaluator = PolicyEvaluator(config, transition_model, generative_model, efe_calculator)

    belief_mean = torch.randn(config.hidden_dim)
    belief_std = torch.ones(config.hidden_dim) * 0.5
    preferred_obs = torch.randn(config.obs_dim)

    efe_per_policy, efe_per_timestep, _ = evaluator.evaluate_policy(
        belief_mean, belief_std, preferred_obs
    )

    assert efe_per_timestep.shape == (config.horizon, config.num_rollouts)
    torch.testing.assert_close(efe_per_timestep.sum(dim=0), efe_per_policy)


def test_agent_uses_efe_per_policy():
    """Test that agent correctly uses per-policy EFE in planning."""
    config = Config(
        hidden_dim=4, obs_dim=2, action_dim=2, num_rollouts=5, num_policy_iterations=3, seed=42
    )

    agent = ActiveInferenceAgent(config)

    observation = torch.randn(config.obs_dim)
    preferred_obs = torch.randn(config.obs_dim)

    # Perceive and plan
    agent.perceive(observation)
    planning_info = agent.plan(preferred_obs)

    # Planning info should contain per-policy EFE
    assert "efe_per_policy" in planning_info
    assert planning_info["efe_per_policy"].shape == (config.num_rollouts,)

    assert "efe_per_policy_per_timestep" in planning_info
    assert planning_info["efe_per_policy_per_timestep"].shape == (
        config.horizon,
        config.num_rollouts,
    )


def test_efe_statistics_in_info():
    """Test that EFE statistics are properly computed."""
    config = Config(num_rollouts=10, seed=42)

    transition_model = TransitionModel(config)
    generative_model = GenerativeModel(config)
    efe_calculator = ExpectedFreeEnergy()

    evaluator = PolicyEvaluator(config, transition_model, generative_model, efe_calculator)

    belief_mean = torch.randn(config.hidden_dim)
    belief_std = torch.ones(config.hidden_dim) * 0.5
    preferred_obs = torch.randn(config.obs_dim)

    _, _, info = evaluator.evaluate_policy(belief_mean, belief_std, preferred_obs)

    assert "mean_efe" in info
    assert "min_efe" in info
    assert "max_efe" in info

    # Check relationships
    assert info["min_efe"] <= info["mean_efe"] <= info["max_efe"]


def test_efe_cubature_predicts_population_moments_across_horizon():
    with torch.random.fork_rng(devices=[]):
        config = Config(
            hidden_dim=2,
            obs_dim=1,
            action_dim=1,
            num_rollouts=1,
            horizon=2,
            precision_obs=2.0,
            dtype=torch.float64,
            seed=42,
        )
        transition = TransitionModel(config)
        transition.transition_net = torch.nn.Linear(3, 2, bias=False, dtype=config.dtype)
        observation = GenerativeModel(config)
        projection = torch.nn.Linear(2, 1, bias=False, dtype=config.dtype)
        observation.observation_model = torch.nn.Sequential(projection, torch.nn.ReLU())
        with torch.no_grad():
            transition.transition_net.weight.copy_(
                torch.tensor([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0]], dtype=config.dtype)
            )
            projection.weight.copy_(torch.tensor([[1.0, 0.0]], dtype=config.dtype))

        calculator = ExpectedFreeEnergy(precision_obs=config.precision_obs)
        evaluator = PolicyEvaluator(config, transition, observation, calculator)
        mean = torch.zeros(2, dtype=config.dtype)
        std = torch.tensor([1.0, 2.0], dtype=config.dtype) / math.sqrt(2.0)
        goal = torch.zeros(1, dtype=config.dtype)
        total, per_timestep, diagnostics = evaluator.evaluate_policy(mean, std, goal)

    # Cubature observations are (1, 2, 0, 0) after one step and (1, 4, 0, 0) after two.
    means = torch.tensor([[3.0 / 4.0], [5.0 / 4.0]], dtype=config.dtype)
    variances = torch.tensor([[11.0 / 16.0], [43.0 / 16.0]], dtype=config.dtype)
    information = 0.5 * torch.log1p(2.0 * variances)
    torch.testing.assert_close(
        torch.stack([step["epistemic"] for step in diagnostics["efe_components"]]), information
    )
    expected_cost = means.square() - information
    torch.testing.assert_close(per_timestep, expected_cost)
    torch.testing.assert_close(total, expected_cost.sum(dim=0))
    torch.testing.assert_close(diagnostics["predicted_observations"], means[-1:])


@pytest.mark.parametrize(
    ("offset", "scale", "precision", "epistemic_weight", "expected_score", "expected_goal_grad"),
    [
        (0.0, 512.0, 2.0**-8, 1.0, 128.0 - 0.5 * math.log(257.0), -1.0),
        (1.0, 2.0**-10, 2.0**20, 0.0, 0.125, -512.0),
    ],
    ids=["large-observations", "mean-between-half-values"],
)
def test_half_efe_scores_cubature_moments_in_working_precision(
    offset, scale, precision, epistemic_weight, expected_score, expected_goal_grad
):
    with torch.random.fork_rng(devices=[]):
        config = Config(
            hidden_dim=1,
            obs_dim=1,
            action_dim=1,
            num_rollouts=3,
            horizon=1,
            precision_obs=precision,
            epistemic_weight=epistemic_weight,
            dtype=torch.float16,
            device="cpu",
            seed=42,
        )
        transition = TransitionModel(config)
        transition.transition_net = torch.nn.Linear(2, 1, bias=False, dtype=config.dtype)
        projection = torch.nn.Linear(1, 1, dtype=config.dtype)
        observation = torch.nn.Sequential(torch.nn.ReLU(), projection)
        with torch.no_grad():
            transition.transition_net.weight.copy_(torch.eye(1, 2, dtype=config.dtype))
            projection.weight.fill_(scale)
            projection.bias.fill_(offset)

        calculator = ExpectedFreeEnergy(
            precision_obs=config.precision_obs, epistemic_weight=config.epistemic_weight
        )
        evaluator = PolicyEvaluator(config, transition, observation, calculator)
        goal = torch.full((1,), offset, dtype=config.dtype, requires_grad=True)
        total, per_timestep, diagnostics = evaluator.evaluate_policy(
            torch.zeros_like(goal), torch.ones_like(goal), goal
        )

    # The ±1 points yield observations offset + scale and offset. The
    # predictive mean is offset + scale / 2, even if that mean rounds in half.
    expected = torch.full((config.num_rollouts,), expected_score, dtype=config.dtype)
    torch.testing.assert_close(total, expected)
    torch.testing.assert_close(per_timestep, expected.unsqueeze(0))
    torch.testing.assert_close(
        diagnostics["predicted_observations"],
        torch.full((config.num_rollouts, 1), offset + scale / 2, dtype=config.dtype),
    )
    (goal_grad,) = torch.autograd.grad(total.mean(), goal)
    torch.testing.assert_close(goal_grad, torch.full_like(goal, expected_goal_grad))


@pytest.mark.parametrize("spread_shape", [(), (1,), (2,)], ids=["scalar", "singleton", "vector"])
def test_efe_cubature_isotropic_spread_with_single_batch_models(spread_shape):
    with torch.random.fork_rng(devices=[]):
        config = Config(
            hidden_dim=2, obs_dim=1, action_dim=1, num_rollouts=3, horizon=2, dtype=torch.float64
        )
        transition = TransitionModel(config)
        dynamics = torch.nn.Linear(3, 2, bias=False, dtype=config.dtype)
        transition.transition_net = torch.nn.Sequential(
            torch.nn.BatchNorm1d(3, eps=0.0, affine=False, dtype=config.dtype).eval(), dynamics
        )
        projection = torch.nn.Linear(2, 1, bias=False, dtype=config.dtype)
        observation = torch.nn.Sequential(
            torch.nn.BatchNorm1d(2, eps=0.0, affine=False, dtype=config.dtype).eval(), projection
        )
        with torch.no_grad():
            dynamics.weight.copy_(torch.eye(2, 3, dtype=config.dtype))
            projection.weight.copy_(torch.tensor([[1.0, -1.0]], dtype=config.dtype))

        evaluator = PolicyEvaluator(
            config, transition, observation, ExpectedFreeEnergy(precision_obs=1.0)
        )
        mean = torch.tensor([1.0, -1.0], dtype=config.dtype)
        std = torch.ones(spread_shape, dtype=config.dtype, requires_grad=True)
        goal = torch.tensor([2.0], dtype=config.dtype)
        _, per_timestep, diagnostics = evaluator.evaluate_policy(mean, std, goal)

    # Identity dynamics preserve unit variances and zero covariance, so s[0] - s[1] has variance 2.
    information = torch.stack([step["epistemic"] for step in diagnostics["efe_components"]])
    expected_variance = torch.full((config.horizon, config.num_rollouts), 2.0, dtype=config.dtype)
    torch.testing.assert_close(torch.expm1(2.0 * information), expected_variance)
    torch.testing.assert_close(diagnostics["predicted_observations"], goal.expand(3, 1))

    # Each latent spread contributes -1/3 to the cost gradient at unit spread.
    (gradient,) = torch.autograd.grad(per_timestep.mean(), std)
    torch.testing.assert_close(gradient, torch.full_like(std, -2.0 / (3.0 * std.numel())))


def test_efe_collapsed_scalar_belief_matches_deterministic_rollout():
    with torch.random.fork_rng(devices=[]):
        config = Config(
            hidden_dim=1,
            obs_dim=1,
            action_dim=1,
            num_rollouts=3,
            horizon=2,
            seed=42,
        )
        evaluator = PolicyEvaluator(
            config, TransitionModel(config), GenerativeModel(config), ExpectedFreeEnergy()
        )
        std = torch.zeros((), requires_grad=True)
        mean = torch.tensor(0.5)
        goal = torch.tensor([1.0])
        total, per_timestep, info = evaluator.evaluate_policy(mean, std, goal)

    with torch.no_grad():
        _, observations = evaluator.rollout(mean, info["action_samples"].unsqueeze(1))
        expected_cost = 0.5 * (torch.stack(observations) - goal).square().sum(dim=-1)
    torch.testing.assert_close(per_timestep, expected_cost)
    torch.testing.assert_close(info["predicted_observations"], observations[-1])
    for component in info["efe_components"]:
        torch.testing.assert_close(component["epistemic"], torch.zeros(config.num_rollouts))

    gradients = torch.autograd.grad(
        total.sum(), (evaluator.action_mean, evaluator.action_log_std, std)
    )
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
    torch.testing.assert_close(gradients[-1], torch.zeros_like(std))


def test_efe_components_per_policy():
    """Test that EFE components are tracked."""
    config = Config(num_rollouts=5, horizon=3, seed=42)

    transition_model = TransitionModel(config)
    generative_model = GenerativeModel(config)
    efe_calculator = ExpectedFreeEnergy()

    evaluator = PolicyEvaluator(config, transition_model, generative_model, efe_calculator)

    belief_mean = torch.randn(config.hidden_dim)
    belief_std = torch.ones(config.hidden_dim) * 0.5
    preferred_obs = torch.randn(config.obs_dim)

    _, per_timestep, info = evaluator.evaluate_policy(belief_mean, belief_std, preferred_obs)

    assert len(info["efe_components"]) == config.horizon
    for time, components in enumerate(info["efe_components"]):
        assert components["epistemic"].shape == (config.num_rollouts,)
        assert components["pragmatic"].shape == (config.num_rollouts,)
        torch.testing.assert_close(components["efe"], per_timestep[time])
