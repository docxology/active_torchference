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
    (
        "dtype",
        "offset",
        "scale",
        "precision",
        "epistemic_weight",
        "expected_score",
        "expected_goal_grad",
    ),
    [
        (torch.float16, 0.0, 512.0, 2.0**-8, 1.0, 128.0 - 0.5 * math.log(257.0), -1.0),
        (torch.float16, 1.0, 2.0**-10, 2.0**20, 0.0, 0.125, -512.0),
        (torch.bfloat16, 1.0, 2.0**-7, 2.0**14, 0.0, 0.125, -64.0),
    ],
    ids=["large-observations", "mean-between-float16-values", "mean-between-bfloat16-values"],
)
def test_low_precision_efe_scores_cubature_moments_in_working_precision(
    dtype, offset, scale, precision, epistemic_weight, expected_score, expected_goal_grad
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
            dtype=dtype,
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
    # predictive mean is offset + scale / 2, even if that mean rounds in storage.
    expected = torch.full((config.num_rollouts,), expected_score, dtype=torch.float32)
    torch.testing.assert_close(total, expected)
    torch.testing.assert_close(per_timestep, expected.unsqueeze(0))
    torch.testing.assert_close(
        diagnostics["predicted_observations"],
        torch.full((config.num_rollouts, 1), offset + scale / 2, dtype=config.dtype),
    )
    (goal_grad,) = torch.autograd.grad(total.mean(), goal)
    torch.testing.assert_close(goal_grad, torch.full_like(goal, expected_goal_grad))


@pytest.mark.parametrize(
    ("goal_dtype", "score_dtype"),
    [(torch.float16, torch.float32), (torch.float64, torch.float64)],
    ids=["half-goal", "double-goal"],
)
def test_half_efe_cancels_out_of_range_timestep_costs(goal_dtype, score_dtype):
    with torch.random.fork_rng(devices=[]):
        config = Config(
            hidden_dim=1,
            obs_dim=1,
            action_dim=1,
            num_rollouts=2,
            horizon=2,
            precision_obs=1.0,
            pragmatic_weight=1.0,
            epistemic_weight=16_000.0,
            dtype=torch.float16,
            seed=42,
        )
        transition = TransitionModel(config)
        transition.transition_net = torch.nn.Linear(2, 1, bias=False, dtype=config.dtype)
        calculator = ExpectedFreeEnergy(
            precision_obs=config.precision_obs,
            pragmatic_weight=config.pragmatic_weight,
            epistemic_weight=config.epistemic_weight,
        )
        evaluator = PolicyEvaluator(config, transition, torch.nn.Identity(), calculator)
        with torch.no_grad():
            transition.transition_net.weight.fill_(1.0)
            evaluator.action_mean.fill_(550.0)
            evaluator.action_log_std.fill_(-20.0)

        total, per_timestep, diagnostics = evaluator.evaluate_policy(
            torch.zeros(1, dtype=config.dtype),
            torch.full((1,), 128.0, dtype=config.dtype),
            torch.full((1,), 550.0, dtype=goal_dtype),
        )

    # The predicted means are 550 and 1100, both with standard deviation 128.
    # The two costs exceed the half range in opposite directions but sum to about -4016.
    information = 0.5 * math.log1p(128.0**2)
    pragmatic = torch.tensor([0.0, -0.5 * 550.0**2], dtype=torch.float64)
    costs = -(16_000.0 * information + pragmatic)
    atol = 0.02 if score_dtype == torch.float32 else 1e-8
    torch.testing.assert_close(
        per_timestep, costs[:, None].to(score_dtype).expand_as(per_timestep), rtol=0, atol=atol
    )
    expected_total = costs.sum().to(score_dtype)
    torch.testing.assert_close(total, expected_total.expand(config.num_rollouts), rtol=0, atol=atol)
    torch.testing.assert_close(diagnostics["mean_efe"], expected_total, rtol=0, atol=atol)
    torch.testing.assert_close(
        torch.stack([step["pragmatic"] for step in diagnostics["efe_components"]]),
        pragmatic[:, None].to(score_dtype).expand_as(per_timestep),
    )
    torch.testing.assert_close(
        torch.stack([step["epistemic"] for step in diagnostics["efe_components"]]),
        torch.full_like(per_timestep, information),
    )
    torch.testing.assert_close(
        diagnostics["predicted_observations"],
        torch.full((config.num_rollouts, 1), 1100.0, dtype=config.dtype),
    )
    torch.testing.assert_close(
        diagnostics["action_samples"],
        torch.full((config.num_rollouts, 1), 550.0, dtype=config.dtype),
    )
    (mean_grad,) = torch.autograd.grad(total.mean(), evaluator.action_mean)
    torch.testing.assert_close(mean_grad, torch.full_like(mean_grad, 1100.0))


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


@pytest.mark.parametrize(
    ("goal_dtype", "calculator_dtype", "expected_dtype"),
    [
        (torch.float32, torch.float16, torch.float32),
        (torch.float32, torch.float64, torch.float64),
        (torch.float64, torch.float32, torch.float64),
    ],
    ids=["half-outputs", "double-outputs", "double-goal"],
)
def test_injected_efe_scores_use_at_least_working_precision(
    goal_dtype, calculator_dtype, expected_dtype
):
    class FixedScore:
        def compute(self, predicted_obs, predicted_obs_std, preferred_obs):
            score = torch.full_like(predicted_obs[:, 0], 40_000.0, dtype=calculator_dtype)
            return score, {
                "efe": score,
                "epistemic": torch.zeros_like(score),
                "pragmatic": -score,
            }

    with torch.random.fork_rng(devices=[]):
        config = Config(
            hidden_dim=1,
            obs_dim=1,
            action_dim=1,
            num_rollouts=2,
            horizon=2,
            dtype=torch.float16,
            device="cpu",
            seed=42,
        )
        evaluator = PolicyEvaluator(
            config, TransitionModel(config), torch.nn.Identity(), FixedScore()
        )
        belief = torch.zeros(1, dtype=config.dtype)
        total, per_timestep, info = evaluator.evaluate_policy(
            belief, belief, torch.zeros(1, dtype=goal_dtype)
        )

    expected = torch.full((config.horizon, config.num_rollouts), 40_000.0, dtype=expected_dtype)
    torch.testing.assert_close(per_timestep, expected)
    torch.testing.assert_close(total, expected.sum(dim=0))
    torch.testing.assert_close(
        torch.stack([step["efe"] for step in info["efe_components"]]), expected
    )


def test_injected_efe_gathers_with_integer_goal():
    class FeatureScorer:
        def compute(self, predicted_obs, predicted_obs_std, preferred_obs):
            # The singleton goal is broadcast across features; select one index per policy.
            score = predicted_obs.gather(-1, preferred_obs[:, :1]).squeeze(-1)
            return score, {"efe": score}

    class FixedObservations(torch.nn.Module):
        def forward(self, state):
            return state.new_tensor([2.0, 5.0]).expand(state.shape[0], -1)

    with torch.random.fork_rng(devices=[]):
        config = Config(
            hidden_dim=1,
            obs_dim=2,
            action_dim=1,
            num_rollouts=2,
            horizon=2,
            dtype=torch.float32,
            device="cpu",
            seed=42,
        )
        evaluator = PolicyEvaluator(
            config, TransitionModel(config), FixedObservations(), FeatureScorer()
        )
        belief = torch.zeros(1, dtype=config.dtype)
        total, per_timestep, _ = evaluator.evaluate_policy(
            belief, belief, torch.tensor([1], dtype=torch.long)
        )

    expected = torch.full((config.horizon, config.num_rollouts), 5.0, dtype=config.dtype)
    torch.testing.assert_close(per_timestep, expected)
    torch.testing.assert_close(total, expected.sum(dim=0))


def test_injected_efe_components_snapshot_each_timestep():
    class ReusingScorer:
        def __init__(self):
            self.components = {}

        def compute(self, predicted_obs, predicted_obs_std, preferred_obs):
            score = predicted_obs.squeeze(-1)
            self.components.update(
                efe=score,
                epistemic=score,
                pragmatic=-2 * score,
                details={"maximum": score.max(dim=0)},
            )
            return score, self.components

    with torch.random.fork_rng(devices=[]):
        config = Config(
            hidden_dim=1,
            obs_dim=1,
            action_dim=1,
            num_rollouts=2,
            horizon=2,
            dtype=torch.float16,
            device="cpu",
            seed=42,
        )
        transition = TransitionModel(config)
        transition.transition_net = torch.nn.Linear(2, 1, dtype=config.dtype)
        with torch.no_grad():
            transition.transition_net.weight.copy_(torch.eye(1, 2, dtype=config.dtype))
            transition.transition_net.bias.fill_(1.0)
        evaluator = PolicyEvaluator(config, transition, torch.nn.Identity(), ReusingScorer())
        belief = torch.zeros(1, dtype=config.dtype)
        _, per_timestep, info = evaluator.evaluate_policy(belief, belief, belief.float())

    expected = torch.tensor([[1.0, 1.0], [2.0, 2.0]])
    torch.testing.assert_close(per_timestep, expected)
    for time, components in enumerate(info["efe_components"]):
        torch.testing.assert_close(components["efe"], expected[time])
        torch.testing.assert_close(components["epistemic"], expected[time])
        torch.testing.assert_close(components["pragmatic"], -2 * expected[time])
        torch.testing.assert_close(components["details"]["maximum"].values, expected[time, 0])


@pytest.mark.parametrize("goal_value", [0.0, 2.0**-14], ids=["cancellation", "nonzero-residual"])
def test_half_goal_gradient_reduces_before_narrowing(goal_value):
    class FixedObservations(torch.nn.Module):
        def forward(self, state):
            # Each of the three candidates has two identical cubature observations.
            return state.new_tensor([[0.5], [-0.5], [0.0]]).repeat_interleave(2, dim=0)

    with torch.random.fork_rng(devices=[]):
        config = Config(
            hidden_dim=1,
            obs_dim=1,
            action_dim=1,
            num_rollouts=3,
            horizon=1,
            precision_obs=393_132.0,
            dtype=torch.float16,
            device="cpu",
            seed=42,
        )
        evaluator = PolicyEvaluator(
            config,
            TransitionModel(config),
            FixedObservations(),
            ExpectedFreeEnergy(precision_obs=config.precision_obs),
        )
        goal = torch.full((1,), goal_value, dtype=config.dtype, requires_grad=True)
        belief = torch.zeros_like(goal)
        total, _, _ = evaluator.evaluate_policy(belief, belief, goal)

    observations = torch.tensor([0.5, -0.5, 0.0])
    torch.testing.assert_close(
        total, (observations - goal_value).square() * (config.precision_obs / 2)
    )
    # The first two candidate contributions cancel before casting the goal gradient to half.
    (gradient,) = torch.autograd.grad(total.mean(), goal)
    torch.testing.assert_close(gradient, torch.full_like(goal, config.precision_obs * goal_value))
