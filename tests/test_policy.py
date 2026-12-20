"""Tests for policy evaluation and selection."""

import math

import pytest
import torch
from active_torchference.agent import ActiveInferenceAgent
from active_torchference.config import Config
from active_torchference.policy import TransitionModel, PolicyEvaluator
from active_torchference.beliefs import GenerativeModel
from active_torchference.free_energy import ExpectedFreeEnergy


def test_transition_model_initialization():
    """Test transition model initialization."""
    config = Config(hidden_dim=4, action_dim=2)
    model = TransitionModel(config)

    assert isinstance(model, torch.nn.Module)


def test_transition_model_forward():
    """Test transition model forward pass."""
    config = Config(hidden_dim=4, action_dim=2)
    model = TransitionModel(config)

    state = torch.randn(4)
    action = torch.randn(2)
    next_state = model(state, action)

    assert next_state.shape == (4,)


def test_transition_model_batch():
    """Test transition model with batch input."""
    config = Config(hidden_dim=4, action_dim=2)
    model = TransitionModel(config)

    states = torch.randn(10, 4)
    actions = torch.randn(10, 2)
    next_states = model(states, actions)

    assert next_states.shape == (10, 4)


def test_policy_evaluator_initialization():
    """Test policy evaluator initialization."""
    config = Config()
    transition_model = TransitionModel(config)
    generative_model = GenerativeModel(config)
    efe_calculator = ExpectedFreeEnergy()

    evaluator = PolicyEvaluator(config, transition_model, generative_model, efe_calculator)

    assert evaluator.action_mean.shape == (config.action_dim,)
    assert evaluator.action_log_std.shape == (config.action_dim,)


def test_policy_evaluator_sample_actions():
    """Test action sampling."""
    config = Config(action_dim=2, seed=42)
    transition_model = TransitionModel(config)
    generative_model = GenerativeModel(config)
    efe_calculator = ExpectedFreeEnergy()

    evaluator = PolicyEvaluator(config, transition_model, generative_model, efe_calculator)

    actions = evaluator.sample_actions(num_samples=10)

    assert actions.shape == (10, 2)


@pytest.mark.parametrize("num_samples", [0, -1, True, 1.5, None])
def test_policy_evaluator_rejects_invalid_sample_counts(num_samples):
    config = Config()
    evaluator = PolicyEvaluator(
        config, TransitionModel(config), GenerativeModel(config), ExpectedFreeEnergy()
    )

    with pytest.raises(ValueError, match="num_samples must be a positive integer"):
        evaluator.sample_actions(num_samples)


def test_policy_evaluator_rollout():
    """Test policy rollout."""
    config = Config(hidden_dim=4, action_dim=2, horizon=3)
    transition_model = TransitionModel(config)
    generative_model = GenerativeModel(config)
    efe_calculator = ExpectedFreeEnergy()

    evaluator = PolicyEvaluator(config, transition_model, generative_model, efe_calculator)

    initial_state = torch.randn(4)
    actions = torch.randn(5, 3, 2)  # 5 rollouts, 3 timesteps, 2 action dims

    states, observations = evaluator.rollout(initial_state, actions)

    assert len(states) == 3
    assert len(observations) == 3
    assert observations[0].shape == (5, config.obs_dim)


@pytest.mark.parametrize("horizon", [0, -1, True, 1.5])
def test_policy_evaluator_rollout_rejects_invalid_horizons(horizon):
    config = Config(hidden_dim=1, action_dim=1)
    evaluator = PolicyEvaluator(
        config, TransitionModel(config), GenerativeModel(config), ExpectedFreeEnergy()
    )

    with pytest.raises(ValueError, match="horizon must be a positive integer"):
        evaluator.rollout(torch.tensor(0.0), torch.zeros(1, 1), horizon)


@pytest.mark.parametrize(
    ("action_shape", "message"),
    [
        ((1,), "actions must have shape"),
        ((1, 1, 1, 1), "actions must have shape"),
        ((1, 2), "actions must have shape"),
        ((0, 1), "actions must contain at least one nonempty sequence"),
        ((0, 1, 1), "actions must contain at least one nonempty sequence"),
        ((1, 0, 1), "actions must contain at least one nonempty sequence"),
    ],
)
def test_policy_evaluator_rollout_rejects_malformed_actions(action_shape, message):
    config = Config(hidden_dim=1, action_dim=1)
    evaluator = PolicyEvaluator(
        config, TransitionModel(config), GenerativeModel(config), ExpectedFreeEnergy()
    )

    with pytest.raises(ValueError, match=message):
        evaluator.rollout(torch.tensor(0.0), torch.zeros(action_shape))


@pytest.mark.parametrize("state_shape", [(), (3,), (1, 2)])
def test_policy_evaluator_rollout_rejects_malformed_state(state_shape):
    config = Config(hidden_dim=2, action_dim=1)
    evaluator = PolicyEvaluator(
        config, TransitionModel(config), GenerativeModel(config), ExpectedFreeEnergy()
    )

    with pytest.raises(ValueError, match="initial_state must have shape"):
        evaluator.rollout(torch.zeros(state_shape), torch.zeros(1, 1))


def test_policy_evaluator_rollout_repeats_last_action_from_scalar_state():
    with torch.random.fork_rng(devices=[]):
        config = Config(hidden_dim=1, obs_dim=1, action_dim=1, horizon=2)
        transition = TransitionModel(config)
        transition.transition_net = torch.nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            transition.transition_net.weight.fill_(1.0)
    evaluator = PolicyEvaluator(config, transition, torch.nn.Identity(), ExpectedFreeEnergy())

    states, observations = evaluator.rollout(
        torch.tensor(1.0), torch.tensor([[2.0], [3.0]]), horizon=4
    )

    expected = torch.tensor([3.0, 6.0, 9.0, 12.0]).reshape(4, 1, 1)
    torch.testing.assert_close(torch.stack(states), expected)
    torch.testing.assert_close(torch.stack(observations), expected)


def test_policy_evaluator_evaluate():
    """Test policy evaluation."""
    config = Config(hidden_dim=4, obs_dim=2, action_dim=2)
    transition_model = TransitionModel(config)
    generative_model = GenerativeModel(config)
    efe_calculator = ExpectedFreeEnergy()

    evaluator = PolicyEvaluator(config, transition_model, generative_model, efe_calculator)

    belief_mean = torch.randn(4)
    belief_std = torch.ones(4) * 0.5
    preferred_obs = torch.tensor([1.0, 1.0])

    efe_per_policy, efe_per_timestep, info = evaluator.evaluate_policy(
        belief_mean, belief_std, preferred_obs
    )

    assert efe_per_policy.shape == (config.num_rollouts,)
    assert efe_per_timestep.shape == (config.horizon, config.num_rollouts)
    assert "action_samples" in info
    assert "efe_per_policy" in info


@pytest.mark.parametrize(
    ("mean_shape", "spread_shape"),
    [
        ((), ()),
        ((3,), ()),
        ((1, 2), (2,)),
        ((2,), (0,)),
        ((2,), (3,)),
        ((2,), (1, 2)),
    ],
)
def test_policy_evaluator_rejects_malformed_beliefs_without_sampling(mean_shape, spread_shape):
    with torch.random.fork_rng(devices=[]):
        config = Config(hidden_dim=2, obs_dim=1, action_dim=1)
        evaluator = PolicyEvaluator(
            config, TransitionModel(config), GenerativeModel(config), ExpectedFreeEnergy()
        )
        mean = torch.zeros(mean_shape)
        spread = torch.ones(spread_shape)
        goal = torch.zeros(1)
        rng_state = torch.random.get_rng_state()

        with pytest.raises(ValueError):
            evaluator.evaluate_policy(mean, spread, goal)

        torch.testing.assert_close(torch.random.get_rng_state(), rng_state)


def test_policy_evaluator_update():
    """Test policy parameter update."""
    config = Config()
    transition_model = TransitionModel(config)
    generative_model = GenerativeModel(config)
    efe_calculator = ExpectedFreeEnergy()

    evaluator = PolicyEvaluator(config, transition_model, generative_model, efe_calculator)

    initial_mean = evaluator.action_mean.detach().clone()
    initial_log_std = evaluator.action_log_std.detach().clone()

    grad_mean = torch.ones_like(evaluator.action_mean)
    grad_log_std = torch.full_like(evaluator.action_log_std, -2.0)

    evaluator.update_policy((grad_mean, grad_log_std), learning_rate=0.1)

    torch.testing.assert_close(evaluator.action_mean, initial_mean - 0.1 * grad_mean)
    torch.testing.assert_close(evaluator.action_log_std, initial_log_std - 0.1 * grad_log_std)


@pytest.mark.parametrize(
    ("dtype", "rate", "grad_mean", "grad_log_std"),
    [
        (torch.float32, 1e38, 4.0, 0.0),
        (torch.float32, 1e38, 1.0, 4.0),
        (torch.float32, 1e100, 1.0, 0.0),
        (torch.float16, 40_000.0, 2.0, 0.0),
    ],
    ids=["mean-overflow", "log-scale-overflow", "rate-overflow", "half-storage-overflow"],
)
def test_policy_update_rejects_nonfinite_candidates(dtype, rate, grad_mean, grad_log_std):
    with torch.random.fork_rng(devices=[]):
        config = Config(action_dim=1, dtype=dtype)
        evaluator = PolicyEvaluator(
            config, TransitionModel(config), GenerativeModel(config), ExpectedFreeEnergy()
        )
    action_mean, action_log_std = evaluator.action_mean, evaluator.action_log_std
    initial_mean = torch.full_like(action_mean, 2.0)
    initial_log_std = torch.full_like(action_log_std, -1.0)
    evaluator.update_policy((-initial_mean, -initial_log_std), learning_rate=1.0)

    with pytest.raises(FloatingPointError, match="policy update"):
        evaluator.update_policy(
            (
                torch.full_like(action_mean, grad_mean),
                torch.full_like(action_log_std, grad_log_std),
            ),
            learning_rate=rate,
        )

    assert evaluator.action_mean is action_mean
    assert evaluator.action_log_std is action_log_std
    torch.testing.assert_close(action_mean, initial_mean, rtol=0, atol=0)
    torch.testing.assert_close(action_log_std, initial_log_std, rtol=0, atol=0)


def test_deterministic_step_rejects_nonfinite_tempered_scale_and_recovers():
    with torch.random.fork_rng(devices=[]):
        config = Config(
            hidden_dim=1,
            obs_dim=1,
            action_dim=1,
            horizon=1,
            num_rollouts=1,
            num_policy_iterations=1,
            num_belief_iterations=1,
            learning_rate_policy=100.0,
            learning_rate_beliefs=0.0,
            temperature=16.0,
            epistemic_weight=0.0,
        )
        agent = ActiveInferenceAgent(config)
        transition = torch.nn.Linear(2, 1, bias=False, dtype=config.dtype)
        with torch.no_grad():
            transition.weight.copy_(torch.tensor([[0.0, 1.0]], dtype=config.dtype))
        agent.transition_model.transition_net = transition
        agent.generative_model.observation_model = torch.nn.Identity()
        policy = agent.policy_evaluator
        action_mean, action_log_std = policy.action_mean, policy.action_log_std

        torch.manual_seed(42)
        rng_state = torch.random.get_rng_state()
        sample = 4.0 * torch.randn_like(action_mean)
        torch.random.set_rng_state(rng_state)
        # For s' = a, the log-scale gradient is (sample - goal) * sample.
        # Aim for log_std=88: exp(88) is finite in float32, but 4*exp(88) is not.
        goal = sample + 88.0 / (config.learning_rate_policy * sample)
        observation = torch.zeros_like(goal)
        with pytest.raises(FloatingPointError, match="tempered action standard deviation"):
            agent.step(observation, goal, deterministic=True)

        torch.testing.assert_close(action_mean, torch.zeros_like(action_mean), rtol=0, atol=0)
        torch.testing.assert_close(action_log_std, torch.zeros_like(action_log_std), rtol=0, atol=0)
        assert agent.get_history()["actions"] == []

        config.learning_rate_policy = 0.1
        torch.random.set_rng_state(rng_state)
        action, _ = agent.step(observation, goal, deterministic=True)

    expected_mean = config.learning_rate_policy * (goal - sample)
    assert policy.action_mean is action_mean
    assert policy.action_log_std is action_log_std
    torch.testing.assert_close(action, expected_mean)
    torch.testing.assert_close(action_mean, expected_mean)
    torch.testing.assert_close(action_log_std, expected_mean * sample)


def test_action_temperature_scales_stochastic_dispersion_not_mean():
    """Temperature multiplies variance in both draws without changing the mean."""
    mean = torch.tensor([0.5, -1.0])
    draws = []
    with torch.random.fork_rng(devices=[]):
        for temperature in (1.0, 4.0):
            config = Config(action_dim=2, temperature=temperature, seed=42)
            evaluator = PolicyEvaluator(
                config, TransitionModel(config), GenerativeModel(config), ExpectedFreeEnergy()
            )
            with torch.no_grad():
                evaluator.action_mean.copy_(mean)

            candidates = evaluator.sample_actions(num_samples=32).detach()
            selected = evaluator.select_action()
            snapshot = evaluator.select_action(deterministic=True)
            evaluator.update_policy((torch.ones_like(mean), torch.zeros_like(mean)))
            torch.testing.assert_close(snapshot, mean)
            draws.append((candidates, selected))

    (base_candidates, base_action), (warm_candidates, warm_action) = draws
    base_variance = base_candidates.var(dim=0, correction=0)
    assert (base_variance > 0).all()
    torch.testing.assert_close(warm_candidates.var(dim=0, correction=0), 4.0 * base_variance)
    torch.testing.assert_close(warm_action - mean, 2.0 * (base_action - mean))


@pytest.mark.parametrize(
    ("dtype", "log_std", "temperature", "rtol"),
    [
        (torch.float16, 12.0, 1e-4, 1e-3),
        (torch.float16, -200.0, 1.0, 0.0),
        (torch.float32, 90.0, 1e-8, 5e-6),
        (torch.float64, 710.0, 1e-8, 1e-12),
    ],
    ids=["float16", "scale-underflow", "float32", "float64"],
)
def test_action_sampling_applies_temperature_before_exponentiation(
    dtype, log_std, temperature, rtol
):
    with torch.random.fork_rng(devices=[]):
        config = Config(action_dim=2, temperature=temperature, dtype=dtype, device="cpu", seed=42)
        evaluator = PolicyEvaluator(
            config, TransitionModel(config), GenerativeModel(config), ExpectedFreeEnergy()
        )
        mean = torch.tensor([0.5, -1.0], dtype=config.dtype, device=config.device)
        evaluator.update_policy((-mean, torch.full_like(mean, -log_std)), learning_rate=1.0)

        rng_before = torch.random.get_rng_state()
        candidates = evaluator.sample_actions(8)
        selected = evaluator.select_action()
        rng_after = torch.random.get_rng_state()
        snapshot = evaluator.select_action(deterministic=True)
        torch.testing.assert_close(snapshot, mean, rtol=0, atol=0)
        torch.testing.assert_close(torch.random.get_rng_state(), rng_after)

        torch.random.set_rng_state(rng_before)
        candidate_noise = torch.randn(
            8, config.action_dim, dtype=config.dtype, device=config.device
        )
        selected_noise = torch.randn_like(mean)
        torch.testing.assert_close(torch.random.get_rng_state(), rng_after)

    scale = math.exp(log_std + math.log(math.sqrt(temperature)))
    for draws, noise in ((candidates, candidate_noise), (selected, selected_noise)):
        assert torch.isfinite(draws).all()
        expected = (mean.double() + scale * noise.double()).to(dtype)
        torch.testing.assert_close(draws, expected, rtol=rtol, atol=0)

    grad_mean, grad_log_std = torch.autograd.grad(
        candidates.sum(), (evaluator.action_mean, evaluator.action_log_std)
    )
    torch.testing.assert_close(grad_mean, torch.full_like(mean, candidates.shape[0]))
    expected_grad = (scale * candidate_noise.double().sum(dim=0)).to(dtype)
    torch.testing.assert_close(grad_log_std, expected_grad, rtol=rtol, atol=0)


@pytest.mark.parametrize("temperature", [0.0, -1.0, float("inf"), float("-inf"), float("nan")])
def test_action_temperature_rejects_nonpositive_or_nonfinite_values(temperature):
    with pytest.raises(ValueError, match="temperature"):
        Config(temperature=temperature)


def test_policy_evaluator_reset():
    """Test policy reset."""
    config = Config()
    transition_model = TransitionModel(config)
    generative_model = GenerativeModel(config)
    efe_calculator = ExpectedFreeEnergy()

    evaluator = PolicyEvaluator(config, transition_model, generative_model, efe_calculator)

    # Modify policy
    with torch.no_grad():
        evaluator.action_mean.fill_(5.0)

    evaluator.reset()

    assert torch.allclose(evaluator.action_mean, torch.zeros_like(evaluator.action_mean))


def test_bfloat16_policy_checkpoint_roundtrip(tmp_path):
    with torch.random.fork_rng(devices=[]):
        agent = ActiveInferenceAgent(Config(dtype=torch.bfloat16, action_dim=2, seed=42))
        policy = agent.policy_evaluator
        with torch.no_grad():
            policy.action_mean.copy_(torch.tensor([-0.625, 1.125]))
            policy.action_log_std.copy_(torch.tensor([0.375, -0.875]))

        path = tmp_path / "agent.pt"
        torch.save(agent.save_state(), path)
        checkpoint = torch.load(path, weights_only=True)
        restored = ActiveInferenceAgent(Config.from_dict(checkpoint["config"]))
        restored.load_state(checkpoint)

    assert restored.config.dtype is torch.bfloat16
    torch.testing.assert_close(
        restored.policy_evaluator.action_mean, policy.action_mean, rtol=0, atol=0
    )
    torch.testing.assert_close(
        restored.policy_evaluator.action_log_std, policy.action_log_std, rtol=0, atol=0
    )


def test_epistemic_gradient_changes_matched_seed_agent_updates():
    """An action-dependent information reward drives real policy optimization."""
    with torch.random.fork_rng(devices=[]):
        agents = []
        for weight in (0.0, 2.0):
            config = Config(
                hidden_dim=1,
                obs_dim=1,
                action_dim=1,
                num_rollouts=5,
                horizon=2,
                num_policy_iterations=1,
                pragmatic_weight=0.0,
                epistemic_weight=weight,
                dtype=torch.float64,
                seed=42,
            )
            agent = ActiveInferenceAgent(config)
            # s' = s + a, then a smooth nonlinear observation that makes
            # predictive spread increase when the action shifts the state up.
            transition = torch.nn.Linear(2, 1, bias=False, dtype=config.dtype)
            with torch.no_grad():
                transition.weight.fill_(1.0)
            agent.transition_model.transition_net = transition
            agent.generative_model.observation_model = torch.nn.Softplus()
            agents.append(agent)

        baseline, explorer = agents
        policy = explorer.policy_evaluator
        mean = explorer.beliefs.mean.detach()
        std = explorer.beliefs.std.detach()
        goal = torch.zeros(1, dtype=explorer.config.dtype)
        torch.manual_seed(7)
        before, _, diagnostics = policy.evaluate_policy(mean, std, goal)
        epistemic = diagnostics["efe_components"][0]["epistemic"]
        assert epistemic.max() > epistemic.min()

        parameters = (policy.action_mean, policy.action_log_std)
        gradients = torch.autograd.grad(before.mean(), parameters)
        for gradient in gradients:
            assert torch.isfinite(gradient).all()
            assert torch.count_nonzero(gradient)

        torch.manual_seed(7)
        baseline_plan = baseline.plan(goal)
        torch.manual_seed(7)
        explorer_plan = explorer.plan(goal)
        torch.manual_seed(7)
        with torch.no_grad():
            after, _, _ = policy.evaluate_policy(mean, std, goal)

    torch.testing.assert_close(baseline_plan["action_samples"], explorer_plan["action_samples"])
    torch.testing.assert_close(baseline_plan["action_mean"], torch.zeros_like(goal))
    torch.testing.assert_close(
        explorer_plan["action_mean"], -explorer.config.learning_rate_policy * gradients[0]
    )
    assert (explorer_plan["action_mean"] > baseline_plan["action_mean"]).all()
    assert after.mean() < before.detach().mean()
