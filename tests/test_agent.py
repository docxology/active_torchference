"""Tests for Active Inference agent."""

import json

import pytest
import torch

from active_torchference.agent import ActiveInferenceAgent
from active_torchference.config import Config


@pytest.fixture(autouse=True)
def isolated_cpu_rng():
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(23)
        yield


@pytest.fixture
def agent():
    return ActiveInferenceAgent(
        Config(num_belief_iterations=2, num_policy_iterations=2, num_rollouts=3, horizon=2)
    )


def test_agent_act(agent):
    action = agent.act(deterministic=True)
    torch.testing.assert_close(action, agent.policy_evaluator.action_mean)
    sample = agent.act()
    assert sample.shape == action.shape == (agent.config.action_dim,)
    assert not torch.equal(sample, action)


def test_agent_step_updates_beliefs_and_policy(agent):
    initial_belief = agent.beliefs.mean.detach().clone()
    initial_action_mean = agent.policy_evaluator.action_mean.detach().clone()

    action, info = agent.step(
        torch.tensor([1.0, 2.0]), torch.tensor([1.5, 2.5]), deterministic=True
    )

    assert not torch.equal(info["belief_mean"], initial_belief)
    assert not torch.equal(action, initial_action_mean)
    torch.testing.assert_close(info["belief_mean"], agent.beliefs.mean)
    torch.testing.assert_close(action, info["action_mean"])
    torch.testing.assert_close(action, info["action"])
    torch.testing.assert_close(
        info["efe_per_policy"], info["efe_per_policy_per_timestep"].sum(dim=0)
    )


def test_step_matches_explicit_loop_with_public_overrides():
    class TransformedAgent(ActiveInferenceAgent):
        def perceive(self, observation, num_iterations=None):
            return super().perceive(observation.square(), num_iterations=num_iterations)

        def plan(self, preferred_obs):
            return super().plan((preferred_obs - 2**24).flip(0))

        def act(self, deterministic=False):
            return super().act(deterministic=deterministic).tanh()

    config = Config(
        num_belief_iterations=2,
        num_policy_iterations=2,
        num_rollouts=3,
        horizon=2,
        dtype=torch.float32,
    )
    observation = torch.tensor([1.0, -2.0])
    preferred_obs = torch.tensor([2**24 + 1, 2**24 + 3], dtype=torch.float64)

    rng_state = torch.get_rng_state()
    agent = TransformedAgent(config)
    actual_action, actual_info = agent.step(observation, preferred_obs)

    torch.set_rng_state(rng_state)
    explicit = TransformedAgent(config)
    perception_info = explicit.perceive(observation)
    planning_info = explicit.plan(preferred_obs)
    expected_action = explicit.act()
    expected_info = {**perception_info, **planning_info, "action": expected_action}

    torch.testing.assert_close(actual_action, expected_action, rtol=0, atol=0)
    torch.testing.assert_close(actual_info, expected_info, rtol=0, atol=0)


def test_step_does_not_accumulate_gradients(agent):
    parameters = (*agent.generative_model.parameters(), *agent.transition_model.parameters())
    existing_grad = torch.ones_like(parameters[0])
    parameters[0].grad = existing_grad.clone()
    observation = torch.tensor([1.0, 2.0], requires_grad=True)
    preferred_obs = torch.tensor([1.5, 2.5], requires_grad=True)

    agent.step(observation, preferred_obs)

    torch.testing.assert_close(parameters[0].grad, existing_grad, rtol=0, atol=0)
    assert all(parameter.grad is None for parameter in parameters[1:])
    assert all(
        leaf.grad is None
        for leaf in (
            observation,
            preferred_obs,
            agent.beliefs.mean,
            agent.beliefs.log_std,
            agent.policy_evaluator.action_mean,
            agent.policy_evaluator.action_log_std,
        )
    )


@pytest.mark.parametrize("trainable", [False, True], ids=["frozen", "trainable"])
def test_step_preserves_policy_with_action_independent_dynamics(agent, trainable):
    class StateOnlyTransition(torch.nn.Module):
        def __init__(self, hidden_dim):
            super().__init__()
            self.dynamics = torch.nn.Linear(hidden_dim, hidden_dim)

        def forward(self, state, _action):
            return self.dynamics(state)

    policy = agent.policy_evaluator
    transition = StateOnlyTransition(agent.config.hidden_dim).requires_grad_(trainable)
    agent.transition_model = policy.transition_model = transition
    agent.generative_model.requires_grad_(trainable)
    with torch.no_grad():
        policy.action_mean.fill_(0.5)
        policy.action_log_std.fill_(-0.25)
        mean_before = policy.action_mean.clone()
        log_std_before = policy.action_log_std.clone()

    action, info = agent.step(
        torch.tensor([1.0, 2.0]), torch.tensor([1.5, 2.5]), deterministic=True
    )

    torch.testing.assert_close(action, mean_before, rtol=0, atol=0)
    torch.testing.assert_close(policy.action_mean, mean_before, rtol=0, atol=0)
    torch.testing.assert_close(policy.action_log_std, log_std_before, rtol=0, atol=0)
    scores = info["efe_per_policy"]
    torch.testing.assert_close(scores, scores[0].expand_as(scores))
    model_parameters = (*agent.generative_model.parameters(), *transition.parameters())
    assert all(
        parameter.grad is None
        for parameter in (*model_parameters, policy.action_mean, policy.action_log_std)
    )


def test_agent_reset(agent):
    agent.step(torch.tensor([1.0, 2.0]), torch.tensor([1.5, 2.5]))
    agent.reset()

    assert all(not values for values in agent.get_history().values())
    torch.testing.assert_close(agent.beliefs.mean, agent.beliefs.prior_mean)
    torch.testing.assert_close(agent.beliefs.log_std, agent.beliefs.prior_log_std)
    policy = agent.policy_evaluator
    torch.testing.assert_close(policy.action_mean, torch.zeros_like(policy.action_mean))
    torch.testing.assert_close(policy.action_std, torch.ones_like(policy.action_std))


def test_agent_history_keeps_independent_snapshots(agent):
    observation = torch.tensor([1.0, 2.0], requires_grad=True)
    preferred_obs = torch.tensor([1.5, 2.5])
    action, info = agent.step(observation, preferred_obs, deterministic=True)
    history = agent.get_history()
    sources = {
        "observations": observation,
        "actions": action,
        "beliefs": info["belief_mean"],
        "belief_stds": info["belief_std"],
        "vfe": info["vfe"],
        "efe": info["efe"],
        "efe_per_policy": info["efe_per_policy"],
        "efe_per_policy_per_timestep": info["efe_per_policy_per_timestep"],
        "action_samples": info["action_samples"],
    }
    expected = {key: value.detach().clone() for key, value in sources.items()}
    components = info["efe_components"]
    expected_components = [
        {key: value.detach().clone() for key, value in timestep.items()} for timestep in components
    ]
    with torch.no_grad():
        for value in sources.values():
            value.add_(7)
        for timestep in components:
            for value in timestep.values():
                value.add_(7)
    components[0].clear()
    components.clear()
    agent.step(torch.tensor([-1.0, 0.0]), preferred_obs)

    assert all(len(values) == 2 for values in history.values())
    for key, value in expected.items():
        snapshot = history[key][0]
        torch.testing.assert_close(snapshot, value, rtol=0, atol=0)
        assert snapshot.device.type == "cpu" and not snapshot.requires_grad
    torch.testing.assert_close(history["efe_components"][0], expected_components, rtol=0, atol=0)
    for timestep in history["efe_components"][0]:
        assert all(
            value.device.type == "cpu" and not value.requires_grad for value in timestep.values()
        )


@pytest.mark.parametrize("name", ["observation", "preferred_obs"])
@pytest.mark.parametrize(
    ("vector", "error"),
    [
        (torch.zeros(1), "have shape"),
        (torch.zeros(1, 2), "have shape"),
        (torch.zeros(3), "have shape"),
        (torch.tensor([0.0, float("nan")]), "contain only finite values"),
        (torch.tensor([float("inf"), 0.0]), "contain only finite values"),
        (torch.tensor([0.0, -float("inf")]), "contain only finite values"),
        (torch.tensor([0.0j, 1.0j]), "contain only real values"),
        (torch.tensor([0.0, 1e40], dtype=torch.float64), "contain only finite values"),
    ],
)
def test_malformed_vector_is_rejected_before_inference_mutates_state(agent, name, vector, error):
    inputs = {
        "observation": torch.tensor([1.0, 2.0]),
        "preferred_obs": torch.tensor([1.5, 2.5]),
        name: vector,
    }
    beliefs_before = agent.beliefs.to_dict()
    policy_before = agent.policy_evaluator.to_dict()
    rng_before = torch.random.get_rng_state()
    operation = agent.perceive if name == "observation" else agent.plan

    for call in (lambda: agent.step(**inputs), lambda: operation(vector)):
        with pytest.raises(ValueError, match=rf"{name} must {error}"):
            call()
        assert agent.beliefs.to_dict() == beliefs_before
        assert agent.policy_evaluator.to_dict() == policy_before
        assert all(not values for values in agent.get_history().values())
        assert torch.equal(torch.random.get_rng_state(), rng_before)


def test_checkpoint_restores_models_priors_and_config(tmp_path):
    config = Config(
        dtype=torch.float64,
        num_belief_iterations=7,
        num_policy_iterations=2,
        num_rollouts=3,
        horizon=2,
    )
    agent = ActiveInferenceAgent(config)
    agent.beliefs.set_prior(
        torch.tensor([1.0, -0.25, 0.5, 1.5]), torch.tensor([0.5, 1.5, 2.0, 0.75])
    )
    preferred_obs = torch.tensor([1.5, 2.5])
    agent.step(torch.tensor([1.0, 2.0]), preferred_obs, deterministic=True)
    state = agent.save_state()

    models = (agent.generative_model, agent.transition_model)
    expected_weights = [
        {key: weight.clone() for key, weight in model.state_dict().items()} for model in models
    ]
    # A saved checkpoint must not reference the live model parameters.
    with torch.no_grad():
        for model in models:
            for parameter in model.parameters():
                parameter.zero_()
    checkpoint = tmp_path / "agent.pt"
    torch.save(state, checkpoint)
    for model, expected in zip(models, expected_weights, strict=True):
        model.load_state_dict(expected)

    loaded = torch.load(checkpoint, weights_only=True)
    restored_config = Config.from_dict(json.loads(json.dumps(loaded["config"])))
    assert restored_config.dtype is torch.float64
    assert restored_config.num_belief_iterations == 7
    restored = ActiveInferenceAgent(restored_config)
    restored.load_state(loaded)

    for model, expected in zip(
        (restored.generative_model, restored.transition_model), expected_weights, strict=True
    ):
        torch.testing.assert_close(model.state_dict(), expected, rtol=0, atol=0)
    for name in ("mean", "log_std", "prior_mean", "prior_log_std"):
        torch.testing.assert_close(
            getattr(restored.beliefs, name), getattr(agent.beliefs, name), rtol=0, atol=0
        )
    for name in ("action_mean", "action_log_std"):
        torch.testing.assert_close(
            getattr(restored.policy_evaluator, name),
            getattr(agent.policy_evaluator, name),
            rtol=0,
            atol=0,
        )

    observation = torch.tensor([-1.0, 1.5])
    rng_state = torch.get_rng_state()
    expected_action, expected_info = agent.step(observation, preferred_obs, deterministic=True)
    torch.set_rng_state(rng_state)
    actual_action, actual_info = restored.step(observation, preferred_obs, deterministic=True)
    torch.testing.assert_close(actual_action, expected_action, rtol=0, atol=0)
    torch.testing.assert_close(actual_info, expected_info, rtol=0, atol=0)

    restored.reset()
    torch.testing.assert_close(restored.beliefs.mean, agent.beliefs.prior_mean, rtol=0, atol=0)
    torch.testing.assert_close(
        restored.beliefs.log_std, agent.beliefs.prior_log_std, rtol=0, atol=0
    )


def test_load_legacy_checkpoint_preserves_model_weights_and_unspecified_priors(agent):
    agent.step(torch.tensor([1.0, 2.0]), torch.tensor([1.5, 2.5]))
    state = agent.save_state()
    del state["models"]
    del state["config"]["num_belief_iterations"]
    del state["beliefs"]["prior_mean"]
    del state["beliefs"]["prior_log_std"]

    legacy = ActiveInferenceAgent(Config.from_dict(state["config"]))
    assert legacy.config.num_belief_iterations == Config().num_belief_iterations
    legacy.beliefs.set_prior(torch.ones(4), torch.full((4,), 2.0))
    models = (legacy.generative_model, legacy.transition_model)
    expected_weights = [
        {key: weight.clone() for key, weight in model.state_dict().items()} for model in models
    ]
    legacy.load_state(state)

    for model, expected in zip(models, expected_weights, strict=True):
        torch.testing.assert_close(model.state_dict(), expected, rtol=0, atol=0)
    torch.testing.assert_close(legacy.beliefs.mean, agent.beliefs.mean, rtol=0, atol=0)
    torch.testing.assert_close(legacy.beliefs.log_std, agent.beliefs.log_std, rtol=0, atol=0)
    assert legacy.policy_evaluator.to_dict() == agent.policy_evaluator.to_dict()
    legacy.reset()
    torch.testing.assert_close(legacy.beliefs.mean, torch.ones(4))
    torch.testing.assert_close(legacy.beliefs.std, torch.full((4,), 2.0))
