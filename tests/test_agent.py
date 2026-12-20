"""Tests for Active Inference agent."""

import json
from collections import defaultdict, namedtuple
from functools import partial
from types import SimpleNamespace

import pytest
import torch

from active_torchference.agent import ActiveInferenceAgent
from active_torchference.config import Config
from active_torchference.environment import OscillatorEnvironment
from active_torchference.orchestrators import ExperimentRunner, Logger, OutputManager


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


@pytest.mark.parametrize("grad_enabled", [True, False], ids=["grad", "no-grad"])
def test_step_matches_explicit_loop_with_public_overrides(grad_enabled):
    class TransformedAgent(ActiveInferenceAgent):
        def perceive(self, observation, num_iterations=None):
            transformed = observation.square()
            return {
                **super().perceive(transformed, num_iterations=num_iterations),
                "transformed_observation": transformed,
                "efe": transformed.sum(),
            }

        def plan(self, preferred_obs):
            goal = (preferred_obs.squeeze(0) - 2**24).flip(0)
            info = super().plan(goal)
            return {
                **info,
                "transformed_goal": goal,
                "belief_mean": info["action_mean"],
                "belief_std": info["action_std"],
                "vfe": info["efe"],
                "vfe_initial": info["efe_history"][0],
                "vfe_final": info["efe_history"][-1],
                "vfe_history": info["efe_history"],
                "vfe_likelihood": info["efe"] + 1,
                "vfe_complexity": info["efe"] + 2,
                "action": info["action_mean"],
            }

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
    preferred_obs = torch.tensor([[2**24 + 1, 2**24 + 3]], dtype=torch.float64)

    rng_state = torch.get_rng_state()
    agent = TransformedAgent(config)
    with torch.set_grad_enabled(grad_enabled):
        actual_action, actual_info = agent.step(observation, preferred_obs)
        assert torch.is_grad_enabled() is grad_enabled

    torch.set_rng_state(rng_state)
    explicit = TransformedAgent(config)
    perception_info = explicit.perceive(observation)
    planning_info = explicit.plan(preferred_obs)
    expected_action = explicit.act()
    expected_info = {
        **planning_info,
        **perception_info,
        "predicted_obs": planning_info["predicted_obs"],
        "efe": planning_info["efe"],
        "action": expected_action,
    }

    torch.testing.assert_close(actual_action, expected_action, rtol=0, atol=0)
    torch.testing.assert_close(actual_info, expected_info, rtol=0, atol=0)
    for history_key, perception_key in (
        ("beliefs", "belief_mean"),
        ("belief_stds", "belief_std"),
        ("vfe", "vfe"),
    ):
        torch.testing.assert_close(
            agent.get_history()[history_key][0], perception_info[perception_key], rtol=0, atol=0
        )


def test_runner_persists_perception_instead_of_planner_forecasts(tmp_path):
    posterior_beliefs, forecasts, vfe, efe = [], [], [], []

    class ForecastingAgent(ActiveInferenceAgent):
        def perceive(self, observation, num_iterations=None):
            info = super().perceive(observation, num_iterations=num_iterations)
            posterior_beliefs.append(info["belief_mean"].tolist())
            vfe.append(info["vfe"].item())
            return info

        def plan(self, preferred_obs):
            info = super().plan(preferred_obs)
            forecast = info["predicted_obs"][0]
            forecasts.append(forecast.tolist())
            efe.append(info["efe"].item())
            return {
                **info,
                "belief_mean": forecast,
                "belief_std": info["action_std"],
                "vfe": info["efe"],
            }

    config = Config(num_belief_iterations=2, num_policy_iterations=1, num_rollouts=2, horizon=1)
    output = OutputManager(output_root=tmp_path, experiment_name="forecasts", exist_ok=False)
    logger = Logger(output_manager=output)
    runner = ExperimentRunner(
        ForecastingAgent(config), OscillatorEnvironment(config, noise_std=0), logger=logger
    )
    runner.run(num_episodes=1, max_steps_per_episode=2, deterministic=True, verbose=False)

    episode = json.loads((output.data_dir / "episode_0000.json").read_text(encoding="utf-8"))
    metrics = json.loads((output.logs_dir / "metrics.json").read_text(encoding="utf-8"))
    assert episode["steps"] == 2
    assert episode["beliefs"] == posterior_beliefs != forecasts
    assert metrics["vfe"] == vfe != efe
    assert metrics["efe"] == efe
    assert episode["total_vfe"] == sum(vfe)
    assert episode["avg_vfe"] == sum(vfe) / 2
    assert logger.get_summary()["vfe_mean"] == pytest.approx(sum(vfe) / 2)


def test_step_matches_explicit_loop_with_class_level_plan_wrapper():
    original_plan = ActiveInferenceAgent.plan

    def transform_goal(self, preferred_obs):
        return original_plan(self, preferred_obs.squeeze(0).flip(0))

    config = Config(num_belief_iterations=1, num_policy_iterations=1, num_rollouts=2, horizon=1)
    observation = torch.tensor([1.0, -2.0])
    preferred_obs = torch.tensor([[1.5, 2.5]])
    rng_state = torch.get_rng_state()
    try:
        ActiveInferenceAgent.plan = transform_goal
        explicit = ActiveInferenceAgent(config)
        perception = explicit.perceive(observation)
        planning = explicit.plan(preferred_obs)
        expected_action = explicit.act()
        expected_info = {**perception, **planning, "action": expected_action}

        torch.set_rng_state(rng_state)
        stepped = ActiveInferenceAgent(config)
        actual_action, actual_info = stepped.step(observation, preferred_obs)
    finally:
        ActiveInferenceAgent.plan = original_plan

    torch.testing.assert_close(actual_action, expected_action, rtol=0, atol=0)
    torch.testing.assert_close(actual_info, expected_info, rtol=0, atol=0)


def test_single_axis_scalar_step_matches_length_one_vectors_under_no_grad():
    config = Config(obs_dim=1, num_belief_iterations=2, num_policy_iterations=2, horizon=2)
    observation = torch.tensor(-1.0)
    preferred_obs = torch.tensor(1.5)
    rng_state = torch.get_rng_state()
    vector_agent = ActiveInferenceAgent(config)
    expected_action, expected_info = vector_agent.step(
        observation.unsqueeze(0), preferred_obs.unsqueeze(0)
    )

    torch.set_rng_state(rng_state)
    scalar_agent = ActiveInferenceAgent(config)
    with torch.no_grad():
        actual_action, actual_info = scalar_agent.step(observation, preferred_obs)

    torch.testing.assert_close(actual_action, expected_action, rtol=0, atol=0)
    torch.testing.assert_close(actual_info, expected_info, rtol=0, atol=0)
    torch.testing.assert_close(
        scalar_agent.get_history()["observations"], vector_agent.get_history()["observations"]
    )


@pytest.mark.parametrize("operation", ["perceive", "plan", "step"])
def test_agent_rejects_inference_mode_before_rng_and_mutation(agent, operation):
    if operation == "step":

        class StochasticPerceptionAgent(ActiveInferenceAgent):
            def perceive(self, observation, num_iterations=None):
                observation = observation + torch.randn_like(observation)
                return super().perceive(observation, num_iterations=num_iterations)

        agent = StochasticPerceptionAgent(agent.config)

    observation = torch.tensor([1.0, 2.0])
    preferred_obs = torch.tensor([1.5, 2.5])
    args = {
        "perceive": (observation,),
        "plan": (preferred_obs,),
        "step": (observation, preferred_obs),
    }
    beliefs_before = agent.beliefs.to_dict()
    policy_before = agent.policy_evaluator.to_dict()
    rng_before = torch.random.get_rng_state()

    with torch.inference_mode(), pytest.raises(RuntimeError, match=r"torch\.inference_mode"):
        getattr(agent, operation)(*args[operation])

    assert agent.beliefs.to_dict() == beliefs_before
    assert agent.policy_evaluator.to_dict() == policy_before
    assert all(not values for values in agent.get_history().values())
    assert torch.equal(torch.random.get_rng_state(), rng_before)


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


def test_nonfinite_policy_gradients_do_not_update_policy():
    agent = ActiveInferenceAgent(
        Config(
            hidden_dim=1,
            obs_dim=1,
            action_dim=1,
            dtype=torch.float16,
            precision_obs=16.0,
            num_policy_iterations=1,
            num_rollouts=1,
            horizon=1,
        )
    )
    with torch.no_grad():
        for model in (agent.generative_model, agent.transition_model):
            for parameter in model.parameters():
                parameter.zero_()
        transition = agent.transition_model.transition_net
        transition[0].weight[0, 1] = 1024.0
        transition[2].weight[0, 0] = transition[4].weight[0, 0] = 1.0
        observation_model = agent.generative_model.observation_model
        observation_model[0].weight[0, 0] = observation_model[2].weight[0, 0] = 1.0
        agent.policy_evaluator.action_log_std.fill_(-10.0)
    before = agent.policy_evaluator.to_dict()

    # This steep local dynamics model gives finite EFE near zero action, but
    # the sensitivity of that EFE to the action is too large for float16.
    with pytest.raises(FloatingPointError, match="expected free energy gradients"):
        agent.plan(torch.tensor(8.0))

    assert agent.policy_evaluator.to_dict() == before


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


def test_agent_history_snapshots_tuples_with_reused_planner_storage():
    PolicyDiagnosticFields = namedtuple("PolicyDiagnosticFields", ("maximum", "scores"))

    class PolicyDiagnostic(PolicyDiagnosticFields):
        def __new__(cls, *, maximum, score):
            return super().__new__(cls, maximum, (score,))

        def __init__(self, *, maximum, score):
            self.display_score = score
            self.details = SimpleNamespace(score=score)

    scratch = torch.zeros((), requires_grad=True).clone()

    class ReusingPlannerAgent(ActiveInferenceAgent):
        def plan(self, preferred_obs):
            info = super().plan(preferred_obs)
            with torch.no_grad():
                scratch.copy_(info["efe"])
            diagnostic = PolicyDiagnostic(
                maximum=torch.max(info["efe_per_policy"], dim=0), score=scratch
            )
            diagnostic.display_score = diagnostic.display_score + 1
            diagnostic.details.source = "planner"
            info["efe_components"] = [
                *info["efe_components"],
                {"diagnostic": ("planning_score", diagnostic)},
            ]
            return info

    agent = ReusingPlannerAgent(
        Config(num_belief_iterations=1, num_policy_iterations=1, num_rollouts=2, horizon=1)
    )
    _, first = agent.step(torch.tensor([1.0, 2.0]), torch.tensor([1.5, 2.5]))
    _, second = agent.step(torch.tensor([-1.0, 0.0]), torch.tensor([8.0, -8.0]))

    assert not torch.equal(first["efe"], second["efe"])
    assert scratch.requires_grad and scratch.grad_fn is not None
    with torch.no_grad():
        scratch.add_(7)
        for info in (first, second):
            diagnostic = info["efe_components"][-1]["diagnostic"][1]
            diagnostic.display_score.add_(7)
            diagnostic.details.source = "mutated"
            diagnostic.maximum.values.add_(7)
            diagnostic.maximum.indices.add_(7)

    history = agent.get_history()
    assert all(len(values) == 2 for values in history.values())
    for components, info in zip(history["efe_components"], (first, second), strict=True):
        entry = components[-1]["diagnostic"]
        assert type(entry) is tuple
        label, diagnostic = entry
        assert label == "planning_score"
        assert type(diagnostic) is PolicyDiagnostic
        assert type(diagnostic.details) is SimpleNamespace
        assert diagnostic.details.source == "planner"
        assert type(diagnostic.scores) is tuple
        (score,) = diagnostic.scores
        maximum = diagnostic.maximum
        expected_maximum = torch.max(info["efe_per_policy"], dim=0)
        assert type(maximum) is type(expected_maximum)
        for snapshot, expected in (
            (score, info["efe"]),
            (diagnostic.details.score, info["efe"]),
            (diagnostic.display_score, info["efe"] + 1),
            (maximum.values, expected_maximum.values),
            (maximum.indices, expected_maximum.indices),
        ):
            assert snapshot.device.type == "cpu"
            assert not snapshot.requires_grad and snapshot.grad_fn is None
            torch.testing.assert_close(snapshot, expected, rtol=0, atol=0)


@pytest.mark.parametrize("bind_keyword", [False, True], ids=["arg", "keyword"])
def test_agent_history_snapshots_tensor_in_diagnostic_default_factory(bind_keyword):
    observation = torch.tensor([1.0, 2.0], requires_grad=True)

    class DiagnosticAgent(ActiveInferenceAgent):
        def plan(self, preferred_obs):
            info = super().plan(preferred_obs)
            score = observation.square()
            factory = (
                partial(torch.zeros_like, input=score)
                if bind_keyword
                else partial(torch.zeros_like, score)
            )
            info["efe_components"].append(defaultdict(factory, {"label": "ready"}))
            return info

    def bound_score(diagnostic):
        factory = diagnostic.default_factory
        return factory.keywords["input"] if bind_keyword else factory.args[0]

    agent = DiagnosticAgent(
        Config(num_belief_iterations=1, num_policy_iterations=1, num_rollouts=2, horizon=1)
    )
    _, info = agent.step(observation, torch.tensor([1.5, 2.5]))
    original = info["efe_components"][-1]
    score = bound_score(original)
    assert score.requires_grad and score.grad_fn is not None
    with torch.no_grad():
        score.fill_(99)
    original["label"] = "changed"

    snapshot = agent.get_history()["efe_components"][0][-1]
    assert snapshot["label"] == "ready"
    archived_score = bound_score(snapshot)
    assert archived_score.device.type == "cpu"
    assert not archived_score.requires_grad and archived_score.grad_fn is None
    torch.testing.assert_close(archived_score, observation.detach().square(), rtol=0, atol=0)
    torch.testing.assert_close(snapshot["missing"], torch.zeros_like(observation), rtol=0, atol=0)


@pytest.mark.parametrize("failure_in_record_state", [False, True], ids=["tensor", "record-state"])
def test_failed_diagnostic_snapshot_keeps_history_columns_aligned(failure_in_record_state):
    DiagnosticFields = namedtuple("DiagnosticFields", ("score",))

    class Diagnostic(DiagnosticFields):
        def __init__(self, score):
            self.display_score = score

    class DiagnosticAgent(ActiveInferenceAgent):
        def plan(self, preferred_obs):
            info = super().plan(preferred_obs)
            if preferred_obs[0] < 0:
                unsupported = torch.empty((), device="meta")
                if failure_in_record_state:
                    diagnostic = Diagnostic(info["efe"])
                    diagnostic.display_score = unsupported
                else:
                    diagnostic = unsupported
                info["efe_components"].append({"diagnostic": diagnostic})
            return info

    agent = DiagnosticAgent(
        Config(num_belief_iterations=1, num_policy_iterations=1, num_rollouts=2, horizon=1)
    )
    observation = torch.tensor([1.0, 2.0])
    agent.step(observation, torch.tensor([1.5, 2.5]))

    with pytest.raises(NotImplementedError, match="Cannot copy out of meta tensor"):
        agent.step(observation, torch.tensor([-1.0, 0.0]))

    assert all(len(values) == 1 for values in agent.get_history().values())


@pytest.mark.parametrize("name", ["observation", "preferred_obs"])
@pytest.mark.parametrize(
    ("vector", "error"),
    [
        (torch.zeros(()), "have shape"),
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
