import json
from collections import OrderedDict, deque
from copy import deepcopy
from dataclasses import dataclass
from threading import Lock
from types import MappingProxyType, SimpleNamespace
from weakref import ref

import pytest
import torch

from active_torchference.agent import ActiveInferenceAgent
from active_torchference.config import Config
from active_torchference.environment import OscillatorEnvironment
from active_torchference.free_energy import VariationalFreeEnergy
from active_torchference.orchestrators.logger import Logger
from active_torchference.orchestrators.runner import ExperimentRunner
from active_torchference.output_manager import OutputManager


@pytest.fixture
def runner_factory(tmp_path):
    def create(
        environment_type=OscillatorEnvironment,
        *,
        agent_type=ActiveInferenceAgent,
        runner_type=ExperimentRunner,
    ):
        config = Config(
            hidden_dim=2,
            num_belief_iterations=1,
            num_policy_iterations=1,
            num_rollouts=2,
            horizon=1,
        )
        agent = agent_type(config)
        environment = environment_type(config, frequency=0.5, noise_std=0.0)
        output = OutputManager(output_root=tmp_path, experiment_name="runner")
        return runner_type(agent, environment, Logger(output_manager=output))

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        yield create


def test_refreshes_preference_for_each_agent_step(runner_factory):
    rng_state = torch.get_rng_state()
    runner = runner_factory()
    episode = runner.run_episode(max_steps=3, deterministic=True)

    torch.set_rng_state(rng_state)
    agent = ActiveInferenceAgent(runner.config)
    oscillator = OscillatorEnvironment(runner.config, frequency=0.5, noise_std=0.0)
    observation = oscillator.reset()
    agent.reset()
    for step in range(episode["steps"]):
        preference = oscillator.get_preferred_observation()
        action, agent_info = agent.step(observation, preference, deterministic=True)
        observation, _ = oscillator.step(action)

        torch.testing.assert_close(episode["preferred_observations"][step], preference)
        torch.testing.assert_close(episode["observations"][step], observation)
        torch.testing.assert_close(episode["actions"][step], action)
        torch.testing.assert_close(episode["beliefs"][step], agent_info["belief_mean"])
        assert runner.logger.metrics["efe"][step] == pytest.approx(agent_info["efe"].item())

    assert episode["steps"] == 3
    assert not torch.equal(*episode["preferred_observations"][:2])


class _ObservationWindow(deque[torch.Tensor]):
    __slots__ = ("total", "__dict__")

    offset: torch.Tensor
    total: torch.Tensor


@dataclass(slots=True)
class _OscillatorDiagnostics:
    observations: SimpleNamespace
    totals: dict[torch.Tensor, "_OscillatorDiagnostics"]


class _BufferedOscillator(OscillatorEnvironment):
    """An oscillator that exposes reusable buffers to callers."""

    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        self.goal_buffer = torch.empty(config.obs_dim)
        self.observation_buffer = torch.empty_like(self.goal_buffer)

    def get_preferred_observation(self):
        return self.goal_buffer.copy_(super().get_preferred_observation())

    def step(self, action):
        observation, info = super().step(action)
        self.observation_buffer.copy_(observation)
        info["observation"] = self.observation_buffer
        info["done"] = torch.tensor(info["done"])
        squared = observation.requires_grad_().square()
        recent = _ObservationWindow([squared + 1], maxlen=1)
        recent.offset = squared + 2
        recent.total = squared.sum() + 1
        diagnostics = _OscillatorDiagnostics(
            SimpleNamespace(squared=squared, alias=squared, recent=recent), {}
        )
        diagnostics.totals[squared.sum()] = diagnostics
        info["diagnostics"] = diagnostics
        return self.observation_buffer, info


def test_history_is_independent_of_reused_buffers_and_step_callbacks(runner_factory):
    runner = runner_factory(_BufferedOscillator)
    oscillator = runner.environment
    oscillator.max_steps = 2
    expected = {key: [] for key in ("observations", "actions", "beliefs", "preferred_observations")}
    done_flags = []

    def record_and_mutate(step, agent_info, env_info):
        done_flags.append(env_info["done"])
        expected["preferred_observations"].append(oscillator.goal_buffer.clone())
        oscillator.get_preferred_observation()  # Reuse the buffer for the post-step goal.
        for key, tensor in (
            ("observations", env_info["observation"]),
            ("actions", agent_info["action"]),
            ("beliefs", agent_info["belief_mean"]),
        ):
            expected[key].append(tensor.clone())
            tensor.add_(0.25)
        diagnostics = env_info["diagnostics"]
        score, owner = next(iter(diagnostics.totals.items()))
        assert owner is diagnostics
        assert diagnostics.observations.alias is diagnostics.observations.squared
        assert not diagnostics.observations.squared.requires_grad
        assert not score.requires_grad
        diagnostics.observations.squared.fill_(99)
        score.fill_(99)
        recent = diagnostics.observations.recent
        assert isinstance(recent, _ObservationWindow)
        for tensor in (recent[0], recent.offset, recent.total):
            assert not tensor.requires_grad
            tensor.fill_(99)
        recent.append(torch.zeros_like(recent[0]))
        assert len(recent) == 1
        env_info["done"] = not env_info["done"]

    def observe(step, agent_info, env_info):
        assert env_info["done"] is done_flags[step]
        torch.testing.assert_close(env_info["observation"], expected["observations"][step])
        torch.testing.assert_close(agent_info["action"], expected["actions"][step])
        torch.testing.assert_close(agent_info["belief_mean"], expected["beliefs"][step])
        diagnostics = env_info["diagnostics"]
        squared = expected["observations"][step].square()
        torch.testing.assert_close(diagnostics.observations.squared, squared)
        torch.testing.assert_close(next(iter(diagnostics.totals)), squared.sum())
        recent = diagnostics.observations.recent
        assert len(recent) == recent.maxlen == 1
        torch.testing.assert_close(recent[0], squared + 1)
        torch.testing.assert_close(recent.offset, squared + 2)
        torch.testing.assert_close(recent.total, squared.sum() + 1)

    runner.add_step_callback(record_and_mutate)
    runner.add_step_callback(observe)
    episode = runner.run_episode(max_steps=5, deterministic=True)

    assert episode["steps"] == 2
    assert episode["done"] is True
    assert done_flags[0] is False
    assert done_flags[1] is True
    for key, values in expected.items():
        torch.testing.assert_close(torch.stack(episode[key]), torch.stack(values))
    torch.testing.assert_close(
        runner.agent.get_history()["observations"][1], episode["observations"][0]
    )


class _ScratchOscillator(OscillatorEnvironment):
    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        self.buffer = torch.empty(config.obs_dim, device=config.device, dtype=torch.float64)

    def reset(self):
        self.samples = [super().reset().to(self.buffer)]
        return self.buffer.copy_(self.samples[0])

    def step(self, action):
        observation, info = super().step(action)
        sample = observation.to(self.buffer)
        self.samples.append(sample)
        return self.buffer.copy_(sample), info

    def get_preferred_observation(self):
        return self.buffer.copy_(super().get_preferred_observation())

    def render(self):
        self.buffer.fill_(99)


class _PerceptionRecordingAgent(ActiveInferenceAgent):
    def __init__(self, config):
        super().__init__(config)
        self.perceived = []

    def perceive(self, observation, num_iterations=None):
        self.perceived.append(observation.detach().clone())
        info = super().perceive(observation, num_iterations)
        observation.fill_(99)
        return info


@pytest.mark.parametrize(
    "agent_type", [ActiveInferenceAgent, _PerceptionRecordingAgent], ids=["stock", "override"]
)
def test_perception_uses_samples_before_environment_reuses_storage(runner_factory, agent_type):
    runner = runner_factory(_ScratchOscillator, agent_type=agent_type)

    def refresh_goal(step, agent_info, env_info):
        runner.environment.get_preferred_observation()

    runner.add_step_callback(refresh_goal)
    episode = runner.run_episode(max_steps=3, deterministic=True, render=True)
    samples = runner.environment.samples
    torch.testing.assert_close(torch.stack(episode["observations"]), torch.stack(samples[1:]))
    perceived = (
        runner.agent.perceived
        if isinstance(runner.agent, _PerceptionRecordingAgent)
        else runner.agent.get_history()["observations"]
    )
    torch.testing.assert_close(
        torch.stack(perceived), torch.stack([samples[0], *episode["observations"][:-1]])
    )


def test_perception_keeps_environment_observation_gradients_under_no_grad(runner_factory):
    class DifferentiableOscillator(OscillatorEnvironment):
        def reset(self):
            observation = super().reset().requires_grad_()
            self.samples = [observation]
            return observation

        def step(self, action):
            observation, info = super().step(action)
            self.samples.append(observation.requires_grad_())
            return observation, info

    class DifferentiatingAgent(ActiveInferenceAgent):
        def __init__(self, config):
            super().__init__(config)
            self.perceived = []

        def perceive(self, observation, num_iterations=None):
            with torch.enable_grad():
                (gradient,) = torch.autograd.grad(observation.square().sum(), observation)
            self.perceived.append((observation, gradient))
            return super().perceive(observation, num_iterations)

    runner = runner_factory(DifferentiableOscillator, agent_type=DifferentiatingAgent)
    with torch.no_grad():
        episode = runner.run_episode(max_steps=2, deterministic=True)

    assert episode["steps"] == 2
    for (observation, gradient), source in zip(
        runner.agent.perceived, runner.environment.samples[:-1], strict=True
    ):
        torch.testing.assert_close(gradient, 2 * source.detach())
        (source_gradient,) = torch.autograd.grad(observation.sum(), source)
        torch.testing.assert_close(source_gradient, torch.ones_like(source))


def test_perception_with_in_place_vfe_does_not_change_archived_observation(runner_factory):
    class OnesOscillator(OscillatorEnvironment):
        def step(self, action):
            observation, info = super().step(action)
            return torch.ones_like(observation), info

    class ClampingVFE(VariationalFreeEnergy):
        def __init__(self):
            super().__init__()
            self.observations = []

        def compute(self, observation, *args, **kwargs):
            self.observations.append(observation.clone())
            observation.clamp_(max=0.5)
            return super().compute(observation, *args, **kwargs)

    runner = runner_factory(OnesOscillator)
    calculator = ClampingVFE()
    runner.agent.vfe_calculator = calculator
    episode = runner.run_episode(max_steps=2, deterministic=True)

    archived = episode["observations"][0]
    torch.testing.assert_close(calculator.observations[1], torch.ones_like(archived))
    torch.testing.assert_close(archived, torch.ones_like(archived))


@pytest.mark.parametrize("mapping_type", [dict, OrderedDict])
@pytest.mark.parametrize("view_first", [True, False], ids=["view-first", "backing-first"])
def test_step_callbacks_get_independent_read_only_mapping_snapshots(
    runner_factory, mapping_type, view_first
):
    class DiagnosticOscillator(OscillatorEnvironment):
        def step(self, action):
            observation, info = super().step(action)
            score = observation.requires_grad_().square()
            nested = {"score": score}
            backing = self.backing = mapping_type(nested=nested, score=score)
            view = MappingProxyType(backing)
            backing["view"] = view
            if view_first:
                info.update(view=view, backing=backing)
            else:
                info.update(backing=backing, view=view)
            info["nested"] = nested
            return observation, info

    runner = runner_factory(DiagnosticOscillator)
    observed = []

    def mutate(step, agent_info, env_info):
        view = env_info["view"]
        assert isinstance(view, MappingProxyType)
        assert view["view"] is view
        assert view["nested"] is env_info["nested"]
        assert view["score"] is view["nested"]["score"]
        assert not view["score"].requires_grad
        with pytest.raises(TypeError):
            view["changed"] = True

        backing = env_info["backing"]
        assert type(backing) is mapping_type
        backing["changed"] = True
        assert view["changed"] is True
        view["score"].fill_(99)
        backing["score"] = 2
        assert view["score"] == 2

    def observe(step, agent_info, env_info):
        view = env_info["view"]
        assert "changed" not in view
        observed.append(view["score"])

    runner.add_step_callback(mutate)
    runner.add_step_callback(observe)
    episode = runner.run_episode(max_steps=1, deterministic=True)

    original = runner.environment.backing
    assert "changed" not in original
    expected = episode["observations"][0].square()
    torch.testing.assert_close(observed[0], expected)
    torch.testing.assert_close(original["score"], expected)


def test_step_callbacks_snapshot_nonleaf_tensor_through_diagnostic_deepcopy(runner_factory):
    class Diagnostic:
        def __init__(self, score):
            self.score = score

        def __deepcopy__(self, memo):
            return type(self)(deepcopy(self.score, memo))

    class DiagnosticOscillator(OscillatorEnvironment):
        def step(self, action):
            observation, info = super().step(action)
            self.diagnostic = Diagnostic(torch.ones(1, requires_grad=True).square())
            info["diagnostic"] = self.diagnostic
            return observation, info

    runner = runner_factory(DiagnosticOscillator)
    observed = []

    def mutate(step, agent_info, env_info):
        diagnostic = env_info["diagnostic"]
        observed.append(diagnostic)
        diagnostic.score.fill_(99)

    def observe(step, agent_info, env_info):
        observed.append(env_info["diagnostic"])

    runner.add_step_callback(mutate)
    runner.add_step_callback(observe)
    runner.run_episode(max_steps=1, deterministic=True)

    original = runner.environment.diagnostic
    assert original.score.requires_grad and original.score.grad_fn is not None
    first, second = observed
    assert first is not second
    for diagnostic in observed:
        assert type(diagnostic) is Diagnostic and diagnostic is not original
        assert not diagnostic.score.requires_grad and diagnostic.score.grad_fn is None
    torch.testing.assert_close(first.score, torch.full((1,), 99.0), rtol=0, atol=0)
    expected = torch.ones(1)
    torch.testing.assert_close(second.score, expected, rtol=0, atol=0)
    torch.testing.assert_close(original.score, expected, rtol=0, atol=0)


@pytest.mark.parametrize("explicit_copy", [True, False], ids=["deepcopy", "reduce"])
def test_step_callback_leaves_private_proxy_state_to_diagnostic(runner_factory, explicit_copy):
    class Diagnostic:
        def __init__(self):
            self.private = MappingProxyType({"lock": Lock()})

    class CopyingDiagnostic(Diagnostic):
        def __deepcopy__(self, memo):
            copied = type(self)()
            memo[id(self)] = copied
            return copied

    class ReducingDiagnostic(Diagnostic):
        def __reduce__(self):
            return type(self), ()

    class DiagnosticOscillator(OscillatorEnvironment):
        def step(self, action):
            observation, info = super().step(action)
            self.diagnostic = CopyingDiagnostic() if explicit_copy else ReducingDiagnostic()
            info.update(diagnostic=self.diagnostic, alias=self.diagnostic)
            return observation, info

    runner = runner_factory(DiagnosticOscillator)
    observed = []

    def remember_lock(step, agent_info, env_info):
        diagnostic = env_info["diagnostic"]
        assert diagnostic is env_info["alias"]
        observed.append(diagnostic.private["lock"])

    runner.add_step_callback(remember_lock)
    runner.add_step_callback(remember_lock)
    runner.run_episode(max_steps=1, deterministic=True)

    original = runner.environment.diagnostic.private["lock"]
    first, second = observed
    assert first is not second
    assert first is not original and second is not original


@pytest.mark.parametrize("value", [0, -1, 1.0, True])
def test_invalid_max_steps_is_rejected_before_reset(runner_factory, value):
    runner = runner_factory()
    episode = runner.run_episode(max_steps=1, deterministic=True)
    assert episode["steps"] == 1
    assert episode["done"] is False

    with pytest.raises(ValueError, match="max_steps must be a positive integer"):
        runner.run_episode(max_steps=value)

    assert runner.environment.time_step == 1
    assert len(runner.agent.get_history()["actions"]) == 1
    assert runner.logger.metrics["timesteps"] == [0]


@pytest.mark.parametrize("parameter", ["num_episodes", "max_steps_per_episode", "save_every"])
@pytest.mark.parametrize("value", [0, -1, 1.0, True])
def test_invalid_run_limits_are_rejected_before_side_effects(runner_factory, parameter, value):
    runner = runner_factory()
    with pytest.raises(ValueError, match=f"{parameter} must be a positive integer"):
        runner.run(verbose=False, **{parameter: value})

    assert runner.environment.state is None
    assert runner.logger.metrics["timesteps"] == []
    assert not any(
        path.is_file() for path in runner.logger.output_manager.experiment_dir.rglob("*")
    )


def test_evaluate_validates_episode_count_before_calculating_checkpoint_interval(runner_factory):
    runner = runner_factory()
    with pytest.raises(ValueError, match="num_episodes must be a positive integer"):
        runner.evaluate(num_episodes="2", verbose=False)


@pytest.mark.parametrize("evaluate", [False, True], ids=["run", "evaluate"])
def test_multi_episode_artifacts(runner_factory, evaluate):
    runner = runner_factory()
    runner.environment.max_steps = 2
    output = runner.logger.output_manager
    events = []
    initial_goals = []

    def on_step(step, agent_info, env_info):
        events.append(("step", step))

    def on_episode(index, episode):
        events.append(("episode", index))
        assert (output.data_dir / f"episode_{index:04d}.json").is_file()
        assert not (output.checkpoints_dir / f"episode_{index + 1}_checkpoint.pt").exists()
        initial_goals.append(episode["preferred_observations"][0].clone())
        episode["preferred_observations"][0].fill_(99)
        episode["steps"] = 99

    def observe_episode(index, episode):
        assert episode["steps"] == 2
        torch.testing.assert_close(episode["preferred_observations"][0], initial_goals[index])

    runner.add_step_callback(on_step)
    runner.add_episode_callback(on_episode)
    runner.add_episode_callback(observe_episode)
    options = {"num_episodes": 3, "max_steps_per_episode": 5, "verbose": False}
    if evaluate:
        results = runner.evaluate(**options)
    else:
        results = runner.run(**options, save_every=2, deterministic=True)

    assert events == [
        event for index in range(3) for event in (("step", 0), ("step", 1), ("episode", index))
    ]
    assert json.loads((output.config_dir / "config.json").read_text()) == results["config"]
    metrics = json.loads((output.logs_dir / "metrics.json").read_text())
    assert metrics["timesteps"] == [0, 1] * 3
    for index, episode in enumerate(results["episodes"]):
        persisted = json.loads((output.data_dir / f"episode_{index:04d}.json").read_text())
        assert persisted["done"] is True
        assert persisted["steps"] == 2
        assert persisted["preferred_observations"] == [
            goal.tolist() for goal in episode["preferred_observations"]
        ]

    checkpoints = {"final_checkpoint.pt"}
    if not evaluate:
        checkpoints.add("episode_2_checkpoint.pt")
    assert {path.name for path in output.checkpoints_dir.iterdir()} == checkpoints
    state = torch.load(output.checkpoints_dir / "final_checkpoint.pt", weights_only=True)
    torch.testing.assert_close(
        torch.tensor(state["policy"]["action_mean"]),
        results["episodes"][-1]["actions"][-1],
    )


def test_run_can_persist_and_release_episodes_without_retaining_them(runner_factory):
    samples = []
    sample_keys = ("observations", "actions", "beliefs", "preferred_observations")

    class LifetimeCheckingRunner(ExperimentRunner):
        def run_episode(self, max_steps=100, deterministic=False, render=False):
            assert all(sample() is None for sample in samples)
            episode = super().run_episode(max_steps, deterministic, render)
            samples.extend(ref(sample) for key in sample_keys for sample in episode[key])
            return episode

    runner = runner_factory(runner_type=LifetimeCheckingRunner)
    runner.environment.max_steps = 2
    output = runner.logger.output_manager
    events = []
    persisted_episodes = []

    def on_step(step, agent_info, env_info):
        events.append(("step", step, env_info["done"]))

    def on_episode(index, episode):
        events.append(("episode", index, episode["done"]))
        persisted = json.loads((output.data_dir / f"episode_{index:04d}.json").read_text())
        assert persisted["steps"] == episode["steps"] == 2
        assert persisted["done"] is episode["done"] is True
        for key in sample_keys:
            assert persisted[key] == [sample.tolist() for sample in episode[key]]
        persisted_episodes.append(persisted)

    runner.add_step_callback(on_step)
    runner.add_episode_callback(on_episode)
    results = runner.run(
        num_episodes=3,
        max_steps_per_episode=5,
        deterministic=True,
        save_every=2,
        verbose=False,
        retain_episodes=False,
    )

    assert all(sample() is None for sample in samples)
    assert results == {
        "config": json.loads((output.config_dir / "config.json").read_text()),
        "episodes": [],
    }
    assert events == [
        event
        for index in range(3)
        for event in (("step", 0, False), ("step", 1, True), ("episode", index, True))
    ]
    metrics = json.loads((output.logs_dir / "metrics.json").read_text())
    assert metrics["timesteps"] == [0, 1] * 3
    assert {path.name for path in output.checkpoints_dir.iterdir()} == {
        "episode_2_checkpoint.pt",
        "final_checkpoint.pt",
    }
    assert [action.tolist() for action in runner.agent.get_history()["actions"]] == (
        persisted_episodes[-1]["actions"]
    )


def _saved_files(directory):
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file()
    }


def test_direct_postprocessing_updates_the_completed_run(runner_factory, tmp_path):
    runner = runner_factory()
    logger = runner.logger
    results = runner.run(num_episodes=1, max_steps_per_episode=1, deterministic=True, verbose=False)
    output = logger.output_manager

    logger.log_custom("tracking_error", 0.25)
    logger.save_metrics()
    runner.config.seed = 43
    logger.save_config(runner.config)
    logger.save_agent_state(runner.agent)
    logger.log_episode(0, {**results["episodes"][0], "reviewed": True})

    assert set(tmp_path.iterdir()) == {output.experiment_dir}
    assert json.loads((output.logs_dir / "metrics.json").read_bytes())["custom"] == {
        "tracking_error": [0.25]
    }
    assert json.loads((output.config_dir / "config.json").read_bytes())["seed"] == 43
    checkpoint = torch.load(output.checkpoints_dir / "final_checkpoint.pt", weights_only=True)
    assert checkpoint["config"]["seed"] == 43
    assert json.loads((output.data_dir / "episode_0000.json").read_bytes())["reviewed"] is True


def test_repeated_runs_and_standalone_episodes_are_independent(runner_factory, tmp_path):
    runner = runner_factory()
    logger = runner.logger
    original = logger.output_manager
    metadata = {"environment": "oscillator", "episodes": 2}
    logger.save_run_metadata(metadata)
    metadata_bytes = (original.metadata_dir / "run.json").read_bytes()
    assert json.loads(metadata_bytes) == metadata

    def track_distance(step, agent_info, env_info):
        logger.log_custom("tracking_error", env_info["distance_to_goal"])

    runner.add_step_callback(track_distance)
    runner.run_episode(max_steps=3, deterministic=True)
    assert logger.metrics["timesteps"] == [0, 1, 2]
    assert _saved_files(original.experiment_dir) == {"metadata/run.json": metadata_bytes}

    first = runner.run(
        num_episodes=2, max_steps_per_episode=2, deterministic=True, save_every=1, verbose=False
    )
    assert logger.output_manager.experiment_dir == original.experiment_dir
    first_files = _saved_files(original.experiment_dir)
    first_metrics = logger.metrics
    assert first_files["metadata/run.json"] == metadata_bytes
    assert first_metrics["timesteps"] == [0, 1, 0, 1]
    assert first_metrics["custom"] == {"tracking_error": first_metrics["distance_to_goal"]}
    assert json.loads(first_files["logs/metrics.json"]) == first_metrics
    assert logger.get_summary()["episodes"] == 2

    with pytest.raises(ValueError, match="max_steps must be a positive integer"):
        runner.run_episode(max_steps=0)
    with pytest.raises(ValueError, match="save_every must be a positive integer"):
        runner.run(save_every=True, verbose=False)
    with pytest.raises(ValueError, match="max_steps_per_episode must be a positive integer"):
        runner.evaluate(num_episodes=1, max_steps_per_episode=0, verbose=False)
    assert logger.metrics is first_metrics
    assert runner.environment.time_step == 2
    assert set(tmp_path.iterdir()) == {original.experiment_dir}

    runner.run_episode(max_steps=3, deterministic=True)
    assert logger.metrics["timesteps"] == [0, 1, 2]
    assert logger.get_summary()["episodes"] == 0
    assert first_metrics == json.loads(first_files["logs/metrics.json"])
    assert set(tmp_path.iterdir()) == {original.experiment_dir}
    assert _saved_files(original.experiment_dir) == first_files

    second = runner.evaluate(num_episodes=1, max_steps_per_episode=1, verbose=False)
    second_dir = logger.output_manager.experiment_dir
    assert second_dir != original.experiment_dir
    assert set(tmp_path.iterdir()) == {original.experiment_dir, second_dir}
    assert [episode["steps"] for episode in second["episodes"]] == [1]
    assert logger.metrics["timesteps"] == [0]
    assert logger.metrics["custom"] == {"tracking_error": logger.metrics["distance_to_goal"]}
    assert logger.get_summary()["episodes"] == 1
    second_files = _saved_files(second_dir)
    assert second_files.keys() == {
        "checkpoints/final_checkpoint.pt",
        "config/config.json",
        "data/episode_0000.json",
        "logs/metrics.json",
    }
    assert json.loads((logger.logs_dir / "metrics.json").read_bytes()) == logger.metrics
    assert json.loads(second_files["config/config.json"]) == second["config"]

    runner.run(num_episodes=1, max_steps_per_episode=2, deterministic=True, verbose=False)
    third_dir = logger.output_manager.experiment_dir
    assert third_dir not in (original.experiment_dir, second_dir)
    assert set(tmp_path.iterdir()) == {original.experiment_dir, second_dir, third_dir}
    assert logger.metrics["timesteps"] == [0, 1]
    assert _saved_files(second_dir) == second_files
    assert _saved_files(original.experiment_dir) == first_files
    for index, episode in enumerate(first["episodes"]):
        saved = json.loads(first_files[f"data/episode_{index:04d}.json"])
        assert [observation.tolist() for observation in episode["observations"]] == saved[
            "observations"
        ]


@pytest.mark.parametrize(
    ("first_artifact", "interrupted"),
    [
        pytest.param("logs/metrics.json", False, id="completed-metrics"),
        pytest.param("logs/metrics.json", True, id="interrupted-metrics"),
        pytest.param("config/config.json", False, id="config"),
        pytest.param("data/episode_0000.json", True, id="episode"),
        pytest.param("checkpoints/episode_1_checkpoint.pt", False, id="checkpoint"),
        pytest.param("metadata/run.json", False, id="completed-metadata-only"),
        pytest.param("metadata/run.json", True, id="interrupted-metadata-only"),
    ],
)
def test_standalone_saves_are_isolated_after_a_run(
    runner_factory, tmp_path, first_artifact, interrupted
):
    runner = runner_factory()
    logger = runner.logger
    previous_dir = logger.output_manager.experiment_dir
    logger.save_run_metadata({"environment": "oscillator", "episodes": 2})
    options = {
        "num_episodes": 2,
        "max_steps_per_episode": 2,
        "deterministic": True,
        "save_every": 1,
        "verbose": False,
    }
    if interrupted:

        def interrupt(index, episode):
            if index == 1:
                raise RuntimeError("episode callback interrupted run")

        runner.add_episode_callback(interrupt)
        with pytest.raises(RuntimeError, match="episode callback interrupted run"):
            runner.run(**options)
        runner.episode_callbacks.remove(interrupt)
    else:
        runner.run(**options)

    previous_files = _saved_files(previous_dir)
    assert "data/episode_0001.json" in previous_files
    assert "checkpoints/episode_1_checkpoint.pt" in previous_files
    assert ("logs/metrics.json" in previous_files) == (not interrupted)
    assert logger.get_summary()["episodes"] == 2

    standalone = runner.run_episode(max_steps=1, deterministic=True)
    assert logger.metrics["timesteps"] == [0]
    assert logger.get_summary()["episodes"] == 0
    with pytest.raises(ValueError, match="Output filename"):
        logger.save_metrics("../metrics.json")
    assert set(tmp_path.iterdir()) == {previous_dir}
    assert _saved_files(previous_dir) == previous_files

    saves = {
        "logs/metrics.json": logger.save_metrics,
        "config/config.json": lambda: logger.save_config({"purpose": "standalone"}),
        "data/episode_0000.json": lambda: logger.log_episode(0, standalone),
        "checkpoints/episode_1_checkpoint.pt": lambda: logger.save_agent_state(
            runner.agent, checkpoint_name="episode_1"
        ),
        "metadata/run.json": lambda: logger.save_run_metadata(
            {"environment": "oscillator", "episodes": 1}
        ),
    }
    saves[first_artifact]()
    standalone_dir = logger.output_manager.experiment_dir
    assert standalone_dir != previous_dir
    assert _saved_files(standalone_dir).keys() == {first_artifact}

    if first_artifact not in ("logs/metrics.json", "metadata/run.json"):
        logger.save_metrics()
    standalone_files = _saved_files(standalone_dir)
    if first_artifact == "metadata/run.json":
        assert json.loads(standalone_files["metadata/run.json"])["episodes"] == 1
    else:
        saved_metrics = json.loads(standalone_files["logs/metrics.json"])
        assert saved_metrics["timesteps"] == [0]
        assert saved_metrics["vfe"] == [standalone["total_vfe"]]
        assert saved_metrics["efe"] == [standalone["total_efe"]]
    assert _saved_files(previous_dir) == previous_files

    runner.run(num_episodes=2, max_steps_per_episode=2, deterministic=True, verbose=False)
    next_dir = logger.output_manager.experiment_dir
    assert next_dir not in (previous_dir, standalone_dir)
    assert set(tmp_path.iterdir()) == {previous_dir, standalone_dir, next_dir}
    assert json.loads((logger.logs_dir / "metrics.json").read_bytes())["timesteps"] == [0, 1, 0, 1]
    assert not (logger.output_manager.metadata_dir / "run.json").exists()
    assert _saved_files(previous_dir) == previous_files
    assert _saved_files(standalone_dir) == standalone_files


def test_first_standalone_metadata_is_not_reused_by_persisted_run(runner_factory):
    runner = runner_factory()
    logger = runner.logger
    runner.run_episode(max_steps=1, deterministic=True)
    logger.save_run_metadata({"episodes": 1})
    standalone = logger.output_manager

    runner.run(num_episodes=2, max_steps_per_episode=1, deterministic=True, verbose=False)

    persisted = logger.output_manager
    assert persisted.experiment_dir != standalone.experiment_dir
    assert json.loads((standalone.metadata_dir / "run.json").read_bytes()) == {"episodes": 1}
    assert not (persisted.metadata_dir / "run.json").exists()
    assert json.loads((persisted.logs_dir / "metrics.json").read_bytes())["timesteps"] == [0, 0]


def test_first_persisted_run_preserves_an_existing_experiment(runner_factory):
    previous = runner_factory()
    previous.run(num_episodes=1, max_steps_per_episode=2, deterministic=True, verbose=False)
    original = previous.logger.output_manager.experiment_dir
    saved = _saved_files(original)

    runner = runner_factory()
    runner.evaluate(num_episodes=1, max_steps_per_episode=1, verbose=False)

    current = runner.logger.output_manager.experiment_dir
    assert current.parent == original.parent
    assert current != original
    assert _saved_files(original) == saved
    assert json.loads((runner.logger.logs_dir / "metrics.json").read_bytes())["timesteps"] == [0]


def test_first_standalone_save_preserves_an_existing_experiment(runner_factory, tmp_path):
    previous = runner_factory()
    previous.run(num_episodes=1, max_steps_per_episode=2, deterministic=True, verbose=False)
    original = previous.logger.output_manager.experiment_dir
    saved = _saved_files(original)

    runner = runner_factory()
    runner.run_episode(max_steps=1, deterministic=True)
    assert set(tmp_path.iterdir()) == {original}

    runner.logger.save_metrics()

    current = runner.logger.output_manager.experiment_dir
    assert current != original
    assert _saved_files(original) == saved
    assert json.loads((runner.logger.logs_dir / "metrics.json").read_bytes())["timesteps"] == [0]
