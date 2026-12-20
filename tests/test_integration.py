"""Integration tests for Active Inference framework."""

import pytest
import torch
from active_torchference.agent import ActiveInferenceAgent
from active_torchference.config import Config
from active_torchference.environment import ContinuousEnvironment, GridWorld, OscillatorEnvironment
from active_torchference.orchestrators import ExperimentRunner, Logger
from active_torchference.output_manager import OutputManager


def _short_episode_config(**dimensions):
    return Config(
        **dimensions,
        num_belief_iterations=1,
        num_policy_iterations=1,
        num_rollouts=2,
        horizon=1,
        seed=42,
    )


def _runner(env, tmp_path):
    logger = Logger(output_manager=OutputManager(output_root=tmp_path, experiment_name="dynamics"))
    return ExperimentRunner(ActiveInferenceAgent(env.config), env, logger)


def test_continuous_episode_records_applied_dynamics(tmp_path):
    config = _short_episode_config(obs_dim=3, action_dim=2)
    goal = torch.tensor([2.0, -2.0, 5.0])
    runner = _runner(ContinuousEnvironment(config, goal_position=goal, noise_std=0.0), tmp_path)

    episode = runner.run_episode(max_steps=4, deterministic=True)

    assert episode["steps"] == 4
    assert episode["done"] is False
    actions = torch.stack(episode["actions"])
    observations = torch.stack(episode["observations"])
    inputs = torch.stack(runner.agent.get_history()["observations"])
    torch.testing.assert_close(inputs[1:], observations[:-1])
    expected = inputs.clone()
    expected[:, :2] += 0.1 * actions
    torch.testing.assert_close(observations, expected)
    distances = torch.linalg.vector_norm(observations - goal, dim=1).tolist()
    assert runner.logger.metrics["distance_to_goal"] == pytest.approx(distances)


def test_gridworld_episode_records_clamped_positions(tmp_path):
    config = _short_episode_config(obs_dim=2, action_dim=3)
    env = GridWorld(config, grid_size=3)
    runner = _runner(env, tmp_path)

    episode = runner.run_episode(max_steps=4, deterministic=True)

    actions = torch.stack(episode["actions"])[:, :2]
    observations = torch.stack(episode["observations"])
    inputs = torch.stack(runner.agent.get_history()["observations"])
    torch.testing.assert_close(inputs[1:], observations[:-1])
    initial_cells = (inputs * env.grid_size).round().int()
    moves = (actions > 0.5).int() - (actions < -0.5).int()
    cells = (initial_cells + moves).clamp(0, env.grid_size - 1)
    torch.testing.assert_close(observations, cells.to(config.dtype) / env.grid_size)
    distances = (cells - torch.tensor(env.goal_position)).abs().sum(dim=1).tolist()
    assert runner.logger.metrics["distance_to_goal"] == distances
    assert episode["done"] is (distances[-1] == 0)


def test_oscillator_episode_records_pre_step_goals_and_post_step_distances(tmp_path):
    config = _short_episode_config(obs_dim=3, action_dim=1, dtype=torch.float64)
    env = OscillatorEnvironment(config, frequency=0.173, amplitude=1.37, noise_std=0.0)
    env.max_steps = 3
    runner = _runner(env, tmp_path)

    episode = runner.run_episode(max_steps=5, deterministic=True)

    assert episode["steps"] == 3
    assert episode["done"] is True
    phases = env.frequency * torch.arange(4, dtype=config.dtype)
    goals = env.amplitude * torch.stack(
        (phases.sin(), phases.cos(), torch.zeros_like(phases)), dim=1
    )
    torch.testing.assert_close(
        torch.stack(episode["preferred_observations"]), goals[:-1], rtol=1e-13, atol=1e-13
    )
    observations = torch.stack(episode["observations"])
    distances = torch.linalg.vector_norm(observations - goals[1:], dim=1).tolist()
    assert runner.logger.metrics["distance_to_goal"] == pytest.approx(distances, rel=1e-13)


def test_agent_vfe_decreases():
    """Test that VFE generally decreases with repeated observations."""
    config = Config(obs_dim=2, seed=42)
    agent = ActiveInferenceAgent(config)

    # Fixed observation
    obs = torch.tensor([1.0, 1.0])
    preferred_obs = torch.tensor([1.0, 1.0])

    vfes = []
    for _ in range(5):
        _, info = agent.step(obs, preferred_obs, deterministic=True)
        vfes.append(info["vfe"].item())

    assert vfes[-1] <= vfes[0]


def test_multiple_episodes():
    """Test agent across multiple episodes."""
    config = Config(obs_dim=2, action_dim=2, seed=42)
    agent = ActiveInferenceAgent(config)
    env = ContinuousEnvironment(config)

    for _ in range(3):
        agent.reset()
        obs = env.reset()
        preferred_obs = env.get_preferred_observation()

        for step in range(10):
            action, _ = agent.step(obs, preferred_obs)
            obs, env_info = env.step(action)

            if env_info["done"]:
                break

        # Check history was accumulated
        assert len(agent.history["observations"]) == step + 1


def test_agent_handles_different_dimensions():
    """Test agent with different dimensionalities."""
    configs = [
        Config(hidden_dim=2, obs_dim=1, action_dim=1),
        Config(hidden_dim=8, obs_dim=4, action_dim=3),
        Config(hidden_dim=16, obs_dim=8, action_dim=4),
    ]

    for config in configs:
        agent = ActiveInferenceAgent(config)

        obs = torch.randn(config.obs_dim)
        preferred_obs = torch.randn(config.obs_dim)

        action, info = agent.step(obs, preferred_obs)

        assert action.shape == (config.action_dim,)
        assert info["vfe"].shape == ()
        assert info["efe"].shape == ()


def test_free_energy_components():
    """Test that free energy components are computed correctly."""
    config = Config(obs_dim=2, action_dim=2)
    agent = ActiveInferenceAgent(config)
    env = ContinuousEnvironment(config)

    obs = env.reset()
    preferred_obs = env.get_preferred_observation()

    _, info = agent.step(obs, preferred_obs)

    # Check VFE components
    assert "vfe_likelihood" in info
    assert "vfe_complexity" in info

    # VFE should be sum of likelihood and complexity
    vfe_reconstructed = info["vfe_likelihood"] + info["vfe_complexity"]
    assert torch.isclose(info["vfe"], vfe_reconstructed, rtol=1e-3)
