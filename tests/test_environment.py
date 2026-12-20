"""Tests for environments."""

import pytest
import torch
from active_torchference.config import Config
from active_torchference.environment import (
    ContinuousEnvironment,
    GridWorld,
    OscillatorEnvironment,
)


def test_continuous_environment_initialization():
    """Test continuous environment initialization."""
    config = Config(obs_dim=2)
    env = ContinuousEnvironment(config)

    assert env.config == config
    assert env.goal_position.shape == (2,)


def test_continuous_environment_reset():
    """Test environment reset."""
    config = Config(obs_dim=2, seed=42)
    env = ContinuousEnvironment(config)

    obs = env.reset()

    assert obs.shape == (2,)
    assert env.state is not None
    assert env.time_step == 0


@pytest.mark.parametrize(
    ("action", "displacement"),
    [
        (2.0, [0.2, 0.0, 0.0]),
        ([2.0], [0.2, 0.0, 0.0]),
        ([2.0, -3.0], [0.2, -0.3, 0.0]),
        ([2.0, -3.0, 4.0, 5.0], [0.2, -0.3, 0.4]),
    ],
)
def test_continuous_step_pairs_action_coordinates_with_observed_axes(action, displacement):
    config = Config(obs_dim=3, dtype=torch.float64)
    env = ContinuousEnvironment(config, noise_std=0.0)
    initial = env.reset()
    expected = initial + torch.tensor(displacement, dtype=config.dtype)

    observation, info = env.step(torch.tensor(action, requires_grad=True))

    torch.testing.assert_close(observation, expected)
    torch.testing.assert_close(info["state"], expected)
    assert not observation.requires_grad and not env.state.requires_grad
    assert info["time_step"] == 1
    assert type(info["done"]) is bool

    info["state"].zero_()
    observation.zero_()
    torch.testing.assert_close(env.state, expected)


@pytest.mark.parametrize("extra_coordinate", [float("nan"), 1e100])
def test_continuous_ignores_extra_action_coordinate(extra_coordinate):
    config = Config(obs_dim=1, dtype=torch.float32, seed=42)
    env = ContinuousEnvironment(config, noise_std=0.0)
    initial = env.reset()

    observation, _ = env.step(torch.tensor([1.0, extra_coordinate], dtype=torch.float64))

    torch.testing.assert_close(observation, initial + 0.1)


def test_continuous_environment_goal_reaching():
    """Test reaching goal."""
    config = Config(obs_dim=2)
    goal = torch.tensor([1.0, 1.0])
    env = ContinuousEnvironment(config, goal_position=goal, noise_std=0.0)
    env.reset()
    env.state = torch.tensor([0.75, 1.0])

    _, first = env.step(torch.zeros(2))
    _, second = env.step(torch.tensor(2.5))

    assert first["distance_to_goal"] == pytest.approx(0.25)
    assert first["done"] is False
    assert second["distance_to_goal"] == pytest.approx(0.0)
    assert second["done"] is True


def test_continuous_environment_preferred_observation():
    """Test getting preferred observation."""
    config = Config(obs_dim=1, dtype=torch.float64)
    goal = torch.tensor(2.0, dtype=config.dtype, requires_grad=True)
    env = ContinuousEnvironment(config, goal_position=goal)
    preferred = env.get_preferred_observation()

    assert not preferred.requires_grad
    torch.testing.assert_close(preferred, torch.tensor([2.0], dtype=config.dtype))
    preferred.fill_(-1)
    with torch.no_grad():
        goal.fill_(3)
    torch.testing.assert_close(
        env.get_preferred_observation(), torch.tensor([2.0], dtype=config.dtype)
    )


@pytest.mark.parametrize("goal", [[], [1.0], [[1.0, 2.0]], [1.0, float("inf")]])
def test_continuous_rejects_malformed_goal(goal):
    with pytest.raises(ValueError, match="goal_position"):
        ContinuousEnvironment(Config(obs_dim=2), goal_position=torch.tensor(goal))


@pytest.mark.parametrize("environment", [ContinuousEnvironment, OscillatorEnvironment])
def test_continuous_dynamics_step_after_inference_mode_reset(environment):
    config = Config(obs_dim=2, dtype=torch.float64)
    env = environment(config, noise_std=0.0)
    with torch.inference_mode():
        env.reset()
        if environment is ContinuousEnvironment:
            # Continuous reset deliberately samples a random starting position.
            env.state.zero_()

    action = torch.tensor([1.0, 0.0], dtype=config.dtype, requires_grad=True)
    first, first_info = env.step(action)
    second, second_info = env.step(action)

    for step, observation, info in ((1, first, first_info), (2, second, second_info)):
        expected = torch.tensor([0.1 * step, 0.0], dtype=config.dtype)
        assert info["time_step"] == step
        assert not observation.requires_grad and not info["state"].requires_grad
        torch.testing.assert_close(observation, expected)
        torch.testing.assert_close(info["state"], expected)

    assert env.time_step == 2
    assert not env.state.requires_grad
    torch.testing.assert_close(env.state, second)


@pytest.mark.parametrize("environment", [ContinuousEnvironment, OscillatorEnvironment])
@pytest.mark.parametrize("action", [[], [[1.0, 2.0]], [float("nan")], [1 + 2j]])
def test_continuous_dynamics_reject_malformed_actions(environment, action):
    env = environment(Config(obs_dim=2), noise_std=0.0)
    initial = env.reset()

    with pytest.raises(ValueError, match="action"):
        env.step(torch.tensor(action))

    assert env.time_step == 0
    torch.testing.assert_close(env.state, initial)


@pytest.mark.parametrize("environment", [ContinuousEnvironment, OscillatorEnvironment])
def test_continuous_dynamics_reject_used_coordinate_that_overflows_dtype(environment):
    env = environment(Config(obs_dim=2, dtype=torch.float32), noise_std=0.0)
    initial = env.reset()

    with pytest.raises(ValueError):
        env.step(torch.tensor([1.0, 1e100, 0.0], dtype=torch.float64))

    assert env.time_step == 0
    torch.testing.assert_close(env.state, initial)


@pytest.mark.parametrize("environment", [ContinuousEnvironment, OscillatorEnvironment])
@pytest.mark.parametrize("noise_std", [-0.1, float("inf"), float("nan")])
def test_continuous_dynamics_reject_invalid_noise(environment, noise_std):
    with pytest.raises(ValueError, match="noise_std"):
        environment(Config(), noise_std=noise_std)


def test_gridworld_initialization():
    """Test grid world initialization."""
    config = Config(obs_dim=2)
    env = GridWorld(config, grid_size=5)

    assert env.grid_size == 5
    assert env.goal_position == (4, 4)


def test_gridworld_reset():
    """Test grid world reset."""
    config = Config(obs_dim=2, seed=42)
    env = GridWorld(config)

    obs = env.reset()

    assert obs.shape == (2,)
    assert env.position is not None
    assert 0 <= env.position[0] < env.grid_size
    assert 0 <= env.position[1] < env.grid_size


def test_gridworld_clamps_each_axis_and_ignores_extra_actions():
    config = Config(obs_dim=3, dtype=torch.float64)
    env = GridWorld(config, grid_size=5)
    env.reset()
    env.position = (0, 4)

    observation, info = env.step(torch.tensor([-2.0, 2.0, -5.0]))

    assert info["position"] == (0, 4)
    assert info["distance_to_goal"] == 4.0
    assert info["done"] is False
    torch.testing.assert_close(observation, torch.tensor([0.0, 0.8, 0.0], dtype=config.dtype))

    _, info = env.step(torch.tensor([1.0, -0.5]))
    assert info["position"] == (1, 4)


def test_gridworld_goal_reaching():
    """Test reaching goal in grid world."""
    config = Config(obs_dim=2)
    env = GridWorld(config)

    env.reset()
    env.position = (3, 4)

    _, info = env.step(torch.tensor([1.0, 0.0, float("nan")]))

    assert info["at_goal"] is True
    assert info["done"] is True
    assert info["distance_to_goal"] == 0.0


def test_gridworld_times_out_when_not_at_goal():
    env = GridWorld(Config(obs_dim=1), grid_size=2)
    env.reset()
    env.position = (0, 0)
    env.time_step = env.max_steps - 1

    observation, info = env.step(torch.tensor([0.0, 1.0]))

    torch.testing.assert_close(observation, torch.tensor([0.0]))
    assert info["position"] == (0, 1)
    assert info["at_goal"] is False
    assert info["done"] is True


def test_gridworld_preferred_observation():
    """Test grid world preferred observation."""
    config = Config(obs_dim=2)
    goal = [3, 4]
    env = GridWorld(config, grid_size=5, goal_position=goal)
    goal[:] = [0, 0]

    preferred_obs = env.get_preferred_observation()

    torch.testing.assert_close(preferred_obs, torch.tensor([3.0 / 5, 4.0 / 5]))


@pytest.mark.parametrize("size", [0, -2, 2.5, True])
def test_gridworld_rejects_invalid_grid_size(size):
    with pytest.raises(ValueError, match="grid_size"):
        GridWorld(Config(), grid_size=size)


@pytest.mark.parametrize("goal", [(), (1,), (1, 2, 3), (1.5, 2), (-1, 2), (5, 2)])
def test_gridworld_rejects_invalid_goal(goal):
    with pytest.raises(ValueError, match="goal_position"):
        GridWorld(Config(), grid_size=5, goal_position=goal)


@pytest.mark.parametrize(
    "action", [0.5, [0.5], [[0.0, 0.0]], [float("inf"), 0.0], [1.0, float("nan"), 0.0]]
)
def test_gridworld_rejects_invalid_action(action):
    env = GridWorld(Config())
    env.reset()
    initial = env.position

    with pytest.raises(ValueError, match="action"):
        env.step(torch.tensor(action))

    assert env.position == initial
    assert env.time_step == 0
