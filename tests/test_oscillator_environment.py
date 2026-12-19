"""Tests for OscillatorEnvironment."""

import torch
import pytest
from active_torchference import Config, OscillatorEnvironment


def test_oscillator_initialization():
    """Test oscillator environment initialization."""
    config = Config(obs_dim=2, action_dim=2, seed=42)
    env = OscillatorEnvironment(config, frequency=0.1, amplitude=2.0)

    assert env.frequency == 0.1
    assert env.amplitude == 2.0
    assert env.noise_std == 0.1
    assert env.max_steps == 200


@pytest.mark.parametrize("parameter", ["frequency", "amplitude"])
@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        -float("inf"),
        "1.0",
        1j,
        True,
        False,
        pytest.param(10**1000, id="float-overflow"),
    ],
)
def test_oscillator_rejects_invalid_parameters(parameter, value):
    with pytest.raises(ValueError, match=rf"^{parameter} must be a finite real number$"):
        OscillatorEnvironment(Config(), **{parameter: value})


def test_oscillator_reset():
    """Test oscillator environment reset."""
    config = Config(obs_dim=2, action_dim=2, seed=42)
    env = OscillatorEnvironment(config)

    observation = env.reset()

    assert observation.shape == (config.obs_dim,)
    assert env.time_step == 0
    assert torch.all(torch.isfinite(observation))


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        (2.0, [0.2, 0.0, 0.0]),
        ([2.0], [0.2, 0.0, 0.0]),
        ([2.0, -3.0], [0.2, -0.3, 0.0]),
        ([2.0, -3.0], [0.2]),
        ([1.0, float("nan")], [0.1]),
        (2.0, [0.2]),
    ],
)
def test_oscillator_applies_only_matching_action_axes(action, expected):
    config = Config(obs_dim=len(expected), dtype=torch.float64)
    env = OscillatorEnvironment(config, noise_std=0.0)
    env.reset()

    observation, info = env.step(torch.tensor(action, requires_grad=True))

    expected = torch.tensor(expected, dtype=config.dtype)
    torch.testing.assert_close(observation, expected)
    torch.testing.assert_close(info["state"], expected)
    assert not observation.requires_grad and not env.state.requires_grad
    assert info["time_step"] == 1
    assert info["done"] is False

    info["state"].zero_()
    observation.zero_()
    torch.testing.assert_close(env.state, expected)


@pytest.mark.parametrize(
    ("frequency", "amplitude"),
    [(0.173, 1.37), (0, 1.37), (0.173, 0), (-0.173, 1.37), (0.173, -1.37)],
)
def test_oscillator_goal_motion_and_distance_use_float64_precision(frequency, amplitude):
    config = Config(obs_dim=3, dtype=torch.float64)
    env = OscillatorEnvironment(config, frequency=frequency, amplitude=amplitude, noise_std=0.0)
    env.reset()

    phases = frequency * torch.arange(4, dtype=config.dtype)
    goals = amplitude * torch.stack((phases.sin(), phases.cos(), torch.zeros_like(phases)), dim=1)
    torch.testing.assert_close(env.get_preferred_observation(), goals[0], rtol=1e-13, atol=1e-13)

    for goal in goals[1:]:
        obs, info = env.step(torch.tensor([1.0, -1.0]))

        torch.testing.assert_close(info["goal"], goal, rtol=1e-13, atol=1e-13)
        assert info["distance_to_goal"] == pytest.approx(
            torch.linalg.vector_norm(obs - goal).item(), rel=1e-13, abs=1e-13
        )
        info["goal"].zero_()
        torch.testing.assert_close(env.get_preferred_observation(), goal, rtol=1e-13, atol=1e-13)


def test_oscillator_termination():
    """Test oscillator termination at max steps."""
    config = Config(obs_dim=2, action_dim=2, seed=42)
    env = OscillatorEnvironment(config, noise_std=0.0)
    env.reset()
    env.time_step = env.max_steps - 2
    action = torch.zeros(config.action_dim)

    _, before_limit = env.step(action)
    _, at_limit = env.step(action)

    assert before_limit["done"] is False
    assert at_limit["done"] is True


def test_oscillator_with_different_dimensions():
    """Test oscillator with various observation dimensions."""
    for obs_dim in [1, 2, 3, 4]:
        config = Config(obs_dim=obs_dim, action_dim=2, seed=42)
        env = OscillatorEnvironment(config)

        observation = env.reset()
        assert observation.shape == (obs_dim,)

        goal = env.get_preferred_observation()
        assert goal.shape == (obs_dim,)

        # For obs_dim > 2, additional dimensions should be zero
        if obs_dim > 2:
            assert torch.all(goal[2:] == 0)


def test_oscillator_noise():
    """Test observation noise."""
    config = Config(obs_dim=2, action_dim=2, seed=42)
    env = OscillatorEnvironment(config, noise_std=0.0)

    observation1 = env.reset()

    # With zero noise, state and observation should match
    assert torch.allclose(observation1, env.state, atol=1e-6)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        env2 = OscillatorEnvironment(config, noise_std=0.5)
        observation2 = env2.reset()

    torch.testing.assert_close(env2.state, env.state)
    assert not torch.equal(observation2, env2.state)


def test_oscillator_frequency_effect():
    """Test different frequencies produce different oscillation speeds."""
    config = Config(obs_dim=2, action_dim=2, seed=42)

    # Low frequency
    env_slow = OscillatorEnvironment(config, frequency=0.01, amplitude=1.0)
    env_slow.reset()
    goal_slow_0 = env_slow.get_preferred_observation()
    for _ in range(10):
        env_slow.step(torch.zeros(config.action_dim))
    goal_slow_10 = env_slow.get_preferred_observation()

    # High frequency
    env_fast = OscillatorEnvironment(config, frequency=0.5, amplitude=1.0)
    env_fast.reset()
    goal_fast_0 = env_fast.get_preferred_observation()
    for _ in range(10):
        env_fast.step(torch.zeros(config.action_dim))
    goal_fast_10 = env_fast.get_preferred_observation()

    # Fast oscillation should move more
    slow_change = torch.norm(goal_slow_10 - goal_slow_0)
    fast_change = torch.norm(goal_fast_10 - goal_fast_0)

    assert fast_change > slow_change
