"""Environment base class and implementations for Active Inference."""

import math
from abc import ABC, abstractmethod
from numbers import Integral, Real
from typing import Any, Optional, Tuple, Union

import torch

from active_torchference.config import Config


def _coordinate_vector(value: torch.Tensor, name: str) -> torch.Tensor:
    """Normalize a real scalar or non-empty coordinate vector."""
    if (
        not isinstance(value, torch.Tensor)
        or value.ndim > 1
        or value.numel() == 0
        or value.is_complex()
    ):
        raise ValueError(f"{name} must be a real scalar or a non-empty vector")
    value = value.detach()
    if value.ndim == 0:
        value = value.unsqueeze(0)
    return value


def _require_finite(value: torch.Tensor, name: str) -> None:
    if not torch.isfinite(value).all().item():
        raise ValueError(f"{name} must contain only finite coordinates")


def _move_position(position: torch.Tensor, action: torch.Tensor) -> None:
    coordinates = _coordinate_vector(action, "action")[: position.numel()]
    _require_finite(coordinates, "action")
    delta = coordinates.to(position)
    if delta.dtype != coordinates.dtype:
        _require_finite(delta, "action")
    position[: delta.numel()].add_(delta, alpha=0.1)


def _noise_std(value: float) -> float:
    if (
        not isinstance(value, Real)
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError("noise_std must be a finite, non-negative number")
    return float(value)


def _finite_real(value: float, name: str) -> float:
    if isinstance(value, Real) and not isinstance(value, bool):
        try:
            value = float(value)
        except OverflowError:
            pass
        else:
            if math.isfinite(value):
                return value
    raise ValueError(f"{name} must be a finite real number")


def _new_position(
    size: int, *, device: Union[torch.device, str], dtype: torch.dtype, random: bool
) -> torch.Tensor:
    factory = torch.randn if random else torch.zeros
    if torch.is_inference_mode_enabled():
        # Persistent state must remain writable after the caller leaves inference mode.
        with torch.inference_mode(False):
            position = factory(size, device=device, dtype=dtype)
    else:
        position = factory(size, device=device, dtype=dtype)
    return position.mul_(0.5) if random else position


def _observe_position(position: torch.Tensor, noise_std: float) -> torch.Tensor:
    if noise_std == 0:
        return position.clone()
    return torch.randn_like(position).mul_(noise_std).add_(position)


class Environment(ABC):
    """
    Abstract base class for Active Inference environments.

    Provides observations to agent and processes actions.
    """

    def __init__(self, config: Config):
        """
        Initialize environment.

        Args:
            config: Configuration object.
        """
        self.config = config
        self.device = config.device
        self.dtype = config.dtype
        self.state = None
        self.time_step = 0

    @abstractmethod
    def reset(self) -> torch.Tensor:
        """
        Reset environment to initial state.

        Returns:
            Initial observation.
        """
        pass

    @abstractmethod
    def step(self, action: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        """
        Execute action and return next observation.

        Args:
            action: Action to execute.

        Returns:
            Tuple of (observation, info_dict).
        """
        pass

    @abstractmethod
    def get_preferred_observation(self) -> torch.Tensor:
        """
        Return goal/preferred observation for agent.

        Returns:
            Preferred observation tensor.
        """
        pass

    def render(self) -> Optional[Any]:
        """
        Render environment state (optional).

        Returns:
            Rendering output or None.
        """
        return None


class ContinuousEnvironment(Environment):
    """
    Simple continuous environment for testing Active Inference.

    Agent must navigate to a goal location in continuous space.
    """

    def __init__(
        self, config: Config, goal_position: Optional[torch.Tensor] = None, noise_std: float = 0.1
    ):
        """
        Initialize continuous environment.

        Args:
            config: Configuration object.
            goal_position: Target position (defaults to one on each observed axis).
            noise_std: Observation noise standard deviation.
        """
        super().__init__(config)

        if goal_position is None:
            self.goal_position = torch.ones(config.obs_dim, device=self.device, dtype=self.dtype)
        else:
            goal = _coordinate_vector(goal_position, "goal_position")
            _require_finite(goal, "goal_position")
            if goal.numel() != config.obs_dim:
                raise ValueError(f"goal_position must have {config.obs_dim} coordinates")
            self.goal_position = goal.to(device=self.device, dtype=self.dtype, copy=True)
            if self.goal_position.dtype != goal.dtype:
                _require_finite(self.goal_position, "goal_position")

        self.noise_std = _noise_std(noise_std)
        self.max_steps = 100

    def reset(self) -> torch.Tensor:
        """Reset to random initial position."""
        self.state = _new_position(
            self.config.obs_dim, device=self.device, dtype=self.dtype, random=True
        )
        self.time_step = 0

        return _observe_position(self.state, self.noise_std)

    def step(self, action: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        """
        Update position based on action.

        Args:
            action: Movement along the first observed axes, in order.

        Returns:
            Tuple of (observation, info).
        """
        _move_position(self.state, action)
        self.time_step += 1

        observation = _observe_position(self.state, self.noise_std)
        distance = torch.linalg.vector_norm(self.state - self.goal_position).item()

        info = {
            "state": self.state.clone(),
            "distance_to_goal": distance,
            "time_step": self.time_step,
            "done": self.time_step >= self.max_steps or distance < 0.1,
        }

        return observation, info

    def get_preferred_observation(self) -> torch.Tensor:
        """Return goal position as preferred observation."""
        return self.goal_position.clone()


class GridWorld(Environment):
    """
    Discrete grid world environment for Active Inference.

    Agent navigates a grid to reach a goal position.
    """

    def __init__(
        self, config: Config, grid_size: int = 5, goal_position: Optional[Tuple[int, int]] = None
    ):
        """
        Initialize grid world.

        Args:
            config: Configuration object.
            grid_size: Size of square grid.
            goal_position: Goal (x, y) coordinates.
        """
        super().__init__(config)

        if isinstance(grid_size, bool) or not isinstance(grid_size, Integral) or grid_size <= 0:
            raise ValueError("grid_size must be a positive integer")
        self.grid_size = int(grid_size)
        if goal_position is None:
            goal_position = (self.grid_size - 1, self.grid_size - 1)
        if (
            not isinstance(goal_position, (list, tuple))
            or len(goal_position) != 2
            or any(
                isinstance(axis, bool) or not isinstance(axis, Integral) for axis in goal_position
            )
        ):
            raise ValueError("goal_position must contain two integer coordinates")
        x, y = goal_position
        if not (0 <= x < self.grid_size and 0 <= y < self.grid_size):
            raise ValueError("goal_position must be within grid bounds")
        self.goal_position = (int(x), int(y))
        self.max_steps = self.grid_size**2 * 2

    def reset(self) -> torch.Tensor:
        """Reset to random initial position."""
        self.position = (
            torch.randint(0, self.grid_size, (1,)).item(),
            torch.randint(0, self.grid_size, (1,)).item(),
        )
        self.time_step = 0

        observation = self._position_to_observation(self.position)
        return observation

    def step(self, action: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        """
        Move in grid based on action.

        Args:
            action: Movement action (interpreted as [dx, dy]).

        Returns:
            Tuple of (observation, info).
        """
        coordinates = _coordinate_vector(action, "action")[:2]
        if coordinates.numel() < 2:
            raise ValueError("grid action must contain at least two coordinates")
        _require_finite(coordinates, "action")
        x, y = coordinates.tolist()
        dx = 1 if x > 0.5 else (-1 if x < -0.5 else 0)
        dy = 1 if y > 0.5 else (-1 if y < -0.5 else 0)

        # Update position with bounds checking
        new_x = max(0, min(self.grid_size - 1, self.position[0] + dx))
        new_y = max(0, min(self.grid_size - 1, self.position[1] + dy))
        self.position = (new_x, new_y)
        self.time_step += 1

        observation = self._position_to_observation(self.position)

        # Check if goal reached
        at_goal = self.position == self.goal_position

        # Compute Manhattan distance to goal
        distance_to_goal = abs(self.position[0] - self.goal_position[0]) + abs(
            self.position[1] - self.goal_position[1]
        )

        info = {
            "position": self.position,
            "at_goal": at_goal,
            "distance_to_goal": float(distance_to_goal),
            "time_step": self.time_step,
            "done": at_goal or self.time_step >= self.max_steps,
        }

        return observation, info

    def get_preferred_observation(self) -> torch.Tensor:
        """Return goal position as preferred observation."""
        return self._position_to_observation(self.goal_position)

    def _position_to_observation(self, position: Tuple[int, int]) -> torch.Tensor:
        """
        Convert grid position to observation vector.

        Args:
            position: (x, y) position.

        Returns:
            Observation tensor.
        """
        # Normalize position to [0, 1] range
        obs = torch.tensor(
            [position[0] / self.grid_size, position[1] / self.grid_size],
            device=self.device,
            dtype=self.dtype,
        )

        # Pad to observation dimension if needed
        if obs.shape[0] < self.config.obs_dim:
            padding = torch.zeros(
                self.config.obs_dim - obs.shape[0], device=self.device, dtype=self.dtype
            )
            obs = torch.cat([obs, padding])

        return obs[: self.config.obs_dim]


class OscillatorEnvironment(Environment):
    """
    Oscillating goal environment for Active Inference.

    Agent must synchronize with oscillating goal position.
    Goal position oscillates sinusoidally, requiring agent to predict
    and track the moving target.
    """

    def __init__(
        self, config: Config, frequency: float = 0.1, amplitude: float = 2.0, noise_std: float = 0.1
    ):
        """
        Initialize oscillator environment.

        Args:
            config: Configuration object.
            frequency: Oscillation frequency.
            amplitude: Oscillation amplitude.
            noise_std: Observation noise standard deviation.
        """
        frequency = _finite_real(frequency, "frequency")
        amplitude = _finite_real(amplitude, "amplitude")
        super().__init__(config)
        self.frequency = frequency
        self.amplitude = amplitude
        self.noise_std = _noise_std(noise_std)
        self.max_steps = 200

    def reset(self) -> torch.Tensor:
        """Reset environment."""
        self.state = _new_position(
            self.config.obs_dim, device=self.device, dtype=self.dtype, random=False
        )
        self.time_step = 0

        return _observe_position(self.state, self.noise_std)

    def step(self, action: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        """Move along the first observed axes and advance the goal."""
        _move_position(self.state, action)
        self.time_step += 1

        observation = _observe_position(self.state, self.noise_std)
        current_goal = self._get_current_goal()
        distance = torch.linalg.vector_norm(self.state - current_goal).item()

        info = {
            "state": self.state.clone(),
            "goal": current_goal,
            "distance_to_goal": distance,
            "time_step": self.time_step,
            "done": self.time_step >= self.max_steps,
        }

        return observation, info

    def get_preferred_observation(self) -> torch.Tensor:
        """Get current goal position (oscillating)."""
        return self._get_current_goal()

    def _get_current_goal(self) -> torch.Tensor:
        """Compute oscillating goal position."""
        t = self.time_step * self.frequency

        goal = torch.zeros(self.config.obs_dim, device=self.device, dtype=self.dtype)
        goal[0] = self.amplitude * math.sin(t)
        if self.config.obs_dim > 1:
            goal[1] = self.amplitude * math.cos(t)

        return goal
