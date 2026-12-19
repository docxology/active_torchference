"""Check the consistency of artifacts from a completed CLI experiment."""

import re
from collections.abc import Iterator
from contextlib import contextmanager
from copy import copy
from itertools import islice
from math import hypot, isclose, sqrt
from pathlib import Path
from typing import Any

import torch

from ._artifacts import Episode, check_checkpoint, evidence_path, read_episode, read_metrics
from .config import Config
from .environment import ContinuousEnvironment, GridWorld, OscillatorEnvironment

_EPISODE_NAME = re.compile(r"episode_([0-9]+)\.json")
_PERIODIC_NAME = re.compile(r"episode_([0-9]+)_checkpoint\.pt")
_CHECKPOINT_INTERVAL = 10
_FINAL_CHECKPOINT = "final_checkpoint.pt"


@contextmanager
def _at_path(path: Path) -> Iterator[None]:
    try:
        yield
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    except OSError as exc:
        if exc.filename is None:
            raise OSError(f"{path}: {exc}") from exc
        raise


def _episode_paths(source: Path, count: int) -> list[Path]:
    directory = source / "data"
    metadata = source / "metadata" / "run.json"
    with _at_path(directory):
        directory = evidence_path(source, directory)
    paths: dict[int, Path] = {}
    for path in directory.iterdir():
        if not path.name.startswith("episode_"):
            continue
        match = _EPISODE_NAME.fullmatch(path.name)
        index = int(match[1]) if match else -1
        if index < 0 or path.name != f"episode_{index:04d}.json":
            raise ValueError(f"{path}: noncanonical episode filename")
        if index >= count:
            raise ValueError(f"{path}: unexpected episode outside the episode count in {metadata}")
        paths[index] = path
    if len(paths) != count:
        # A gap occurs no later than the number of observed files, even if the
        # metadata advertises arbitrarily many episodes.
        missing = next(index for index in range(len(paths) + 1) if index not in paths)
        path = directory / f"episode_{missing:04d}.json"
        raise ValueError(f"{path}: missing episode file required by {metadata}")
    return [paths[index] for index in range(len(paths))]


def _checkpoint_paths(source: Path, count: int) -> Iterator[tuple[Path, int]]:
    directory = source / "checkpoints"
    with _at_path(directory):
        directory = evidence_path(source, directory)
    for path in directory.iterdir():
        name = path.name
        if name == _FINAL_CHECKPOINT or not (
            name.startswith("episode_") or name.endswith("_checkpoint.pt")
        ):
            continue
        match = _PERIODIC_NAME.fullmatch(name)
        completed = int(match[1]) if match else 0
        if (
            not 0 < completed <= count
            or completed % _CHECKPOINT_INTERVAL
            or name != f"episode_{completed}_checkpoint.pt"
        ):
            raise ValueError(f"{path}: unexpected periodic checkpoint filename")
    for completed in range(_CHECKPOINT_INTERVAL, count + 1, _CHECKPOINT_INTERVAL):
        yield directory / f"episode_{completed}_checkpoint.pt", completed - 1
    yield directory / _FINAL_CHECKPOINT, count - 1


def _same_checkpoint_value(left: Any, right: Any) -> bool:
    if isinstance(left, dict):
        return (
            isinstance(right, dict)
            and left.keys() == right.keys()
            and all(_same_checkpoint_value(value, right[key]) for key, value in left.items())
        )
    if type(left) is not type(right):
        return False
    if isinstance(left, torch.Tensor):
        return left.dtype == right.dtype and torch.equal(left, right)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(
            _same_checkpoint_value(a, b) for a, b in zip(left, right)
        )
    return left == right


def _grid_predecessor(
    grid: GridWorld,
    observation: list[float],
    action: torch.Tensor,
    distance: float,
    metrics_path: Path,
) -> tuple[int, int]:
    coordinates = torch.tensor(
        [index / grid.grid_size for index in range(grid.grid_size)],
        dtype=grid.dtype,
        device=grid.device,
    ).tolist()
    try:
        x = coordinates.index(observation[0])
        y = coordinates.index(observation[1]) if len(observation) > 1 else None
    except ValueError as exc:
        raise ValueError("grid observation is not on the grid") from exc
    if y is None:
        # The default goal is the far corner, so Manhattan distance recovers y.
        goal_x, goal_y = grid.goal_position
        hidden = goal_x + goal_y - x - distance
        if not 0 <= hidden < grid.grid_size or hidden != int(hidden):
            raise ValueError(f"distance_to_goal in {metrics_path} is incompatible with grid x")
        y = int(hidden)

    def undo(position: int, move: float) -> int:
        delta = (move > 0.5) - (move < -0.5)
        return max(0, min(grid.grid_size - 1, position - delta))

    dx, dy = action.tolist()
    return undo(x, dx), undo(y, dy)


def _check_trajectories(
    environment: ContinuousEnvironment | GridWorld | OscillatorEnvironment,
    paths: list[Path],
    episodes: list[Episode],
    metrics_path: Path,
    distances: list[float],
    runner_cap: int,
) -> None:
    grid = isinstance(environment, GridWorld)
    oscillator = isinstance(environment, OscillatorEnvironment)
    continuous = isinstance(environment, ContinuousEnvironment)
    if continuous:
        fixed_goal = environment.goal_position.tolist()
    else:
        fixed_goal = None if oscillator else environment.get_preferred_observation().tolist()
    action_axes = 2 if grid else environment.config.obs_dim
    roundoff = 4 * torch.finfo(environment.dtype).eps if oscillator or continuous else 0.0
    # Allow rounding in CPU vs. accelerator movement/norm for the oscillator.
    distance_tolerance = roundoff if oscillator else 0.0
    # The continuous goal is one on each axis, but only used axes round in the update.
    position_roundoff = (
        roundoff * sqrt(min(action_axes, environment.config.action_dim)) if continuous else 0.0
    )
    # The oscillator computes its preferred goal in Python before casting to dtype.
    goal_tolerance = 2 * torch.finfo(torch.float64).eps
    metrics_ref = f" (see {metrics_path})" if continuous else ""
    cap = min(environment.max_steps, runner_cap)
    offset = 0
    for path, episode in zip(paths, episodes, strict=True):
        if episode.steps > cap:
            raise ValueError(
                f"{path}: {episode.steps} steps exceeds the episode step limit of {cap}"
            )
        if oscillator:
            environment.reset()
        samples = zip(
            episode.preferred_observations, episode.actions, episode.observations, strict=True
        )
        for step, (preferred, action, observation) in enumerate(samples):
            expected_goal = (
                environment.get_preferred_observation().tolist()
                if fixed_goal is None
                else fixed_goal
            )
            if preferred != expected_goal and not (
                oscillator
                and all(
                    isclose(actual, expected, rel_tol=goal_tolerance)
                    for actual, expected in zip(preferred, expected_goal, strict=True)
                )
            ):
                raise ValueError(
                    f"{path}: step {step}: preferred_observations do not match the goal"
                )

            distance = distances[offset + step]
            if continuous:
                # Both distances are post-action. The reset and noisy observations
                # do not establish the underlying position, but the goal is fixed.
                if step and distance != (previous := distances[offset + step - 1]):
                    movement = hypot(*(0.1 * value for value in islice(action, action_axes)))
                    change = abs(distance - previous)
                    # Account for rounding in the position update and both norms.
                    # Position magnitude is bounded by distance plus goal magnitude.
                    tolerance = position_roundoff + roundoff * distance + roundoff * previous
                    if movement == 0 or change - movement > tolerance:
                        raise ValueError(
                            f"{metrics_path}: {path.name} step {step}: distance_to_goal "
                            f"changes by {change}, more than allowed by movement norm {movement}"
                        )
                done = distance < 0.1 or step + 1 >= environment.max_steps
            else:
                try:
                    used = action if len(action) <= action_axes else action[:action_axes]
                    recorded = torch.tensor(
                        used, device=environment.device, dtype=environment.dtype
                    )
                    if isinstance(environment, GridWorld) and step == 0:
                        environment.position = _grid_predecessor(
                            environment, observation, recorded, distance, metrics_path
                        )
                        environment.time_step = 0
                    predicted, info = environment.step(recorded)
                except (OverflowError, RuntimeError, ValueError) as exc:
                    raise ValueError(f"{path}: step {step}: {exc}") from exc
                if grid and observation != predicted.tolist():
                    raise ValueError(
                        f"{path}: step {step}: grid observation does not follow the action"
                    )
                expected_distance = info["distance_to_goal"]
                if not isclose(
                    distance,
                    expected_distance,
                    rel_tol=distance_tolerance,
                    abs_tol=distance_tolerance,
                ):
                    raise ValueError(
                        f"{metrics_path}: {path.name} step {step}: distance_to_goal {distance} "
                        f"does not match {expected_distance} for the recorded movement"
                    )
                done = info["done"]

            if step + 1 < episode.steps:
                if done:
                    raise ValueError(
                        f"{path}: step {step}: episode continues after environment done{metrics_ref}"
                    )
            elif episode.done != done:
                raise ValueError(
                    f"{path}: step {step}: done must be {done} at episode end{metrics_ref}"
                )
            elif not done and episode.steps < cap:
                raise ValueError(
                    f"{path}: step {step}: episode stops before the goal or step limit{metrics_ref}"
                )
        offset += episode.steps


def verify_run(source: Path, config: Config, options: dict[str, Any]) -> dict[str, Any]:
    """Validate a run with prevalidated saved settings, returning its raw metrics."""
    name = options["environment"]
    paths = _episode_paths(source, options["episodes"])
    saved_config = config.to_dict()
    episodes: list[Episode] = []
    for path in paths:
        with _at_path(path):
            episodes.append(read_episode(evidence_path(source, path), saved_config))

    metrics_path = source / "logs" / "metrics.json"
    with _at_path(metrics_path):
        metrics = read_metrics(evidence_path(source, metrics_path), episodes)
        if metrics["custom"]:
            raise ValueError("custom metrics must be empty for a CLI run")
        if unexpected := metrics.keys() - {"timesteps", "vfe", "efe", "distance_to_goal", "custom"}:
            raise ValueError(f"unexpected CLI metrics: {', '.join(sorted(unexpected))}")

    # Shapes are now backed by evidence. A shallow copy changes placement without
    # reconstructing the config (which would apply its saved seed).
    cpu = copy(config)
    cpu.device = torch.device("cpu")
    environment: ContinuousEnvironment | GridWorld | OscillatorEnvironment
    if name == "grid":
        environment = GridWorld(cpu)
    elif name == "oscillator":
        environment = OscillatorEnvironment(cpu, noise_std=0)
    else:
        environment = ContinuousEnvironment(cpu, noise_std=0)
    _check_trajectories(
        environment,
        paths,
        episodes,
        metrics_path,
        metrics["distance_to_goal"],
        options["max_steps_per_episode"],
    )

    previous_path = previous_index = previous_state = None
    for path, index in _checkpoint_paths(source, len(episodes)):
        with _at_path(path):
            state = check_checkpoint(
                evidence_path(source, path),
                saved_config,
                episodes[index],
                deterministic=options["deterministic"],
            )
            if previous_state is not None:
                # CLI runs never update model weights. At the very same episode
                # the periodic and final saves must agree on the rest as well.
                same_episode = index == previous_index
                try:
                    matches = _same_checkpoint_value(
                        state if same_episode else state["models"],
                        previous_state if same_episode else previous_state["models"],
                    )
                except RuntimeError as exc:
                    raise ValueError(
                        f"cannot compare checkpoint with {previous_path}: {exc}"
                    ) from exc
                if not matches:
                    field = "state" if same_episode else "models"
                    raise ValueError(f"checkpoint {field} disagrees with {previous_path}")
        previous_path, previous_index, previous_state = path, index, state
    return metrics
