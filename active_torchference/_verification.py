"""Validate and compare artifacts from completed CLI experiments."""

import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import copy
from decimal import Decimal
from itertools import chain, islice, zip_longest
from math import hypot, isclose, sqrt
from pathlib import Path
from typing import Any

import torch

from ._artifacts import (
    Episode,
    _RecordedFloat,
    _check_metric_slice,
    _parse_episode,
    _read_metric_series,
    check_checkpoint,
    evidence_path,
    read_object,
)
from .config import Config
from .environment import ContinuousEnvironment, GridWorld, OscillatorEnvironment

_CONFIG = "config/config.json"
_OPTIONS = "metadata/run.json"
_METRICS = "logs/metrics.json"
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


def _episode_paths(source: Path, count: int) -> Iterator[Path]:
    directory = source / "data"
    metadata = source / _OPTIONS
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
    return (paths[index] for index in range(count))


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


def _decimal_key(token: str) -> tuple[str, int]:
    mantissa, _, exponent_text = token.lower().partition("e")
    whole, _, fraction = mantissa.removeprefix("-").partition(".")
    digits = (whole + fraction).lstrip("0")
    if not digits:
        return "", 0
    coefficient = digits.rstrip("0")
    # Keep even extreme underflowing exponents exact, outside Decimal's scale range.
    exponent = int(Decimal(exponent_text)) if exponent_text else 0
    power = exponent + len(digits) - len(coefficient) - len(fraction)
    return ("-" + coefficient if mantissa.startswith("-") else coefficient), power


def _typed_mapping_key(key: Any) -> tuple[Any, ...]:
    if not isinstance(key, tuple):
        return type(key), key

    # Keep tuple arity and member types without nesting the signature itself.
    signature: list[Any] = [type(key), len(key)]
    stack = [iter(key)]
    while stack:
        for member in stack[-1]:
            signature.append(type(member))
            if isinstance(member, tuple):
                signature.append(len(member))
                stack.append(iter(member))
                break
            signature.append(member)
        else:
            stack.pop()
    return tuple(signature)


def _first_difference(left: Any, right: Any) -> str | None:
    """Return a JSON Pointer to an unequal value, or None for equality."""
    missing = object()

    def object_children(a: dict, b: dict) -> Iterator[tuple[Any, tuple[Any, Any]]]:
        if all(type(key) is str for key in chain(a, b)):
            for key in sorted(a.keys() | b.keys()):
                yield key, (a.get(key, missing), b.get(key, missing))
            return

        # A plain key union merges equal keys of different types, such as True and 1.
        entries = {_typed_mapping_key(key): (key, value, missing) for key, value in a.items()}
        for key, value in b.items():
            identity = _typed_mapping_key(key)
            if identity in entries:
                key, left_value, _ = entries[identity]
            else:
                left_value = missing
            entries[identity] = (key, left_value, value)
        for key, left_value, right_value in sorted(
            entries.values(), key=lambda entry: (str(entry[0]), type(entry[0]).__name__)
        ):
            yield key, (left_value, right_value)

    # Keep one child iterator per depth, not a frame for every sibling.
    stack: list[Iterator[tuple[Any, tuple[Any, Any]]]] = [iter(((None, (left, right)),))]
    path: list[Any] = [None]
    while stack:
        child = next(stack[-1], None)
        if child is None:
            stack.pop()
            path.pop()
            continue
        path[-1], (left, right) = child
        if isinstance(left, dict) and isinstance(right, dict):
            children = object_children(left, right)
        elif isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
            if not (
                left.shape == right.shape and left.dtype == right.dtype and torch.equal(left, right)
            ):
                break
            continue
        elif left is missing or right is missing or type(left) is not type(right):
            break
        elif isinstance(left, (list, tuple)):
            children = enumerate(zip_longest(left, right, fillvalue=missing))
        else:
            if isinstance(left, _RecordedFloat):
                equal = left == right and (
                    left.token == right.token
                    or _decimal_key(left.token) == _decimal_key(right.token)
                )
            else:
                equal = left == right
            if not equal:
                break
            continue
        stack.append(children)
        path.append(None)
    else:
        return None

    # Escape and join only the differing path; the synthetic root has no token.
    return "".join(
        f"/{str(token).replace('~', '~0').replace('/', '~1')}" for token in islice(path, 1, None)
    )


def _check_checkpoint_agreement(
    state: dict[str, Any], previous: tuple[Path, int, dict[str, Any]], index: int
) -> None:
    previous_path, previous_index, expected = previous
    same_episode = index == previous_index
    try:
        pointer = _first_difference(state if same_episode else state["models"], expected)
    except (RuntimeError, TypeError) as exc:
        raise ValueError(f"cannot compare checkpoint with {previous_path}: {exc}") from exc
    if pointer is not None:
        field = "state" if same_episode else "models"
        raise ValueError(f"checkpoint {field} disagrees with {previous_path}")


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


def _trajectory_checker(
    config: Config, options: dict[str, Any], metrics_path: Path, distances: list[float]
) -> Callable[[Path, Episode, int], None]:
    # An episode has backed the dimensions. Copy config without applying its seed.
    cpu = copy(config)
    cpu.device = torch.device("cpu")
    environment: ContinuousEnvironment | GridWorld | OscillatorEnvironment
    name = options["environment"]
    if name == "grid":
        environment = GridWorld(cpu)
    elif name == "oscillator":
        environment = OscillatorEnvironment(cpu, noise_std=0)
    else:
        environment = ContinuousEnvironment(cpu, noise_std=0)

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
    cap = min(environment.max_steps, options["max_steps_per_episode"])

    def check(path: Path, episode: Episode, offset: int) -> None:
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
                if step:
                    previous = distances[offset + step - 1]
                    movement = hypot(*(0.1 * value for value in islice(action, action_axes)))
                    change = abs(distance - previous)
                    # Account for rounding in the position update and both norms.
                    # Position magnitude is bounded by distance plus goal magnitude.
                    tolerance = position_roundoff + roundoff * distance + roundoff * previous
                    if (movement == 0 and change != 0) or change - movement > tolerance:
                        raise ValueError(
                            f"{metrics_path}: {path.name} step {step}: distance_to_goal "
                            f"changes by {change}, more than allowed by movement norm {movement}"
                        )
                    limit = distance + previous
                    if movement - limit > tolerance:
                        raise ValueError(
                            f"{metrics_path}: {path.name} step {step}: movement norm {movement} "
                            f"exceeds the sum of consecutive distance_to_goal values {limit}"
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

    return check


def _run_artifacts(
    source: Path, config: Config, options: dict[str, Any], *, preserve_decimals: bool = False
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield evidence in comparison order; exhaustion completes validation."""
    saved_config = config.to_dict()
    yield _CONFIG, saved_config
    yield _OPTIONS, options

    count = options["episodes"]
    paths = _episode_paths(source, count)
    metrics_path = source / _METRICS
    with _at_path(metrics_path):
        metrics = _read_metric_series(
            evidence_path(source, metrics_path), preserve_decimals=preserve_decimals
        )
        if metrics["custom"]:
            raise ValueError("custom metrics must be empty for a CLI run")
        if unexpected := metrics.keys() - {"timesteps", "vfe", "efe", "distance_to_goal", "custom"}:
            raise ValueError(f"unexpected CLI metrics: {', '.join(sorted(unexpected))}")
    yield _METRICS, metrics

    checkpoints = _checkpoint_paths(source, count)
    next_checkpoint = next(checkpoints, None)
    previous = None
    check_trajectory = None
    offset = 0
    for index, path in enumerate(paths):
        with _at_path(path):
            raw_episode = read_object(
                evidence_path(source, path), preserve_decimals=preserve_decimals
            )
            episode = _parse_episode(raw_episode, saved_config)
        with _at_path(metrics_path):
            end = _check_metric_slice(metrics, episode, index, offset, final=index + 1 == count)
        if check_trajectory is None:
            check_trajectory = _trajectory_checker(
                config, options, metrics_path, metrics["distance_to_goal"]
            )
        check_trajectory(path, episode, offset)
        offset = end
        yield path.relative_to(source).as_posix(), raw_episode
        del raw_episode

        while next_checkpoint is not None and next_checkpoint[1] == index:
            checkpoint_path, _ = next_checkpoint
            with _at_path(checkpoint_path):
                state = check_checkpoint(
                    evidence_path(source, checkpoint_path),
                    saved_config,
                    episode,
                    deterministic=options["deterministic"],
                )
                if previous is not None:
                    _check_checkpoint_agreement(state, previous, index)

            next_checkpoint = next(checkpoints, None)
            if next_checkpoint is None:
                previous = None
            else:
                # CLI runs never update weights. Keep the full state only for
                # a periodic and final checkpoint from the same episode.
                previous = (
                    checkpoint_path,
                    index,
                    state if next_checkpoint[1] == index else state["models"],
                )
            yield checkpoint_path.relative_to(source).as_posix(), state
            del state
        del episode


def verify_run(source: Path, config: Config, options: dict[str, Any]) -> dict[str, Any]:
    """Validate a run with prevalidated saved settings, returning its raw metrics."""
    records = _run_artifacts(source, config, options)
    metrics = next(value for artifact, value in records if artifact == _METRICS)
    for record in records:
        del record
    return metrics


def compare_runs(
    left: tuple[Path, Config, dict[str, Any]], right: tuple[Path, Config, dict[str, Any]]
) -> dict[str, str] | None:
    """Validate both runs and report the first semantic difference, if any."""
    left_records = _run_artifacts(*left, preserve_decimals=True)
    right_records = _run_artifacts(*right, preserve_decimals=True)
    difference = None
    while (record := next(left_records, None)) is not None:
        artifact, left_value = record
        # Once the run options match, both traversals have the same paths.
        right_value = next(right_records)[1]
        try:
            pointer = _first_difference(left_value, right_value)
        except (RuntimeError, TypeError) as exc:
            raise ValueError(
                f"{left[0] / artifact}: cannot compare with {right[0] / artifact}: {exc}"
            ) from exc
        del record, left_value, right_value
        if pointer is not None:
            difference = {"artifact": artifact, "pointer": pointer}
            break

    # Finish validation even if a difference was found before either run ended.
    for record in chain(left_records, right_records):
        del record
    return difference
