"""Read and validate shared experiment artifacts without changing the run."""

from dataclasses import dataclass, fields
from itertools import chain, islice
import json
import math
from pathlib import Path
from pickle import UnpicklingError
from stat import S_ISDIR, S_ISLNK, S_ISREG
from struct import error as StructError
from sys import float_info
from typing import Any

import torch

from .agent import ActiveInferenceAgent, _require_checkpoint_keys
from .beliefs import GenerativeModel
from .config import Config
from .policy import TransitionModel

_CONFIG_FIELDS = frozenset(field.name for field in fields(Config) if field.init)
_CHECKPOINT_MODELS = {"generative": GenerativeModel, "transition": TransitionModel}
_JSON_NESTING_ERROR = "JSON nesting is too deep"


@dataclass(frozen=True)
class Episode:
    steps: int
    done: bool
    total_vfe: float
    total_efe: float
    observations: list[list[float]]
    preferred_observations: list[list[float]]
    actions: list[list[float]]
    final_belief: list[float]


def _finite_json_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number: {text}")
    return value


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    values = {}
    for key, value in pairs:
        if key in values:
            raise ValueError(f"duplicate JSON key: {key!r}")
        values[key] = value
    return values


def _number(value: Any) -> bool:
    # Compare directly so even an integer larger than a float is handled safely.
    return type(value) in (int, float) and -float_info.max <= value <= float_info.max


def read_object(path: Path) -> dict:
    """Read a JSON object with unique keys and no non-finite numbers."""
    try:
        with path.open(encoding="utf-8") as file:
            data = json.load(
                file,
                object_pairs_hook=_unique_json_object,
                parse_float=_finite_json_float,
                parse_constant=_finite_json_float,
            )
    except RecursionError as error:
        raise ValueError(_JSON_NESTING_ERROR) from error
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    return data


def validate_config(mapping: dict) -> Config:
    """Restore a complete saved configuration without applying its seed."""
    try:
        if missing := _CONFIG_FIELDS - mapping.keys():
            raise ValueError(f"missing configuration fields: {', '.join(sorted(missing))}")
        if unexpected := mapping.keys() - _CONFIG_FIELDS:
            names = ", ".join(sorted(map(str, unexpected)))
            raise ValueError(f"unexpected configuration fields: {names}")
        return Config.from_dict(mapping, apply_seed=False)
    except RecursionError as error:
        raise ValueError(_JSON_NESTING_ERROR) from error
    except (OverflowError, RuntimeError, TypeError) as error:
        raise ValueError(str(error)) from error


def evidence_path(root: Path, path: Path) -> Path:
    """Check the lexical path from the evidence root without resolving aliases."""
    try:
        parts = path.relative_to(root).parts
    except ValueError as error:
        raise ValueError("evidence path must be within its root") from error
    if ".." in parts:
        raise ValueError("evidence path cannot contain '..'")

    current = root
    for part in chain(parts, (None,)):
        try:
            entry = current.lstat()
        except FileNotFoundError:
            break  # The caller reports missing evidence.
        mode = entry.st_mode
        if S_ISLNK(mode):
            raise ValueError(f"symlink is not allowed: {current}")
        if not S_ISDIR(mode):
            if not S_ISREG(mode):
                raise ValueError(f"not a regular file or directory: {current}")
            if part is not None:
                raise ValueError(f"not a directory: {current}")
            if entry.st_nlink > 1:
                raise ValueError(f"hard link is not allowed: {current}")
        if part is not None:
            current /= part
    return path


def read_episode(path: Path, config: dict | None) -> Episode:
    episode = read_object(path)
    steps = episode.get("steps")
    if type(steps) is not int or steps <= 0:
        raise ValueError("steps must be a positive integer")
    done = episode.get("done")
    if type(done) is not bool:
        raise ValueError("done must be a boolean")
    for key, dimension in (
        ("observations", "obs_dim"),
        ("preferred_observations", "obs_dim"),
        ("actions", "action_dim"),
        ("beliefs", "hidden_dim"),
    ):
        values = episode.get(key)
        width = config[dimension] if config is not None else None
        if (
            not isinstance(values, list)
            or len(values) != steps
            or any(
                not isinstance(row, list)
                or not row
                or (width is not None and len(row) != width)
                or not all(map(_number, row))
                for row in values
            )
        ):
            raise ValueError(
                f"{key} must contain {steps} finite vectors of the configured dimension"
            )
    for key in ("vfe", "efe"):
        total, average = episode.get(f"total_{key}"), episode.get(f"avg_{key}")
        if not _number(total) or not _number(average) or not math.isclose(total / steps, average):
            raise ValueError(f"total_{key} and avg_{key} must be finite and agree with steps")
    return Episode(
        steps=steps,
        done=done,
        total_vfe=episode["total_vfe"],
        total_efe=episode["total_efe"],
        observations=episode["observations"],
        preferred_observations=episode["preferred_observations"],
        actions=episode["actions"],
        final_belief=episode["beliefs"][-1],
    )


def check_series(values: Any, key: str, count: int) -> None:
    if not isinstance(values, list) or len(values) != count or not all(map(_number, values)):
        raise ValueError(f"{key} must contain {count} finite values")


def read_metrics(path: Path, episodes: list[Episode]) -> dict:
    metrics = read_object(path)
    timesteps = metrics.get("timesteps")
    if (
        not isinstance(timesteps, list)
        or not timesteps
        or any(type(step) is not int for step in timesteps)
    ):
        raise ValueError("timesteps must be a nonempty integer series")
    count = len(timesteps)
    if episodes:
        expected_steps = chain.from_iterable(range(episode.steps) for episode in episodes)
        if count != sum(episode.steps for episode in episodes) or any(
            actual != expected for actual, expected in zip(timesteps, expected_steps)
        ):
            raise ValueError("timesteps disagree with the sequence of episode lengths")

    for key in ("vfe", "efe", "distance_to_goal"):
        check_series(metrics.get(key), key, count)
    for key in ("vfe", "efe"):
        values = iter(metrics[key])
        for index, episode in enumerate(episodes):
            # Match the runner's stepwise accumulation, including for signed EFE.
            total = 0.0
            for value in islice(values, episode.steps):
                total += value
            if not math.isclose(total, getattr(episode, f"total_{key}"), abs_tol=1e-9):
                raise ValueError(f"{key} total disagrees with episode {index:04d}")
    if not isinstance(metrics.get("custom"), dict):
        raise ValueError("custom must be a JSON object")

    distances = iter(metrics["distance_to_goal"])
    if episodes:
        for index, episode in enumerate(episodes):
            if any(distance < 0 for distance in islice(distances, episode.steps)):
                raise ValueError(f"episode {index:04d} distance_to_goal cannot be negative")
    elif any(distance < 0 for distance in distances):
        raise ValueError("distance_to_goal cannot be negative")
    return metrics


def _read_checkpoint(path: Path) -> dict:
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except (
        AssertionError,
        AttributeError,
        EOFError,
        IndexError,
        KeyError,
        MemoryError,
        OverflowError,
        RuntimeError,
        StructError,
        TypeError,
        UnpicklingError,
        ValueError,
    ) as error:
        raise ValueError(f"unreadable PyTorch checkpoint: {error}") from error
    if not isinstance(state, dict):
        raise ValueError("expected a saved agent state")
    for section in ("models", "beliefs", "policy", "config"):
        if not isinstance(state.get(section), dict):
            raise ValueError(f"checkpoint {section} must be a dictionary")
    return state


def _check_checkpoint_models(models: dict[str, Any], config: Config) -> None:
    _require_checkpoint_keys(models, _CHECKPOINT_MODELS, "models")
    for name, model_type in _CHECKPOINT_MODELS.items():
        field = f"models.{name}"
        values = models[name]
        targets = model_type(config).state_dict()
        _require_checkpoint_keys(values, targets, field)
        for key, target in targets.items():
            value = values[key]
            label = f"checkpoint {field}.{key}"
            if not isinstance(value, torch.Tensor):
                raise ValueError(f"{label} must be a tensor")
            if value.layout != torch.strided or value.device.type != "cpu":
                raise ValueError(f"{label} must be a dense, materialized tensor")
            if value.shape != target.shape:
                raise ValueError(
                    f"{label} must have shape {tuple(target.shape)}, got {tuple(value.shape)}"
                )
            if value.dtype != target.dtype:
                raise ValueError(f"{label} must have dtype {target.dtype}, got {value.dtype}")
            # A broadcast view can have the right shape without backing every element.
            if value.untyped_storage().nbytes() < value.nbytes:
                raise ValueError(f"{label} must have materialized storage for every element")


def check_checkpoint(
    path: Path, config: dict | None, last_episode: Episode | None, *, deterministic: bool
) -> dict[str, Any]:
    """Restore a saved agent on CPU, check its terminal state, and return the loaded state."""
    state = _read_checkpoint(path)
    restore_config = validate_config(state["config"])
    if config is not None and state["config"] != config:
        raise ValueError("checkpoint configuration disagrees with config.json")

    for name in _CHECKPOINT_MODELS:
        model = state["models"].get(name)
        if not isinstance(model, dict) or not model:
            raise ValueError(f"checkpoint models.{name} must be a nonempty state dictionary")
        if not all(isinstance(key, str) for key in model):
            raise ValueError(f"checkpoint models.{name} parameter names must be strings")
    for section, names, width in (
        (
            "beliefs",
            ("mean", "log_std", "prior_mean", "prior_log_std"),
            restore_config.hidden_dim,
        ),
        ("policy", ("action_mean", "action_log_std"), restore_config.action_dim),
    ):
        for name in names:
            vector = state[section].get(name)
            if (
                not isinstance(vector, list)
                or len(vector) != width
                or not all(map(_number, vector))
            ):
                raise ValueError(
                    f"checkpoint {section}.{name} must be a vector of {width} finite numbers"
                )

    try:
        # Layers initialize before moving to config.device. Describe them without
        # storage first, then allocate only after matching the saved tensors.
        with torch.random.fork_rng(devices=[]):
            restore_config.device = torch.device("meta")
            with restore_config.device:
                _check_checkpoint_models(state["models"], restore_config)

            restore_config.device = torch.device("cpu")
            with restore_config.device:
                ActiveInferenceAgent(restore_config).load_state(state)
    except (MemoryError, OverflowError, RuntimeError, TypeError, ValueError) as error:
        raise ValueError(f"could not restore checkpoint: {error}") from error
    if last_episode is not None:
        # Both artifacts serialize the same post-update tensors as numeric lists.
        if state["beliefs"]["mean"] != last_episode.final_belief:
            raise ValueError(
                "checkpoint belief mean disagrees with the final episode's last belief"
            )
        if deterministic and state["policy"]["action_mean"] != last_episode.actions[-1]:
            raise ValueError("checkpoint action mean disagrees with the final deterministic action")
    return state
