"""Run reproducible Active Inference experiments from the command line."""

import argparse
import json
import math
from collections.abc import Sequence, Set
from dataclasses import fields
from os.path import samestat
from pathlib import Path
from secrets import randbits
from stat import S_ISDIR
from typing import Any

import torch

from .agent import ActiveInferenceAgent
from .config import Config
from .environment import ContinuousEnvironment, GridWorld, OscillatorEnvironment
from .orchestrators.logger import Logger
from .orchestrators.runner import ExperimentRunner
from .output_manager import OutputManager, _validate_basename

_ENVIRONMENTS = {
    "continuous": ContinuousEnvironment,
    "grid": GridWorld,
    "oscillator": OscillatorEnvironment,
}
_CONFIG_FIELDS = {item.name for item in fields(Config) if item.init}
_MAX_TENSOR_DIM = torch.iinfo(torch.int64).max
_RUN_OPTION_TYPES = {
    "environment": str,
    "episodes": int,
    "max_steps_per_episode": int,
    "deterministic": bool,
    "seed": int,
}


def _positive_int(value: str) -> int:
    try:
        count = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a positive integer") from None
    if count <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return count


def _finite_json_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"non-finite JSON number: {value}")
    return number


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    values = {}
    for key, value in pairs:
        if key in values:
            raise ValueError(f"duplicate JSON key: {key!r}")
        values[key] = value
    return values


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as stream:
            values = json.load(
                stream,
                object_pairs_hook=_unique_json_object,
                parse_float=_finite_json_float,
                parse_constant=_finite_json_float,
            )
        if not isinstance(values, dict):
            raise ValueError("expected a JSON object")
    except (RecursionError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    return values


def _load_config(path: Path | None, seed: int | None) -> Config:
    values = _read_json_object(path) if path is not None else {}
    if seed is not None:
        values["seed"] = seed
    elif values.get("seed") is None:
        values["seed"] = randbits(63)
    return Config.from_dict(values, apply_seed=False)


def _require_fields(values: dict[str, Any], expected: Set[str], path: Path) -> None:
    if values.keys() == expected:
        return
    if missing := expected - values.keys():
        raise ValueError(f"{path}: missing fields: {sorted(missing)}")
    raise ValueError(f"{path}: unexpected fields: {sorted(values.keys() - expected)}")


def _load_replay(source: Path) -> tuple[Config, dict[str, Any]]:
    metadata_path = source / "metadata/run.json"
    options = _read_json_object(metadata_path)
    _require_fields(options, _RUN_OPTION_TYPES.keys(), metadata_path)
    for key, expected_type in _RUN_OPTION_TYPES.items():
        if type(options[key]) is not expected_type:
            raise ValueError(f"{metadata_path}: {key} must be of type {expected_type.__name__}")
    if options["environment"] not in _ENVIRONMENTS:
        raise ValueError(f"{metadata_path}: unknown environment {options['environment']!r}")
    for key in ("episodes", "max_steps_per_episode"):
        if options[key] <= 0:
            raise ValueError(f"{metadata_path}: {key} must be a positive integer")

    config_path = source / "config/config.json"
    values = _read_json_object(config_path)
    _require_fields(values, _CONFIG_FIELDS, config_path)
    if type(values["seed"]) is not int:
        raise ValueError(f"{config_path}: seed must be an integer")
    if values["seed"] != options["seed"]:
        raise ValueError(f"{config_path}: seed does not match run metadata")
    return Config.from_dict(values, apply_seed=False), options


def _validate_destination(root: Path, name: str | None, source: Path | None) -> Path:
    source_stat = None
    if source is not None:
        # Use this resolved path for creation as well: mkdir(parents=True) on a
        # path through a missing directory and '..' could create it in the source.
        root = root.resolve()
        source_stat = source.stat()

    for directory in (root, *root.parents):
        try:
            info = directory.stat()
        except FileNotFoundError:
            continue
        if not S_ISDIR(info.st_mode):
            raise NotADirectoryError(f"output path is not a directory: {directory}")
        if source_stat is None:
            break
        # Compare directory identities so aliases work on case-insensitive filesystems too.
        if samestat(info, source_stat):
            raise ValueError("replay output must be outside the source run directory")

    if name is not None:
        destination = root / _validate_basename(name, "Experiment name")
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"experiment directory already exists: {destination}")
    return root


def _validate_device(config: Config) -> None:
    device = config.device
    if device.type == "cpu":
        return
    if device.type == "mps":
        available = torch.backends.mps.is_available() and device.index in (None, 0)
    elif device.type in ("cuda", "xpu"):
        backend = getattr(torch, device.type, None)
        available = (
            backend is not None
            and backend.is_available()
            and (device.index is None or device.index < backend.device_count())
        )
    else:
        raise ValueError(
            f"unsupported device type {device.type!r}; expected cpu, cuda, mps, or xpu"
        )

    if not available:
        raise ValueError(f"device {device!s} is unavailable")
    if device.type == "mps" and config.dtype == torch.float64:
        raise ValueError(f"device {device!s} does not support {config.dtype}")


def main(argv: Sequence[str] | None = None) -> int:
    """Run an experiment, write its artifacts, and print a JSON summary."""
    parser = argparse.ArgumentParser(
        prog="active-torchference",
        description=__doc__,
        allow_abbrev=False,
        argument_default=argparse.SUPPRESS,
    )
    parser.add_argument("--environment", choices=_ENVIRONMENTS)
    parser.add_argument("--episodes", type=_positive_int)
    parser.add_argument("--steps", type=_positive_int, help="maximum steps per episode")
    parser.add_argument("--config", type=Path, help="JSON configuration file")
    parser.add_argument("--seed", type=int, help="override the configuration seed")
    parser.add_argument(
        "--deterministic", action="store_true", help="select actions deterministically"
    )
    parser.add_argument(
        "--replay",
        type=Path,
        metavar="RUN_DIR",
        help="rerun using saved configuration and settings",
    )
    parser.add_argument("--output-root", type=Path, default=Path("output"))
    parser.add_argument("--name", help="new experiment directory name")
    supplied = vars(parser.parse_args(argv))
    replay = supplied.pop("replay", None)
    output_root = supplied.pop("output_root")
    name = supplied.pop("name", None)
    if replay is not None and supplied:
        overrides = ", ".join(f"--{option.replace('_', '-')}" for option in supplied)
        parser.error(f"--replay cannot be combined with {overrides}")

    source = None
    try:
        if replay is not None:
            source = replay.resolve(strict=True)
            config, run_options = _load_replay(source)
        else:
            config = _load_config(supplied.get("config"), supplied.get("seed"))
            run_options = {
                "environment": supplied.get("environment", "continuous"),
                "episodes": supplied.get("episodes", 1),
                "max_steps_per_episode": supplied.get("steps", 10),
                "deterministic": supplied.get("deterministic", False),
                "seed": config.seed,
            }
        for field_name in ("hidden_dim", "action_dim", "obs_dim", "num_rollouts"):
            if getattr(config, field_name) > _MAX_TENSOR_DIM:
                raise ValueError(
                    f"{field_name} exceeds the signed int64 tensor dimension limit ({_MAX_TENSOR_DIM})"
                )
        environment_name = run_options["environment"]
        if environment_name == "grid" and config.action_dim < 2:
            raise ValueError("the grid environment requires action_dim >= 2")
        _validate_device(config)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        description = "replay settings" if replay is not None else "configuration"
        parser.error(f"invalid {description}: {exc}")

    try:
        output_root = _validate_destination(output_root, name, source)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(f"cannot reserve experiment directory: {exc}")

    try:
        torch.manual_seed(run_options["seed"])
        environment = _ENVIRONMENTS[environment_name](config)
        agent = ActiveInferenceAgent(config)
    except (OSError, ValueError, FloatingPointError, OverflowError, RuntimeError) as exc:
        parser.exit(1, f"{parser.prog}: error: cannot initialize experiment: {exc}\n")

    try:
        output = OutputManager(output_root=output_root, experiment_name=name, exist_ok=False)
    except (OSError, ValueError) as exc:
        parser.error(f"cannot reserve experiment directory: {exc}")

    try:
        output.get_path("metadata", "run.json").write_text(
            json.dumps(run_options, indent=2) + "\n", encoding="utf-8"
        )
        runner = ExperimentRunner(agent, environment, logger=Logger(output_manager=output))
        episodes = runner.run(
            num_episodes=run_options["episodes"],
            max_steps_per_episode=run_options["max_steps_per_episode"],
            deterministic=run_options["deterministic"],
            verbose=False,
        )["episodes"]

        total_steps = sum(episode["steps"] for episode in episodes)
        summary = {
            "experiment_dir": str(output.experiment_dir),
            "environment": environment_name,
            "episodes": len(episodes),
            "total_steps": total_steps,
            "seed": config.seed,
            "vfe_mean": sum(episode["total_vfe"] for episode in episodes) / total_steps,
            "efe_mean": sum(episode["total_efe"] for episode in episodes) / total_steps,
        }
        print(json.dumps(summary, allow_nan=False))
    except OSError as exc:
        parser.exit(1, f"{parser.prog}: error: cannot write experiment output: {exc}\n")
    except (FloatingPointError, OverflowError) as exc:
        parser.exit(1, f"{parser.prog}: error: numerical failure: {exc}\n")
    except (RuntimeError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: error: experiment failed: {exc}\n")
    return 0
