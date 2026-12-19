"""Run reproducible Active Inference experiments from the command line."""

import argparse
import json
from collections.abc import Sequence
from os.path import samestat
from pathlib import Path
from secrets import randbits
from stat import S_ISDIR
from statistics import mean
from sys import maxsize
from typing import Any

import torch

from ._artifacts import _JSON_NESTING_ERROR, evidence_path, read_object, validate_config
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
_MAX_TENSOR_DIM = 2**63 - 1
_MAX_CPU_STORAGE_BYTES = min(_MAX_TENSOR_DIM, maxsize)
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


def _load_config(path: Path | None, seed: int | None, environment: str) -> Config:
    try:
        values = read_object(path) if path is not None else {}
        if seed is not None:
            values["seed"] = seed
        elif values.get("seed") is None:
            values["seed"] = randbits(63)
        config = Config.from_dict(values, apply_seed=False)
        _validate_run_config(config, environment)
    except RecursionError as exc:
        raise ValueError(f"{path}: {_JSON_NESTING_ERROR}") from exc
    except (TypeError, ValueError) as exc:
        if path is None:
            raise
        raise ValueError(f"{path}: {exc}") from exc
    return config


def _validate_run_config(config: Config, environment: str) -> None:
    for field_name in ("hidden_dim", "action_dim", "obs_dim", "num_rollouts", "horizon"):
        if getattr(config, field_name) > _MAX_TENSOR_DIM:
            raise ValueError(
                f"{field_name} exceeds the signed int64 tensor dimension limit ({_MAX_TENSOR_DIM})"
            )
    if environment == "grid" and config.action_dim < 2:
        raise ValueError("the grid environment requires action_dim >= 2")
    if config.device.type not in ("cpu", "cuda", "mps", "xpu"):
        raise ValueError(
            f"unsupported device type {config.device.type!r}; expected cpu, cuda, mps, or xpu"
        )
    if config.device.type == "cpu":
        _validate_cpu_rollout_storage(config)


def _validate_cpu_rollout_storage(config: Config) -> None:
    states, actions, observations = config.hidden_dim, config.action_dim, config.obs_dim
    rollouts = config.num_rollouts
    # PolicyEvaluator uses 2 points per state dimension for every sampled policy.
    batch = rollouts * (2 * states)
    width = torch.finfo(config.dtype).bits // 8
    # Low-precision action sampling, observation moments, and horizon scores use float32 buffers.
    working_width = max(width, 4)
    for label, elements, element_width in (
        ("rollout actions", rollouts * actions, working_width),
        ("expanded cubature states", batch * states, width),
        ("expanded cubature actions", batch * actions, width),
        ("cubature transition inputs", batch * (states + actions), width),
        ("cubature hidden activations", batch * (2 * states), width),
        ("cubature observations", batch * observations, working_width),
        ("horizon scores", config.horizon * rollouts, working_width),
    ):
        required_bytes = elements * element_width
        if required_bytes > _MAX_CPU_STORAGE_BYTES:
            raise ValueError(
                f"{label} require {required_bytes} bytes, exceeding the signed CPU tensor "
                f"storage limit ({_MAX_CPU_STORAGE_BYTES} bytes)"
            )


def _load_saved_settings(source: Path) -> tuple[Config, dict[str, Any]]:
    metadata_path = source / "metadata/run.json"
    try:
        options = read_object(evidence_path(source, metadata_path))
        if missing := _RUN_OPTION_TYPES.keys() - options.keys():
            raise ValueError(f"missing fields: {sorted(missing)}")
        if unexpected := options.keys() - _RUN_OPTION_TYPES.keys():
            raise ValueError(f"unexpected fields: {sorted(unexpected)}")
        for key, expected_type in _RUN_OPTION_TYPES.items():
            if type(options[key]) is not expected_type:
                raise ValueError(f"{key} must be of type {expected_type.__name__}")
        if options["environment"] not in _ENVIRONMENTS:
            raise ValueError(f"unknown environment {options['environment']!r}")
        for key in ("episodes", "max_steps_per_episode"):
            if options[key] <= 0:
                raise ValueError(f"{key} must be a positive integer")
    except ValueError as exc:
        raise ValueError(f"{metadata_path}: {exc}") from exc

    config_path = source / "config/config.json"
    try:
        values = read_object(evidence_path(source, config_path))
        if "seed" in values:
            if type(values["seed"]) is not int:
                raise ValueError("seed must be an integer")
            if values["seed"] != options["seed"]:
                raise ValueError("seed does not match run metadata")
        config = validate_config(values)
        _validate_run_config(config, options["environment"])
    except ValueError as exc:
        raise ValueError(f"{config_path}: {exc}") from exc
    return config, options


def _resolve_output_directory(path: Path) -> Path:
    try:
        info = path.stat()
    except FileNotFoundError:
        pass  # Allow cancellation through a missing directory without creating it.
    else:
        if not S_ISDIR(info.st_mode):
            raise NotADirectoryError(f"output path is not a directory: {path}")
    return path.resolve()


def _normalize_replay_root(root: Path) -> Path:
    absolute = root.absolute()
    directory = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        if part == "..":
            # Check traversal before canceling a component. Resolving the
            # whole path at once would silently discard a file before '..'.
            directory = _resolve_output_directory(directory).parent
        else:
            directory /= part
    return _resolve_output_directory(directory)


def _validate_destination(root: Path, name: str | None, source: Path | None) -> Path:
    source_stat = None
    if source is not None:
        root = _normalize_replay_root(root)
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


def _validate_device_availability(config: Config) -> None:
    device = config.device
    if device.type == "cpu":
        return
    if device.type == "mps":
        available = torch.backends.mps.is_available() and device.index in (None, 0)
    else:
        backend = getattr(torch, device.type, None)
        available = (
            backend is not None
            and backend.is_available()
            and (device.index is None or device.index < backend.device_count())
        )

    if not available:
        raise ValueError(f"device {device!s} is unavailable")
    if device.type == "mps" and config.dtype == torch.float64:
        raise ValueError(f"device {device!s} does not support {config.dtype}")


def _summarize(
    experiment_dir: Path, options: dict[str, Any], metrics: dict[str, Any]
) -> dict[str, Any]:
    return {
        "experiment_dir": str(experiment_dir),
        "environment": options["environment"],
        "episodes": options["episodes"],
        "total_steps": len(metrics["timesteps"]),
        "seed": options["seed"],
        "vfe_mean": mean(metrics["vfe"]),
        "efe_mean": mean(metrics["efe"]),
    }


def _verify(parser: argparse.ArgumentParser, source: Path) -> int:
    from ._verification import verify_run

    try:
        source = source.absolute()
        config, options = _load_saved_settings(source)
        metrics = verify_run(source, config, options)
        summary = _summarize(source, options, metrics)
        summary["verified"] = True
        print(json.dumps(summary, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: error: invalid run evidence: {exc}\n")
    return 0


def _compare(parser: argparse.ArgumentParser, left: Path, right: Path) -> int:
    from ._verification import compare_runs

    try:
        left, right = left.absolute(), right.absolute()
        difference = compare_runs(
            (left, *_load_saved_settings(left)), (right, *_load_saved_settings(right))
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: error: invalid run evidence: {exc}\n")

    print(
        json.dumps(
            {
                "left": str(left),
                "right": str(right),
                "equal": difference is None,
                "first_difference": difference,
            },
            allow_nan=False,
        )
    )
    return 0 if difference is None else 1


def main(argv: Sequence[str] | None = None) -> int:
    """Run, verify, or compare experiments and print a JSON result."""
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
    parser.add_argument(
        "--verify",
        type=Path,
        metavar="RUN_DIR",
        help="validate saved run evidence without rerunning the experiment",
    )
    parser.add_argument(
        "--compare",
        type=Path,
        nargs=2,
        action="append",
        metavar=("LEFT", "RIGHT"),
        help="validate and compare two saved runs without rerunning either experiment",
    )
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--name", help="new experiment directory name")
    supplied = vars(parser.parse_args(argv))
    if "compare" in supplied or "verify" in supplied:
        mode = "compare" if "compare" in supplied else "verify"
        paths = supplied.pop(mode)
        if supplied:
            overrides = ", ".join(f"--{option.replace('_', '-')}" for option in supplied)
            parser.error(f"--{mode} cannot be combined with {overrides}")
        if mode == "verify":
            return _verify(parser, paths)
        if len(paths) != 1:
            parser.error("--compare may only be supplied once")
        return _compare(parser, *paths[0])

    replay = supplied.pop("replay", None)
    output_root = supplied.pop("output_root", Path("output"))
    name = supplied.pop("name", None)
    if replay is not None and supplied:
        overrides = ", ".join(f"--{option.replace('_', '-')}" for option in supplied)
        parser.error(f"--replay cannot be combined with {overrides}")

    source = None
    try:
        if replay is not None:
            # Keep the lexical root for evidence validation, which rejects a
            # symlink at the run directory but allows aliases above it.
            source = replay.absolute()
            config, run_options = _load_saved_settings(source)
        else:
            environment_name = supplied.get("environment", "continuous")
            config = _load_config(supplied.get("config"), supplied.get("seed"), environment_name)
            run_options = {
                "environment": environment_name,
                "episodes": supplied.get("episodes", 1),
                "max_steps_per_episode": supplied.get("steps", 10),
                "deterministic": supplied.get("deterministic", False),
                "seed": config.seed,
            }
        _validate_device_availability(config)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        description = "replay settings" if replay is not None else "configuration"
        parser.error(f"invalid {description}: {exc}")

    try:
        output_root = _validate_destination(output_root, name, source)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(f"cannot reserve experiment directory: {exc}")

    try:
        torch.manual_seed(run_options["seed"])
        environment = _ENVIRONMENTS[run_options["environment"]](config)
        agent = ActiveInferenceAgent(config)
    except (OSError, ValueError, FloatingPointError, OverflowError, RuntimeError) as exc:
        parser.exit(1, f"{parser.prog}: error: cannot initialize experiment: {exc}\n")

    try:
        output = OutputManager(output_root=output_root, experiment_name=name, exist_ok=False)
    except (OSError, ValueError) as exc:
        parser.error(f"cannot reserve experiment directory: {exc}")

    try:
        logger = Logger(output_manager=output)
        logger.save_run_metadata(run_options)
        runner = ExperimentRunner(agent, environment, logger=logger)
        runner.run(
            num_episodes=run_options["episodes"],
            max_steps_per_episode=run_options["max_steps_per_episode"],
            deterministic=run_options["deterministic"],
            verbose=False,
            retain_episodes=False,
        )
        summary = _summarize(output.experiment_dir, run_options, logger.metrics)
        print(json.dumps(summary, allow_nan=False))
    except OSError as exc:
        parser.exit(1, f"{parser.prog}: error: cannot write experiment output: {exc}\n")
    except (FloatingPointError, OverflowError) as exc:
        parser.exit(1, f"{parser.prog}: error: numerical failure: {exc}\n")
    except (RuntimeError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: error: experiment failed: {exc}\n")
    return 0
