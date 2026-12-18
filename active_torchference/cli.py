"""Run reproducible Active Inference experiments from the command line."""

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path
from secrets import randbits

import torch

from .agent import ActiveInferenceAgent
from .config import Config
from .environment import ContinuousEnvironment, GridWorld, OscillatorEnvironment
from .orchestrators.logger import Logger
from .orchestrators.runner import ExperimentRunner
from .output_manager import OutputManager

_ENVIRONMENTS = {
    "continuous": ContinuousEnvironment,
    "grid": GridWorld,
    "oscillator": OscillatorEnvironment,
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


def _load_config(path: Path | None, seed: int | None) -> Config:
    values = {}
    if path is not None:
        with path.open(encoding="utf-8") as stream:
            values = json.load(
                stream,
                parse_float=_finite_json_float,
                parse_constant=_finite_json_float,
            )
        if not isinstance(values, dict):
            raise ValueError("expected a JSON object")
    if seed is not None:
        values["seed"] = seed
    elif values.get("seed") is None:
        values["seed"] = randbits(63)
    return Config.from_dict(values)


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
        prog="active-torchference", description=__doc__, allow_abbrev=False
    )
    parser.add_argument("--environment", choices=_ENVIRONMENTS, default="continuous")
    parser.add_argument("--episodes", type=_positive_int, default=1)
    parser.add_argument("--steps", type=_positive_int, default=10, help="maximum steps per episode")
    parser.add_argument("--config", type=Path, help="JSON configuration file")
    parser.add_argument("--seed", type=int, help="override the configuration seed")
    parser.add_argument(
        "--deterministic", action="store_true", help="select actions deterministically"
    )
    parser.add_argument("--output-root", type=Path, default=Path("output"))
    parser.add_argument("--name", help="new experiment directory name")
    args = parser.parse_args(argv)

    try:
        config = _load_config(args.config, args.seed)
        if args.environment == "grid" and config.action_dim < 2:
            raise ValueError("the grid environment requires action_dim >= 2")
        _validate_device(config)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(f"invalid configuration: {exc}")

    try:
        environment = _ENVIRONMENTS[args.environment](config)
        agent = ActiveInferenceAgent(config)
    except (OSError, ValueError, FloatingPointError, OverflowError, RuntimeError) as exc:
        parser.exit(1, f"{parser.prog}: error: cannot initialize experiment: {exc}\n")

    try:
        output = OutputManager(
            output_root=args.output_root, experiment_name=args.name, exist_ok=False
        )
    except (OSError, ValueError) as exc:
        parser.error(f"cannot reserve experiment directory: {exc}")

    run_options = {
        "environment": args.environment,
        "episodes": args.episodes,
        "max_steps_per_episode": args.steps,
        "deterministic": args.deterministic,
        "seed": config.seed,
    }
    try:
        output.get_path("metadata", "run.json").write_text(
            json.dumps(run_options, indent=2) + "\n", encoding="utf-8"
        )
        runner = ExperimentRunner(agent, environment, logger=Logger(output_manager=output))
        episodes = runner.run(
            num_episodes=args.episodes,
            max_steps_per_episode=args.steps,
            deterministic=args.deterministic,
            verbose=False,
        )["episodes"]

        total_steps = sum(episode["steps"] for episode in episodes)
        summary = {
            "experiment_dir": str(output.experiment_dir),
            "environment": args.environment,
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
    except ValueError as exc:
        parser.exit(1, f"{parser.prog}: error: experiment failed: {exc}\n")
    return 0
