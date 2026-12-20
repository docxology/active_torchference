"""Shared settings and execution of the built-in, replayable experiments."""

from pathlib import Path
from statistics import mean
from sys import maxsize
from typing import Any

import torch

from ._artifacts import evidence_path, read_object, validate_config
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
_MAX_TENSOR_DIM = 2**63 - 1
_MAX_CPU_STORAGE_BYTES = min(_MAX_TENSOR_DIM, maxsize)
_RUN_OPTION_TYPES = {
    "environment": str,
    "episodes": int,
    "max_steps_per_episode": int,
    "deterministic": bool,
    "seed": int,
}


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


def validate_run_options(options: dict[str, Any]) -> None:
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


def _load_saved_settings(source: Path) -> tuple[Config, dict[str, Any]]:
    metadata_path = source / "metadata/run.json"
    try:
        options = read_object(evidence_path(source, metadata_path))
        validate_run_options(options)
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


def run_experiment(
    config: Config, options: dict[str, Any], output_root: Path, name: str | None
) -> dict[str, Any]:
    """Execute one prevalidated trial and persist the standard CLI evidence."""
    try:
        if config.device.type == "cpu":
            # A CPU-only trial must not reseed unrelated accelerator generators.
            torch.default_generator.manual_seed(options["seed"])
        else:
            torch.manual_seed(options["seed"])
        environment = _ENVIRONMENTS[options["environment"]](config)
        agent = ActiveInferenceAgent(config)
    except (OSError, ValueError, FloatingPointError, OverflowError, RuntimeError) as exc:
        raise RuntimeError(f"cannot initialize experiment: {exc}") from exc

    output = OutputManager(output_root=output_root, experiment_name=name, exist_ok=False)
    logger = Logger(output_manager=output)
    logger.save_run_metadata(options)
    runner = ExperimentRunner(agent, environment, logger=logger)
    runner.run(
        num_episodes=options["episodes"],
        max_steps_per_episode=options["max_steps_per_episode"],
        deterministic=options["deterministic"],
        verbose=False,
        retain_episodes=False,
    )
    return _summarize(output.experiment_dir, options, logger.metrics)
