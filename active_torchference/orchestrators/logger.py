"""Logging system for Active Inference experiments."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from enum import Enum, auto
from math import isfinite
from numbers import Integral, Real
from pathlib import Path
from statistics import mean, pstdev
from sys import float_info
from tempfile import NamedTemporaryFile
from typing import Any, Dict, Optional

import torch

from active_torchference.output_manager import OutputManager, _validate_basename


@contextmanager
def _atomic_output(path: Path, *, binary: bool = False):
    temporary = NamedTemporaryFile(
        mode="wb" if binary else "w",
        encoding=None if binary else "utf-8",
        dir=path.parent,
        delete=False,
    )
    temporary_path = Path(temporary.name)
    replaced = False
    try:
        with temporary:
            yield temporary
        temporary_path.replace(path)
        replaced = True
    finally:
        if not replaced:
            temporary_path.unlink(missing_ok=True)


def _real_metric_value(value: Any) -> int | float | None:
    if not isinstance(value, Real) or isinstance(value, bool):
        return None
    if isinstance(value, Integral):
        return int.__int__(value) if isinstance(value, int) else int(value)
    try:
        number = float.__float__(value) if isinstance(value, float) else float(value)
    except OverflowError:
        return None
    return number if isfinite(number) else None


def _step_metric_value(value: Any, key: str) -> int | float:
    try:
        if isinstance(value, torch.Tensor) and value.numel() == 1 and not value.is_complex():
            value = value.item()
    except RuntimeError as exc:
        raise ValueError(f"Step metric {key!r} must be a finite real scalar") from exc

    number = _real_metric_value(value)
    if number is not None and (
        isinstance(number, float) or -float_info.max <= number <= float_info.max
    ):
        return number
    raise ValueError(f"Step metric {key!r} must be a finite real scalar")


def _custom_metric_value(value: Any, key: str) -> Any:
    if isinstance(value, torch.Tensor) and not value.is_complex():
        if value.numel() == 1:
            value = value.item()
        elif value.isfinite().all().item():
            return value.tolist()
    if isinstance(value, (list, tuple)):
        return [_custom_metric_value(item, key) for item in value]
    if isinstance(value, bool):
        return value
    number = _real_metric_value(value)
    if number is not None:
        return number
    raise ValueError(f"Custom metric {key!r} must contain only finite real values")


class _OutputState(Enum):
    AVAILABLE = auto()
    RUNNING = auto()
    RUN_ENDED = auto()
    STANDALONE_PENDING = auto()
    STANDALONE = auto()


class Logger:
    """
    Logs experiment data, metrics, and agent states.

    Writes JSON data and PyTorch checkpoints using OutputManager.
    """

    def __init__(
        self,
        output_manager: Optional[OutputManager] = None,
        log_dir: Optional[str] = None,
        experiment_name: Optional[str] = None,
    ):
        """
        Initialize logger.

        Args:
            output_manager: OutputManager instance for unified structure.
            log_dir: (Deprecated) Use output_manager instead.
            experiment_name: Name for experiment (auto-generated if None).
        """
        if output_manager is None:
            output_manager = OutputManager(log_dir or "./output", experiment_name)
        self._run_name = output_manager.experiment_name
        self._set_output_manager(output_manager)
        self._output_state = _OutputState.AVAILABLE
        self._prepared_run_metadata = False
        self._reset_metrics()

    def _set_output_manager(self, output_manager: OutputManager) -> None:
        self.output_manager = output_manager
        self.experiment_name = output_manager.experiment_name
        self.logs_dir = output_manager.logs_dir
        self.checkpoints_dir = output_manager.checkpoints_dir
        self.data_dir = output_manager.data_dir
        self.config_dir = output_manager.config_dir

    def _rotate_output(self) -> None:
        output = self.output_manager
        self._set_output_manager(output.new_run(self._run_name, output_root=output.output_root))
        self._prepared_run_metadata = False

    def _output_path(self, category: str, filename: str) -> Path:
        state = self._output_state
        if state is _OutputState.STANDALONE_PENDING or (
            state is _OutputState.AVAILABLE and self._has_unprepared_metadata()
        ):
            _validate_basename(filename, "Output filename")
            self._rotate_output()
            if state is _OutputState.STANDALONE_PENDING:
                self._output_state = _OutputState.STANDALONE
        return self.output_manager.get_path(category, filename)

    def _reset_metrics(self) -> None:
        self.metrics = {"timesteps": [], "vfe": [], "efe": [], "distance_to_goal": [], "custom": {}}
        self.episode_count = 0

    def _has_unprepared_metadata(self) -> bool:
        # Inspect entries without dereferencing run.json, including a dangling link.
        return any(
            entry.name != "run.json" or not self._prepared_run_metadata
            for entry in self.output_manager.metadata_dir.iterdir()
        )

    def _has_run_artifacts(self) -> bool:
        output = self.output_manager
        return self._has_unprepared_metadata() or any(
            any(directory.iterdir())
            for directory in (
                output.config_dir,
                output.logs_dir,
                output.checkpoints_dir,
                output.data_dir,
                output.visualizations_dir,
                output.animations_dir,
            )
        )

    @contextmanager
    def _run_scope(self) -> Iterator[None]:
        if (
            self._output_state
            in (
                _OutputState.RUN_ENDED,
                _OutputState.STANDALONE_PENDING,
            )
            or self._has_run_artifacts()
        ):
            self._rotate_output()
        self._prepared_run_metadata = False
        self._reset_metrics()
        self._output_state = _OutputState.RUNNING
        try:
            yield
        finally:
            # Direct saves can still update this run until another run or episode starts.
            self._output_state = _OutputState.RUN_ENDED

    def _start_episode(self) -> None:
        if self._output_state is _OutputState.RUN_ENDED:
            self._reset_metrics()
            self._output_state = _OutputState.STANDALONE_PENDING
        elif self._output_state is _OutputState.AVAILABLE:
            self._output_state = (
                _OutputState.STANDALONE_PENDING
                if self._has_run_artifacts()
                else _OutputState.STANDALONE
            )

    def log_step(self, timestep: int, agent_info: Dict[str, Any], env_info: Dict[str, Any]):
        """
        Log data from a single step after validating all supplied metrics.

        Args:
            timestep: Current timestep.
            agent_info: Information from agent.
            env_info: Information from environment.
        """
        step = _step_metric_value(timestep, "timestep")
        sample = [
            (key, _step_metric_value(source[key], key))
            for source, key in (
                (agent_info, "vfe"),
                (agent_info, "efe"),
                (env_info, "distance_to_goal"),
            )
            if key in source
        ]

        self.metrics["timesteps"].append(step)
        for key, value in sample:
            self.metrics[key].append(value)

    def log_episode(self, episode_num: int, episode_data: Dict[str, Any]):
        """
        Log episode-level data.

        Args:
            episode_num: Episode number.
            episode_data: Episode summary data.
        """
        path = self._output_path("data", f"episode_{episode_num:04d}.json")
        self._write_json(path, episode_data)
        self.episode_count += 1

    def log_custom(self, key: str, value: Any):
        """
        Log custom metric.

        Args:
            key: Metric name.
            value: Finite real number, boolean, tensor, or sequence of such values.
        """
        value = _custom_metric_value(value, key)
        custom = self.metrics["custom"]
        if key not in custom:
            custom[key] = []
        custom[key].append(value)

    def save_agent_state(self, agent, checkpoint_name: str = "final"):
        """
        Save agent state to checkpoint.

        Args:
            agent: Active Inference agent.
            checkpoint_name: Basename for <checkpoint_name>_checkpoint.pt.
        """
        name = _validate_basename(checkpoint_name, "Checkpoint name")
        path = self._output_path("checkpoints", f"{name}_checkpoint.pt")
        state = agent.save_state()
        with _atomic_output(path, binary=True) as output:
            torch.save(state, output)

    def save_metrics(self, filename: str = "metrics.json"):
        """
        Save accumulated metrics to file.

        Args:
            filename: Output filename.
        """
        path = self._output_path("logs", filename)
        self._write_json(path, self.metrics)

    def save_config(self, config: Any):
        """
        Save configuration to file.

        Args:
            config: Configuration object.
        """
        path = self._output_path("config", "config.json")
        self._write_json(path, config.to_dict() if hasattr(config, "to_dict") else config)

    def save_run_metadata(self, options: dict) -> None:
        """Save run options to metadata/run.json."""
        path = self._output_path("metadata", "run.json")
        self._write_json(path, options)
        self._prepared_run_metadata = self._output_state is _OutputState.AVAILABLE

    def _write_json(self, path: Path, value: Any):
        with _atomic_output(path) as output:
            json.dump(value, output, indent=2, allow_nan=False, default=self._json_default)

    @staticmethod
    def _json_default(obj: Any) -> Any:
        if isinstance(obj, torch.Tensor):
            return obj.tolist()
        if isinstance(obj, (Path, torch.device, torch.dtype)):
            return str(obj)
        if hasattr(obj, "__dict__"):
            return vars(obj)
        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

    def get_summary(self) -> Dict[str, Any]:
        """
        Get experiment summary statistics.

        Returns:
            Dictionary of summary statistics.
        """
        summary = {
            "experiment_name": self.experiment_name,
            "total_steps": len(self.metrics["timesteps"]),
            "episodes": self.episode_count,
        }

        for key, prefix in (("vfe", "vfe"), ("efe", "efe"), ("distance_to_goal", "distance")):
            values = self.metrics[key]
            if not values:
                continue
            if not all(isfinite(value) for value in values):
                raise ValueError(f"Summary metric {key!r} must contain only finite values")
            summary[f"{prefix}_mean"] = mean(values)
            summary[f"{prefix}_final"] = values[-1]
            if key != "distance_to_goal":
                summary[f"{prefix}_std"] = pstdev(values)

        return summary

    def print_summary(self):
        """Print experiment summary to console."""
        summary = self.get_summary()

        print(f"\n{'='*60}")
        print(f"Experiment Summary: {summary['experiment_name']}")
        print(f"{'='*60}")
        print(f"Total Steps: {summary['total_steps']}")
        print(f"Episodes: {summary['episodes']}")

        if "vfe_mean" in summary:
            print("\nVariational Free Energy:")
            print(f"  Mean: {summary['vfe_mean']:.4f}")
            print(f"  Std:  {summary['vfe_std']:.4f}")
            print(f"  Final: {summary['vfe_final']:.4f}")

        if "efe_mean" in summary:
            print("\nExpected Free Energy:")
            print(f"  Mean: {summary['efe_mean']:.4f}")
            print(f"  Std:  {summary['efe_std']:.4f}")
            print(f"  Final: {summary['efe_final']:.4f}")

        if "distance_mean" in summary:
            print("\nDistance to Goal:")
            print(f"  Mean: {summary['distance_mean']:.4f}")
            print(f"  Final: {summary['distance_final']:.4f}")

        print(f"{'='*60}\n")
