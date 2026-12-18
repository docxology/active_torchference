"""Logging system for Active Inference experiments."""

import json
from contextlib import contextmanager
from math import isfinite
from pathlib import Path
from statistics import mean, pstdev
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
        self.output_manager = output_manager
        self.experiment_name = output_manager.experiment_name
        self.logs_dir = output_manager.logs_dir
        self.checkpoints_dir = output_manager.checkpoints_dir
        self.data_dir = output_manager.data_dir
        self.config_dir = output_manager.config_dir

        # Initialize metric storage
        self.metrics = {"timesteps": [], "vfe": [], "efe": [], "distance_to_goal": [], "custom": {}}

        self.episode_count = 0

    def log_step(self, timestep: int, agent_info: Dict[str, Any], env_info: Dict[str, Any]):
        """
        Log data from a single step.

        Args:
            timestep: Current timestep.
            agent_info: Information from agent.
            env_info: Information from environment.
        """
        self.metrics["timesteps"].append(timestep)

        for source, key in (
            (agent_info, "vfe"),
            (agent_info, "efe"),
            (env_info, "distance_to_goal"),
        ):
            if key in source:
                value = source[key]
                if isinstance(value, torch.Tensor):
                    value = value.item()
                self.metrics[key].append(value)

    def log_episode(self, episode_num: int, episode_data: Dict[str, Any]):
        """
        Log episode-level data.

        Args:
            episode_num: Episode number.
            episode_data: Episode summary data.
        """
        path = self.output_manager.get_path("data", f"episode_{episode_num:04d}.json")
        self._write_json(path, episode_data)
        self.episode_count += 1

    def log_custom(self, key: str, value: Any):
        """
        Log custom metric.

        Args:
            key: Metric name.
            value: Metric value.
        """
        if key not in self.metrics["custom"]:
            self.metrics["custom"][key] = []

        if isinstance(value, torch.Tensor):
            value = value.item() if value.numel() == 1 else value.tolist()

        self.metrics["custom"][key].append(value)

    def save_agent_state(self, agent, checkpoint_name: str = "final"):
        """
        Save agent state to checkpoint.

        Args:
            agent: Active Inference agent.
            checkpoint_name: Basename for <checkpoint_name>_checkpoint.pt.
        """
        name = _validate_basename(checkpoint_name, "Checkpoint name")
        path = self.output_manager.get_path("checkpoints", f"{name}_checkpoint.pt")
        state = agent.save_state()
        with _atomic_output(path, binary=True) as output:
            torch.save(state, output)

    def save_metrics(self, filename: str = "metrics.json"):
        """
        Save accumulated metrics to file.

        Args:
            filename: Output filename.
        """
        path = self.output_manager.get_path("logs", filename)
        self._write_json(path, self.metrics)

    def save_config(self, config: Any):
        """
        Save configuration to file.

        Args:
            config: Configuration object.
        """
        path = self.output_manager.get_path("config", "config.json")
        self._write_json(path, config.to_dict() if hasattr(config, "to_dict") else config)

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
