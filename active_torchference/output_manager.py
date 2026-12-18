"""Unified output management for all experiment artifacts."""

from datetime import datetime
from os import fspath
from pathlib import Path
from tempfile import mkdtemp
from typing import Optional
from uuid import uuid4


def _validate_basename(value: str | Path, label: str) -> str:
    name = fspath(value)
    # Reject names that can become path separators, drives, or streams on Windows.
    if not name.strip().strip(". ") or any(char in name for char in "/\\:\0"):
        raise ValueError(f"{label} must be a single, nonempty path component: {name!r}")
    return name


def _reject_symlink(path: Path) -> None:
    if path.is_symlink():
        raise ValueError(f"Experiment artifact paths cannot be symlinks: {path}")


def reserve_run_directory(experiment_name: str, *, output_root: str | Path = "./output") -> Path:
    """Create an empty run directory, using a unique suffix if the name is taken."""
    name = _validate_basename(experiment_name, "Experiment name")
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    run_dir = root / name
    try:
        run_dir.mkdir()
    except FileExistsError:
        return root / Path(mkdtemp(prefix=f"{name}-", dir=root)).name
    return run_dir


class OutputManager:
    """
    Manages unified output directory structure for all experiment artifacts.

    All outputs go into subdirectories of a single top-level output directory:

    output_root/
    ├── experiment_name/
    │   ├── config/              # Configuration files
    │   ├── logs/                # Metric logs and summaries
    │   ├── checkpoints/         # Agent state checkpoints
    │   ├── visualizations/      # Static plots and figures
    │   ├── animations/          # GIF/video animations
    │   ├── data/                # Raw data and episode records
    │   └── metadata/            # Experiment metadata
    """

    @classmethod
    def new_run(
        cls, experiment_name: str, *, output_root: str | Path = "./output"
    ) -> "OutputManager":
        """Create a fresh run with the standard artifact subdirectories."""
        run_dir = reserve_run_directory(experiment_name, output_root=output_root)
        return cls(output_root=run_dir.parent, experiment_name=run_dir.name)

    def __init__(
        self,
        output_root: str | Path = "./output",
        experiment_name: Optional[str] = None,
        *,
        exist_ok: bool = True,
    ):
        """
        Initialize unified output manager.

        Args:
            output_root: Root directory for all outputs.
            experiment_name: Single directory name (auto-generated if None).
            exist_ok: Allow reuse of a named experiment directory. A generated
                name is always reserved exclusively.
        """
        self.output_root = Path(output_root)
        if experiment_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            experiment_name = f"exp_{timestamp}_{uuid4().hex}"
            exist_ok = False

        self.experiment_name = _validate_basename(experiment_name, "Experiment name")
        self.experiment_dir = self.output_root / self.experiment_name
        if exist_ok:
            _reject_symlink(self.experiment_dir)
        self.experiment_dir.mkdir(parents=True, exist_ok=exist_ok)

        # Define subdirectory structure
        self.config_dir = self.experiment_dir / "config"
        self.logs_dir = self.experiment_dir / "logs"
        self.checkpoints_dir = self.experiment_dir / "checkpoints"
        self.visualizations_dir = self.experiment_dir / "visualizations"
        self.animations_dir = self.experiment_dir / "animations"
        self.data_dir = self.experiment_dir / "data"
        self.metadata_dir = self.experiment_dir / "metadata"

        self._directories = {
            "config": self.config_dir,
            "logs": self.logs_dir,
            "checkpoints": self.checkpoints_dir,
            "visualizations": self.visualizations_dir,
            "animations": self.animations_dir,
            "data": self.data_dir,
            "metadata": self.metadata_dir,
        }
        for directory in self._directories.values():
            _reject_symlink(directory)
            directory.mkdir(exist_ok=True)

    def get_path(self, category: str, filename: str) -> Path:
        """
        Get full path for a file in a specific category.

        Args:
            category: One of 'config', 'logs', 'checkpoints', 'visualizations',
                     'animations', 'data', 'metadata'.
            filename: Single filename, not a path.

        Returns:
            Full path to the file.
        """
        directory = self._directories.get(category)
        if directory is None:
            raise ValueError(
                f"Unknown category '{category}'. " f"Must be one of {list(self._directories)}"
            )

        path = directory / _validate_basename(filename, "Output filename")
        for component in (self.experiment_dir, directory, path):
            _reject_symlink(component)
        return path

    def get_experiment_summary(self) -> dict:
        """
        Get summary of experiment directory structure.

        Returns:
            Dictionary with directory information.
        """
        summary = {
            "experiment_name": self.experiment_name,
            "output_root": str(self.output_root),
            "experiment_dir": str(self.experiment_dir),
            "subdirectories": {
                name: str(directory) for name, directory in self._directories.items()
            },
        }
        return summary

    def print_structure(self):
        """Print directory structure to console."""
        print(f"\n{'='*70}")
        print(f"Experiment Output Structure: {self.experiment_name}")
        print(f"{'='*70}")
        print(f"Root: {self.experiment_dir}")
        print("  ├── config/           # Configuration files")
        print("  ├── logs/             # Metric logs and summaries")
        print("  ├── checkpoints/      # Agent state checkpoints")
        print("  ├── visualizations/   # Static plots")
        print("  ├── animations/       # GIF/video files")
        print("  ├── data/             # Raw episode data")
        print("  └── metadata/         # Experiment metadata")
        print(f"{'='*70}\n")

    @staticmethod
    def list_experiments(output_root: str = "./output") -> list:
        """
        List all experiments in output root.

        Args:
            output_root: Root directory to scan.

        Returns:
            List of experiment directory names.
        """
        root = Path(output_root)
        if not root.exists():
            return []

        return [d.name for d in root.iterdir() if d.is_dir()]
