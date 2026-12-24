"""Software and host details saved alongside experiment evidence."""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _distribution_version
from pathlib import Path
from platform import (
    machine,
    platform,
    python_implementation,
    python_version,
)
from typing import Any

import numpy
import torch

from . import __version__
from ._artifacts import evidence_path, read_object

ENVIRONMENT_PATH = "metadata/environment.json"
_ENVIRONMENT_FIELDS = frozenset(
    {
        "active_torchference",
        "python_version",
        "python_implementation",
        "torch_version",
        "numpy_version",
        "platform",
        "machine",
        "device",
        "dtype",
    }
)


def _package_version() -> str:
    try:
        return _distribution_version("active-torchference")
    except PackageNotFoundError:
        return __version__


def runtime_environment(*, device: str, dtype: str) -> dict[str, str]:
    """Describe the interpreter, libraries, host and resolved tensor settings."""
    return {
        "active_torchference": _package_version(),
        "python_version": python_version(),
        "python_implementation": python_implementation(),
        "torch_version": torch.__version__,
        "numpy_version": numpy.__version__,
        "platform": platform(),
        "machine": machine(),
        "device": device,
        "dtype": dtype,
    }


def validate_environment_metadata(mapping: Any) -> dict[str, str]:
    """Require every recorded environment value to be a nonempty string."""
    if not isinstance(mapping, dict):
        raise ValueError("environment metadata must be a JSON object")
    if missing := _ENVIRONMENT_FIELDS - mapping.keys():
        raise ValueError(f"missing environment fields: {', '.join(sorted(missing))}")
    if unexpected := mapping.keys() - _ENVIRONMENT_FIELDS:
        names = ", ".join(sorted(map(str, unexpected)))
        raise ValueError(f"unexpected environment fields: {names}")
    for key in sorted(_ENVIRONMENT_FIELDS):
        value = mapping[key]
        if not isinstance(value, str) or not value:
            raise ValueError(f"environment field {key!r} must be a nonempty string")
    return mapping


def read_environment(source: Path) -> dict[str, str] | None:
    """Read optional software metadata, rejecting malformed records."""
    path = source / ENVIRONMENT_PATH
    try:
        recorded = read_object(evidence_path(source, path))
    except FileNotFoundError:
        return None
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    try:
        return validate_environment_metadata(recorded)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
