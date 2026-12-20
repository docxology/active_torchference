"""Orchestrators for running, visualizing, and logging Active Inference experiments."""

from __future__ import annotations

from typing import TYPE_CHECKING

from active_torchference.orchestrators.logger import Logger
from active_torchference.orchestrators.runner import ExperimentRunner
from active_torchference.output_manager import OutputManager

if TYPE_CHECKING:
    from active_torchference.orchestrators.animator import Animator
    from active_torchference.orchestrators.visualizer import Visualizer

__all__ = ["ExperimentRunner", "Visualizer", "Animator", "Logger", "OutputManager"]


def __getattr__(name: str) -> type[Animator] | type[Visualizer]:
    renderer: type[Animator] | type[Visualizer]
    if name == "Animator":
        from active_torchference.orchestrators.animator import Animator as _Animator

        renderer = _Animator
    elif name == "Visualizer":
        from active_torchference.orchestrators.visualizer import Visualizer as _Visualizer

        renderer = _Visualizer
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    globals()[name] = renderer
    return renderer


def __dir__() -> list[str]:
    return sorted(globals().keys() | __all__)
