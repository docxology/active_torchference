"""Animation tools for Active Inference experiments."""

from contextlib import contextmanager
from numbers import Integral
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from active_torchference.orchestrators._plot_data import _as_numpy
from active_torchference.orchestrators.visualizer import _candidate_series
from active_torchference.output_manager import _reject_symlink, _validate_basename


def _history_array(history, key, *, components=None, frames=None, required=False):
    values = history.get(key, ())
    count = len(values)
    if not count and not required:
        return None
    if frames is not None and count != frames:
        raise ValueError(f"{key} must contain one entry per observation ({frames})")

    data = (
        _as_numpy(values)
        if isinstance(values, (np.ndarray, torch.Tensor))
        else np.stack([_as_numpy(value) for value in values])
    )
    if components is None:
        if data.size != count:
            raise ValueError(f"{key} must contain scalar values")
        return data.reshape(count)
    if data.ndim != 2 or data.shape[1] < components:
        raise ValueError(f"{key} must contain vectors with at least {components} components")
    return data


def _candidate_points(history, frames):
    candidates = _candidate_series(history)
    if candidates is None:
        return None
    if len(candidates) != frames:
        raise ValueError(f"efe_per_policy must contain one entry per observation ({frames})")

    # Store only observed scores. Candidate indices belong to individual steps,
    # not to policies that can be traced across the episode.
    ends = np.cumsum([min(row.size, 10) for row in candidates])
    points = np.empty((ends[-1], 2))
    start = 0
    for step, (row, end) in enumerate(zip(candidates, ends)):
        points[start:end, 0] = step
        points[start:end, 1] = row[: end - start]
        start = end
    return points, ends


def _trajectory_data(history, goal):
    observations = _history_array(history, "observations", components=2)
    if observations is None:
        return None, None
    if goal is not None:
        goal = _as_numpy(goal)
        if goal.ndim != 1 or len(goal) < 2:
            raise ValueError("goal must be a vector with at least 2 components")
        goal = goal[:2]
    return observations[:, :2], goal


def _padded_limits(low, high):
    span = np.max(high - low)
    if span == 0:
        span = max(1.0, np.max(np.abs(low)))
    padding = 0.1 * span
    return low - padding, high + padding


def _series_limits(ax, frames, *series):
    low = min(float(values.min()) for values in series)
    high = max(float(values.max()) for values in series)
    ax.set(xlim=(0, frames), ylim=_padded_limits(low, high))
    ax.grid(True, alpha=0.3)


def _trajectory_axes(ax, observations, goal):
    low = observations.min(axis=0).astype(float)
    high = observations.max(axis=0).astype(float)
    if goal is not None:
        low = np.minimum(low, goal)
        high = np.maximum(high, goal)
        ax.scatter(*goal, c="red", s=200, marker="*", label="Supplied goal", zorder=5)
    lower, upper = _padded_limits(low, high)
    ax.set(
        xlim=(lower[0], upper[0]),
        ylim=(lower[1], upper[1]),
        xlabel="Observation dimension 0",
        ylabel="Observation dimension 1",
    )
    ax.set_aspect("equal", adjustable="box")
    (line,) = ax.plot([], [], "b-", linewidth=2, alpha=0.6, label="Observation history")
    (current,) = ax.plot([], [], "go", markersize=10, label="Current observation")
    ax.legend()
    ax.grid(True, alpha=0.3)
    return line, current


def _update_trajectory(line, current, observations, frame):
    line.set_data(*observations[: frame + 1].T)
    current.set_data(*observations[frame : frame + 1].T)


@contextmanager
def _animation_figure(figsize, *, for_export):
    if not for_export:
        # Initialize on an unmanaged canvas: an interactive draw starts a timer,
        # and closing a window does not stop it on every backend (e.g. WebAgg).
        fig = Figure(figsize=figsize)
        FigureCanvasAgg(fig)
        yield fig
        return

    fig = plt.figure(figsize=figsize)
    try:
        yield fig
    finally:
        plt.close(fig)


class _GifWriter(PillowWriter):
    @contextmanager
    def saving(self, *args, **kwargs):
        self._render_complete = False
        with super().saving(*args, **kwargs):
            yield self
            self._render_complete = True

    def finish(self):
        # Matplotlib calls finish even after a render error. Do not encode
        # partial frames or mask the render error by trying to encode none.
        if self._render_complete:
            super().finish()


def _animate(fig, update, frames, fps, path):
    animation = FuncAnimation(
        fig,
        update,
        frames=frames,
        interval=1000 / fps,
        cache_frame_data=False,
    )
    if path is not None:
        animation.save(path, writer=_GifWriter(fps=fps))
    else:
        # Initialize the returned animation even without an export.
        fig.canvas.draw()
    return animation


class Animator:
    """Create trajectory, belief, and multi-panel GIFs via OutputManager."""

    def __init__(self, output_manager=None, save_dir: Optional[str] = None):
        """Use an OutputManager, a legacy save directory, or no output directory."""
        self._output_manager = output_manager
        if output_manager is not None:
            self.save_dir = output_manager.animations_dir
        elif save_dir is not None:
            self.save_dir = Path(save_dir)
            self.save_dir.mkdir(parents=True, exist_ok=True)
        else:
            self.save_dir = None

    def _export_path(self, fps, filename):
        if isinstance(fps, bool) or not isinstance(fps, Integral) or fps <= 0:
            raise ValueError("fps must be a positive integer")
        name = _validate_basename(filename, "Animation filename")
        if Path(name).suffix.lower() != ".gif":
            raise ValueError("Animation filename must end in .gif")
        if self._output_manager is not None:
            return self._output_manager.get_path("animations", name)
        if self.save_dir is not None:
            path = self.save_dir / name
            _reject_symlink(path)
            return path
        return None

    def animate_trajectory_2d(
        self,
        history: Dict[str, List],
        goal: Optional[torch.Tensor] = None,
        fps: int = 10,
        filename: str = "trajectory_animation.gif",
    ):
        """Animate the first two observation coordinates, or return None if empty."""
        path = self._export_path(fps, filename)
        observations, goal = _trajectory_data(history, goal)
        if observations is None:
            return None

        frames = len(observations)
        with _animation_figure((6, 6), for_export=path is not None) as fig:
            ax = fig.subplots()
            line, current = _trajectory_axes(ax, observations, goal)
            title = ax.set_title("Observation Trajectory", fontweight="bold")

            def update(frame):
                _update_trajectory(line, current, observations, frame)
                title.set_text(f"Observation Trajectory (Step {frame + 1}/{frames})")

            return _animate(fig, update, frames, fps, path)

    def animate_beliefs(
        self,
        history: Dict[str, List],
        fps: int = 10,
        filename: str = "beliefs_animation.gif",
    ):
        """Animate up to four belief coordinates, or return None if empty."""
        path = self._export_path(fps, filename)
        beliefs = _history_array(history, "beliefs", components=1)
        if beliefs is None:
            return None

        frames = len(beliefs)
        num_plots = min(beliefs.shape[1], 4)
        with _animation_figure((7, 2 * num_plots), for_export=path is not None) as fig:
            axes = fig.subplots(num_plots, 1, squeeze=False)[:, 0]
            lines = []
            for i, ax in enumerate(axes):
                (line,) = ax.plot([], [], linewidth=2, marker=".")
                lines.append(line)
                _series_limits(ax, frames, beliefs[:, i])
                ax.set_ylabel(f"Belief Dim {i}")
            axes[-1].set_xlabel("Timestep")
            title = fig.suptitle("Belief States Evolution", fontweight="bold")
            fig.tight_layout()

            def update(frame):
                steps = range(frame + 1)
                for i, line in enumerate(lines):
                    line.set_data(steps, beliefs[: frame + 1, i])
                title.set_text(f"Belief States Evolution (Step {frame + 1}/{frames})")

            return _animate(fig, update, frames, fps, path)

    def animate_comprehensive(
        self,
        history: Dict[str, List],
        goal: Optional[torch.Tensor] = None,
        fps: int = 10,
        filename: str = "comprehensive_animation.gif",
    ):
        """Animate observations, free energy, and any recorded beliefs together."""
        path = self._export_path(fps, filename)
        observations, goal = _trajectory_data(history, goal)
        if observations is None:
            return None

        frames = len(observations)
        vfe = _history_array(history, "vfe", frames=frames, required=True)
        efe = _history_array(history, "efe", frames=frames, required=True)
        candidates = _candidate_points(history, frames)
        beliefs = _history_array(history, "beliefs", components=1, frames=frames)

        with _animation_figure((10, 6), for_export=path is not None) as fig:
            (trajectory_ax, vfe_ax), (efe_ax, belief_ax) = fig.subplots(2, 2)
            trajectory, current = _trajectory_axes(trajectory_ax, observations, goal)
            trajectory_ax.set_title("Observation Trajectory", fontweight="bold")

            (vfe_line,) = vfe_ax.plot([], [], "b-", linewidth=2, marker=".")
            _series_limits(vfe_ax, frames, vfe)
            vfe_ax.set_title("Variational Free Energy", fontweight="bold")
            series = [(vfe_line, vfe)]

            if candidates is not None:
                points, ends = candidates
                dots = efe_ax.scatter([], [], s=16, alpha=0.6, label="Candidate scores")
                _series_limits(efe_ax, frames, points[:, 1], efe)
                efe_ax.set_title("Candidate Expected Free Energy", fontweight="bold")
            else:
                _series_limits(efe_ax, frames, efe)
                efe_ax.set_title("Mean Candidate Expected Free Energy", fontweight="bold")
            (efe_line,) = efe_ax.plot([], [], "r-", linewidth=2, marker=".", label="Candidate mean")
            if candidates is not None:
                efe_ax.legend(fontsize=8)
            series.append((efe_line, efe))

            belief_ax.set_title("Belief States", fontweight="bold")
            if beliefs is not None:
                displayed = beliefs[:, :3]
                for i, values in enumerate(displayed.T):
                    (line,) = belief_ax.plot([], [], linewidth=2, marker=".", label=f"Dim {i}")
                    series.append((line, values))
                _series_limits(belief_ax, frames, displayed)
                belief_ax.legend()
            for ax in (vfe_ax, efe_ax, belief_ax):
                ax.set_xlabel("Timestep")
            title = fig.suptitle("Active Inference Episode", fontweight="bold")
            fig.tight_layout()

            def update(frame):
                _update_trajectory(trajectory, current, observations, frame)
                if candidates is not None:
                    dots.set_offsets(points[: ends[frame]])
                steps = range(frame + 1)
                for line, values in series:
                    line.set_data(steps, values[: frame + 1])
                title.set_text(f"Active Inference Episode (Step {frame + 1}/{frames})")

            return _animate(fig, update, frames, fps, path)
