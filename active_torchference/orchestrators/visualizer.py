"""Visualization tools for Active Inference experiments."""

from base64 import b64encode
from contextlib import contextmanager
from html import escape
from io import BytesIO
from pathlib import Path
from statistics import fmean

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from active_torchference.orchestrators._plot_data import _as_numpy
from active_torchference.output_manager import _reject_symlink

_STEP_LABEL = "Interaction step (0-based)"
_INK = "#182b44"
_MUTED = "#425871"
_GRID = "#dbe5ef"
_BLUE = "#2251b5"
_TEAL = "#08786e"
_RED = "#ac3550"
_PURPLE = "#69459c"

_REPORT_CSS = """
    * { box-sizing: border-box; }
    body { margin: 0; background: #f1f5fa; color: #182b44;
        font: 1rem/1.55 system-ui, sans-serif; }
    main { max-width: 72rem; margin: auto; padding: clamp(1rem, 4vw, 3rem); }
    header { border-top: .35rem solid #08786e; padding-top: 1.15rem; }
    h1 { margin: 0; font-size: clamp(1.75rem, 5vw, 2.75rem);
        line-height: 1.15; overflow-wrap: anywhere; }
    h2 { margin: 0 0 .65rem; font-size: 1.3rem; line-height: 1.25; }
    p, figcaption, .metric-detail { color: #425871; }
    header p, figcaption { max-width: 72ch; }
    .metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 12rem), 1fr));
        gap: .8rem; margin: 0; }
    .metrics div, .panel { background: #fff; border: 1px solid #dbe5ef;
        border-radius: .75rem; padding: clamp(.9rem, 2.5vw, 1.5rem); }
    .metrics dd { margin: 0; font-size: 1.6rem; font-weight: 700; }
    .metric-detail { display: block; font-size: .875rem; font-weight: 400; }
    .panel { margin: 1.15rem 0 0; }
    figure { margin: 0; }
    .plot { overflow-x: auto; }
    .plot img { display: block; width: 100%; min-width: 30rem; height: auto; }
    figcaption { margin-top: .65rem; }
"""


def _series(history: dict[str, list], key: str) -> np.ndarray | None:
    values = history.get(key)
    if values is None or len(values) == 0:
        return None
    if isinstance(values, (torch.Tensor, np.ndarray)):
        return _as_numpy(values)
    return np.stack([_as_numpy(value) for value in values])


def _candidate_series(history: dict[str, list]) -> list[np.ndarray] | None:
    values = history.get("efe_per_policy")
    if values is None:
        return None
    scores = []
    for step, value in enumerate(values):
        row = _as_numpy(value)
        if row.ndim != 1 or row.size == 0:
            raise ValueError(f"efe_per_policy at step {step} must be a nonempty candidate vector")
        if row.dtype.kind not in "iuf" or not np.isfinite(row).all():
            raise ValueError(f"efe_per_policy at step {step} must contain finite real scores")
        scores.append(row)
    return scores or None


def _step_count(history: dict[str, list]) -> int:
    fields = (
        "observations",
        "actions",
        "beliefs",
        "vfe",
        "efe",
        "efe_per_policy",
        "efe_components",
    )
    return max(
        (len(values) for name in fields if (values := history.get(name)) is not None),
        default=0,
    )


def _component_means(history: dict[str, list]) -> np.ndarray | None:
    plans = history.get("efe_components")
    if not plans:
        return None
    return np.array(
        [
            [
                fmean(_as_numpy(terms[name]).mean(dtype=np.float64) for terms in plan)
                for name in ("epistemic", "pragmatic", "efe")
            ]
            for plan in plans
        ]
    )


def _style_axis(ax):
    ax.set_facecolor("#f7f9fc")
    ax.set_axisbelow(True)
    ax.tick_params(colors=_MUTED)
    ax.xaxis.label.set_color(_INK)
    ax.yaxis.label.set_color(_INK)
    for edge, spine in ax.spines.items():
        spine.set_visible(edge in ("left", "bottom"))
        spine.set_color(_GRID)
    ax.grid(True, color=_GRID, linewidth=0.75)


def _heading(ax, title):
    ax.set_title(title, loc="left", color=_INK, fontweight="bold")


def _steps(ax, count):
    ax.set_xlabel(_STEP_LABEL)
    if count == 1:
        ax.set_xlim(-0.5, 0.5)
        ax.set_xticks([0])
    else:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))


def _curve(ax, values, color, **kwargs):
    ax.plot(
        values,
        color=color,
        linewidth=2,
        marker="o" if len(values) == 1 else None,
        **kwargs,
    )


def _legend(ax, **kwargs):
    ax.legend(facecolor="white", edgecolor=_GRID, labelcolor=_INK, **kwargs)


def _missing(ax, message):
    ax.set_axis_off()
    ax.text(0.5, 0.5, message, transform=ax.transAxes, ha="center", va="center", color=_MUTED)


def _energy_panel(ax, values, *, planning=False):
    name, color = ("EFE", _PURPLE) if planning else ("VFE", _BLUE)
    _heading(ax, "Mean horizon-summed EFE" if planning else "Variational free energy (VFE)")
    if values is None:
        _missing(ax, f"No {name} recorded")
    else:
        _curve(ax, values, color)
        ax.set_ylabel("Weighted EFE" if planning else name)
        _steps(ax, len(values))


def _trajectory(ax, observations, goal):
    x, y = observations[:, 0], observations[:, 1]
    if len(x) == 1:
        ax.scatter(x, y, color=_BLUE, label="Only recorded observation", zorder=3)
    else:
        ax.plot(x, y, color=_BLUE, linewidth=2)
        ax.scatter(x[0], y[0], color=_TEAL, label="First recorded observation", zorder=3)
        ax.scatter(
            x[-1], y[-1], color=_BLUE, marker="s", label="Last recorded observation", zorder=3
        )
    if goal is not None:
        reference = _as_numpy(goal)
        ax.scatter(
            reference[0],
            reference[1],
            color=_RED,
            marker="*",
            s=115,
            label="Supplied goal",
            zorder=3,
        )
    ax.set_xlabel("Observation dimension 0")
    ax.set_ylabel("Observation dimension 1")
    ax.set_aspect("equal", adjustable="datalim")
    _legend(ax)


class Visualizer:
    """Plot Active Inference diagnostics and save artifacts via an OutputManager."""

    def __init__(self, output_manager=None, save_dir: str | None = None):
        """Use an OutputManager, or a legacy save directory if provided."""
        self._output_manager = output_manager
        self.save_dir = output_manager.visualizations_dir if output_manager is not None else None
        if output_manager is None and save_dir is not None:
            self.save_dir = Path(save_dir)
            self.save_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, filename):
        if self._output_manager is not None:
            return self._output_manager.get_path("visualizations", filename)
        path = self.save_dir / filename
        _reject_symlink(path)
        return path

    @contextmanager
    def _figure(self, filename, title, *, shape=(1, 1), size=(9, 5), sharex=False, image=None):
        path = self._path(filename) if self.save_dir is not None else None
        fig = plt.figure(figsize=size, layout="constrained", facecolor="white")
        keep = False
        try:
            axes = fig.subplots(*shape, squeeze=False, sharex=sharex)
            if title:
                fig.suptitle(title, fontsize=15, fontweight="bold", color=_INK)
            for ax in axes.flat:
                _style_axis(ax)
            yield fig, axes
            if image is not None:
                fig.savefig(image, format="png", dpi=150, facecolor="white", transparent=False)
                with path.open("wb") as artifact, image.getbuffer() as png:
                    artifact.write(png)
            elif path is not None:
                fig.savefig(path, dpi=150, facecolor="white", transparent=False)
            keep = image is None
        finally:
            # Public plots are caller-owned only after a successful draw and save.
            if not keep:
                plt.close(fig)

    def plot_free_energy(
        self, history: dict[str, list], title: str = "Free Energy Over Time"
    ) -> Figure:
        """Plot recorded VFE and mean horizon-summed EFE by interaction step."""
        return self._free_energy(_series(history, "vfe"), _series(history, "efe"), title)

    def _free_energy(self, vfe, efe, title, image=None):
        with self._figure("free_energy.png", title, shape=(2, 1), size=(9, 5.4), image=image) as (
            fig,
            axes,
        ):
            _energy_panel(axes[0, 0], vfe)
            _energy_panel(axes[1, 0], efe, planning=True)
        return fig

    def _vector_series(self, values, filename, title, label, color):
        dimensions = min(values.shape[1], 4)
        with self._figure(
            filename, title, shape=(dimensions, 1), size=(9, 1.8 * dimensions + 0.7), sharex=True
        ) as (fig, axes):
            for dim, ax in enumerate(axes[:, 0]):
                _curve(ax, values[:, dim], color)
                ax.set_ylabel(f"{label} {dim}")
            _steps(axes[-1, 0], len(values))
        return fig

    def plot_beliefs(
        self, history: dict[str, list], title: str = "Belief States Over Time"
    ) -> Figure | None:
        """Plot up to four recorded posterior means; return None if absent."""
        beliefs = _series(history, "beliefs")
        if beliefs is None:
            return None
        return self._vector_series(beliefs, "beliefs.png", title, "Belief mean", _BLUE)

    def plot_trajectory_2d(
        self,
        history: dict[str, list],
        goal: torch.Tensor | None = None,
        title: str = "Agent Trajectory",
    ) -> Figure | None:
        """Plot the first two observation dimensions, if recorded."""
        observations = _series(history, "observations")
        if observations is None or observations.shape[1] < 2:
            return None
        with self._figure("trajectory.png", title, size=(8, 6)) as (fig, axes):
            _trajectory(axes[0, 0], observations, goal)
        return fig

    def plot_actions(
        self, history: dict[str, list], title: str = "Actions Over Time"
    ) -> Figure | None:
        """Plot up to four components of recorded actions; return None if absent."""
        actions = _series(history, "actions")
        if actions is None:
            return None
        return self._vector_series(actions, "actions.png", title, "Action dimension", _TEAL)

    def plot_comprehensive_summary(
        self, history: dict[str, list], goal: torch.Tensor | None = None
    ) -> Figure:
        """Summarize the recorded series, including population statistics."""
        vfe = _series(history, "vfe")
        efe = _series(history, "efe")
        observations = _series(history, "observations")
        steps = _step_count(history)
        with self._figure("summary.png", None, shape=(3, 2), size=(12, 9)) as (fig, axes):
            _energy_panel(axes[0, 0], vfe)
            _energy_panel(axes[0, 1], efe, planning=True)

            ax = axes[1, 0]
            _heading(ax, "2D observations")
            if observations is None or observations.shape[1] < 2:
                _missing(ax, "No two-dimensional observations recorded")
            else:
                _trajectory(ax, observations, goal)

            for ax, key, title in (
                (axes[1, 1], "beliefs", "Belief means"),
                (axes[2, 0], "actions", "Recorded actions"),
            ):
                _heading(ax, title)
                values = _series(history, key)
                if values is None:
                    _missing(ax, f"No {key} recorded")
                    continue
                for dim in range(min(values.shape[1], 3)):
                    _curve(
                        ax, values[:, dim], (_BLUE, _TEAL, _PURPLE)[dim], label=f"Dimension {dim}"
                    )
                _steps(ax, len(values))
                _legend(ax)

            ax = axes[2, 1]
            ax.set_axis_off()
            _heading(ax, "Recorded statistics")
            text = [f"Interaction steps: {steps}"]
            for name, values in (("VFE", vfe), ("EFE", efe)):
                if values is None:
                    text.extend(("", f"{name}: not recorded"))
                else:
                    mean = values.mean(dtype=np.float64)
                    std = values.std(dtype=np.float64, ddof=0)
                    text.extend(
                        (
                            "",
                            f"{name} mean (n={len(values)}): {mean:.4f}",
                            f"{name} population SD: {std:.4f}",
                        )
                    )
            ax.text(0.02, 0.87, "\n".join(text), transform=ax.transAxes, va="top", color=_INK)
        return fig

    def plot_efe_per_action(
        self, history: dict[str, list], title: str = "EFE Per Action Sample"
    ) -> Figure | None:
        """Plot candidate scores; the minimum is diagnostic, not the executed action."""
        scores = _candidate_series(history)
        if scores is None:
            return None
        return self._candidate_scores(scores, title)

    def _candidate_scores(self, scores, title, image=None):
        count = len(scores)
        candidates = max(map(len, scores))
        steps = np.arange(count)
        if all(len(row) == candidates for row in scores):
            grid = np.stack(scores)
            best = grid.argmin(axis=1)
        else:
            # NaNs represent missing candidate slots in the heatmap, not recorded scores.
            grid = np.full((count, candidates), np.nan)
            best = np.empty(count, dtype=int)
            for step, row in enumerate(scores):
                grid[step, : len(row)] = row
                best[step] = row.argmin()
        minima = grid[steps, best]
        with self._figure(
            "efe_per_action.png", title, shape=(2, 1), size=(9, 6.2), sharex=True, image=image
        ) as (fig, axes):
            heat_ax, box_ax = axes[:, 0]
            heat_ax.grid(False)
            heatmap = heat_ax.imshow(
                grid.T,
                aspect="auto",
                cmap="viridis",
                interpolation="nearest",
                origin="lower",
            )
            heat_ax.scatter(
                steps,
                best,
                color="#ffd36a",
                edgecolor=_INK,
                linewidth=0.7,
                marker="*",
                s=90,
                label="Candidate minimum",
                zorder=3,
            )
            heat_ax.yaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
            if candidates == 1:
                heat_ax.set_yticks([0])
            heat_ax.set_ylabel("Candidate index within step")
            _heading(heat_ax, "Horizon-summed EFE (stars: candidate minima)")
            colorbar = fig.colorbar(heatmap, ax=heat_ax)
            colorbar.set_label("Weighted EFE", color=_INK)
            colorbar.ax.tick_params(colors=_MUTED)

            stride = max(1, (count + 49) // 50)
            box_ax.boxplot(
                scores if stride == 1 else scores[::stride],
                positions=range(0, count, stride),
                widths=0.62 * stride,
                manage_ticks=False,
                patch_artist=True,
                boxprops={"facecolor": "#dbe8fd", "edgecolor": _BLUE},
                medianprops={"color": _BLUE},
            )
            _curve(box_ax, minima, _RED, label="Candidate minimum (diagnostic only)", zorder=4)
            subtitle = "Candidate score distribution"
            if stride > 1:
                subtitle += f" (one box every {stride} steps)"
            _heading(box_ax, subtitle)
            box_ax.set_ylabel("Weighted EFE")
            _steps(box_ax, count)
            _legend(box_ax)
        return fig

    def plot_epistemic_pragmatic_balance(
        self, history: dict[str, list], title: str = "Epistemic vs Pragmatic Value"
    ) -> Figure | None:
        """Plot the signed terms and recorded weighted EFE, without a ratio."""
        means = _component_means(history)
        if means is None:
            return None
        return self._objective_components(means, title)

    def _objective_components(self, means, title, image=None):
        with self._figure(
            "epistemic_pragmatic_balance.png",
            title,
            shape=(3, 1),
            size=(9, 6.7),
            sharex=True,
            image=image,
        ) as (fig, axes):
            panels = (
                ("Epistemic term", "Unweighted", _BLUE),
                ("Pragmatic log-preference", "Unweighted", _TEAL),
                ("Recorded weighted expected free energy", "Weighted EFE", _PURPLE),
            )
            for ax, values, (heading, label, color) in zip(axes[:, 0], means.T, panels):
                _curve(ax, values, color)
                ax.axhline(0, color=_MUTED, linewidth=0.8, linestyle=":", zorder=1)
                _heading(ax, heading)
                ax.set_ylabel(label)
            _steps(axes[-1, 0], len(means))
            fig.supxlabel(
                "Each value averages across horizon positions and candidate rollouts.",
                color=_MUTED,
                fontsize=10,
            )
        return fig

    def plot_belief_with_uncertainty(
        self, history: dict[str, list], title: str = "Belief States with Uncertainty"
    ) -> Figure | None:
        """Plot posterior means with standard deviations when recorded."""
        beliefs = _series(history, "beliefs")
        if beliefs is None:
            return None
        return self._belief_uncertainty(beliefs, _series(history, "belief_stds"), title)

    def _belief_uncertainty(self, beliefs, stds, title, image=None):
        if stds is not None and stds.shape != beliefs.shape:
            raise ValueError("belief_stds must match beliefs in steps and dimensions")
        dimensions = min(beliefs.shape[1], 4)
        count = len(beliefs)
        steps = range(count)
        with self._figure(
            "beliefs_with_uncertainty.png",
            title,
            image=image,
            shape=(dimensions, 1),
            size=(9, 2.4 * dimensions + 0.8),
            sharex=True,
        ) as (fig, axes):
            if stds is None:
                _heading(axes[0, 0], "Posterior standard deviations not recorded")
            for dim, ax in enumerate(axes[:, 0]):
                mean = beliefs[:, dim]
                _curve(ax, mean, _BLUE, label="Posterior mean")
                if stds is not None:
                    std = stds[:, dim]
                    band = "±1 posterior SD"
                    if count == 1:
                        ax.errorbar(
                            steps, mean, yerr=std, fmt="none", color=_BLUE, capsize=4, label=band
                        )
                    else:
                        ax.fill_between(
                            steps, mean - std, mean + std, color=_BLUE, alpha=0.2, label=band
                        )
                    sd_axis = ax.twinx()
                    sd_axis.grid(False)
                    sd_axis.spines[["left", "bottom", "top"]].set_visible(False)
                    sd_axis.spines["right"].set_visible(True)
                    sd_axis.spines["right"].set_color(_RED)
                    _curve(sd_axis, std, _RED, linestyle="--")
                    sd_axis.set_ylabel("Posterior SD", color=_RED)
                    sd_axis.tick_params(axis="y", colors=_RED)
                ax.set_ylabel(f"Belief mean {dim}")
                _legend(ax)
            _steps(axes[-1, 0], count)
        return fig

    def show(self):
        """Display all plots (deprecated; use the saved plots or HTML report)."""
        print("Plots are saved when an output directory is configured. See generate_html_report().")

    def generate_html_report(
        self, history: dict[str, list], title: str = "Active Inference Analysis"
    ) -> str | None:
        """Save a standalone report and its PNGs, or return None without an output directory."""
        if self.save_dir is None:
            return None

        path = self._path("analysis_report.html")
        vfe = _series(history, "vfe")
        efe = _series(history, "efe")
        beliefs = _series(history, "beliefs")
        stds = _series(history, "belief_stds") if beliefs is not None else None
        scores = _candidate_series(history)
        components = _component_means(history)
        escaped_title = escape(title)
        parts = [f"""<!doctype html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>{escaped_title}</title>
    <style>{_REPORT_CSS}</style>
</head>
<body>
<main>
    <header>
        <h1>{escaped_title}</h1>
        <p>Step 0 is the first recorded interaction. Beliefs and planning scores are computed
        before the action at that index. Planning horizons are rolled up within each step.</p>
    </header>
    <section aria-labelledby="metrics-title">
        <h2 id="metrics-title">Recorded metrics</h2>
        <dl class="metrics">
"""]
        metrics = [
            ("Recorded steps", _step_count(history), "Longest interaction series in this history.")
        ]
        if scores is not None:
            fewest = min(map(len, scores))
            most = max(map(len, scores))
            if fewest == most:
                metrics.append(("Candidates per step", most, "Scored in the final planning batch."))
            else:
                metrics.append(
                    (
                        "Candidates per step",
                        f"{fewest}–{most}",
                        "Range across final planning batches; count varies by step.",
                    )
                )
        if vfe is not None:
            metrics.append(
                ("Mean VFE", f"{vfe.mean(dtype=np.float64):.4f}", f"Recorded steps: {len(vfe)}.")
            )
        if efe is not None:
            metrics.append(
                (
                    "Mean weighted EFE",
                    f"{efe.mean(dtype=np.float64):.4f}",
                    f"Candidate means of horizon sums (steps: {len(efe)}).",
                )
            )
        for label, value, detail in metrics:
            parts.append(
                f'<div><dt>{label}</dt><dd>{value}<span class="metric-detail">{detail}</span></dd></div>\n'
            )
        parts.append("        </dl>\n    </section>\n")

        charts = (
            (
                "Free energy by interaction step",
                "Plots of VFE and mean horizon-summed EFE.",
                "VFE is the recorded perception objective. EFE averages horizon-summed "
                "scores across candidates in the final planning iteration.",
                vfe is not None or efe is not None,
                lambda image: self._free_energy(vfe, efe, "Free Energy Over Time", image),
            ),
            (
                "Posterior beliefs",
                "Time series of posterior belief means by hidden dimension.",
                "Shows up to four hidden dimensions. "
                + (
                    "Intervals are ±1 posterior standard deviation, not across-step error bars."
                    if stds is not None
                    else "Posterior standard deviations were not recorded."
                ),
                beliefs is not None,
                lambda image: self._belief_uncertainty(
                    beliefs, stds, "Belief States with Uncertainty", image
                ),
            ),
            (
                "Candidate scores",
                "Heatmap and boxplots of weighted EFE, with candidate minima marked.",
                "Candidate indices are local to each step; blank heatmap cells indicate "
                "unscored candidate slots. The marked candidate minimum is a diagnostic, "
                "not the executed action.",
                scores is not None,
                lambda image: self._candidate_scores(scores, "EFE Per Action Sample", image),
            ),
            (
                "Expected free energy components",
                "Plots of the unweighted epistemic and pragmatic terms and weighted EFE.",
                "The epistemic term can be an information reward or negated state entropy, "
                "depending on the objective. Weighted EFE is the negative weighted sum of the "
                "epistemic and pragmatic terms. Each plotted value averages the recorded "
                "values over horizon positions and candidates.",
                components is not None,
                lambda image: self._objective_components(
                    components, "Epistemic vs Pragmatic Value", image
                ),
            ),
        )
        for heading, alt, caption, available, draw in charts:
            parts.append(f'    <section class="panel"><h2>{heading}</h2>\n')
            if available:
                with BytesIO() as image:
                    draw(image)
                    with image.getbuffer() as png:
                        encoded = b64encode(png).decode("ascii")
                parts.append(
                    f'        <figure><div class="plot" tabindex="0">'
                    f'<img src="data:image/png;base64,{encoded}" alt="{alt}"></div>'
                    f"<figcaption>{caption}</figcaption></figure>\n"
                )
            else:
                parts.append("        <p>Not recorded in this history.</p>\n")
            parts.append("    </section>\n")
        parts.append("</main>\n</body>\n</html>\n")

        with path.open("w", encoding="utf-8") as report:
            report.writelines(parts)
        return str(path)

    def close_all(self):
        """Close all figures."""
        plt.close("all")
