import gc
import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from matplotlib import font_manager
from matplotlib.animation import FuncAnimation
from PIL import Image, ImageChops

from active_torchference.agent import ActiveInferenceAgent
from active_torchference.config import Config
from active_torchference.environment import ContinuousEnvironment
from active_torchference.orchestrators.animator import Animator
from active_torchference.output_manager import OutputManager

EXPORTS = (
    ("animate_trajectory_2d", "trajectory_animation.gif"),
    ("animate_beliefs", "beliefs_animation.gif"),
    ("animate_comprehensive", "comprehensive_animation.gif"),
)
TRAJECTORY_METHODS = ("animate_trajectory_2d", "animate_comprehensive")


@pytest.fixture
def stationary_history():
    return {
        "observations": [torch.zeros(2, dtype=torch.bfloat16, requires_grad=True), [0.0, 0.0]],
        "beliefs": [torch.tensor([0.1], dtype=torch.bfloat16, requires_grad=True), [0.9]],
        "vfe": [torch.tensor(1.0, dtype=torch.bfloat16), 0.4],
        "efe": [0.0, 0.2],
        "efe_per_policy": [torch.tensor([-0.5, 0.5], dtype=torch.bfloat16), [0.1, 0.3]],
    }


@pytest.mark.parametrize(("method", "filename"), EXPORTS)
def test_real_gif_exports_from_bfloat16_history(tmp_path, stationary_history, method, filename):
    output = OutputManager(output_root=tmp_path, experiment_name="animation-run")
    animator = Animator(output_manager=output)
    goal = torch.tensor([8.0, -5.0], dtype=torch.bfloat16, requires_grad=True)
    kwargs = {"goal": goal} if method in TRAJECTORY_METHODS else {}
    figures = plt.get_fignums()

    animation = getattr(animator, method)(stationary_history, fps=5, **kwargs)

    assert isinstance(animation, FuncAnimation)
    assert plt.get_fignums() == figures
    with Image.open(output.get_path("animations", filename)) as gif:
        assert gif.format == "GIF"
        assert gif.n_frames == 2
        assert gif.info["duration"] == 200
        first = gif.convert("RGB")
        gif.seek(1)
        assert ImageChops.difference(first, gif.convert("RGB")).getbbox() is not None

    axes = animation._fig.axes
    if method in TRAJECTORY_METHODS:
        _assert_trajectory_limits(animation, [(0.0, 0.0), goal.tolist()])
        _assert_trajectory_legend_fits(animation)
        axes = axes[1:]
    for ax in axes:
        _assert_short_series_margins(ax, 2)


def _assert_trajectory_limits(animation, points):
    ax = animation._fig.axes[0]
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    for x, y in points:
        assert x_min < x < x_max
        assert y_min < y < y_max
    assert ax.get_aspect() == 1.0


def _assert_trajectory_legend_fits(animation):
    fig = animation._fig
    legend = fig.axes[0].get_legend().get_window_extent()
    assert fig.bbox.contains(legend.x0, legend.y0)
    assert fig.bbox.contains(legend.x1, legend.y1)
    for ax in fig.axes:
        assert not legend.overlaps(ax.get_tightbbox(bbox_extra_artists=[]))


def _assert_short_series_margins(ax, frames):
    left, right = ax.get_xlim()
    assert -1 < left < 0
    assert frames - 1 < right < frames
    assert -left == pytest.approx(right - (frames - 1))


@pytest.mark.parametrize("method", TRAJECTORY_METHODS)
def test_short_narrow_trajectory_legend_leaves_axes_and_labels_visible(tmp_path, method):
    observations = [[0.0, 0.0], [0.1, 0.2]]
    history = {"observations": observations, "vfe": [0.4, 0.3], "efe": [0.1, 0.2]}

    animation = getattr(Animator(save_dir=tmp_path), method)(history, filename="narrow.gif")

    with Image.open(tmp_path / "narrow.gif") as gif:
        assert gif.n_frames == 2
    _assert_trajectory_limits(animation, observations)
    _assert_trajectory_legend_fits(animation)


@pytest.mark.parametrize("method", TRAJECTORY_METHODS)
def test_gif_trajectory_represents_noisy_observations(tmp_path, method):
    env = ContinuousEnvironment(Config(obs_dim=3, device="cpu"), noise_std=0.5)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        env.reset()
        steps = [env.step(torch.zeros(3)) for _ in range(2)]
    observations = torch.stack([observation for observation, _ in steps])
    assert all(not torch.equal(observation[:2], info["state"][:2]) for observation, info in steps)
    history = {"observations": observations, "vfe": [0.4, 0.3], "efe": [0.1, 0.2]}

    animation = getattr(Animator(save_dir=tmp_path), method)(
        history, goal=env.get_preferred_observation()
    )

    ax = animation._fig.axes[0]
    assert (ax.get_xlabel(), ax.get_ylabel()) == (
        "Observation dimension 0",
        "Observation dimension 1",
    )
    assert ax.get_title().startswith("Observation Trajectory")
    assert {text.get_text() for text in ax.get_legend().get_texts()} == {
        "Observation history",
        "Current observation",
        "Supplied goal",
    }
    lines = {line.get_label(): line for line in ax.lines}
    trail = lines["Observation history"]
    current = lines["Current observation"]
    np.testing.assert_array_equal(np.column_stack(trail.get_data()), observations[:, :2].numpy())
    np.testing.assert_array_equal(
        np.column_stack(current.get_data()), observations[-1:, :2].numpy()
    )


@pytest.mark.parametrize("method", TRAJECTORY_METHODS)
def test_single_observation_has_padding_without_goal(method, recwarn):
    history = {"observations": [[2.0, -3.0]], "vfe": [0.4], "efe": [0.1]}
    figures = plt.get_fignums()

    animation = getattr(Animator(), method)(history)

    _assert_trajectory_limits(animation, [(2.0, -3.0)])
    assert plt.get_fignums() == figures
    del animation
    gc.collect()
    assert not any("Animation was deleted without rendering" in str(w.message) for w in recwarn)


def test_unsaved_beliefs_do_not_schedule_webagg_timer_and_can_be_saved(tmp_path):
    # The core is a real WebAgg backend with asyncio timers, but no Tornado server.
    # Isolate pyplot's backend selection and the event loop from the rest of pytest.
    # Give the child a private config directory but reuse this interpreter's font
    # inventory. A cold macOS system_profiler call can exceed the entire timeout
    # before WebAgg starts. The animation and asyncio checks still run in full.
    cache_file = tmp_path / f"fontlist-v{font_manager.FontManager.__version__}.json"
    font_manager.json_dump(font_manager.fontManager, cache_file)
    script = dedent("""
        import asyncio
        import sys

        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_webagg_core import FigureCanvasWebAggCore
        from PIL import Image

        from active_torchference.orchestrators.animator import Animator

        async def main():
            with plt.ioff():
                figure = plt.figure()
                try:
                    assert isinstance(figure.canvas, FigureCanvasWebAggCore)
                    figures = plt.get_fignums()
                    tasks = asyncio.all_tasks()

                    animation = Animator().animate_beliefs({"beliefs": [[0.25], [0.75]]})

                    # Let the event loop settle any timer cancellation before checking.
                    await asyncio.sleep(0)
                    assert asyncio.all_tasks() == tasks, "animation left a WebAgg timer pending"
                    assert plt.get_fignums() == figures
                    line = animation._fig.axes[0].lines[0]
                    assert list(line.get_ydata()) == [0.25]

                    animation.save(sys.argv[1], writer="pillow")
                    with Image.open(sys.argv[1]) as gif:
                        assert gif.format == "GIF"
                        assert gif.n_frames == 2
                    assert list(line.get_ydata()) == [0.25, 0.75]
                    assert plt.get_fignums() == figures
                finally:
                    plt.close(figure)

        asyncio.run(main())
        """)
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "later.gif")],
        cwd=Path(__file__).resolve().parents[1],
        env={
            **os.environ,
            "MPLBACKEND": "module://matplotlib.backends.backend_webagg_core",
            "MPLCONFIGDIR": str(tmp_path),
        },
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(("method", "_filename"), EXPORTS)
def test_empty_history_skips_animation(tmp_path, method, _filename):
    animator = Animator(save_dir=tmp_path)
    figures = plt.get_fignums()

    assert getattr(animator, method)({"observations": [], "beliefs": []}) is None
    assert list(tmp_path.iterdir()) == []
    assert plt.get_fignums() == figures


@pytest.mark.parametrize("method", TRAJECTORY_METHODS)
@pytest.mark.parametrize("observations", [[0.0], [[0.0]], [[0.0, 1.0], [2.0]]])
def test_incomplete_observation_coordinates_are_rejected(method, observations):
    figures = plt.get_fignums()
    with pytest.raises(ValueError):
        getattr(Animator(), method)({"observations": observations})
    assert plt.get_fignums() == figures


def test_comprehensive_gif_keeps_only_recorded_candidates_and_the_full_mean(tmp_path):
    config = Config(
        hidden_dim=1,
        obs_dim=2,
        action_dim=1,
        horizon=2,
        num_rollouts=2,
        num_belief_iterations=1,
        num_policy_iterations=1,
        device="cpu",
    )
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(23)
        agent = ActiveInferenceAgent(config)
        goal = torch.tensor([2.0, -3.0])
        for rollouts, observation in [(2, [0.2, -0.1]), (4, [-0.15, 0.3]), (12, [0.1, 0.4])]:
            config.num_rollouts = rollouts
            agent.step(torch.tensor(observation), goal, deterministic=True)
    history = agent.get_history()
    rows = history["efe_per_policy"]
    assert [len(row) for row in rows] == [2, 4, 12]

    animation = Animator(save_dir=tmp_path).animate_comprehensive(history, goal=goal)

    with Image.open(tmp_path / "comprehensive_animation.gif") as gif:
        assert gif.format == "GIF"
        assert gif.n_frames == 3
        previous = gif.convert("RGB")
        for frame in range(1, gif.n_frames):
            gif.seek(frame)
            current = gif.convert("RGB")
            assert ImageChops.difference(previous, current).getbbox() is not None
            previous = current

    efe_ax = next(ax for ax in animation._fig.axes if "Expected Free Energy" in ax.get_title())
    candidates = next(
        artist for artist in efe_ax.collections if artist.get_label() == "Candidate scores"
    )
    expected = [(step, score.item()) for step, row in enumerate(rows) for score in row]
    np.testing.assert_array_equal(candidates.get_offsets(), expected)
    lower, upper = efe_ax.get_ylim()
    assert lower < min(score for _, score in expected)
    assert upper > max(score for _, score in expected)
    mean = next(line for line in efe_ax.lines if line.get_label() == "Candidate mean")
    np.testing.assert_array_equal(mean.get_xdata(), range(3))
    np.testing.assert_array_equal(mean.get_ydata(), torch.stack(history["efe"]).numpy())
    for ax in animation._fig.axes[1:]:
        _assert_short_series_margins(ax, 3)


def test_comprehensive_gif_plots_large_python_integer_mean(tmp_path):
    history = {"observations": [[0, 0]], "vfe": [1], "efe": [10**20]}

    animation = Animator(save_dir=tmp_path).animate_comprehensive(history)

    efe_ax = next(ax for ax in animation._fig.axes if "Expected Free Energy" in ax.get_title())
    mean = next(line for line in efe_ax.lines if line.get_label() == "Candidate mean")
    np.testing.assert_array_equal(mean.get_xdata(), [0])
    np.testing.assert_array_equal(mean.get_ydata(orig=False), [1e20])
    lower, upper = efe_ax.get_ylim()
    assert np.isfinite([lower, upper]).all()
    assert lower < 1e20 < upper
    assert efe_ax.get_ylabel() == ""
    _assert_short_series_margins(efe_ax, 1)

    with Image.open(tmp_path / "comprehensive_animation.gif") as gif:
        assert gif.format == "GIF"
        assert gif.n_frames == 1
        assert any(low < high for low, high in gif.convert("RGB").getextrema())


_LONGDOUBLE_SCORE = np.ldexp(np.longdouble(1), np.finfo(np.longdouble).maxexp - 2)


@pytest.mark.parametrize(
    ("rows", "full_means", "row_dtype", "mean_dtype"),
    [
        ([[0.0, 0.0], [0.0] * 10 + [-1e308, 1e308]], [0.0, 0.0], np.float64, np.float32),
        ([[1.7e308], [1.7e308]], [1.7e308, 1.7e308], np.float64, np.float64),
        (
            [[0.0, 0.0], [0.0] * 10 + [-_LONGDOUBLE_SCORE, _LONGDOUBLE_SCORE]],
            [0.0, 0.0],
            np.longdouble,
            np.float32,
        ),
    ],
    ids=["opposite-extrema", "stationary-extremum", "native-longdouble-extrema"],
)
def test_comprehensive_gif_scales_extreme_candidate_scores(
    tmp_path, rows, full_means, row_dtype, mean_dtype
):
    history = {
        "observations": [[0.0, 0.0], [0.2, -0.1]],
        "vfe": [1.0, 0.5],
        "efe": np.array(full_means, dtype=mean_dtype),
        "efe_per_policy": [np.array(row, dtype=row_dtype) for row in rows],
    }

    animation = Animator(save_dir=tmp_path).animate_comprehensive(history)

    with Image.open(tmp_path / "comprehensive_animation.gif") as gif:
        assert gif.format == "GIF"
        assert gif.n_frames == 2
        first = gif.convert("RGB")
        gif.seek(1)
        assert ImageChops.difference(first, gif.convert("RGB")).getbbox() is not None

    efe_ax = next(ax for ax in animation._fig.axes if "Expected Free Energy" in ax.get_title())
    candidates = next(
        artist for artist in efe_ax.collections if artist.get_label() == "Candidate scores"
    )
    mean = next(line for line in efe_ax.lines if line.get_label() == "Candidate mean")
    label = efe_ax.get_ylabel()
    assert label.startswith("Score (× ") and label.endswith(")")
    scale = np.longdouble(label.removeprefix("Score (× ").removesuffix(")"))
    assert np.isfinite(scale) and scale > 1.0

    offsets = candidates.get_offsets()
    assert offsets.shape == (sum(map(len, rows)), 2)
    assert np.isfinite(offsets).all()
    assert np.isfinite(mean.get_ydata()).all()
    assert np.isfinite(efe_ax.get_yticks()).all()
    lower, upper = efe_ax.get_ylim()
    assert np.isfinite([lower, upper]).all()
    assert lower < offsets[:, 1].min() <= offsets[:, 1].max() < upper
    np.testing.assert_array_equal(offsets[:, 0], np.repeat(np.arange(2), list(map(len, rows))))
    expected_scores = np.concatenate(rows).astype(np.longdouble) / scale
    np.testing.assert_allclose(offsets[:, 1], expected_scores, rtol=1e-15, atol=0)
    np.testing.assert_array_equal(mean.get_xdata(), [0, 1])
    expected_means = np.asarray(full_means, dtype=np.longdouble) / scale
    np.testing.assert_allclose(mean.get_ydata(), expected_means, rtol=1e-15, atol=0)
    np.testing.assert_array_equal(history["efe"], full_means)
    for values, row in zip(history["efe_per_policy"], rows):
        np.testing.assert_array_equal(values, row)


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ([], "must be a nonempty candidate vector"),
        ([[0.2]], "must be a nonempty candidate vector"),
        ([0.2] * 10 + [float("nan")], "must contain finite real scores"),
    ],
)
def test_comprehensive_rejects_invalid_candidate_rows(stationary_history, row, message):
    stationary_history["efe_per_policy"][1] = row
    with pytest.raises(ValueError, match=rf"efe_per_policy at step 1 {message}"):
        Animator().animate_comprehensive(stationary_history)


@pytest.mark.parametrize("key", ["vfe", "efe", "efe_per_policy", "beliefs"])
def test_comprehensive_rejects_misaligned_history(stationary_history, key):
    stationary_history[key].pop()
    with pytest.raises(ValueError, match=rf"{key} must contain one entry per observation"):
        Animator().animate_comprehensive(stationary_history)


@pytest.mark.parametrize(("method", "_filename"), EXPORTS)
@pytest.mark.parametrize("fps", [0, -1, True, 1.5, float("inf"), float("nan")])
def test_invalid_fps_is_rejected(stationary_history, method, _filename, fps):
    with pytest.raises(ValueError, match="fps must be a positive integer"):
        getattr(Animator(), method)(stationary_history, fps=fps)


@pytest.mark.parametrize(
    "filename",
    ["", "..", "../escape.gif", "plots/run.gif", "plots\\run.gif", "C:run.gif", "run.png"],
)
def test_unsafe_or_non_gif_filename_is_rejected(tmp_path, stationary_history, filename):
    animator = Animator(save_dir=tmp_path / "animations")
    with pytest.raises(ValueError, match="Animation filename"):
        animator.animate_trajectory_2d(stationary_history, filename=filename)
    assert list(animator.save_dir.iterdir()) == []


def test_symlink_destination_is_rejected(tmp_path, stationary_history):
    animator = Animator(save_dir=tmp_path / "animations")
    outside = tmp_path / "outside.gif"
    (animator.save_dir / "link.gif").symlink_to(outside)

    with pytest.raises(ValueError, match="symlinks"):
        animator.animate_beliefs(stationary_history, filename="link.gif")
    assert not outside.exists()


@pytest.mark.parametrize(("method", "filename"), EXPORTS)
def test_save_failure_propagates_and_closes_figure(tmp_path, stationary_history, method, filename):
    animator = Animator(save_dir=tmp_path)
    (tmp_path / filename).mkdir()
    figures = plt.get_fignums()

    with pytest.raises(OSError):
        getattr(animator, method)(stationary_history, filename=Path(filename))
    assert plt.get_fignums() == figures


def test_invalid_plot_limits_propagate_and_close_figure(tmp_path):
    animator = Animator(save_dir=tmp_path)
    figures = plt.get_fignums()

    with pytest.raises(ValueError, match="NaN or Inf"):
        animator.animate_trajectory_2d({"observations": [[float("nan"), 0.0]]})
    assert plt.get_fignums() == figures
    assert list(tmp_path.iterdir()) == []
