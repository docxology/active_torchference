from pathlib import Path

import matplotlib.pyplot as plt
import pytest
import torch
from matplotlib.animation import FuncAnimation
from PIL import Image, ImageChops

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

    if method in TRAJECTORY_METHODS:
        _assert_trajectory_limits(animation, [(0.0, 0.0), goal.tolist()])


def _assert_trajectory_limits(animation, points):
    ax = animation._fig.axes[0]
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    for x, y in points:
        assert x_min < x < x_max
        assert y_min < y < y_max
    assert ax.get_aspect() == 1.0


@pytest.mark.parametrize("method", TRAJECTORY_METHODS)
def test_single_observation_has_padding_without_goal(method):
    history = {"observations": [[2.0, -3.0]], "vfe": [0.4], "efe": [0.1]}
    figures = plt.get_fignums()

    animation = getattr(Animator(), method)(history)

    _assert_trajectory_limits(animation, [(2.0, -3.0)])
    assert plt.get_fignums() == figures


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
