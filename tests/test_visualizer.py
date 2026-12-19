from base64 import b64decode
from html import escape
from html.parser import HTMLParser
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from active_torchference.agent import ActiveInferenceAgent
from active_torchference.config import Config
from active_torchference.free_energy import ExpectedFreeEnergy
from active_torchference.orchestrators.visualizer import Visualizer
from active_torchference.output_manager import OutputManager


@pytest.fixture(scope="module")
def short_history():
    config = Config(
        hidden_dim=1,
        obs_dim=2,
        action_dim=1,
        horizon=2,
        num_rollouts=1,
        num_belief_iterations=1,
        num_policy_iterations=1,
        epistemic_weight=2.5,
        pragmatic_weight=0.75,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(19)
        agent = ActiveInferenceAgent(config)
        agent.step(torch.tensor([0.2, -0.1]), torch.tensor([2.0, -3.0]), deterministic=True)
    return config, agent.get_history()


@pytest.fixture(autouse=True)
def close_test_figures():
    existing = set(plt.get_fignums())
    yield
    for number in set(plt.get_fignums()) - existing:
        plt.close(number)


def assert_single_point(line, expected):
    np.testing.assert_array_equal(line.get_xdata(), [0])
    values = line.get_ydata()
    assert np.isfinite(values).all()
    np.testing.assert_allclose(values, [expected], rtol=1e-6)
    assert line.get_marker() not in (None, "None", "", " ")


def test_signed_objective_and_population_stats_for_one_step(short_history):
    config, history = short_history
    components = history["efe_components"][0]
    information = np.mean([terms["epistemic"].item() for terms in components])
    log_preference = np.mean([terms["pragmatic"].item() for terms in components])
    assert information > 0 > log_preference
    weighted = -(config.epistemic_weight * information + config.pragmatic_weight * log_preference)
    horizon_sum = config.horizon * weighted
    viz = Visualizer()

    terms_fig = viz.plot_epistemic_pragmatic_balance(history)
    for ax, expected in zip(terms_fig.axes, (information, log_preference, weighted), strict=True):
        assert ax.get_yscale() == "linear"
        assert_single_point(ax.lines[0], expected)
    assert terms_fig.axes[0].get_title(loc="left") == "Epistemic term"
    assert terms_fig.axes[0].get_ylabel() == "Unweighted"
    assert "log-preference" in terms_fig.axes[1].get_title(loc="left").lower()
    assert terms_fig.axes[1].get_ylabel() == "Unweighted"
    assert terms_fig.axes[2].get_ylabel() == "Weighted EFE"
    np.testing.assert_array_equal(terms_fig.axes[2].get_xticks(), [0])

    energy = viz.plot_free_energy(history)
    assert_single_point(energy.axes[0].lines[0], history["vfe"][0].item())
    assert_single_point(energy.axes[1].lines[0], horizon_sum)
    assert "horizon-summed" in energy.axes[1].get_title(loc="left")

    candidate = viz.plot_efe_per_action(history)
    np.testing.assert_allclose(candidate.axes[0].images[0].get_array(), [[horizon_sum]], rtol=1e-6)
    assert_single_point(candidate.axes[1].lines[-1], horizon_sum)

    summary = viz.plot_comprehensive_summary(history)
    stats = summary.axes[-1].texts[0].get_text()
    assert f"VFE mean (n=1): {history['vfe'][0].item():.4f}" in stats
    assert f"EFE mean (n=1): {history['efe'][0].item():.4f}" in stats
    assert "VFE population SD: 0.0000" in stats and "EFE population SD: 0.0000" in stats
    assert summary.axes[2].get_legend_handles_labels()[1] == ["Only recorded observation"]
    assert_single_point(summary.axes[3].lines[0], history["beliefs"][0].item())
    assert_single_point(summary.axes[4].lines[0], history["actions"][0].item())


def test_explicit_state_entropy_plots_the_signed_epistemic_term():
    _, components = ExpectedFreeEnergy().compute(
        predicted_obs=torch.tensor([0.25]),
        predicted_obs_std=torch.tensor([0.1]),
        preferred_obs=torch.tensor([0.0]),
        state_entropy=torch.tensor(0.5),
    )
    fig = Visualizer().plot_epistemic_pragmatic_balance({"efe_components": [[components]]})
    epistemic = fig.axes[0]
    assert_single_point(epistemic.lines[0], -0.5)
    assert epistemic.get_title(loc="left") == "Epistemic term"
    assert epistemic.get_ylabel() == "Unweighted"


def test_candidate_overlay_reports_minima_not_executed_actions():
    history = {"efe_per_policy": [[3.0, -1.0, 2.0], [4.0, 1.0, 0.0]]}
    fig = Visualizer().plot_efe_per_action(history)
    heat, distribution = fig.axes[:2]
    np.testing.assert_array_equal(heat.images[0].get_array(), [[3, 4], [-1, 1], [2, 0]])
    np.testing.assert_array_equal(heat.collections[0].get_offsets(), [[0, 1], [1, 2]])
    minimum = distribution.lines[-1]
    np.testing.assert_array_equal(minimum.get_ydata(), [-1, 0])
    assert "diagnostic" in minimum.get_label().lower()
    assert "selected action" not in " ".join(distribution.get_legend_handles_labels()[1]).lower()


@pytest.mark.parametrize("invalid_row", [1.0, [], [[1.0]], [float("nan")], [float("inf")]])
def test_candidate_rows_must_be_nonempty_finite_vectors(invalid_row):
    with pytest.raises(ValueError, match="efe_per_policy at step 1"):
        Visualizer().plot_efe_per_action({"efe_per_policy": [[1.0, 2.0], invalid_row]})


def test_single_bfloat16_belief_exports_uncertainty_and_preserves_caller_style(tmp_path):
    history = {
        "beliefs": [torch.tensor([1.5], dtype=torch.bfloat16, requires_grad=True)],
        "belief_stds": [torch.tensor([0.5], dtype=torch.bfloat16, requires_grad=True)],
    }
    with matplotlib.rc_context({"axes.facecolor": "pink"}):
        fig = Visualizer(save_dir=tmp_path).plot_belief_with_uncertainty(history)
        assert matplotlib.rcParams["axes.facecolor"] == "pink"
    assert (tmp_path / "beliefs_with_uncertainty.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    mean_axis, sd_axis = fig.axes
    assert_single_point(mean_axis.lines[0], 1.5)
    assert_single_point(sd_axis.lines[0], 0.5)
    np.testing.assert_array_equal(mean_axis.collections[0].get_segments(), [[[0, 1], [0, 2]]])
    assert mean_axis.get_xlabel() == "Interaction step (0-based)"


def test_optional_data_can_be_absent_but_not_misaligned():
    viz = Visualizer()
    assert viz.plot_efe_per_action({}) is None
    assert viz.plot_epistemic_pragmatic_balance({"efe_components": []}) is None
    assert viz.plot_belief_with_uncertainty({"beliefs": []}) is None

    fig = viz.plot_belief_with_uncertainty({"beliefs": [[1.5]]})
    (axis,) = fig.axes
    assert_single_point(axis.lines[0], 1.5)
    assert "not recorded" in axis.get_title(loc="left").lower()
    with pytest.raises(ValueError, match="belief_stds must match beliefs"):
        viz.plot_belief_with_uncertainty({"beliefs": [[1.5]], "belief_stds": [[0.5], [0.5]]})


class ReportTags(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = []

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))


def test_report_is_offline_safe_and_does_not_leave_figures(short_history, tmp_path):
    _, history = short_history
    output = OutputManager(output_root=tmp_path, experiment_name="report")
    plt.figure()  # An existing caller-owned figure must be left alone.
    existing = set(plt.get_fignums())
    title = 'Run & "trial" </title><script>alert(1)</script> π'
    path = Path(Visualizer(output_manager=output).generate_html_report(history, title=title))
    assert path == output.visualizations_dir / "analysis_report.html"
    assert set(plt.get_fignums()) == existing

    html = path.read_text(encoding="utf-8")
    assert f"<title>{escape(title)}</title>" in html
    assert f"<h1>{escape(title)}</h1>" in html
    assert "Step 0 is the first recorded interaction" in html
    assert "not the executed action" in html
    assert "<dt>Recorded steps</dt><dd>1<span" in html
    assert "<dt>Candidates per step</dt><dd>1<span" in html
    assert f"<dt>Mean VFE</dt><dd>{history['vfe'][0].item():.4f}<span" in html
    assert f"<dt>Mean weighted EFE</dt><dd>{history['efe'][0].item():.4f}<span" in html
    assert_standalone_report(html, path.parent)


def test_report_handles_changing_candidate_counts(tmp_path):
    config = Config(
        hidden_dim=1,
        obs_dim=2,
        action_dim=1,
        horizon=2,
        num_rollouts=2,
        num_belief_iterations=1,
        num_policy_iterations=1,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(23)
        agent = ActiveInferenceAgent(config)
        goal = torch.tensor([2.0, -3.0])
        agent.step(torch.tensor([0.2, -0.1]), goal, deterministic=True)
        config.num_rollouts = 4
        agent.step(torch.tensor([-0.15, 0.3]), goal, deterministic=True)
    history = agent.get_history()
    rows = history["efe_per_policy"]
    assert [len(row) for row in rows] == [2, 4]

    viz = Visualizer()
    heat, distribution, _ = viz.plot_efe_per_action(history).axes
    values = heat.images[0].get_array()
    np.testing.assert_array_equal(
        values.mask, [[False, False], [False, False], [True, False], [True, False]]
    )
    for step, row in enumerate(rows):
        np.testing.assert_allclose(values[:, step].compressed(), row.numpy())
    np.testing.assert_array_equal(
        heat.collections[0].get_offsets(),
        [[step, row.argmin().item()] for step, row in enumerate(rows)],
    )
    np.testing.assert_allclose(
        distribution.lines[-1].get_ydata(), [row.min().item() for row in rows]
    )

    components = viz.plot_epistemic_pragmatic_balance(history)
    for axis, name in zip(components.axes, ("epistemic", "pragmatic", "efe"), strict=True):
        expected = [
            torch.stack([terms[name] for terms in plan]).double().mean()
            for plan in history["efe_components"]
        ]
        np.testing.assert_allclose(axis.lines[0].get_ydata(), expected)
    energy = viz.plot_free_energy(history)
    for axis, key in zip(energy.axes, ("vfe", "efe"), strict=True):
        np.testing.assert_allclose(axis.lines[0].get_ydata(), history[key])

    report = Path(Visualizer(save_dir=tmp_path).generate_html_report(history))
    html = report.read_text(encoding="utf-8")
    assert "<dt>Recorded steps</dt><dd>2<span" in html
    assert "<dt>Candidates per step</dt><dd>2–4<span" in html
    assert "unscored candidate slots" in html
    assert "an information reward or negated state entropy" in html
    for label, key in (("Mean VFE", "vfe"), ("Mean weighted EFE", "efe")):
        mean = torch.stack(history[key]).double().mean().item()
        assert f"<dt>{label}</dt><dd>{mean:.4f}<span" in html
    assert_standalone_report(html, report.parent)


def assert_standalone_report(html, directory):
    parsed = ReportTags()
    parsed.feed(html)
    images = []
    for tag, attrs in parsed.tags:
        assert tag not in {"script", "iframe", "link"}
        if tag == "img":
            images.append(attrs)
        else:
            assert "src" not in attrs and "href" not in attrs
    assert any(tag == "meta" and attrs.get("name") == "viewport" for tag, attrs in parsed.tags)

    files = (
        "free_energy.png",
        "beliefs_with_uncertainty.png",
        "efe_per_action.png",
        "epistemic_pragmatic_balance.png",
    )
    for attrs, filename in zip(images, files, strict=True):
        assert attrs["alt"].strip()
        prefix, payload = attrs["src"].split(",", 1)
        assert prefix == "data:image/png;base64"
        png = b64decode(payload, validate=True)
        assert png.startswith(b"\x89PNG\r\n\x1a\n")
        assert png == (directory / filename).read_bytes()


@pytest.mark.parametrize(
    ("method", "filename"),
    [
        ("plot_free_energy", "free_energy.png"),
        ("generate_html_report", "free_energy.png"),
        ("generate_html_report", "analysis_report.html"),
    ],
)
def test_legacy_exports_reject_symlink_destinations(tmp_path, method, filename):
    viz = Visualizer(save_dir=tmp_path / "visualizations")
    outside = tmp_path / filename
    (viz.save_dir / filename).symlink_to(outside)
    existing = set(plt.get_fignums())

    with pytest.raises(ValueError, match="symlinks"):
        getattr(viz, method)({"vfe": [0.0]})

    assert not outside.exists()
    assert set(plt.get_fignums()) == existing


def test_report_propagates_write_error_without_leaving_figure(tmp_path):
    (tmp_path / "efe_per_action.png").mkdir()
    existing = set(plt.get_fignums())
    with pytest.raises(IsADirectoryError):
        Visualizer(save_dir=tmp_path).generate_html_report({"efe_per_policy": [[0.0]]})
    assert set(plt.get_fignums()) == existing
    assert not (tmp_path / "analysis_report.html").exists()
