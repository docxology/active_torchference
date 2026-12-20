"""Check paired reports against actual saved trials, including negative cases."""

import hashlib
import json
import re
from pathlib import Path
from shutil import copytree
from statistics import mean, median

import pytest
import torch

from active_torchference import Config
from active_torchference.cli import main
from active_torchference.paired_report import _sensitivity, write_paired_report
from active_torchference.study import run_study
from active_torchference.study_comparison import compare_studies


def _trial(root, seeds, deterministic):
    config = Config(
        hidden_dim=4,
        num_rollouts=2,
        horizon=2,
        num_policy_iterations=1,
        num_belief_iterations=1,
        extra={
            "private_name": "</script><script>private_value()</script>" if deterministic else None
        },
    )
    result = run_study(
        seeds,
        config=config,
        environment="oscillator",
        steps=3,
        episodes=2,
        deterministic=deterministic,
        output_root=root,
    )
    return Path(result["study_dir"])


@pytest.fixture(scope="module")
def trials(tmp_path_factory):
    root = tmp_path_factory.mktemp("paired")
    return _trial(root, [9, 1, 6], True), _trial(root, [6, 1, 9], False)


def _data(path):
    html = path.read_text(encoding="utf-8")
    assert "private_value" not in html and "private_name" not in html
    assert "https://" not in html and "<script src" not in html
    return json.loads(
        re.search(r'<script id="data" type="application/json">(.*?)</script>', html)[1]
    )


def test_paired_report_matches_verified_values(trials, tmp_path):
    a, b = trials
    html = tmp_path / "compare.html"
    info = write_paired_report(a, b, html)
    assert info["verified"] and Path(info["html"]) == html
    assert str(a) not in html.read_text(encoding="utf-8")
    expected = compare_studies(a, b)
    data = _data(html)
    assert data["metrics"]["goal_rate"] is None
    assert data["changes"] == [{"pointer": "/deterministic", "left": True, "right": False}]
    assert data["hidden_changes"] == 1
    assert data["mode"] == "shared"
    for side, path in zip(("left", "right"), trials, strict=True):
        assert (
            info[side + "_sha256"] == hashlib.sha256((path / "study.json").read_bytes()).hexdigest()
        )
    assert [x["seed"] for x in data["pairs"]] == [1, 6, 9]
    for row, pair in zip(data["pairs"], expected["pairs"], strict=True):
        assert row["deltas"] == pair["deltas"]
        for side, path in zip(("left", "right"), trials, strict=True):
            log = json.loads((path / f"seed-{row['seed']}" / "logs" / "metrics.json").read_text())
            assert row[side]["traces"]["vfe"] == log["vfe"]
    for key, details in data["metrics"].items():
        if details is None:
            continue
        assert details["delta"] == expected["aggregate"][key]
        values = [r["deltas"][key] for r in data["pairs"]]
        assert details["median"] == pytest.approx(median(values))
        assert details["without"] == pytest.approx(
            [mean(values[:i] + values[i + 1 :]) for i in range(len(values))]
        )
    target = tmp_path / "relocated"
    copytree(a, target)
    copy = tmp_path / "relocated.html"
    write_paired_report(target, b, copy)
    assert html.read_bytes() == copy.read_bytes()


@pytest.mark.parametrize(
    "values", [[0, 0], [1, -1], [1e308, 1e308], [1e300, 1, -1e300], [5, 2, -1, 0]]
)
def test_leave_one_out_preserves_small_values(values):
    stats = _sensitivity(values)
    assert stats["without"] == [mean(values[:i] + values[i + 1 :]) for i in range(len(values))]
    assert stats["median"] == pytest.approx(
        mean(sorted(values)[(len(values) - 1) // 2 : len(values) // 2 + 1])
    )


def test_same_study_and_cli(trials, tmp_path, capsys):
    a, b = trials
    path = tmp_path / "same.html"
    args = ["--compare-studies", str(a), str(a), "--html", str(path)]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["verified"]
    data = _data(path)
    assert data["metrics"]["efe_mean"]["without"] == [0, 0, 0]
    assert data["changes"] == []
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 1
    assert _data(path) == data
    for directory in trials:
        with pytest.raises(ValueError, match="outside"):
            write_paired_report(a, b, directory / "bad.html")
        assert not (directory / "bad.html").exists()


def test_corrupt_or_unmatched_studies_never_written(trials, tmp_path):
    a, b = trials
    damaged = tmp_path / "damaged"
    copytree(b, damaged)
    (damaged / "seed-1/logs/metrics.json").write_text("{}", encoding="utf-8")
    report = tmp_path / "report.html"
    for other in (damaged, _trial(tmp_path, [42, 43], True)):
        with pytest.raises(ValueError):
            write_paired_report(a, other, report)
        assert not report.exists()


def test_comparison_audits_initial_observations_and_repeated_episode_streams(tmp_path):
    # Second root's second stream equals the first root's first stream, and vice versa.
    alias = (0x9E3779B9 ^ (2 * 0x9E3779B9)) & 0xFFFFFFFF
    kwargs = dict(isolate_environment=True, episodes=2, steps=1, output_root=tmp_path)
    a = run_study([0, alias], **kwargs)["study_dir"]
    b = run_study([alias, 0], deterministic=True, **kwargs)["study_dir"]
    result = compare_studies(a, b)
    expected = {"total": 4, "matching": 4, "distinct_streams": 2, "mismatches": []}
    assert result["reset_alignment"] == expected
    path = tmp_path / "paired.html"
    write_paired_report(a, b, path)
    assert _data(path)["reset_alignment"] == expected
    assert "reused" in path.read_text(encoding="utf-8")


def test_comparison_measures_cross_precision_reset_differences(tmp_path):
    kwargs = dict(isolate_environment=True, episodes=2, steps=1, output_root=tmp_path)
    a = run_study([3, 5], config=Config(dtype=torch.float32), **kwargs)["study_dir"]
    b = run_study([5, 3], config=Config(dtype=torch.float64), **kwargs)["study_dir"]
    record = compare_studies(a, b)["reset_alignment"]
    assert record["distinct_streams"] == record["total"] == 4
    assert record["matching"] == 0
    assert record["mismatches"] == [
        {"seed": seed, "episode": ep} for seed in [3, 5] for ep in [1, 2]
    ]
