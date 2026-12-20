"""Pair real studies by seed and check descriptive statistics against each child."""

import json
from math import fsum, sqrt
from pathlib import Path
from shutil import copytree

import pytest
import torch

from active_torchference import Config
from active_torchference.cli import main
from active_torchference.study import run_study
from active_torchference.study_comparison import compare_studies

_METRICS = (
    "total_steps",
    "vfe_mean",
    "efe_mean",
    "distance_mean",
    "terminal_distance_mean",
    "goal_rate",
)


def _study(
    root, *, seeds=(29, 7), environment="grid", episodes=1, steps=2, deterministic=False, **kwargs
):
    settings = {
        "num_belief_iterations": 1,
        "num_policy_iterations": 1,
        "num_rollouts": 1,
        "horizon": 1,
        "hidden_dim": 2,
        **kwargs,
    }
    result = run_study(
        seeds,
        config=Config(**settings),
        environment=environment,
        episodes=episodes,
        steps=steps,
        deterministic=deterministic,
        output_root=root,
    )
    return Path(result["study_dir"])


def _error(capsys, code, *args):
    with pytest.raises(SystemExit) as exc:
        main(["--compare-studies", *map(str, args)])
    assert exc.value.code == code
    streams = capsys.readouterr()
    assert not streams.out and streams.err and "Traceback" not in streams.err
    return streams.err


def _rows(root):
    manifest = json.loads((root / "study.json").read_text(encoding="utf-8"))
    return {row["seed"]: row for row in manifest["runs"]}


def _snapshot(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.fixture(scope="module")
def baseline(tmp_path_factory):
    return _study(tmp_path_factory.mktemp("baseline"))


def test_compare_studies_pairs_by_seed_and_reports_typed_setting_changes(tmp_path, capsys):
    options = {"episodes": 2, "steps": 3}
    left = _study(
        tmp_path,
        seeds=[29, 7, 13],
        extra={"a/~": [True, 1.0], "before": None},
        **options,
    )
    right = _study(
        tmp_path,
        seeds=[13, 29, 7],
        temperature=0.25,
        deterministic=True,
        extra={"a/~": [1, 1, None], "after": None},
        **options,
    )
    before = _snapshot(tmp_path)
    rng = torch.get_rng_state()
    assert main(["--compare-studies", str(left), str(right)]) == 0
    streams = capsys.readouterr()
    assert streams.err == ""
    result = json.loads(streams.out)
    assert result == compare_studies(left, right)
    assert torch.equal(rng, torch.get_rng_state())
    assert _snapshot(tmp_path) == before
    assert result["left"] == str(left)
    assert result["right"] == str(right)
    assert result["verified"] is True
    assert result["environment"] == "grid"
    assert result["episodes"] == 2
    assert result["max_steps_per_episode"] == 3
    assert result["seeds"] == [7, 13, 29]
    changes = result["settings_differences"]
    assert changes == [
        {"pointer": "/config/extra/a~1~0/0", "left": True, "right": 1},
        {"pointer": "/config/extra/a~1~0/1", "left": 1.0, "right": 1},
        {"pointer": "/config/extra/a~1~0/2", "right": None},
        {"pointer": "/config/extra/after", "right": None},
        {"pointer": "/config/extra/before", "left": None},
        {"pointer": "/config/temperature", "left": 1.0, "right": 0.25},
        {"pointer": "/deterministic", "left": False, "right": True},
    ]
    assert changes[0]["left"] is True and type(changes[0]["right"]) is int
    assert type(changes[1]["left"]) is float and type(changes[1]["right"]) is int

    a, b = _rows(left), _rows(right)
    assert [row["seed"] for row in result["pairs"]] == result["seeds"]
    assert set(result["aggregate"]) == set(_METRICS)
    for metric in _METRICS:
        expected = [b[seed][metric] - a[seed][metric] for seed in result["seeds"]]
        assert [row["deltas"][metric] for row in result["pairs"]] == expected
        average = fsum(expected) / len(expected)
        assert result["aggregate"][metric] == {
            "mean": pytest.approx(average),
            "std": pytest.approx(sqrt(fsum((d - average) ** 2 for d in expected) / len(expected))),
            "min": min(expected),
            "max": max(expected),
            "negative": sum(d < 0 for d in expected),
            "zero": sum(d == 0 for d in expected),
            "positive": sum(d > 0 for d in expected),
        }
    assert any(row["deltas"]["distance_mean"] != 0 for row in result["pairs"])


def test_identical_relocated_oscillator_has_zero_deltas_and_no_goal_rate(tmp_path):
    left = _study(tmp_path, environment="oscillator")
    right = copytree(left, tmp_path / "copy")
    result = compare_studies(str(left), str(right))
    assert not result["settings_differences"]
    for metric in _METRICS:
        values = [row["deltas"][metric] for row in result["pairs"]]
        summary = result["aggregate"][metric]
        if metric == "goal_rate":
            assert values == [None, None] and summary is None
        else:
            assert values == [0, 0]
            assert summary["mean"] == summary["std"] == summary["min"] == summary["max"] == 0
            assert (summary["negative"], summary["zero"], summary["positive"]) == (0, 2, 0)


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({"environment": "continuous"}, "environment"),
        ({"episodes": 2}, "episodes"),
        ({"steps": 3}, "max_steps_per_episode"),
        ({"seeds": [7, 13]}, "left only [29], right only [13]"),
        ({"seeds": [7, 13, 29]}, "right only [13]"),
        ({"obs_dim": 3}, "config/obs_dim"),
        ({"action_dim": 3}, "config/action_dim"),
    ],
)
def test_incompatible_studies_are_not_pooled(tmp_path, baseline, options, expected, capsys):
    other = _study(tmp_path, **options)
    assert expected in _error(capsys, 1, baseline, other)


@pytest.mark.parametrize("swapped", [False, True])
def test_invalid_evidence_takes_precedence_over_incompatibility(
    tmp_path, baseline, capsys, swapped
):
    other = _study(tmp_path, environment="oscillator")
    file = other / "seed-7/checkpoints/final_checkpoint.pt"
    file.write_bytes(b"corrupt")
    args = (other, baseline) if swapped else (baseline, other)
    assert str(file) in _error(capsys, 1, *args)


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["one"],
        ["left", "right", "third"],
        ["left", "right", "--compare-studies", "x", "y"],
        ["left", "right", "--compare", "x", "y"],
        ["left", "right", "--seeds", "7", "29"],
        ["left", "right", "--verify-study", "x"],
        ["left", "right", "--output-root", "x"],
    ],
)
def test_compare_studies_stands_alone(tmp_path, monkeypatch, capsys, args):
    monkeypatch.chdir(tmp_path)
    assert "--compare-studies" in _error(capsys, 2, *args)
    assert not list(tmp_path.iterdir())
