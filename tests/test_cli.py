"""Regression tests for the experiment CLI and its replay artifacts."""

import json
import math
from pathlib import Path

import pytest
import torch

from active_torchference.cli import main


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def config_path(tmp_path):
    path = tmp_path / "input.json"
    path.write_text(
        json.dumps({"seed": 19, "num_rollouts": 2, "horizon": 1, "num_belief_iterations": 1}),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize(
    ("environment", "first_goal"),
    [("continuous", [1.0, 1.0]), ("grid", [0.8, 0.8]), ("oscillator", [0.0, 2.0])],
)
def test_cli_writes_one_step_experiment(tmp_path, capsys, config_path, environment, first_goal):
    assert (
        main(
            [
                "--environment",
                environment,
                "--steps",
                "1",
                "--deterministic",
                "--config",
                str(config_path),
                "--output-root",
                str(tmp_path),
                "--name",
                "trial",
            ]
        )
        == 0
    )

    streams = capsys.readouterr()
    assert not streams.err
    summary = json.loads(streams.out)
    experiment = tmp_path / "trial"
    assert Path(summary["experiment_dir"]) == experiment
    assert summary["environment"] == environment
    assert summary["episodes"] == summary["total_steps"] == 1
    assert summary["seed"] == _read_json(experiment / "config/config.json")["seed"] == 19

    replay = _read_json(experiment / "metadata/run.json")
    assert replay == {
        "environment": environment,
        "episodes": 1,
        "max_steps_per_episode": 1,
        "deterministic": True,
        "seed": 19,
    }
    episode = _read_json(experiment / "data/episode_0000.json")
    assert episode["preferred_observations"][0] == pytest.approx(first_goal)
    logs = _read_json(experiment / "logs/metrics.json")
    for metric in ("vfe", "efe"):
        assert math.isfinite(summary[f"{metric}_mean"])
        assert summary[f"{metric}_mean"] == pytest.approx(logs[metric][0])
    checkpoint = torch.load(experiment / "checkpoints/final_checkpoint.pt", weights_only=True)
    assert checkpoint["config"]["seed"] == replay["seed"]


def test_cli_seed_override_replays_config_seed(tmp_path, capsys, config_path):
    matching_config = tmp_path / "matching.json"
    matching_config.write_text(
        json.dumps({**_read_json(config_path), "seed": 23}), encoding="utf-8"
    )
    options = [
        "--environment",
        "oscillator",
        "--episodes",
        "2",
        "--steps",
        "2",
        "--output-root",
        str(tmp_path),
    ]

    assert (
        main(
            [
                *options,
                "--config",
                str(config_path),
                "--seed",
                "23",
                "--name",
                "overridden",
            ]
        )
        == 0
    )
    first = json.loads(capsys.readouterr().out)
    assert main([*options, "--config", str(matching_config), "--name", "configured"]) == 0
    second = json.loads(capsys.readouterr().out)

    assert first["seed"] == second["seed"] == 23
    assert first["episodes"] == second["episodes"] == 2
    assert first["total_steps"] == second["total_steps"] == 4
    overridden = tmp_path / "overridden"
    configured = tmp_path / "configured"
    assert _read_json(overridden / "metadata/run.json")["seed"] == 23
    assert _read_json(overridden / "config/config.json")["seed"] == 23
    for artifact in ("data/episode_0000.json", "data/episode_0001.json", "logs/metrics.json"):
        assert _read_json(overridden / artifact) == _read_json(configured / artifact)


@pytest.mark.parametrize(
    ("contents", "error"),
    [
        ("{", "invalid configuration"),
        ("[]", "expected a JSON object"),
        ('{"unknown_field": 1}', "unknown_field"),
        ('{"extra": {"invalid_number": NaN}}', "non-finite JSON number"),
        ('{"device": "invalid-device"}', "invalid configuration"),
        ('{"device": "meta"}', "device 'meta' cannot run inference"),
        ('{"device": "vulkan"}', "unsupported device type 'vulkan'"),
        ('{"action_dim": 1}', "requires action_dim >= 2"),
    ],
)
def test_cli_rejects_invalid_config_without_output(tmp_path, capsys, contents, error):
    config_path = tmp_path / "invalid.json"
    config_path.write_text(contents, encoding="utf-8")
    output_root = tmp_path / "output"

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "--environment",
                "grid",
                "--config",
                str(config_path),
                "--output-root",
                str(output_root),
            ]
        )

    assert exc.value.code == 2
    streams = capsys.readouterr()
    assert not streams.out
    assert error in streams.err
    assert not output_root.exists()


def test_cli_rejects_invalid_cuda_index_without_output(tmp_path, capsys, config_path):
    device = f"cuda:{torch.cuda.device_count()}"
    config_path.write_text(
        json.dumps({**_read_json(config_path), "device": device}), encoding="utf-8"
    )
    output_root = tmp_path / "output"

    with pytest.raises(SystemExit) as exc:
        main(["--config", str(config_path), "--output-root", str(output_root)])

    assert exc.value.code == 2
    streams = capsys.readouterr()
    assert not streams.out
    assert f"device {device} is unavailable" in streams.err
    assert not output_root.exists()


def test_cli_reports_unrepresentable_tensor_storage(tmp_path, capsys, config_path):
    # This float32 observation would require 2**64 bytes, so allocation cannot begin.
    config_path.write_text(
        json.dumps({**_read_json(config_path), "obs_dim": 2**62, "dtype": "float32"}),
        encoding="utf-8",
    )
    output_root = tmp_path / "output"

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "--environment",
                "continuous",
                "--config",
                str(config_path),
                "--output-root",
                str(output_root),
            ]
        )

    assert exc.value.code == 1
    streams = capsys.readouterr()
    assert not streams.out
    assert "cannot initialize experiment" in streams.err
    assert len(streams.err.splitlines()) == 1
    assert not output_root.exists()


def test_cli_reports_numeric_failure(tmp_path, capsys, config_path):
    # The first update makes the squared distance from the prior overflow in float32.
    config_path.write_text(
        json.dumps(
            {
                **_read_json(config_path),
                "dtype": "float32",
                "precision_obs": 1e30,
                "num_belief_iterations": 2,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "--config",
                str(config_path),
                "--output-root",
                str(tmp_path),
                "--steps",
                "1",
                "--deterministic",
            ]
        )

    assert exc.value.code == 1
    streams = capsys.readouterr()
    assert not streams.out
    assert "numerical failure: variational free energy became non-finite" in streams.err


def test_cli_reports_invalid_output_root(tmp_path, capsys, config_path):
    output_root = tmp_path / "output"
    output_root.write_text("existing file", encoding="utf-8")

    with pytest.raises(SystemExit) as exc:
        main(["--config", str(config_path), "--output-root", str(output_root), "--name", "trial"])

    assert exc.value.code == 2
    streams = capsys.readouterr()
    assert not streams.out
    assert "cannot reserve experiment directory" in streams.err
    assert output_root.read_text(encoding="utf-8") == "existing file"


@pytest.mark.parametrize(
    ("args", "error"),
    [
        (["--steps", "0"], "positive integer"),
        (["--episodes", "-1"], "positive integer"),
        (["--environment", "unknown"], "invalid choice"),
        (["--name", "../escape"], "experiment directory"),
    ],
)
def test_cli_rejects_invalid_options_without_output(tmp_path, capsys, args, error):
    output_root = tmp_path / "output"

    with pytest.raises(SystemExit) as exc:
        main(["--output-root", str(output_root), *args])

    assert exc.value.code == 2
    streams = capsys.readouterr()
    assert not streams.out
    assert error in streams.err
    assert not output_root.exists()
    assert not (tmp_path / "escape").exists()


def test_cli_does_not_modify_existing_experiment(tmp_path, capsys):
    existing = tmp_path / "trial"
    existing.mkdir()
    marker = existing / "existing.txt"
    marker.write_text("prior experiment", encoding="utf-8")

    with pytest.raises(SystemExit) as exc:
        main(["--output-root", str(tmp_path), "--name", "trial"])

    assert exc.value.code == 2
    streams = capsys.readouterr()
    assert not streams.out
    assert "trial" in streams.err
    assert list(existing.iterdir()) == [marker]
    assert marker.read_text(encoding="utf-8") == "prior experiment"
