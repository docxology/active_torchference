"""Software and host metadata recorded with CLI experiment evidence."""

import json
import platform

import numpy
import pytest
import torch

from active_torchference import __version__
from active_torchference._environment import ENVIRONMENT_PATH
from active_torchference.cli import main

_CONFIG = {
    "seed": 19,
    "hidden_dim": 1,
    "obs_dim": 2,
    "action_dim": 2,
    "num_belief_iterations": 1,
    "num_policy_iterations": 1,
    "num_rollouts": 1,
    "horizon": 1,
}


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path, data):
    path.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")


def _run(tmp_path, name):
    config = tmp_path / f"{name}.json"
    _write_json(config, _CONFIG)
    assert (
        main(
            [
                "--config",
                str(config),
                "--environment",
                "oscillator",
                "--steps",
                "1",
                "--output-root",
                str(tmp_path),
                "--name",
                name,
            ]
        )
        == 0
    )
    return tmp_path / name


def test_new_run_records_environment_metadata(tmp_path, capsys):
    experiment = _run(tmp_path, "trial")
    capsys.readouterr()
    recorded = _read_json(experiment / ENVIRONMENT_PATH)
    assert set(recorded) == {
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
    assert recorded["active_torchference"] == __version__
    assert recorded["python_version"] == platform.python_version()
    assert recorded["python_implementation"] == platform.python_implementation()
    assert recorded["torch_version"] == torch.__version__
    assert recorded["numpy_version"] == numpy.__version__
    assert recorded["device"] == "cpu"
    assert recorded["dtype"] == "torch.float32"


def test_verify_and_compare_accept_runs_without_environment_metadata(tmp_path, capsys):
    first = _run(tmp_path, "first")
    assert main(["--replay", str(first), "--output-root", str(tmp_path), "--name", "replay"]) == 0
    capsys.readouterr()
    replay = tmp_path / "replay"
    for experiment in (first, replay):
        (experiment / ENVIRONMENT_PATH).unlink()
    assert main(["--verify", str(first)]) == 0
    capsys.readouterr()
    assert main(["--compare", str(first), str(replay)]) == 0
    capsys.readouterr()


def test_compare_ignores_recorded_environment_differences(tmp_path, capsys):
    first = _run(tmp_path, "first")
    assert main(["--replay", str(first), "--output-root", str(tmp_path), "--name", "replay"]) == 0
    capsys.readouterr()
    replay = tmp_path / "replay"
    path = replay / ENVIRONMENT_PATH
    recorded = _read_json(path)
    recorded["torch_version"] = "0.0.0"
    _write_json(path, recorded)
    assert main(["--compare", str(first), str(replay)]) == 0
    capsys.readouterr()


def test_verify_rejects_malformed_environment_metadata(tmp_path, capsys):
    experiment = _run(tmp_path, "trial")
    capsys.readouterr()
    path = experiment / ENVIRONMENT_PATH
    recorded = _read_json(path)
    recorded["torch_version"] = 1
    _write_json(path, recorded)
    with pytest.raises(SystemExit) as error:
        main(["--verify", str(experiment)])
    assert error.value.code == 1
    streams = capsys.readouterr()
    assert str(path) in streams.err


def test_verify_accepts_matching_environment_metadata(tmp_path, capsys):
    experiment = _run(tmp_path, "trial")
    capsys.readouterr()
    assert main(["--verify", str(experiment)]) == 0
    capsys.readouterr()


@pytest.mark.parametrize(
    ("field", "value"),
    [("device", "cuda:0"), ("dtype", "torch.float64")],
)
def test_verify_rejects_environment_disagreeing_with_config(tmp_path, capsys, field, value):
    experiment = _run(tmp_path, "trial")
    capsys.readouterr()
    path = experiment / ENVIRONMENT_PATH
    recorded = _read_json(path)
    recorded[field] = value
    _write_json(path, recorded)
    with pytest.raises(SystemExit) as error:
        main(["--verify", str(experiment)])
    assert error.value.code == 1
    streams = capsys.readouterr()
    assert str(path) in streams.err
    assert field in streams.err
