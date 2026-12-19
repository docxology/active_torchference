"""Regression tests for the experiment CLI and its replay artifacts."""

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from active_torchference.cli import main

_CONFIG_JSON = "config/config.json"
_RUN_JSON = "metadata/run.json"
_DEEP_ARRAY = "[" * 2000 + "0" + "]" * 2000


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _snapshot_tree(root):
    return {
        path.relative_to(root): None if path.is_dir() else path.read_bytes()
        for path in root.rglob("*")
    }


def _assert_parser_error(args, capsys, error):
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(101)
        rng_state = torch.random.get_rng_state()
        with pytest.raises(SystemExit) as exc:
            main(args)

        assert exc.value.code == 2
        assert torch.equal(torch.random.get_rng_state(), rng_state)
    streams = capsys.readouterr()
    assert not streams.out
    assert error in streams.err
    assert "Traceback" not in streams.err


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


@pytest.mark.parametrize("deterministic", [False, True])
def test_cli_replays_saved_settings(tmp_path, capsys, config_path, deterministic):
    source = tmp_path / "source"
    args = [
        "--environment",
        "oscillator",
        "--episodes",
        "2",
        "--steps",
        "2",
        "--config",
        str(config_path),
        "--seed",
        "23",
        "--output-root",
        str(tmp_path),
        "--name",
        source.name,
    ]
    if deterministic:
        args.append("--deterministic")
    with torch.random.fork_rng(devices=[]):
        assert main(args) == 0
    streams = capsys.readouterr()
    assert not streams.err
    original = json.loads(streams.out)
    assert original["seed"] == 23
    assert original["episodes"] == 2
    assert original["total_steps"] == 4
    assert _read_json(source / _RUN_JSON)["deterministic"] is deterministic

    # Replay must work even with an unreadable checkpoint.
    (source / "checkpoints/final_checkpoint.pt").write_bytes(b"not a checkpoint")
    before = _snapshot_tree(source)
    # Normalizing the destination must not create this intermediate directory in the source.
    output_root = source / "not-created" / ".." / ".." / "replays"
    destination = tmp_path / "replays" / "trial"
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(101)
        assert (
            main(
                [
                    "--replay",
                    str(source),
                    "--output-root",
                    str(output_root),
                    "--name",
                    destination.name,
                ]
            )
            == 0
        )

    streams = capsys.readouterr()
    assert not streams.err
    assert json.loads(streams.out) == {**original, "experiment_dir": str(destination.resolve())}
    for artifact in (
        _CONFIG_JSON,
        _RUN_JSON,
        "data/episode_0000.json",
        "data/episode_0001.json",
        "logs/metrics.json",
    ):
        assert _read_json(destination / artifact) == _read_json(source / artifact)
    assert _snapshot_tree(source) == before


@pytest.fixture
def replay_source(tmp_path, capsys, config_path):
    with torch.random.fork_rng(devices=[]):
        assert (
            main(
                [
                    "--steps",
                    "1",
                    "--config",
                    str(config_path),
                    "--output-root",
                    str(tmp_path),
                    "--name",
                    "source",
                ]
            )
            == 0
        )
    capsys.readouterr()
    return tmp_path / "source"


def _assert_replay_error(source, root, capsys, error, *options):
    _assert_parser_error(
        ["--replay", str(source), "--output-root", str(root), *options], capsys, error
    )
    assert not root.exists()


def test_cli_replay_rejects_explicit_manual_options(tmp_path, capsys, replay_source):
    for options in (
        ("--environment=continuous",),
        ("--episodes", "1"),
        ("--steps", "10"),
        ("--seed", "19"),
        ("--deterministic",),
        ("--config", str(replay_source / _CONFIG_JSON)),
    ):
        flag = options[0].split("=")[0]
        _assert_replay_error(
            replay_source,
            tmp_path / "replays",
            capsys,
            f"--replay cannot be combined with {flag}",
            *options,
        )


@pytest.mark.parametrize(
    ("artifact", "change", "error"),
    [
        (_RUN_JSON, {"environment": []}, "environment must be of type str"),
        (_RUN_JSON, {"environment": "unknown"}, "unknown environment"),
        (_RUN_JSON, {"episodes": True}, "episodes must be of type int"),
        (_RUN_JSON, {"episodes": 0}, "episodes must be a positive integer"),
        (_RUN_JSON, {"max_steps_per_episode": 1.0}, "max_steps_per_episode must be of type int"),
        (
            _RUN_JSON,
            {"max_steps_per_episode": -1},
            "max_steps_per_episode must be a positive integer",
        ),
        (_RUN_JSON, {"deterministic": 0}, "deterministic must be of type bool"),
        (_RUN_JSON, {"seed": 19.0}, "seed must be of type int"),
        (_RUN_JSON, {"seed": 23}, "seed does not match"),
        (_RUN_JSON, {"extra": None}, "unexpected fields"),
        (_RUN_JSON, "deterministic", "missing fields"),
        (_CONFIG_JSON, {"seed": None}, "seed must be an integer"),
        (_CONFIG_JSON, {"seed": 19.0}, "seed must be an integer"),
        (_CONFIG_JSON, {"action_dim": True}, "action_dim must be a positive integer"),
        (_CONFIG_JSON, {"temperature": math.nan}, "non-finite JSON number"),
        (_CONFIG_JSON, {"unexpected": 1}, "unexpected fields"),
        (_CONFIG_JSON, "hidden_dim", "missing fields"),
    ],
)
def test_cli_rejects_invalid_replay_settings(
    tmp_path, capsys, replay_source, artifact, change, error
):
    path = replay_source / artifact
    settings = _read_json(path)
    if isinstance(change, str):
        del settings[change]
    else:
        settings.update(change)
    path.write_text(json.dumps(settings), encoding="utf-8")

    _assert_replay_error(replay_source, tmp_path / "replays", capsys, error)


@pytest.mark.parametrize(
    ("artifact", "contents", "error"),
    [
        (_RUN_JSON, None, _RUN_JSON),
        (_CONFIG_JSON, None, _CONFIG_JSON),
        (_RUN_JSON, "[]", "expected a JSON object"),
        (_CONFIG_JSON, "{", "invalid replay settings"),
        (_RUN_JSON, '{"seed": 19, "seed": 19}', "duplicate JSON key"),
    ],
)
def test_cli_rejects_unreadable_replay_files(
    tmp_path, capsys, replay_source, artifact, contents, error
):
    path = replay_source / artifact
    if contents is None:
        path.unlink()
    else:
        path.write_text(contents, encoding="utf-8")

    _assert_replay_error(replay_source, tmp_path / "replays", capsys, error)


def test_cli_rejects_deeply_nested_replay_config(tmp_path, capsys, replay_source):
    path = replay_source / _CONFIG_JSON
    settings = _read_json(path)
    settings["extra"] = {"nested": "@NESTED_ARRAY@"}
    path.write_text(
        json.dumps(settings).replace('"@NESTED_ARRAY@"', _DEEP_ARRAY, 1), encoding="utf-8"
    )
    before = _snapshot_tree(replay_source)

    _assert_replay_error(
        replay_source, tmp_path / "replays", capsys, "maximum recursion depth exceeded"
    )
    assert _snapshot_tree(replay_source) == before


@pytest.mark.parametrize("field", ["hidden_dim", "action_dim", "obs_dim", "num_rollouts"])
def test_cli_replay_rejects_tensor_dimensions_outside_int64(tmp_path, capsys, replay_source, field):
    path = replay_source / _CONFIG_JSON
    path.write_text(json.dumps({**_read_json(path), field: 2**63}), encoding="utf-8")
    before = _snapshot_tree(replay_source)

    _assert_replay_error(
        replay_source,
        tmp_path / "replays",
        capsys,
        f"{field} exceeds the signed int64 tensor dimension limit",
    )
    assert _snapshot_tree(replay_source) == before


def test_cli_replay_refuses_existing_destination(tmp_path, capsys, replay_source):
    destination = tmp_path / "existing"
    destination.mkdir()
    (destination / "marker.txt").write_text("keep existing contents", encoding="utf-8")
    before = _snapshot_tree(destination)
    _assert_parser_error(
        [
            "--replay",
            str(replay_source),
            "--output-root",
            str(tmp_path),
            "--name",
            destination.name,
        ],
        capsys,
        "experiment directory already exists",
    )
    assert _snapshot_tree(destination) == before


@pytest.mark.parametrize("location", [".", "new/nested"])
def test_cli_replay_refuses_destination_under_source(capsys, replay_source, location):
    before = _snapshot_tree(replay_source)
    _assert_parser_error(
        ["--replay", str(replay_source), "--output-root", str(replay_source / location)],
        capsys,
        "replay output must be outside the source run directory",
    )
    assert _snapshot_tree(replay_source) == before


@pytest.mark.parametrize(
    ("contents", "error"),
    [
        ("{", "invalid configuration"),
        ("[]", "expected a JSON object"),
        ('{"unknown_field": 1}', "unknown_field"),
        ('{"extra": {"invalid_number": NaN}}', "non-finite JSON number"),
        ('{"temperature": 1e309}', "non-finite JSON number"),
        ('{"extra": {"tag": 1, "tag": 2}}', "duplicate JSON key"),
        pytest.param(
            '{"extra": {"nested":' + _DEEP_ARRAY + "}}", "recursion", id="deeply-nested-array"
        ),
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

    _assert_parser_error(
        ["--environment", "grid", "--config", str(config_path), "--output-root", str(output_root)],
        capsys,
        error,
    )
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


@pytest.mark.parametrize("field", ["hidden_dim", "action_dim", "obs_dim", "num_rollouts"])
def test_cli_rejects_tensor_dimensions_outside_int64(tmp_path, capsys, config_path, field):
    config_path.write_text(json.dumps({**_read_json(config_path), field: 2**63}), encoding="utf-8")
    output_root = tmp_path / "output"

    _assert_parser_error(
        ["--config", str(config_path), "--steps", "1", "--output-root", str(output_root)],
        capsys,
        f"{field} exceeds the signed int64 tensor dimension limit",
    )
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


def test_cli_reports_rollout_storage_overflow(tmp_path, config_path):
    # A single float32 rollout-action batch would require 2**64 bytes.
    config_path.write_text(
        json.dumps(
            {
                **_read_json(config_path),
                "device": "cpu",
                "dtype": "float32",
                "action_dim": 4,
                "num_rollouts": 2**60,
            }
        ),
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from active_torchference.cli import main; raise SystemExit(main())",
            "--config",
            str(config_path),
            "--steps",
            "1",
            "--output-root",
            str(tmp_path / "output"),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 1, result.stderr
    assert not result.stdout
    assert "experiment failed:" in result.stderr
    assert "storage size calculation overflowed" in result.stderr.lower()
    assert "Traceback" not in result.stderr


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
