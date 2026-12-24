"""Seeded studies use real CLI trials, including when checked after relocation."""

import hashlib
import json
from pathlib import Path
from shutil import copytree
from statistics import mean, pstdev

import pytest
import torch

from active_torchference import Config
from active_torchference.cli import main
from active_torchference.study import evidence_sha256, run_study, verify_study

_SETTINGS = {
    "hidden_dim": 1,
    "horizon": 1,
    "num_rollouts": 1,
    "num_belief_iterations": 1,
    "num_policy_iterations": 1,
    "extra": {"nested": [True, 2.0]},
}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, data):
    path.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")


def _cli(capsys, *args):
    assert main(list(map(str, args))) == 0
    streams = capsys.readouterr()
    assert not streams.err
    return json.loads(streams.out)


def _error(capsys, status, *args):
    with pytest.raises(SystemExit) as exc:
        main(list(map(str, args)))
    assert exc.value.code == status
    streams = capsys.readouterr()
    assert streams.out == ""
    assert streams.err and "Traceback" not in streams.err
    return streams.err


def _snapshot(path):
    return {p.relative_to(path): p.read_bytes() for p in path.rglob("*") if p.is_file()}


@pytest.fixture(scope="module")
def original(tmp_path_factory):
    root = tmp_path_factory.mktemp("original")
    result = run_study(
        [7, 23], config=Config(**_SETTINGS), environment="oscillator", steps=3, output_root=root
    )
    return Path(result["study_dir"])


@pytest.fixture
def saved(original, tmp_path):
    return copytree(original, tmp_path / "relocated")


def test_cli_study_and_relocation(tmp_path, capsys):
    path = tmp_path / "settings.json"
    _write(path, {**_SETTINGS, "seed": 99})
    args = ["--config", path, "--environment", "grid", "--steps", 3, "--episodes", 10]
    result = _cli(
        capsys,
        *args,
        "--seeds",
        19,
        0,
        "--deterministic",
        "--name",
        "grid",
        "--output-root",
        tmp_path,
    )
    root = tmp_path / "grid"
    assert result["study_dir"] == str(root)
    assert result["verified"] is True
    assert result["seeds"] == [19, 0]
    assert result["schema_version"] == 2
    assert "seed" not in result["config"]
    assert result["config"]["extra"] == _SETTINGS["extra"]
    assert {**_read(root / "study.json"), "study_dir": str(root), "verified": True} == result
    assert str(tmp_path) not in (root / "study.json").read_text(encoding="utf-8")
    for row, seed in zip(result["runs"], result["seeds"], strict=True):
        assert row["seed"] == seed
        assert row["directory"] == f"seed-{seed}"
        child = root / row["directory"]
        assert _read(child / "config/config.json") == {**result["config"], "seed": seed}
        assert _read(child / "metadata/run.json") == {
            "environment": "grid",
            "episodes": 10,
            "max_steps_per_episode": 3,
            "deterministic": True,
            "seed": seed,
        }
        paths = [
            "config/config.json",
            "metadata/run.json",
            "logs/metrics.json",
            "metadata/environment.json",
        ]
        paths.extend(f"data/episode_{i:04d}.json" for i in range(10))
        paths += ["checkpoints/episode_10_checkpoint.pt", "checkpoints/final_checkpoint.pt"]
        environment = _read(child / "metadata/environment.json")
        assert environment == result["runtime"]
        assert set(environment) == {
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
        digest = hashlib.sha256()
        for relative in paths:
            digest.update(relative.encode() + b"\0")
            digest.update(hashlib.sha256((child / relative).read_bytes()).digest())
        assert row["evidence_sha256"] == digest.hexdigest()
        metrics = _read(child / "logs/metrics.json")
        distance = metrics["distance_to_goal"]
        assert row["total_steps"] == len(distance)
        assert row["vfe_mean"] == mean(metrics["vfe"])
        assert row["efe_mean"] == mean(metrics["efe"])
        assert row["distance_mean"] == mean(distance)
        ends = []
        offset = 0
        for episode in sorted((child / "data").glob("episode_*.json")):
            offset += _read(episode)["steps"]
            ends.append(distance[offset - 1])
        assert row["terminal_distance_mean"] == mean(ends)
        assert row["goal_rate"] == sum(value == 0 for value in ends) / len(ends)

    for key, summary in result["aggregate"].items():
        values = [run[key] for run in result["runs"]]
        assert summary == {
            "mean": mean(values),
            "std": pstdev(values),
            "min": min(values),
            "max": max(values),
        }
    moved = root.rename(tmp_path / "moved")
    before = _snapshot(moved)
    rng_state = torch.get_rng_state()
    assert _cli(capsys, "--verify-study", moved) == {**result, "study_dir": str(moved)}
    assert torch.equal(torch.get_rng_state(), rng_state)
    assert _snapshot(moved) == before


def test_seed_order_does_not_affect_trials_or_caller(tmp_path, capsys, original):
    rng_state = torch.get_rng_state()
    config = Config.from_dict({**_SETTINGS, "seed": 42}, apply_seed=False)
    result = run_study(
        (23, 7), config=config, environment="oscillator", steps=3, output_root=tmp_path
    )
    assert config.seed == 42 and config.extra == _SETTINGS["extra"]
    assert torch.equal(torch.get_rng_state(), rng_state)
    assert result["aggregate"]["goal_rate"] is None
    assert result["aggregate"] == verify_study(original)["aggregate"]
    for row in result["runs"]:
        assert row["goal_rate"] is None
        name = row["directory"]
        child = Path(result["study_dir"]) / name
        assert _cli(capsys, "--compare", original / name, child)["equal"]
        replay = _cli(capsys, "--replay", child, "--output-root", tmp_path)
        assert _cli(capsys, "--compare", child, replay["experiment_dir"])["equal"]


def test_continuous_goal_rate_uses_post_action_distance(tmp_path):
    result = run_study(
        [0, 2**32 - 1], config=Config(**_SETTINGS), episodes=2, steps=1, output_root=tmp_path
    )
    for row in result["runs"]:
        path = Path(result["study_dir"]) / row["directory"]
        distances = _read(path / "logs/metrics.json")["distance_to_goal"]
        assert row["goal_rate"] == mean(d < 0.1 for d in distances)
        assert row["terminal_distance_mean"] == row["distance_mean"] == mean(distances)


@pytest.mark.parametrize(
    "seeds", [[], [0], [3, 3], [0, True], [1, 2.0], [-1, 1], [1, 2**32 + 1], {1, 2}, "12"]
)
def test_invalid_seeds_do_not_mutate_rng_or_create_output(tmp_path, seeds):
    rng_state = torch.get_rng_state()
    with pytest.raises(ValueError, match="seed"):
        run_study(seeds, output_root=tmp_path)
    assert torch.equal(torch.get_rng_state(), rng_state)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "options",
    [
        {"environment": "missing"},
        {"steps": 0},
        {"episodes": False},
        {"deterministic": 1},
        {"name": "../outside"},
        {"environment": "grid", "config": Config(action_dim=1)},
    ],
)
def test_invalid_study_arguments_fail_before_output(tmp_path, options):
    with pytest.raises(ValueError):
        run_study([7, 23], output_root=tmp_path, **options)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "args",
    [
        ["--seeds", "1"],
        ["--seeds", "1", "1"],
        ["--seeds", "1", "2", "--seed", "3"],
        ["--seeds", "1", "2", "--seeds", "3", "4"],
        ["--seeds", "1", "2", "--verify", "a"],
        ["--seeds", "1", "2", "--replay", "a"],
        ["--seeds", "1", "2", "--compare", "a", "b"],
        ["--verify-study", "a", "--deterministic"],
        ["--verify-study", "a", "--verify-study", "b"],
        ["--verify", "a", "--verify", "b"],
        ["--replay", "a", "--replay", "b"],
        ["--seed", 1, "--seed", 2],
        ["--config", "a.json", "--config", "b.json"],
    ],
)
def test_cli_rejects_ambiguous_requests_before_io(tmp_path, monkeypatch, capsys, args):
    monkeypatch.chdir(tmp_path)
    _error(capsys, 2, *args)
    assert not list(tmp_path.iterdir())


def test_study_reservation_refuses_existing_evidence(saved, capsys):
    before = _snapshot(saved)
    _error(capsys, 2, "--seeds", 11, 12, "--output-root", saved.parent, "--name", saved.name)
    with pytest.raises(FileExistsError):
        run_study([11, 12], output_root=saved.parent, name=saved.name)
    assert _snapshot(saved) == before


def test_failed_study_has_no_completed_manifest(tmp_path, capsys):
    path = tmp_path / "settings.json"
    _write(path, {**_SETTINGS, "precision_obs": 1e30, "num_belief_iterations": 2})
    err = _error(
        capsys, 1, "--seeds", 19, 23, "--config", path, "--output-root", tmp_path, "--name", "bad"
    )
    assert "seed 19" in err and "non-finite" in err
    assert (tmp_path / "bad/seed-19/config/config.json").is_file()
    assert not (tmp_path / "bad/study.json").exists()
    assert "study.json" in _error(capsys, 1, "--verify-study", tmp_path / "bad")


@pytest.mark.parametrize(
    ("pointer", "value"),
    [
        ("/schema_version", True),
        ("/runtime/python_version", "0.0.0"),
        ("/config/extra/nested/0", 1),
        ("/deterministic", 0),
        ("/runs/0/directory", "../elsewhere"),
        ("/runs/1/evidence_sha256", "0" * 64),
        ("/runs/1/terminal_distance_mean", -1),
        ("/aggregate/total_steps/mean", 3.0),
        ("/aggregate/goal_rate", 0),
        ("/seeds", [7, 7]),
    ],
)
def test_verify_recomputes_manifest_and_rejects_typed_changes(saved, capsys, pointer, value):
    path = saved / "study.json"
    result = _read(path)
    target = result
    *parents, key = pointer.lstrip("/").split("/")
    for part in parents:
        target = target[int(part) if part.isdigit() else part]
    target[int(key) if key.isdigit() else key] = value
    _write(path, result)
    before = _snapshot(saved)
    err = _error(capsys, 1, "--verify-study", saved)
    assert str(path) in err
    assert pointer.lstrip("/") in err
    assert _snapshot(saved) == before


def test_verify_study_checks_unchanged_summaries_against_file_bytes(saved, capsys):
    child = saved / "seed-23"
    episode = child / "data/episode_0000.json"
    payload = _read(episode)
    payload["beliefs"][0][0] += 0.5
    _write(episode, payload)
    assert _cli(capsys, "--verify", child)["verified"]
    assert "/runs/1/evidence_sha256" in _error(capsys, 1, "--verify-study", saved)


def test_verify_study_reports_invalid_child_before_stale_digest(saved, capsys):
    path = saved / "seed-23/checkpoints/final_checkpoint.pt"
    path.write_bytes(b"invalid")
    assert str(path) in _error(capsys, 1, "--verify-study", saved)


def test_verify_study_refuses_different_valid_child_settings(saved, capsys):
    child = saved / "seed-23"
    child.rename(saved.parent / "preserved")
    path = saved.parent / "other.json"
    _write(path, {**_SETTINGS, "extra": {"nested": [1, 2.0]}})
    _cli(
        capsys,
        "--environment",
        "oscillator",
        "--steps",
        3,
        "--config",
        path,
        "--seed",
        23,
        "--output-root",
        saved,
        "--name",
        child.name,
    )
    assert _cli(capsys, "--verify", child)["verified"]
    assert "/config/extra/nested/0" in _error(capsys, 1, "--verify-study", saved)


def test_verify_rejects_checkpoint_config_scalar_type_change(saved, capsys):
    child = saved / "seed-7"
    path = child / "checkpoints/final_checkpoint.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    state["config"]["extra"]["nested"][0] = 1
    torch.save(state, path)
    assert "/extra/nested/0" in _error(capsys, 1, "--verify", child)


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "extra", "missing", "duplicate"])
def test_verify_study_rejects_ambiguous_or_missing_evidence(saved, capsys, kind):
    if kind == "symlink":
        child = saved / "seed-7"
        child.symlink_to(child.rename(saved.parent / "external"), target_is_directory=True)
    elif kind == "hardlink":
        (saved.parent / "external").hardlink_to(saved / "study.json")
    elif kind == "extra":
        (saved / "seed-42").mkdir()
    elif kind == "missing":
        (saved / "seed-7").rename(saved.parent / "preserved")
    elif kind == "duplicate":
        manifest = saved / "study.json"
        manifest.write_text('{"seeds":[1,2],"seeds":[7,23]}', encoding="utf-8")
    _error(capsys, 1, "--verify-study", saved)


def test_verifier_catches_decimal_changes_below_float_resolution(saved):
    path = saved / "study.json"
    before = _read(path)
    raw = json.dumps(before)
    changed = raw.replace("[true, 2.0]", "[true, 2.0000000000000000001]", 1)
    assert changed != raw and json.loads(changed) == before
    path.write_text(changed, encoding="utf-8")
    with pytest.raises(ValueError, match="disagrees"):
        verify_study(saved)


def _strip_environment_metadata(saved):
    manifest_path = saved / "study.json"
    manifest = _read(manifest_path)
    manifest["schema_version"] = 1
    del manifest["runtime"]
    for row in manifest["runs"]:
        child = saved / row["directory"]
        (child / "metadata/environment.json").unlink()
        row["evidence_sha256"] = evidence_sha256(child, manifest["episodes"])
    _write(manifest_path, manifest)
    return manifest


def test_verify_study_accepts_legacy_manifest_without_environment(saved):
    _strip_environment_metadata(saved)
    verified = verify_study(saved)
    assert verified["schema_version"] == 1
    assert "runtime" not in verified


def test_verify_study_requires_environment_for_current_schema(saved):
    (saved / "seed-7/metadata/environment.json").unlink()
    with pytest.raises(ValueError, match="metadata/environment.json"):
        verify_study(saved)


@pytest.mark.parametrize(
    "key,a,b",
    [
        ("--steps", "1", "3"),
        ("--episodes", "2", "3"),
        ("--environment", "grid", "oscillator"),
    ],
)
def test_study_rejects_repeated_settings(tmp_path, capsys, key, a, b):
    _error(capsys, 2, "--seeds", 7, 9, key, a, key, b, "--output-root", tmp_path)
    assert not list(tmp_path.iterdir())
