"""Tests for unified output management."""

import pytest

from active_torchference.output_manager import OutputManager, reserve_run_directory


@pytest.mark.parametrize("fresh", [False, True])
def test_output_manager_layout(tmp_path, fresh):
    experiment_name = "balance_e1.0_p0.5"
    if fresh:
        output_mgr = OutputManager.new_run(experiment_name, output_root=tmp_path)
    else:
        output_mgr = OutputManager(tmp_path, experiment_name)
    experiment_dir = tmp_path / experiment_name
    filenames = {
        "config": "config.json",
        "logs": "metrics.json",
        "checkpoints": "final_checkpoint.pt",
        "visualizations": "summary.png",
        "animations": "trajectory_animation.gif",
        "data": "episode_0000.json",
        "metadata": "run.json",
    }

    assert output_mgr.get_experiment_summary() == {
        "experiment_name": experiment_name,
        "output_root": str(tmp_path),
        "experiment_dir": str(experiment_dir),
        "subdirectories": {name: str(experiment_dir / name) for name in filenames},
    }
    assert {path.name for path in experiment_dir.iterdir() if path.is_dir()} == set(filenames)
    for category, filename in filenames.items():
        assert output_mgr.get_path(category, filename) == experiment_dir / category / filename


def test_generated_names_reserve_distinct_directories(tmp_path):
    first = OutputManager(tmp_path)
    second = OutputManager(tmp_path)

    assert first.experiment_name != second.experiment_name
    assert first.experiment_dir.is_dir()
    assert second.experiment_dir.is_dir()


def test_exclusive_reservation_preserves_existing_experiment(tmp_path):
    output_mgr = OutputManager(tmp_path, "trial", exist_ok=False)
    existing_file = output_mgr.get_path("metadata", "run.json")
    existing_file.write_text("{}", encoding="utf-8")

    with pytest.raises(FileExistsError):
        OutputManager(tmp_path, "trial", exist_ok=False)

    reused = OutputManager(tmp_path, "trial")
    assert reused.get_path("metadata", "run.json").read_text(encoding="utf-8") == "{}"


def test_new_run_preserves_previous_runs(tmp_path):
    root = tmp_path / "output"
    first = OutputManager.new_run("trial", output_root=root)
    assert first.experiment_dir == root / "trial"
    original = first.get_path("logs", "metrics.json")
    original.write_text("original", encoding="utf-8")

    second = OutputManager.new_run("trial", output_root=root)
    assert second.experiment_dir.parent == root
    assert second.experiment_dir.name.startswith("trial-")
    second_metrics = second.get_path("logs", "metrics.json")
    assert not second_metrics.exists()
    second_metrics.write_text("second", encoding="utf-8")

    third = OutputManager.new_run("trial", output_root=root)
    assert third.experiment_dir.parent == root
    assert third.experiment_dir.name.startswith("trial-")
    assert third.experiment_dir != second.experiment_dir
    assert original.read_text(encoding="utf-8") == "original"
    assert second_metrics.read_text(encoding="utf-8") == "second"


def test_reserve_run_directory_preserves_previous_sweep(tmp_path):
    root = tmp_path / "output"
    name = "epistemic_pragmatic_comparison"
    first = reserve_run_directory(name, output_root=root)
    assert first == root / name
    assert list(first.iterdir()) == []
    summary = first / "comparison_summary.png"
    summary.write_bytes(b"previous summary")
    previous_run = OutputManager.new_run("balance_e1.9_p0.1", output_root=first)
    checkpoint = previous_run.get_path("checkpoints", "final_checkpoint.pt")
    checkpoint.write_bytes(b"previous checkpoint")

    second = reserve_run_directory(name, output_root=root)
    assert second.parent == root
    assert second.name.startswith(f"{name}-")
    assert list(second.iterdir()) == []
    assert summary.read_bytes() == b"previous summary"
    assert checkpoint.read_bytes() == b"previous checkpoint"


def test_output_manager_invalid_category(tmp_path):
    output_mgr = OutputManager(tmp_path, "trial")
    with pytest.raises(ValueError, match="Unknown category"):
        output_mgr.get_path("invalid_category", "file.txt")


@pytest.mark.parametrize(
    "invalid",
    [
        "",
        " ",
        ".",
        "..",
        ".. ",
        "../escape",
        "a/../escape",
        "a/file",
        r"..\escape",
        r"a\file",
        "C:escape",
    ],
)
def test_names_must_be_single_components(tmp_path, invalid):
    root = tmp_path / "output"
    with pytest.raises(ValueError, match="Experiment name"):
        OutputManager(root, invalid)
    with pytest.raises(ValueError):
        OutputManager.new_run(invalid, output_root=root)
    with pytest.raises(ValueError):
        reserve_run_directory(invalid, output_root=root)
    assert not root.exists()

    output_mgr = OutputManager(root, "trial")
    with pytest.raises(ValueError, match="Output filename"):
        output_mgr.get_path("logs", invalid)


def test_absolute_names_are_rejected(tmp_path):
    root = tmp_path / "output"
    absolute = str(tmp_path / "escape")
    with pytest.raises(ValueError, match="Experiment name"):
        OutputManager(root, absolute)

    output_mgr = OutputManager(root, "trial")
    with pytest.raises(ValueError, match="Output filename"):
        output_mgr.get_path("logs", absolute)


def test_experiment_symlink_is_rejected(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    root = tmp_path / "output"
    root.mkdir()
    (root / "trial").symlink_to(outside, target_is_directory=True)

    with pytest.raises(ValueError, match="symlink"):
        OutputManager(root, "trial")
    assert not list(outside.iterdir())


@pytest.mark.parametrize("target_exists", [False, True])
def test_new_run_does_not_reuse_symlink(tmp_path, target_exists):
    outside = tmp_path / "outside"
    if target_exists:
        outside.mkdir()
    root = tmp_path / "output"
    root.mkdir()
    symlink = root / "trial"
    symlink.symlink_to(outside, target_is_directory=True)

    output_mgr = OutputManager.new_run("trial", output_root=root)

    assert output_mgr.experiment_dir.parent == root
    assert output_mgr.experiment_dir.name.startswith("trial-")
    assert output_mgr.logs_dir.is_dir()
    assert symlink.readlink() == outside
    if target_exists:
        assert list(outside.iterdir()) == []
    else:
        assert not outside.exists()


def test_get_path_rejects_symlinked_file_and_category(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    output_mgr = OutputManager(tmp_path / "output", "trial")
    metrics_path = output_mgr.get_path("logs", "metrics.json")
    metrics_path.symlink_to(outside / "metrics.json")

    with pytest.raises(ValueError, match="symlink"):
        output_mgr.get_path("logs", "metrics.json")

    metrics_path.unlink()
    output_mgr.logs_dir.rmdir()
    output_mgr.logs_dir.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        output_mgr.get_path("logs", "metrics.json")


def test_output_manager_list_experiments(tmp_path):
    assert OutputManager.list_experiments(tmp_path / "missing") == []
    (tmp_path / "unrelated.txt").touch()
    OutputManager(tmp_path, "exp1")
    OutputManager(tmp_path, "exp2")

    assert set(OutputManager.list_experiments(tmp_path)) == {"exp1", "exp2"}
