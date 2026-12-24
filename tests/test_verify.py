"""End-to-end checks of CLI verification against real saved experiments."""

import json
import math
from contextlib import chdir, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from shutil import copytree

import pytest
import torch

from active_torchference.cli import main

_CONFIG = "config/config.json"
_RUN = "metadata/run.json"
_METRICS = "logs/metrics.json"
_FIRST = "data/episode_0000.json"
_FINAL = "checkpoints/final_checkpoint.pt"
_PERIODIC = "checkpoints/episode_10_checkpoint.pt"


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path, contents):
    path.write_text(json.dumps(contents, allow_nan=False), encoding="utf-8")


def _snapshot(root):
    return {
        path.relative_to(root): (
            path.readlink() if path.is_symlink() else None if path.is_dir() else path.read_bytes()
        )
        for path in root.rglob("*")
    }


def _exit_code(args):
    try:
        return main(args)
    except SystemExit as exc:
        return exc.code


def _generate(root, environment, *, episodes=1, steps=3, deterministic=False, **config):
    root = root.resolve()
    settings = root / "input.json"
    _write_json(
        settings,
        {
            "seed": 19,
            "hidden_dim": 1,
            "obs_dim": 2,
            "action_dim": 2,
            "num_belief_iterations": 1,
            "num_policy_iterations": 1,
            "num_rollouts": 1,
            "horizon": 1,
            **config,
        },
    )
    args = [
        "--environment",
        environment,
        "--config",
        str(settings),
        "--episodes",
        str(episodes),
        "--steps",
        str(steps),
        "--output-root",
        str(root),
        "--name",
        "source",
    ]
    if deterministic:
        args.append("--deterministic")
    stdout, stderr = StringIO(), StringIO()
    with torch.random.fork_rng(devices=[]), redirect_stdout(stdout), redirect_stderr(stderr):
        status = _exit_code(args)
    assert status == 0, stderr.getvalue()
    assert not stderr.getvalue()
    original = json.loads(stdout.getvalue())
    return Path(original["experiment_dir"]), original


def _verify(source, capsys):
    with chdir(source.parent), torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(101)
        rng_before = torch.get_rng_state()
        status = _exit_code(["--verify", str(source)])
        assert torch.equal(torch.get_rng_state(), rng_before)
    streams = capsys.readouterr()
    assert status == 0, streams.err
    assert not streams.err
    return json.loads(streams.out)


def _assert_summary(source, original, capsys):
    summary = _verify(source, capsys)
    expected = {**original, "experiment_dir": str(source), "verified": True}
    metrics = _read_json(source / _METRICS)
    assert original["total_steps"] == len(metrics["timesteps"])
    for key in ("vfe", "efe"):
        assert original[f"{key}_mean"] == pytest.approx(
            math.fsum(metrics[key]) / original["total_steps"], rel=1e-12, abs=1e-12
        )
        expected[f"{key}_mean"] = pytest.approx(original[f"{key}_mean"], rel=1e-12, abs=1e-12)
    assert summary == expected
    assert summary["verified"] is True
    return summary


def _assert_invalid(source, path, capsys, *, command="--verify", expected_status=1, workdir=None):
    if workdir is None:
        workdir = source.parent
    before = _snapshot(workdir)
    with chdir(workdir), torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(101)
        rng_before = torch.get_rng_state()
        status = _exit_code([command, str(source)])
        assert torch.equal(torch.get_rng_state(), rng_before)
    streams = capsys.readouterr()
    assert status == expected_status, streams.err
    assert not streams.out
    assert str(path) in streams.err
    assert "Traceback" not in streams.err
    assert _snapshot(workdir) == before
    return streams.err


@pytest.mark.parametrize(
    ("environment", "obs_dim", "action_dim", "dtype", "deterministic"),
    [
        pytest.param("continuous", 3, 1, "float64", False, id="continuous-narrow-action"),
        pytest.param("grid", 1, 2, "float16", True, id="projected-grid"),
        pytest.param("oscillator", 3, 4, "float16", True, id="oscillator-wide-action"),
    ],
)
def test_verify_short_run(tmp_path, capsys, environment, obs_dim, action_dim, dtype, deterministic):
    source, original = _generate(
        tmp_path,
        environment,
        obs_dim=obs_dim,
        action_dim=action_dim,
        dtype=dtype,
        deterministic=deterministic,
    )
    episode = _read_json(source / _FIRST)
    if environment != "grid":
        assert (episode["steps"], episode["done"]) == (3, False)
    _assert_summary(source, original, capsys)


def _episodes(source):
    return sorted((source / "data").glob("episode_*.json"))


@pytest.fixture(scope="module")
def padded_grid_run(tmp_path_factory):
    # Select a seeded real run with an early goal and a longer trajectory,
    # without depending on where a particular PyTorch build draws its resets.
    for seed in (19, 23, 41, 83):
        source, original = _generate(
            tmp_path_factory.mktemp("verify-padded-grid"),
            "grid",
            episodes=11,
            steps=8,
            obs_dim=4,
            action_dim=3,
            dtype="bfloat16",
            seed=seed,
        )
        lengths = {_read_json(path)["steps"] for path in _episodes(source)}
        if len(lengths) > 1 and max(lengths) >= 3:
            return source, original
    pytest.fail("seeded grid trials did not produce unequal episode lengths")


def test_verify_relocated_grid_preserves_tree_and_reports_step_weighted_means(
    tmp_path, capsys, padded_grid_run
):
    original_path, original = padded_grid_run
    parent = tmp_path.resolve()
    source = copytree(original_path, parent / "original-location")
    before_move = _snapshot(source)
    source = source.rename(parent / "relocated-run")
    assert not (parent / "original-location").exists()
    assert _snapshot(source) == before_move
    before_verify = _snapshot(parent)

    episodes = [_read_json(path) for path in _episodes(source)]
    assert len({episode["steps"] for episode in episodes}) > 1
    summary = _assert_summary(source, original, capsys)
    assert any(
        summary[f"{metric}_mean"]
        != pytest.approx(
            math.fsum(episode[f"avg_{metric}"] for episode in episodes) / len(episodes)
        )
        for metric in ("vfe", "efe")
    )
    assert _snapshot(parent) == before_verify


@pytest.mark.parametrize(
    ("environment", "cutoff"), [("grid", 50), ("continuous", 100), ("oscillator", 200)]
)
def test_verify_native_environment_cutoff(tmp_path, capsys, environment, cutoff):
    # A stationary grid can start on its goal. Select a seed actually exercising
    # the cutoff rather than pinning the random start to a particular coordinate.
    for seed in ((19, 23, 41, 83) if environment == "grid" else (19,)):
        trial = tmp_path / str(seed)
        trial.mkdir()
        source, original = _generate(
            trial,
            environment,
            steps=cutoff + 1,
            deterministic=True,
            obs_dim=3,
            learning_rate_policy=0.0,
            seed=seed,
        )
        path = source / _FIRST
        episode = _read_json(path)
        if episode["steps"] == cutoff:
            break
    assert (episode["steps"], episode["done"]) == (cutoff, True)
    _assert_summary(source, original, capsys)

    episode["done"] = False
    _write_json(path, episode)
    _assert_invalid(source, path, capsys)


@pytest.fixture(scope="module")
def oscillator_run(tmp_path_factory):
    source, _ = _generate(
        tmp_path_factory.mktemp("verify-oscillator"), "oscillator", episodes=11, deterministic=True
    )
    return source


@pytest.fixture
def oscillator_evidence(tmp_path, oscillator_run):
    return copytree(oscillator_run, tmp_path.resolve() / "evidence")


@pytest.fixture(scope="module")
def short_oscillator_run(tmp_path_factory):
    return _generate(tmp_path_factory.mktemp("verify-short-oscillator"), "oscillator")


@pytest.mark.parametrize("problem", ["movement", "coordinate", "padding", "distance"])
def test_verify_rejects_impossible_grid_records(tmp_path, capsys, padded_grid_run, problem):
    source = copytree(padded_grid_run[0], tmp_path.resolve() / "evidence")
    if problem == "distance":
        path = source / _METRICS
        metrics = _read_json(path)
        distances = metrics["distance_to_goal"]
        distances[0] += 1 if distances[0] < 8 else -1
        _write_json(path, metrics)
    else:
        for path in _episodes(source):
            episode = _read_json(path)
            if episode["steps"] >= 3:
                break
        else:
            pytest.fail("the seeded grid fixture must contain a multi-step trajectory")
        if problem == "movement":
            before, after = (row[0] for row in episode["observations"][:2])
            movement = 0.0
            if before == after:
                movement = 1.0 if before < 0.7 else -1.0
            episode["actions"][1][0] = movement
        elif problem == "coordinate":
            episode["observations"][0][0] = 0.1
        else:
            episode["observations"][0][2] = 0.5
        _write_json(path, episode)
    _assert_invalid(source, path, capsys)


def test_verify_rejects_wrong_continuous_goal(tmp_path, capsys):
    source, _ = _generate(tmp_path, "continuous", obs_dim=3, action_dim=1)
    path = source / _FIRST
    episode = _read_json(path)
    episode["preferred_observations"][0][1] = 0.0
    _write_json(path, episode)
    _assert_invalid(source, path, capsys)


@pytest.mark.parametrize("stationary", [False, True], ids=["moving", "stationary"])
def test_verify_bounds_continuous_distance_changes(tmp_path, capsys, stationary):
    source, original = _generate(
        tmp_path,
        "continuous",
        steps=2,
        obs_dim=3,
        action_dim=4,
        deterministic=stationary,
        learning_rate_policy=0.0 if stationary else 0.05,
        dtype="float64" if stationary else "bfloat16",
    )
    _assert_summary(source, original, capsys)

    path = source / _METRICS
    metrics = _read_json(path)
    distances = metrics["distance_to_goal"]
    if stationary:
        assert distances[1] == distances[0]
        distances[1] = math.nextafter(distances[0], math.inf)
    else:
        episode_path = source / _FIRST
        episode = _read_json(episode_path)
        action = episode["actions"][1]
        action[-1] = 100.0  # The fourth coordinate is not applied in this environment.
        _write_json(episode_path, episode)
        _assert_summary(source, original, capsys)
        distances[1] = distances[0] + 0.1 * math.hypot(*action[:3]) + 1.0
    _write_json(path, metrics)
    stderr = _assert_invalid(source, path, capsys)
    assert f"{Path(_FIRST).name} step 1" in stderr
    assert "more than allowed by movement norm" in stderr


@pytest.mark.parametrize("next_distance", [0.375, 0.25], ids=["unequal-radii", "equal-radii"])
def test_verify_rejects_continuous_movement_exceeding_both_radii(tmp_path, capsys, next_distance):
    source, _ = _generate(
        tmp_path,
        "continuous",
        deterministic=True,
        learning_rate_policy=0.0,
        obs_dim=3,
        action_dim=1,
        dtype="float64",
    )
    episode_path = source / _FIRST
    episode = _read_json(episode_path)
    episode["actions"][1][0] = 10.0
    _write_json(episode_path, episode)

    path = source / _METRICS
    metrics = _read_json(path)
    metrics["distance_to_goal"] = [0.25, next_distance, next_distance]
    _write_json(path, metrics)
    stderr = _assert_invalid(source, path, capsys)
    assert f"{Path(_FIRST).name} step 1" in stderr
    assert "exceeds the sum of consecutive distance_to_goal values" in stderr


@pytest.mark.parametrize("problem", ["early-done", "phase", "distance"])
def test_verify_rejects_impossible_oscillator_records(oscillator_evidence, capsys, problem):
    source = oscillator_evidence
    if problem == "distance":
        path = source / _METRICS
        metrics = _read_json(path)
        metrics["distance_to_goal"][1] += 1.0
        _write_json(path, metrics)
    else:
        path = source / _FIRST
        episode = _read_json(path)
        if problem == "early-done":
            episode["done"] = True
        else:
            episode["preferred_observations"][0] = episode["preferred_observations"][1]
        _write_json(path, episode)
    _assert_invalid(source, path, capsys)


@pytest.mark.parametrize("metric", ["vfe", "efe"])
def test_verify_reconciles_episode_totals_with_step_metrics(oscillator_evidence, capsys, metric):
    source = oscillator_evidence
    path = source / _METRICS
    metrics = _read_json(path)
    # Opposite offsets cancel across the run but break individual episode totals.
    metrics[metric][0] += 1.0
    metrics[metric][_read_json(source / _FIRST)["steps"]] -= 1.0
    _write_json(path, metrics)
    _assert_invalid(source, path, capsys)


def test_verify_requires_timestep_resets(oscillator_evidence, capsys):
    source = oscillator_evidence
    path = source / _METRICS
    metrics = _read_json(path)
    boundary = _read_json(source / _FIRST)["steps"]
    metrics["timesteps"][boundary] = boundary
    _write_json(path, metrics)
    _assert_invalid(source, path, capsys)


@pytest.mark.parametrize("tail", ["missing", "extra"])
def test_verify_requires_exact_timestep_count(oscillator_evidence, capsys, tail):
    source = oscillator_evidence
    path = source / _METRICS
    metrics = _read_json(path)
    # Keep the series lengths equal to one another, but not to the episodes.
    for key in ("timesteps", "vfe", "efe", "distance_to_goal"):
        if tail == "missing":
            metrics[key].pop()
        else:
            metrics[key].append(metrics[key][-1])
    _write_json(path, metrics)
    assert "timesteps disagree with the sequence of episode lengths" in _assert_invalid(
        source, path, capsys
    )


@pytest.mark.parametrize("tail", ["missing", "extra"])
def test_verify_identifies_mismatched_timesteps(tmp_path, capsys, short_oscillator_run, tail):
    saved, _ = short_oscillator_run
    source = copytree(saved, tmp_path.resolve() / "evidence")
    path = source / _METRICS
    metrics = _read_json(path)
    assert metrics["timesteps"] == [0, 1, 2]
    if tail == "missing":
        metrics["timesteps"].pop()
    else:
        metrics["timesteps"].append(3)
    _write_json(path, metrics)

    diagnostic = _assert_invalid(source, path, capsys)
    assert "timesteps" in diagnostic
    assert "vfe" not in diagnostic


@pytest.mark.parametrize("problem", ["missing", "unexpected", "symbolic-link", "hard-link"])
def test_verify_requires_exact_regular_episode_files(oscillator_evidence, capsys, problem):
    source = oscillator_evidence
    path = source / _FIRST
    if problem == "missing":
        path.unlink()
    elif problem == "unexpected":
        extra = source / "data/episode_0011.json"
        extra.write_bytes(path.read_bytes())
        path = extra
    elif problem == "symbolic-link":
        target = path.rename(source.parent / "external-episode.json")
        path.symlink_to(target)
    else:
        (source.parent / "external-episode.json").hardlink_to(path)
    _assert_invalid(source, path, capsys)


@pytest.mark.parametrize(("command", "expected_status"), [("--verify", 1), ("--replay", 2)])
@pytest.mark.parametrize(
    "suffix", ["", "data/..", "data/../data/.."], ids=["direct", "via-child", "via-child-twice"]
)
def test_cli_rejects_linked_saved_root(
    tmp_path, capsys, short_oscillator_run, command, expected_status, suffix
):
    saved, _ = short_oscillator_run
    root = tmp_path.resolve()
    source = copytree(saved, root / "evidence")
    alias = root / "alias"
    alias.symlink_to(source, target_is_directory=True)
    operand = alias / suffix

    diagnostic = _assert_invalid(
        operand, operand, capsys, command=command, expected_status=expected_status, workdir=root
    )
    assert "symlink is not allowed" in diagnostic
    if suffix:
        assert str(alias) in diagnostic.replace(str(operand), "")


@pytest.mark.parametrize("command", ["--verify", "--replay"])
@pytest.mark.parametrize(
    "operand",
    [
        pytest.param("../evidence", id="leading-parent"),
        pytest.param("../evidence/data/..", id="real-root-via-child"),
        pytest.param("../../alias/../evidence/data/..", id="parent-alias-via-child"),
        pytest.param("../canceled-alias/../evidence", id="canceled-alias"),
        pytest.param("../canceled-alias/../evidence/data/..", id="canceled-alias-via-child"),
    ],
)
def test_cli_accepts_saved_root_spellings(tmp_path, capsys, short_oscillator_run, command, operand):
    saved, original = short_oscillator_run
    root = tmp_path.resolve()
    storage = root / "storage"
    source = copytree(saved, storage / "evidence")
    sibling = storage / "sibling"
    sibling.mkdir()
    # The parent of the alias's target is storage, not the alias's lexical parent.
    (root / "alias").symlink_to(sibling, target_is_directory=True)
    (storage / "canceled-alias").symlink_to(source, target_is_directory=True)

    args = [command, operand]
    inspected = root
    output = root / "replay-output"
    if command == "--replay":
        output.mkdir()
        args.extend(["--output-root", str(output)])
        inspected = storage
    before = _snapshot(inspected)
    with chdir(sibling), torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(101)
        rng_before = torch.get_rng_state()
        status = _exit_code(args)
        if command == "--verify":
            assert torch.equal(torch.get_rng_state(), rng_before)

    streams = capsys.readouterr()
    assert status == 0, streams.err
    assert streams.err == ""
    summary = json.loads(streams.out)
    assert summary["total_steps"] == original["total_steps"]
    if command == "--verify":
        assert summary["verified"] is True
    else:
        replay = Path(summary["experiment_dir"])
        assert replay.is_relative_to(output)
        assert (replay / _FIRST).is_file()
    assert _snapshot(inspected) == before


@pytest.mark.parametrize("artifact", [_CONFIG, _RUN])
@pytest.mark.parametrize(("command", "expected_status"), [("--verify", 1), ("--replay", 2)])
def test_cli_rejects_hard_linked_saved_settings(
    oscillator_evidence, capsys, artifact, command, expected_status
):
    source = oscillator_evidence
    path = source / artifact
    (source.parent / "external-settings.json").hardlink_to(path)
    stderr = _assert_invalid(source, path, capsys, command=command, expected_status=expected_status)
    assert "hard link" in stderr


@pytest.mark.parametrize(
    ("artifact", "problem"), [(_FIRST, "syntax"), (_METRICS, "duplicate"), (_METRICS, "overflow")]
)
def test_verify_rejects_invalid_json_records(oscillator_evidence, capsys, artifact, problem):
    source = oscillator_evidence
    path = source / artifact
    if problem == "syntax":
        contents = path.read_text(encoding="utf-8").rstrip()[:-1]
    elif problem == "duplicate":
        valid = path.read_text(encoding="utf-8")
        contents = '{"custom": {},' + valid[1:]
    else:
        metrics = _read_json(path)
        metrics["vfe"][0] = "OVERFLOW"
        contents = json.dumps(metrics).replace('"OVERFLOW"', "1e309", 1)
    path.write_text(contents, encoding="utf-8")
    _assert_invalid(source, path, capsys)


def test_verify_rejects_episode_count_beyond_recorded_evidence(oscillator_evidence, capsys):
    source = oscillator_evidence
    path = source / _RUN
    settings = _read_json(path)
    settings["episodes"] = 10**30
    _write_json(path, settings)
    _assert_invalid(source, path, capsys)


@pytest.mark.parametrize("artifact", [_FINAL, _PERIODIC], ids=["final", "periodic"])
@pytest.mark.parametrize("problem", ["missing", "unreadable", "wrong-episode"])
def test_verify_reconciles_saved_checkpoints(oscillator_evidence, capsys, artifact, problem):
    source = oscillator_evidence
    path = source / artifact
    if problem == "missing":
        path.unlink()
    elif problem == "unreadable":
        path.write_bytes(b"not a PyTorch checkpoint")
    else:
        own_state = torch.load(path, map_location="cpu", weights_only=True)
        other_path = source / (_PERIODIC if artifact == _FINAL else _FINAL)
        other_state = torch.load(other_path, map_location="cpu", weights_only=True)
        assert own_state["beliefs"]["mean"] != other_state["beliefs"]["mean"]
        path.write_bytes(other_path.read_bytes())
    _assert_invalid(source, path, capsys)


@pytest.mark.parametrize(
    ("artifact", "other", "model"),
    [(_FINAL, _PERIODIC, "generative"), (_PERIODIC, _FINAL, "transition")],
)
def test_verify_rejects_changed_checkpoint_weights(
    oscillator_evidence, capsys, artifact, other, model
):
    source = oscillator_evidence
    path = source / artifact
    state = torch.load(path, map_location="cpu", weights_only=True)
    weight = next(iter(state["models"][model].values()))
    weight.view(-1)[0] += 0.5
    torch.save(state, path)
    assert str(source / other) in _assert_invalid(source, path, capsys)


@pytest.fixture(scope="module")
def final_periodic_run(tmp_path_factory):
    return _generate(
        tmp_path_factory.mktemp("verify-final-periodic"),
        "oscillator",
        episodes=20,
        steps=1,
        deterministic=True,
    )


@pytest.mark.parametrize(
    ("section", "field"), [("beliefs", "log_std"), ("policy", "action_log_std")]
)
def test_verify_checks_complete_state_at_final_periodic_save(
    tmp_path, capsys, final_periodic_run, section, field
):
    original_path, original = final_periodic_run
    source = copytree(original_path, tmp_path.resolve() / "evidence")
    _assert_summary(source, original, capsys)

    path = source / _FINAL
    state = torch.load(path, map_location="cpu", weights_only=True)
    state[section][field][0] += 0.25  # Leave the logged belief and deterministic action intact.
    torch.save(state, path)
    periodic = source / "checkpoints/episode_20_checkpoint.pt"
    assert str(periodic) in _assert_invalid(source, path, capsys)


def test_verify_checks_mapping_key_types_at_final_periodic_save(
    tmp_path, capsys, final_periodic_run
):
    original_path, original = final_periodic_run
    source = copytree(original_path, tmp_path.resolve() / "evidence")
    periodic = source / "checkpoints/episode_20_checkpoint.pt"
    final = source / _FINAL
    for path in (periodic, final):
        state = torch.load(path, map_location="cpu", weights_only=True)
        state["additional_state"] = {"nested": [{True: "on"}]}
        torch.save(state, path)
    _assert_summary(source, original, capsys)

    state["additional_state"]["nested"][0] = {1: "on"}
    torch.save(state, final)
    assert f"checkpoint state disagrees with {periodic}" in _assert_invalid(source, final, capsys)


def test_verify_accepts_shared_references_at_final_periodic_save(
    tmp_path, capsys, final_periodic_run
):
    original_path, original = final_periodic_run
    source = copytree(original_path, tmp_path.resolve() / "evidence")
    shared = {"samples": [1, 2]}
    for artifact, children in (
        (_FINAL, [shared, shared]),
        ("checkpoints/episode_20_checkpoint.pt", [{"samples": [1, 2]}, {"samples": [1, 2]}]),
    ):
        path = source / artifact
        state = torch.load(path, map_location="cpu", weights_only=True)
        state["additional_state"] = children
        torch.save(state, path)

    _assert_summary(source, original, capsys)


def test_verify_checks_final_deterministic_action_against_checkpoint(oscillator_evidence, capsys):
    source = oscillator_evidence
    path = source / _FINAL
    state = torch.load(path, map_location="cpu", weights_only=True)
    state["policy"]["action_mean"][0] += 1.0
    torch.save(state, path)
    _assert_invalid(source, path, capsys)


def test_verify_accelerator_authored_run_on_cpu(tmp_path, capsys):
    source, original = _generate(tmp_path, "continuous", obs_dim=3, action_dim=1)
    config_path = source / _CONFIG
    checkpoint_path = source / _FINAL
    config = _read_json(config_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert config == checkpoint["config"]
    # Preserve every recorded value and tensor, but record a CUDA device that a
    # normal test host cannot use. Checking the evidence must not replay there.
    config["device"] = "cuda:99"
    checkpoint["config"] = config
    _write_json(config_path, config)
    environment_path = source / "metadata/environment.json"
    environment = _read_json(environment_path)
    environment["device"] = "cuda:99"
    _write_json(environment_path, environment)
    torch.save(checkpoint, checkpoint_path)
    before = _snapshot(source.parent)
    _assert_summary(source, original, capsys)
    assert _snapshot(source.parent) == before
