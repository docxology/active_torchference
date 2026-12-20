"""Paired environmental inputs must be independent of the agent's Torch draws."""

import json
from pathlib import Path

import pytest
import torch

from active_torchference import Config, ContinuousEnvironment, GridWorld, OscillatorEnvironment
from active_torchference.cli import main
from active_torchference.study import run_study, verify_study
from active_torchference.study_comparison import compare_studies

_MODE = "cpu-episode-v1"
_FAST = {
    "num_belief_iterations": 1,
    "num_policy_iterations": 1,
    "horizon": 1,
    "num_rollouts": 1,
}


def _generator(seed, episode):
    # Compute the documented stream directly, without using the implementation.
    key = (seed ^ ((episode + 1) * 0x9E3779B9)) & 0xFFFFFFFF
    return torch.Generator(device="cpu").manual_seed(key)


def _normal(generator, dtype):
    return torch.randn(2, dtype=torch.float64, generator=generator).to(dtype)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False), encoding="utf-8")


def _cli(capsys, *args):
    assert main(list(map(str, args))) == 0
    streams = capsys.readouterr()
    assert not streams.err
    return json.loads(streams.out)


def _error(capsys, code, *args):
    with pytest.raises(SystemExit) as exc:
        main(list(map(str, args)))
    assert exc.value.code == code
    streams = capsys.readouterr()
    assert not streams.out and streams.err and "Traceback" not in streams.err
    return streams.err


@pytest.mark.parametrize("kind", [ContinuousEnvironment, OscillatorEnvironment, GridWorld])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_private_environment_draws_by_episode(kind, dtype):
    config = Config(dtype=dtype)
    seed = 2**32 - 1
    env = kind(config, episode_seed=seed)
    with torch.random.fork_rng(devices=[]):
        for episode, length in enumerate([2, 1, 5]):
            torch.rand(17 + episode)
            before = torch.get_rng_state()
            observation = env.reset()
            generator = _generator(seed, episode)
            if kind is GridWorld:
                xy = torch.randint(0, 5, (2,), generator=generator)
                expected = (xy.to(torch.float64) / 5).to(dtype)
                assert torch.equal(observation, expected)
                assert torch.equal(before, torch.get_rng_state())
                continue

            initial = torch.zeros(2, dtype=dtype)
            if kind is ContinuousEnvironment:
                initial = _normal(generator, dtype) * 0.5
            assert torch.equal(env.state, initial)
            assert torch.equal(observation, initial + _normal(generator, dtype) * 0.1)
            assert torch.equal(before, torch.get_rng_state())
            for step in range(length):
                torch.randn(20 + step)
                before = torch.get_rng_state()
                observation, _ = env.step(torch.zeros(2, dtype=dtype))
                assert torch.equal(observation, initial + _normal(generator, dtype) * 0.1)
                assert torch.equal(before, torch.get_rng_state())


def test_legacy_environments_still_share_default_generator():
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(93)
        env = ContinuousEnvironment(Config())
        actual = env.reset()
        torch.default_generator.manual_seed(93)
        state = torch.randn(2) * 0.5
        noise = torch.randn_like(state) * 0.1
        assert torch.equal(actual, state + noise)


def _assert_draws(trial, seed, environment, episodes):
    """Reconstruct resets and each additive noise draw from saved actions."""
    for index in range(episodes):
        episode = _read(trial / f"data/episode_{index:04d}.json")
        generator = _generator(seed, index)
        if environment == "grid":
            xy = torch.randint(0, 5, (2,), generator=generator)
            initial = xy.to(torch.float64).div(5).float()
        else:
            position = torch.zeros(2)
            if environment == "continuous":
                position = _normal(generator, torch.float32) * 0.5
            initial = position + _normal(generator, torch.float32) * 0.1
        assert episode["initial_observation"] == initial.tolist()
        for action, saved in zip(episode["actions"], episode["observations"], strict=True):
            a = torch.tensor(action)
            if environment == "grid":
                xy = (xy + (a > 0.5).int() - (a < -0.5).int()).clamp(0, 4)
                expected = xy.to(torch.float64).div(5).float()
            else:
                position.add_(a, alpha=0.1)
                expected = position + _normal(generator, torch.float32) * 0.1
            assert saved == expected.tolist()


@pytest.mark.parametrize("environment", ["continuous", "oscillator", "grid"])
def test_study_controls_inputs_across_model_and_sampling_changes(tmp_path, capsys, environment):
    settings = tmp_path / "settings.json"
    _write(settings, {**_FAST, "hidden_dim": 1})
    left = _cli(
        capsys,
        "--seeds",
        19,
        31,
        "--config",
        settings,
        "--environment",
        environment,
        "--episodes",
        3,
        "--steps",
        4,
        "--output-root",
        tmp_path,
        "--isolate-environment",
    )
    right = run_study(
        [31, 19],
        config=Config(**{**_FAST, "hidden_dim": 5, "num_rollouts": 3}),
        environment=environment,
        episodes=3,
        steps=4,
        deterministic=True,
        isolate_environment=True,
        output_root=tmp_path,
    )
    for study in left, right:
        root = Path(study["study_dir"])
        assert _read(root / "study.json")["environment_rng"] == _MODE
        for seed in study["seeds"]:
            trial = root / f"seed-{seed}"
            assert _read(trial / "metadata/run.json")["environment_rng"] == _MODE
            _assert_draws(trial, seed, environment, 3)

    before = torch.get_rng_state()
    result = compare_studies(left["study_dir"], right["study_dir"])
    assert torch.equal(torch.get_rng_state(), before)
    assert result["environment_rng"] == _MODE
    assert result["seeds"] == [19, 31]
    assert {change["pointer"] for change in result["settings_differences"]} == {
        "/config/hidden_dim",
        "/config/num_rollouts",
        "/deterministic",
    }


@pytest.mark.parametrize("environment", ["grid", "continuous", "oscillator"])
def test_unseeded_isolated_run_replays_and_verifies_trajectory(tmp_path, capsys, environment):
    settings = tmp_path / "settings.json"
    _write(settings, _FAST)
    original = _cli(
        capsys,
        "--config",
        settings,
        "--environment",
        environment,
        "--isolate-environment",
        "--episodes",
        2,
        "--steps",
        3,
        "--output-root",
        tmp_path,
    )
    assert 0 <= original["seed"] < 2**32
    assert original["environment_rng"] == _MODE
    trial = Path(original["experiment_dir"])
    assert _cli(capsys, "--verify", trial)["environment_rng"] == _MODE
    replay = _cli(capsys, "--replay", trial, "--output-root", tmp_path)
    assert replay["environment_rng"] == _MODE
    assert _cli(capsys, "--compare", trial, replay["experiment_dir"])["equal"]
    path = trial / "data/episode_0001.json"
    episode = _read(path)
    episode["observations"][0][0] += 0.01
    _write(path, episode)
    assert str(path) in _error(capsys, 1, "--verify", trial)


def test_mixed_modes_refused_and_legacy_shape_unchanged(tmp_path, capsys):
    options = dict(config=Config(**_FAST), environment="oscillator", steps=2, output_root=tmp_path)
    old = run_study([13, 17], **options)
    new = run_study([13, 17], isolate_environment=True, **options)
    left, right = Path(old["study_dir"]), Path(new["study_dir"])
    assert "environment_rng" not in verify_study(left)
    assert "environment_rng" not in _read(left / "seed-13/metadata/run.json")
    assert "environment_rng" in _error(capsys, 1, "--compare-studies", left, right)
    assert "environment_rng" in _error(capsys, 1, "--compare-studies", right, left)
    assert "environment_rng" not in compare_studies(left, left)
    path = right / "study.json"
    manifest = _read(path)
    del manifest["environment_rng"]
    _write(path, manifest)
    assert "/environment_rng" in _error(capsys, 1, "--verify-study", right)


@pytest.mark.parametrize("invalid", [None, False, "cpu-episode-v2", []])
def test_rejects_invalid_saved_stream_before_replay(tmp_path, capsys, invalid):
    result = run_study([7, 23], config=Config(**_FAST), steps=1, output_root=tmp_path)
    trial = Path(result["study_dir"]) / "seed-7"
    path = trial / "metadata/run.json"
    _write(path, {**_read(path), "environment_rng": invalid})
    assert "environment_rng" in _error(capsys, 1, "--verify", trial)
    dest = tmp_path / "replays"
    assert "environment_rng" in _error(capsys, 2, "--replay", trial, "--output-root", dest)
    assert not dest.exists()


@pytest.mark.parametrize(
    "args",
    [
        ["--seed", -1],
        ["--seed", 2**32],
        ["--verify", "a"],
        ["--replay", "a"],
        ["--verify-study", "a"],
        ["--compare", "a", "b"],
        ["--compare-studies", "a", "b"],
        ["--isolate-environment"],
    ],
)
def test_invalid_isolation_cli_before_io(tmp_path, capsys, monkeypatch, args):
    monkeypatch.chdir(tmp_path)
    _error(capsys, 2, "--isolate-environment", *args)
    assert not list(tmp_path.iterdir())


def test_invalid_isolation_setting_or_device_before_io(tmp_path, capsys):
    options = dict(seeds=[0, 1], output_root=tmp_path)
    with pytest.raises(ValueError, match="isolate_environment"):
        run_study(**options, isolate_environment=1)
    with pytest.raises(ValueError, match="CPU"):
        run_study(**options, config=Config(device="cuda"), isolate_environment=True)
    assert not list(tmp_path.iterdir())
    settings = tmp_path / "gpu.json"
    _write(settings, {"device": "cuda"})
    dest = tmp_path / "runs"
    err = _error(capsys, 2, "--isolate-environment", "--config", settings, "--output-root", dest)
    assert "CPU" in err and not dest.exists()


@pytest.mark.parametrize("problem", ["missing", "altered", "boolean"])
def test_isolated_reset_input_is_required_and_reconstructed(tmp_path, capsys, problem):
    study = run_study(
        [7, 12],
        config=Config(**_FAST),
        episodes=2,
        steps=1,
        output_root=tmp_path,
        isolate_environment=True,
    )
    trial = Path(study["study_dir"]) / "seed-7"
    path = trial / "data/episode_0001.json"
    episode = _read(path)
    if problem == "missing":
        del episode["initial_observation"]
    elif problem == "altered":
        episode["initial_observation"][1] += 0.5
    else:
        episode["initial_observation"][0] = False
    _write(path, episode)
    err = _error(capsys, 1, "--verify", trial)
    assert "initial_observation" in err and str(path) in err


@pytest.mark.parametrize("problem", ["missing-mode", "missing-seed", "changed-seed", "boolean"])
def test_inconsistent_isolation_settings_block_both_replay_and_verify(tmp_path, capsys, problem):
    study = run_study(
        [1, 2], config=Config(**_FAST), steps=1, output_root=tmp_path, isolate_environment=True
    )
    trial = Path(study["study_dir"]) / "seed-1"
    path = trial / "metadata/run.json"
    options = _read(path)
    assert options["seed"] == options["environment_seed"] == 1
    if problem == "missing-mode":
        del options["environment_rng"]
    elif problem == "missing-seed":
        del options["environment_seed"]
    else:
        options["environment_seed"] = True if problem == "boolean" else 2
    _write(path, options)
    assert "environment_" in _error(capsys, 1, "--verify", trial)
    dest = tmp_path / "new"
    assert "environment_" in _error(capsys, 2, "--replay", trial, "--output-root", dest)
    assert not dest.exists()


def test_removal_of_both_stream_settings_conflicts_with_saved_reset(tmp_path, capsys):
    study = run_study(
        [7, 12], config=Config(**_FAST), steps=1, output_root=tmp_path, isolate_environment=True
    )
    trial = Path(study["study_dir"]) / "seed-7"
    path = trial / "metadata/run.json"
    options = _read(path)
    del options["environment_seed"], options["environment_rng"]
    _write(path, options)
    assert "initial_observation" in _error(capsys, 1, "--verify", trial)


@pytest.mark.parametrize(
    "args",
    [
        ["--html", "a.html", "--html", "b.html"],
        ["--html", "a.html", "--isolate-environment"],
        ["--html", "a.html", "--report-study", "x"],
        ["--html", "a.html", "--output-root", "out"],
        ["--html", "a.html", "--compare-studies", "a", "b"],
    ],
)
def test_paired_report_refuses_ambiguous_cli_before_io(tmp_path, capsys, monkeypatch, args):
    monkeypatch.chdir(tmp_path)
    _error(capsys, 2, "--compare-studies", "left", "right", *args)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("environment", ["continuous", "oscillator"])
def test_cpu_norm_roundoff_tolerated_only_for_reconstruction(tmp_path, capsys, environment):
    result = run_study(
        [7, 19],
        config=Config(**_FAST),
        environment=environment,
        steps=1,
        output_root=tmp_path,
        isolate_environment=True,
    )
    study = Path(result["study_dir"])
    trial = study / "seed-7"
    path = trial / "logs/metrics.json"
    metrics = _read(path)
    distance = torch.tensor(metrics["distance_to_goal"][0], dtype=torch.float32)
    # Torch CPU norm reductions can differ by one representable float across builds.
    metrics["distance_to_goal"][0] = torch.nextafter(
        distance, distance.new_tensor(float("inf"))
    ).item()
    _write(path, metrics)
    assert _cli(capsys, "--verify", trial)["verified"]
    assert "study.json" in _error(capsys, 1, "--verify-study", study)
    metrics["distance_to_goal"][0] += 0.01
    _write(path, metrics)
    assert "distance_to_goal" in _error(capsys, 1, "--verify", trial)


def test_only_private_resets_ignore_intervening_agent_draws():
    def inputs(episode_seed, draws):
        torch.default_generator.manual_seed(31)
        env = ContinuousEnvironment(Config(), episode_seed=episode_seed)
        torch.randn(draws)
        return env.reset()

    with torch.random.fork_rng(devices=[]):
        assert torch.equal(inputs(31, 1), inputs(31, 100))
        assert not torch.equal(inputs(None, 1), inputs(None, 100))
