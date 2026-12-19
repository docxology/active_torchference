"""Check the example harness with real, small artifacts and child processes."""

from dataclasses import replace
from functools import partial
import json
from math import dist
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
from shutil import copyfile, copytree
import subprocess
import sys
from zlib import crc32

import matplotlib.pyplot as plt
from PIL import Image
import pytest
import torch

import active_torchference
from active_torchference import (
    ActiveInferenceAgent,
    Config,
    ContinuousEnvironment,
    GridWorld,
    OscillatorEnvironment,
    OutputManager,
)
from active_torchference._artifacts import read_object
from active_torchference.orchestrators import ExperimentRunner, Logger, Visualizer
from examples import epistemic_pragmatic_balance as balance
import run_all_examples as runner


def _write_run(
    directory, *, episode_steps=(2,), done=False, num_rollouts=5, seed=None, goal=(1.0, 1.0)
):
    config = Config(num_rollouts=num_rollouts)
    config.seed = seed
    logger = Logger(
        output_manager=OutputManager(output_root=directory.parent, experiment_name=directory.name)
    )
    with torch.random.fork_rng(devices=[]):
        agent = ActiveInferenceAgent(config)
    logger.save_config(config)
    gradient = (torch.tensor([0.0, 0.0, 0.0, -0.5]), torch.zeros(4))
    with torch.no_grad():
        agent.policy_evaluator.action_mean.copy_(torch.tensor([0.1, 0.2]))
    action = agent.act(deterministic=True).tolist()
    for episode, steps in enumerate(episode_steps):
        agent.beliefs.reset()
        total_vfe = total_efe = 0.0
        observations, beliefs = [], []
        for step in range(steps):
            vfe, efe = 1.0 + step, 2.0 + step
            at_goal = done and step == steps - 1
            observation = goal if at_goal else (0.2, 0.3)
            distance = dist(observation, goal)
            logger.log_step(step, {"vfe": vfe, "efe": efe}, {"distance_to_goal": distance})
            total_vfe += vfe
            total_efe += efe
            observations.append(observation)
            agent.beliefs.update(gradient)
            beliefs.append(agent.beliefs.mean.tolist())
        logger.log_episode(
            episode,
            {
                "steps": steps,
                "done": done,
                "observations": observations,
                "preferred_observations": [goal] * steps,
                "actions": [action] * steps,
                "beliefs": beliefs,
                "total_vfe": total_vfe,
                "avg_vfe": total_vfe / steps,
                "total_efe": total_efe,
                "avg_efe": total_efe / steps,
            },
        )
    logger.save_metrics()
    logger.save_agent_state(agent)
    return logger


def _episode_file(directory, episode=0):
    return directory / "data" / f"episode_{episode:04d}.json"


def _read_episode(directory, episode=0):
    return json.loads(_episode_file(directory, episode).read_text(encoding="utf-8"))


def _write_grid_rollout(logger, index, initial, actions):
    episode = _read_episode(logger.output_manager.experiment_dir, index)
    env = GridWorld(Config(), grid_size=5)
    env.position = initial
    episode["preferred_observations"] = [env.get_preferred_observation().tolist()] * len(actions)
    episode["actions"] = actions
    episode["observations"] = []
    steps = []
    for action in actions:
        observation, info = env.step(torch.tensor(action))
        episode["observations"].append(observation.tolist())
        steps.append(info)
    logger.log_episode(index, episode)
    return steps


def _run_oscillator(directory):
    config = Config(num_belief_iterations=1, num_policy_iterations=1, num_rollouts=2, horizon=1)
    logger = Logger(
        output_manager=OutputManager(output_root=directory.parent, experiment_name=directory.name)
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        environment = OscillatorEnvironment(config, frequency=0.05)
        experiment = ExperimentRunner(ActiveInferenceAgent(config), environment, logger)
        experiment.add_step_callback(
            lambda _step, _agent, env: logger.log_custom("tracking_error", env["distance_to_goal"])
        )
        experiment.run(num_episodes=2, max_steps_per_episode=3, verbose=False)
    return logger


def _run_sweep_arm(directory, weights, dtype):
    logger = Logger(
        output_manager=OutputManager(output_root=directory.parent, experiment_name=directory.name)
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        config = Config(
            num_belief_iterations=1,
            num_policy_iterations=1,
            num_rollouts=6,
            horizon=1,
            epistemic_weight=weights[0],
            pragmatic_weight=weights[1],
            dtype=dtype,
        )
        config.seed = 42
        environment = ContinuousEnvironment(
            config, goal_position=torch.full((2,), 2.0), noise_std=0
        )
        agent = ActiveInferenceAgent(config)
        ExperimentRunner(agent, environment, logger).run(
            num_episodes=1, max_steps_per_episode=3, deterministic=True, verbose=False
        )
    return logger, agent


def _errors(work_dir, example):
    validator = runner._ArtifactValidator(work_dir)
    validator.validate(example)
    return validator.errors


@pytest.mark.parametrize(
    ("artifact", "replacement", "reason"),
    [
        ("config/config.json", "[1, 2]", "expected a JSON object"),
        ("config/config.json", "{}", "missing configuration fields"),
        ("config/config.json", {"dtype": "torch.int64"}, "dtype must be"),
        ("config/config.json", {"device": "not-a-device"}, "invalid device 'not-a-device'"),
        ("config/config.json", {"learning_rate_policy": -0.1}, "learning_rate_policy"),
        (
            "config/config.json",
            {"seed": 2**64},
            "seed must be an integer in [-2**63, 2**64 - 1]",
        ),
        (
            "config/config.json",
            {"seed": -(2**63) - 1},
            "seed must be an integer in [-2**63, 2**64 - 1]",
        ),
        (
            "config/config.json",
            {"seed": True},
            "seed must be an integer in [-2**63, 2**64 - 1]",
        ),
        ("data/episode_0000.json", None, "missing"),
        ("data/episode_0000.json", {"preferred_observations": []}, "preferred_observations"),
        ("logs/metrics.json", {"vfe": [1.0]}, "vfe must contain 2 finite values"),
        (
            "logs/metrics.json",
            {"timesteps": [0, 0]},
            "timesteps disagree with the sequence of episode lengths",
        ),
        ("logs/metrics.json", {"efe": [1.0, float("nan")]}, "non-finite JSON number"),
        ("logs/metrics.json", {"efe": [2.0, 8.0]}, "efe total disagrees with episode 0000"),
        ("checkpoints/final_checkpoint.pt", "not a checkpoint", "unreadable PyTorch checkpoint"),
    ],
)
def test_invalid_experiment_artifacts(tmp_path, artifact, replacement, reason):
    directory = tmp_path / "output/demo"
    _write_run(directory)
    path = directory / artifact
    if replacement is None:
        path.unlink()
    elif isinstance(replacement, dict):
        data = json.loads(path.read_text(encoding="utf-8"))
        data.update(replacement)
        path.write_text(json.dumps(data), encoding="utf-8")
    else:
        path.write_text(replacement, encoding="utf-8")

    errors = _errors(tmp_path, runner._Example("demo", 5))
    assert any(error.startswith(f"output/demo/{artifact}: {reason}") for error in errors)


@pytest.mark.parametrize(
    ("keys", "replacement", "reason"),
    [
        (
            ("models", "transition"),
            None,
            "checkpoint models.transition must be a nonempty state dictionary",
        ),
        (
            ("models", "generative"),
            {1: torch.zeros(1)},
            "checkpoint models.generative parameter names must be strings",
        ),
        (
            ("models", "generative", "observation_model.0.weight"),
            torch.zeros(1, 1),
            "could not restore checkpoint:",
        ),
        (
            ("beliefs", "prior_mean"),
            None,
            "checkpoint beliefs.prior_mean must be a vector of 4 finite numbers",
        ),
        (
            ("beliefs", "prior_log_std"),
            [0.0],
            "checkpoint beliefs.prior_log_std must be a vector of 4 finite numbers",
        ),
        (
            ("beliefs", "mean"),
            [0.0] * 3,
            "checkpoint beliefs.mean must be a vector of 4 finite numbers",
        ),
        (
            ("policy", "action_log_std"),
            [[0.0, 0.0]],
            "checkpoint policy.action_log_std must be a vector of 2 finite numbers",
        ),
    ],
)
def test_malformed_checkpoint_payloads(tmp_path, keys, replacement, reason):
    directory = tmp_path / "output/demo"
    _write_run(directory)
    checkpoint = directory / "checkpoints/final_checkpoint.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    section = state
    for key in keys[:-1]:
        section = section[key]
    if replacement is None:
        del section[keys[-1]]
    else:
        section[keys[-1]] = replacement
    torch.save(state, checkpoint)
    rng_state = torch.random.get_rng_state()

    (error,) = _errors(tmp_path, runner._Example("demo", 5))
    assert error.startswith(f"{checkpoint.relative_to(tmp_path)}: {reason}")
    assert torch.equal(torch.random.get_rng_state(), rng_state)


@pytest.mark.parametrize(("dtype", "value"), [(torch.float32, float("nan")), (torch.float64, 1e40)])
def test_checkpoint_rejects_nonfinite_model_bias(tmp_path, dtype, value):
    directory = tmp_path / "output/demo"
    _write_run(directory)
    checkpoint = directory / "checkpoints/final_checkpoint.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = state["models"]["generative"]
    name = "observation_model.0.bias"
    model[name] = model[name].to(dtype)
    model[name][0] = value
    torch.save(state, checkpoint)

    (error,) = _errors(tmp_path, runner._Example("demo", 5))
    assert error.startswith(f"{checkpoint.relative_to(tmp_path)}: could not restore checkpoint:")


def test_final_checkpoint_rejects_same_config_initial_beliefs(tmp_path):
    directory = tmp_path / "output/demo"
    logger = _write_run(directory, episode_steps=(2, 3))
    example = runner._Example("demo", 5, episodes=2)
    assert _errors(tmp_path, example) == []

    config = Config.from_dict(
        json.loads((directory / "config/config.json").read_text(encoding="utf-8")),
        apply_seed=False,
    )
    with torch.random.fork_rng(devices=[]):
        logger.save_agent_state(ActiveInferenceAgent(config))
    assert _errors(tmp_path, example) == [
        "output/demo/checkpoints/final_checkpoint.pt: checkpoint belief mean disagrees "
        "with the final episode's last belief"
    ]


@pytest.mark.parametrize("seed", [42, -(2**63), 2**64 - 1])
def test_seeded_config_validation_preserves_rng(tmp_path, seed):
    _write_run(tmp_path / "output/demo", seed=seed)
    rng_state = torch.random.get_rng_state()

    assert _errors(tmp_path, runner._Example("demo", 5)) == []
    assert torch.equal(torch.random.get_rng_state(), rng_state)


@pytest.mark.parametrize(
    ("name", "cap"),
    [
        ("unified_output_example", 50),
        ("simple_navigation", 32),
        ("gridworld_exploration", 40),
        ("custom_environment", 128),
        ("epistemic_pragmatic_balance", 24),
        ("complete_analysis_demo", 16),
        ("comprehensive_fixes_demo", 12),
    ],
)
def test_demo_episode_step_caps(tmp_path, name, cap):
    example = runner._EXAMPLES[name]
    directory = tmp_path / "output" / example.output_name
    episode = _episode_file(directory)
    oscillator = name == "custom_environment"
    goal = (2.0, 2.0) if name == "epistemic_pragmatic_balance" else (1.0, 1.0)
    short = f"expected {cap} steps"
    if oscillator:
        short += "; early termination is not possible"
    for steps, done, reason in (
        (cap, False, None),
        (cap, True, "oscillator cannot report done within the step cap" if oscillator else None),
        (cap + 1, True, f"steps exceeds the per-episode cap of {cap}"),
        (cap - 1, False, short if oscillator else f"{short} unless done"),
        (cap - 1, True, short if oscillator else None),
    ):
        logger = _write_run(directory, episode_steps=(steps,), done=done, goal=goal)
        settings = read_object(logger.output_manager.get_path("config", "config.json"))
        validator = runner._ArtifactValidator(tmp_path)
        validator.check(
            episode,
            partial(runner._read_demo_episode, settings=settings, example=example),
        )
        assert validator.errors == (
            [] if reason is None else [f"{episode.relative_to(tmp_path)}: {reason}"]
        )


@pytest.mark.parametrize(
    ("distances", "done", "reason"),
    [
        ([0.11, 0.1], False, None),
        ([0.11, 0.09], True, None),
        ([0.11, 0.1], True, "done disagrees with its last distance_to_goal"),
        ([0.11, 0.09], False, "done disagrees with its last distance_to_goal"),
        ([0.09, 0.08], True, "continued after reaching its goal at step 0"),
    ],
)
def test_navigation_stops_at_first_goal(tmp_path, distances, done, reason):
    example = replace(
        runner._EXAMPLES["simple_navigation"], episodes=1, plots=(), animations=(), max_steps=2
    )
    directory = tmp_path / "output" / example.output_name
    logger = _write_run(directory, done=done)
    logger.metrics["distance_to_goal"] = distances
    logger.save_metrics()
    path = directory.relative_to(tmp_path) / "logs/metrics.json"
    assert _errors(tmp_path, example) == (
        [] if reason is None else [f"{path}: episode 0000 {reason}"]
    )


def test_oscillator_tracking_error_matches_post_action_distance(tmp_path):
    example = replace(runner._EXAMPLES["custom_environment"], episodes=2, plots=(), max_steps=3)
    directory = tmp_path / "output" / example.output_name
    logger = _run_oscillator(directory)
    assert _errors(tmp_path, example) == []

    tracking_error = logger.metrics["custom"]["tracking_error"]
    tracking_error[1] += 0.25
    logger.save_metrics()
    path = directory.relative_to(tmp_path) / "logs/metrics.json"
    assert _errors(tmp_path, example) == [
        f"{path}: custom.tracking_error disagrees with distance_to_goal"
    ]

    # Make both series agree on the distance to the *pre-action* goal instead.
    episode = _read_episode(directory, 1)
    tracking_error[1] = logger.metrics["distance_to_goal"][1]
    saved_distance = tracking_error[3]
    tracking_error[3] = dist([0.1 * coordinate for coordinate in episode["actions"][0]], (0.0, 2.0))
    logger.metrics["distance_to_goal"][3] = tracking_error[3]
    logger.save_metrics()
    assert _errors(tmp_path, example) == [
        f"{path}: episode 0001 distance_to_goal disagrees with oscillator replay at step 0"
    ]

    logger.metrics["distance_to_goal"][3] = tracking_error[3] = saved_distance
    logger.save_metrics()
    preferences = episode["preferred_observations"]
    for step in (0, 1):
        # Distance can still be right even when the recorded preference is one step ahead.
        shifted = preferences.copy()
        shifted[step] = preferences[step + 1]
        logger.log_episode(1, {**episode, "preferred_observations": shifted})
        assert _errors(tmp_path, example) == [
            f"{path}: episode 0001 preferred_observations disagree with pre-action oscillator "
            f"target at step {step}"
        ]


def test_grid_coverage_counts_post_action_cells_across_episodes(tmp_path):
    example = replace(runner._EXAMPLES["gridworld_exploration"], episodes=2, plots=(), max_steps=3)
    directory = tmp_path / "output" / example.output_name
    logger = _write_run(directory, episode_steps=(3, 3))
    visited = set()
    for index, (initial, actions) in enumerate(
        [
            ((0, 0), [[1, 0], [1, 0], [0, 0]]),
            ((2, 1), [[0, -1], [0, 1], [1, 0]]),
        ]
    ):
        for step, info in enumerate(_write_grid_rollout(logger, index, initial, actions)):
            visited.add(info["position"])
            logger.log_custom("unique_positions", len(visited))
            logger.metrics["distance_to_goal"][index * 3 + step] = info["distance_to_goal"]
    logger.save_metrics()
    assert _errors(tmp_path, example) == []

    path = directory.relative_to(tmp_path) / "logs/metrics.json"
    pre_action_counts = [1, 2, 3, 4, 4, 4]
    reset_counts = [1, 2, 2, 1, 2, 3]
    for stale, step in ((pre_action_counts, 2), (reset_counts, 3)):
        logger.metrics["custom"]["unique_positions"] = stale
        logger.save_metrics()
        assert _errors(tmp_path, example) == [
            f"{path}: custom.unique_positions disagrees with cumulative grid coverage "
            f"at recorded step {step}"
        ]


def test_grid_observations_follow_recorded_actions_from_each_reset(tmp_path):
    example = replace(runner._EXAMPLES["gridworld_exploration"], episodes=2, plots=(), max_steps=4)
    directory = tmp_path / "output" / example.output_name
    logger = _write_run(directory, episode_steps=(4, 4))
    visited = set()
    rollouts = (
        ((0, 0), [[-1, -1], [1, 0], [-1, 1], [0.5, -0.5]]),
        ((4, 0), [[1, -1], [1, 1], [-1, -1], [0.5, -0.5]]),
    )
    for index, (initial, actions) in enumerate(rollouts):
        for step, info in enumerate(_write_grid_rollout(logger, index, initial, actions)):
            visited.add(info["position"])
            logger.log_custom("unique_positions", len(visited))
            logger.metrics["distance_to_goal"][index * 4 + step] = info["distance_to_goal"]
    logger.save_metrics()
    assert _errors(tmp_path, example) == []

    path = directory.relative_to(tmp_path) / "logs/metrics.json"
    for index, field, step, replacement, reason in (
        (0, "actions", 0, [1, -1], "grid observation disagrees with action"),
        (0, "actions", 2, [1, 1], "grid observation disagrees with action"),
        (1, "actions", 1, [-1, 1], "grid observation disagrees with action"),
        (
            1,
            "preferred_observations",
            2,
            [0.6, 0.8],
            "preferred_observations disagree with grid goal",
        ),
    ):
        episode = _read_episode(directory, index)
        modified = episode[field].copy()
        modified[step] = replacement
        logger.log_episode(index, {**episode, field: modified})
        assert _errors(tmp_path, example) == [
            f"{path}: episode {index:04d} {reason} at step {step}"
        ]
        logger.log_episode(index, episode)


@pytest.mark.parametrize(
    ("observation", "distance", "reason"),
    [
        (0.6, 1.0, None),  # Decimal and float32 forms of the same cell count once.
        (0.61, 1.0, "observation at recorded step 1 is not a normalized 5x5 grid cell"),
        (1.0, 1.0, "observation at recorded step 1 is not a normalized 5x5 grid cell"),
        (0.6, 2.0, "distance_to_goal disagrees with grid cell at recorded step 1"),
    ],
)
def test_grid_checks_cell_coordinates_and_manhattan_distance(
    tmp_path, observation, distance, reason
):
    example = replace(runner._EXAMPLES["gridworld_exploration"], episodes=1, plots=(), max_steps=2)
    directory = tmp_path / "output" / example.output_name
    logger = _write_run(directory)
    for info in _write_grid_rollout(logger, 0, (2, 4), [[1, 0], [0, 0]]):
        logger.log_custom("unique_positions", 1)
        logger.metrics["distance_to_goal"][info["time_step"] - 1] = info["distance_to_goal"]
    episode = _read_episode(directory)
    episode["observations"][1][0] = observation
    logger.log_episode(0, episode)
    logger.metrics["distance_to_goal"][1] = distance
    logger.save_metrics()
    path = directory.relative_to(tmp_path) / "logs/metrics.json"
    assert _errors(tmp_path, example) == ([] if reason is None else [f"{path}: {reason}"])


def test_grid_stops_at_first_goal(tmp_path):
    example = replace(runner._EXAMPLES["gridworld_exploration"], episodes=1, plots=(), max_steps=2)
    directory = tmp_path / "output" / example.output_name
    logger = _write_run(directory, done=True)
    for info in _write_grid_rollout(logger, 0, (2, 4), [[1, 0], [1, 0]]):
        logger.log_custom("unique_positions", info["time_step"])
        logger.metrics["distance_to_goal"][info["time_step"] - 1] = info["distance_to_goal"]
    logger.save_metrics()
    assert _errors(tmp_path, example) == []

    episode = _read_episode(directory)
    logger.log_episode(0, {**episode, "done": False})
    path = directory.relative_to(tmp_path) / "logs/metrics.json"
    assert _errors(tmp_path, example) == [
        f"{path}: episode 0000 done disagrees with its last distance_to_goal"
    ]

    _write_grid_rollout(logger, 0, (3, 4), [[1, 0], [0, 0]])
    logger.log_episode(0, {**_read_episode(directory), "done": True})
    logger.metrics["custom"]["unique_positions"] = [1, 1]
    logger.metrics["distance_to_goal"] = [0.0, 0.0]
    logger.save_metrics()
    assert _errors(tmp_path, example) == [
        f"{path}: episode 0000 continued after reaching its goal at step 0"
    ]


@pytest.mark.parametrize(
    "name",
    ["complete_analysis_demo", "comprehensive_fixes_demo", "epistemic_pragmatic_balance"],
)
def test_checkpoint_action_mean_matches_final_deterministic_action(tmp_path, name):
    example = replace(runner._EXAMPLES[name], plots=(), animations=(), max_steps=2)
    directory = tmp_path / "output" / example.output_name
    goal = (2.0, 2.0) if name == "epistemic_pragmatic_balance" else (1.0, 1.0)
    _write_run(directory, goal=goal)
    validator = runner._ArtifactValidator(tmp_path)
    validator.experiment(directory, example)
    assert validator.errors == []

    checkpoint = directory / "checkpoints/final_checkpoint.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state["policy"]["action_mean"][0] += 0.125
    torch.save(state, checkpoint)
    validator.experiment(directory, example)
    assert validator.errors == [
        f"{checkpoint.relative_to(tmp_path)}: checkpoint action mean disagrees "
        "with the final deterministic action"
    ]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_comparative_artifacts(tmp_path, dtype):
    example = replace(runner._EXAMPLES["epistemic_pragmatic_balance"], max_steps=3)
    directory = tmp_path / "output" / balance.COMPARISON_OUTPUT
    balanced_weights = balance.SWEEP_SETTINGS[1]
    balanced = directory / balance.balance_run_name(*balanced_weights)
    logger, agent = _run_sweep_arm(balanced, balanced_weights, dtype)
    for weights in balance.SWEEP_SETTINGS:
        if weights != balanced_weights:
            _run_sweep_arm(directory / balance.balance_run_name(*weights), weights, dtype)
    summary = directory / balance.COMPARISON_PLOT
    with Image.new("RGB", (4, 4)) as image:
        image.save(summary)
    assert _errors(tmp_path, example) == []

    config_path = balanced.relative_to(tmp_path) / "config/config.json"
    config = agent.config
    # Change both saved copies of the config while preserving the actual matched rollout.
    for field, value, reason in (
        ("seed", 43, "expected seed 42"),
        ("num_rollouts", 7, "non-weight settings differ across comparison arms: num_rollouts"),
        ("epistemic_weight", 0.9, f"expected weights {balanced_weights}"),
    ):
        original_value = getattr(config, field)
        setattr(config, field, value)
        logger.save_config(config)
        logger.save_agent_state(agent)
        assert _errors(tmp_path, example) == [f"{config_path}: {reason}"]
        setattr(config, field, original_value)
    logger.save_config(config)
    logger.save_agent_state(agent)

    episode_path = _episode_file(balanced).relative_to(tmp_path)
    original = _read_episode(balanced)
    preferences = [*original["preferred_observations"][:-1], [1.0, 2.0]]
    logger.log_episode(0, {**original, "preferred_observations": preferences})
    assert _errors(tmp_path, example) == [
        f"{episode_path}: sweep preferred_observations must all equal [2.0, 2.0]"
    ]

    # Translate the noiseless rollout and update its distances without changing its seed.
    shifted = torch.tensor(original["observations"], dtype=dtype)
    shifted[:, 0] += 0.25
    logger.log_episode(0, {**original, "observations": shifted})
    distances = logger.metrics["distance_to_goal"]
    logger.metrics["distance_to_goal"] = torch.linalg.vector_norm(shifted - 2.0, dim=1).tolist()
    logger.save_metrics()
    assert _errors(tmp_path, example) == [
        f"{episode_path}: initial position differs across comparison arms"
    ]

    # Keep the matched start and make distances agree with a wrong interior observation.
    moved = torch.tensor(original["observations"], dtype=dtype)
    moved[1, 0] += 0.025 if dtype == torch.float32 else 1e-9
    logger.log_episode(0, {**original, "observations": moved})
    logger.metrics["distance_to_goal"] = torch.linalg.vector_norm(moved - 2.0, dim=1).tolist()
    logger.save_metrics()
    assert _errors(tmp_path, example) == [
        f"{episode_path}: sweep observation disagrees with action at step 1"
    ]

    logger.log_episode(0, original)
    logger.metrics["distance_to_goal"] = distances
    original_distance = distances[1]
    distances[1] = 999.0
    logger.save_metrics()
    metrics_path = balanced.relative_to(tmp_path) / "logs/metrics.json"
    assert _errors(tmp_path, example) == [
        f"{metrics_path}: episode 0000 distance_to_goal disagrees with sweep observation at step 1"
    ]
    distances[1] = original_distance
    logger.save_metrics()

    exploration = directory / balance.balance_run_name(*balance.SWEEP_SETTINGS[0])
    unexpected = directory / "balance_wrong"
    summary.rename(directory / "other_plot.png")
    exploration.rename(unexpected)
    errors = _errors(tmp_path, example)
    assert f"{summary.relative_to(tmp_path)}: missing" in errors
    assert f"{unexpected.relative_to(tmp_path)}: unexpected balance run" in errors
    assert f"{exploration.relative_to(tmp_path)}/data/episode_0000.json: missing" in errors


def test_complete_analysis_report_artifacts(tmp_path):
    example = runner._EXAMPLES["complete_analysis_demo"]
    directory = tmp_path / "output" / example.output_name
    logger = _write_run(directory, done=True, num_rollouts=6)
    episode = _read_episode(directory)
    efe = logger.metrics["efe"]
    offsets = (-0.25, -0.125, 0.0, 0.0, 0.125, 0.25)
    history = {
        "beliefs": episode["beliefs"],
        "vfe": logger.metrics["vfe"],
        "efe": efe,
        "efe_per_policy": [[value + offset for offset in offsets] for value in efe],
        "efe_components": [
            [
                {"epistemic": [0.5], "pragmatic": [-value - offset - 0.5], "efe": [value + offset]}
                for offset in offsets
            ]
            for value in efe
        ],
    }
    visualizer = Visualizer(save_dir=directory / "visualizations")
    plt.close(visualizer.plot_beliefs(history))
    report = Path(visualizer.generate_html_report(history))
    relative_report = report.relative_to(tmp_path)
    animation = directory / "animations/beliefs_animation.gif"
    with Image.new("RGB", (4, 4), "red") as first, Image.new("RGB", (4, 4), "blue") as second:
        first.save(animation, save_all=True, append_images=[second], duration=100)
        assert _errors(tmp_path, example) == []

        # A shorter subsequent run still has a matching checkpoint and animation;
        # the old HTML and its four PNGs were left untouched.
        _write_run(directory, episode_steps=(1,), done=True, num_rollouts=6)
        first.save(animation)
        assert _errors(tmp_path, example) == [
            f"{relative_report}: Recorded steps disagrees with metrics.json (expected 1)"
        ]
        logger = _write_run(directory, done=True, num_rollouts=6)
        first.save(animation, save_all=True, append_images=[second], duration=100)

    for metric, label in (("vfe", "Mean VFE"), ("efe", "Mean weighted EFE")):
        previous = logger.metrics[metric]
        current = [value + 0.125 for value in previous]
        total = sum(current)
        average = total / len(current)
        logger.metrics[metric] = current
        logger.save_metrics()
        logger.log_episode(0, {**episode, f"total_{metric}": total, f"avg_{metric}": average})
        assert _errors(tmp_path, example) == [
            f"{relative_report}: {label} disagrees with metrics.json (expected {average:.4f})"
        ]
        logger.metrics[metric] = previous
    logger.save_metrics()
    logger.log_episode(0, episode)

    html = report.read_text(encoding="utf-8")
    report.write_text(
        html.replace("<dt>Candidates per step</dt><dd>6<", "<dt>Candidates per step</dt><dd>3<"),
        encoding="utf-8",
    )
    assert _errors(tmp_path, example) == [
        f"{relative_report}: Candidates per step disagrees with config.json (expected 6)"
    ]

    image, second, *_ = re.finditer(r'<img src="data:image/png;base64,([^"]+)"[^>]*>', html)
    plot = report.with_name("beliefs_with_uncertainty.png")
    original = plot.read_bytes()
    plot.write_bytes(report.with_name("free_energy.png").read_bytes())
    report.write_text(html[: second.start(1)] + image[1] + html[second.end(1) :], encoding="utf-8")
    assert _errors(tmp_path, example) == [
        f"{relative_report}: embedded beliefs_with_uncertainty.png duplicates another report plot"
    ]
    plot.write_bytes(original)
    report.write_text(html[: image.start()] + html[image.end() :], encoding="utf-8")
    assert f"{relative_report}: expected 4 embedded plots, found 3" in _errors(tmp_path, example)

    # Truncating a whole base64 group leaves decodable data but an incomplete PNG.
    end = image.end(1)
    report.write_text(html[: end - 4] + html[end:], encoding="utf-8")
    assert f"{relative_report}: embedded free_energy.png does not match the saved plot" in _errors(
        tmp_path, example
    )

    report.write_text(html, encoding="utf-8")
    plot = report.with_name("epistemic_pragmatic_balance.png")
    plot.unlink()
    animation.write_bytes(animation.read_bytes()[:-1])
    errors = _errors(tmp_path, example)
    assert f"{plot.relative_to(tmp_path)}: missing" in errors
    assert f"{animation.relative_to(tmp_path)}: incomplete GIF image" in errors


@pytest.mark.parametrize(("episode_steps", "expected_frames"), [((2, 1), 1), ((1, 2), 2)])
def test_animation_uses_final_episode_length(tmp_path, episode_steps, expected_frames):
    directory = tmp_path / "output/demo"
    _write_run(directory, episode_steps=episode_steps)
    animation = directory / "animations/demo.gif"
    with Image.new("RGB", (4, 4)) as frame:
        frame.save(animation)

    example = runner._Example("demo", 5, episodes=len(episode_steps), animations=(animation.name,))
    errors = _errors(tmp_path, example)
    if expected_frames == 1:
        assert errors == []
    else:
        assert errors == [f"{animation.relative_to(tmp_path)}: expected 2 GIF frames, found 1"]


def test_png_rejects_corrupt_pixel_stream(tmp_path):
    directory = tmp_path / "output/demo"
    _write_run(directory)
    plot = directory / "visualizations/demo.png"
    with Image.new("RGB", (4, 4), "red") as image:
        image.save(plot)
    data = plot.read_bytes()
    start = data.index(b"IDAT")
    length = int.from_bytes(data[start - 4 : start], "big")
    end = start + 4 + length
    corrupt_chunk = b"IDAT" + b"\0" * length
    checksum = crc32(corrupt_chunk).to_bytes(4, "big")
    plot.write_bytes(data[:start] + corrupt_chunk + checksum + data[end + 4 :])

    # A valid CRC and trailer do not establish that the PNG's pixels can be decoded.
    with Image.open(plot) as image:
        image.verify()
    (error,) = _errors(tmp_path, runner._Example("demo", 5, plots=(plot.name,)))
    assert error.startswith(f"{plot.relative_to(tmp_path)}: invalid PNG image:")


def test_artifact_failures_are_reported_even_when_children_exit_zero(tmp_path):
    # A complete but unrelated run must not make the failing child pass.
    previous = tmp_path / "output/demo"
    _write_run(previous)
    good_script = tmp_path / "good.py"
    good_script.write_text(
        f"from shutil import copytree\ncopytree({str(previous)!r}, 'output/demo')\n",
        encoding="utf-8",
    )
    bad_script = tmp_path / "bad.py"
    bad_script.write_text(
        "from pathlib import Path\n"
        "Path('output/demo/config').mkdir(parents=True)\n"
        "Path('output/demo/config/config.json').write_text('[]')\n"
        "print('child finished')\n",
        encoding="utf-8",
    )
    example = runner._Example("demo", 5)
    results = {
        "bad": runner._run_example(bad_script, tmp_path / "bad", example),
        "good": runner._run_example(good_script, tmp_path / "good", example),
    }
    assert runner._write_reports(tmp_path, results) == 1

    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert (report["successful"], report["failed"]) == (1, 1)
    failed = report["results"]["bad"]
    assert failed["returncode"] == 0
    assert failed["success"] is False
    assert "output/demo/config/config.json: expected a JSON object" in failed["errors"]
    assert failed["artifacts"] == ["output/demo/config/config.json"]
    assert Path(failed["log"]).read_text(encoding="utf-8") == "child finished\n"
    text = (tmp_path / "report.txt").read_text(encoding="utf-8")
    assert "bad: FAILED" in text and "good: PASSED" in text


def test_isolated_child_imports_parent_project(tmp_path):
    # The inherited path has another real copy of the harness, not the one the child should use.
    inherited = tmp_path / "inherited"
    inherited.mkdir()
    copyfile(runner.__file__, inherited / "run_all_examples.py")

    directory = tmp_path / "output/demo"
    _write_run(directory)
    work_dir = tmp_path / "isolated"
    script = tmp_path / "child.py"
    script.write_text(
        "import json\n"
        "from pathlib import Path\n"
        "from shutil import copytree\n"
        "import active_torchference\n"
        "import run_all_examples\n"
        f"copytree({str(directory)!r}, 'output/demo')\n"
        "print(json.dumps([str(Path(run_all_examples.__file__).resolve()),\n"
        "                  str(Path(active_torchference.__file__).resolve()),\n"
        "                  str(Path.cwd().resolve())]))\n",
        encoding="utf-8",
    )
    launcher = (
        "from pathlib import Path\n"
        "import sys\n"
        "from run_all_examples import _Example, _run_example\n"
        "result = _run_example(Path(sys.argv[1]), Path(sys.argv[2]), _Example('demo', 20))\n"
        "if not result['success']:\n"
        "    raise SystemExit(result['errors'])\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", launcher, str(script), str(work_dir)],
        cwd=runner._ROOT,
        env={**os.environ, "PYTHONPATH": str(inherited)},
        capture_output=True,
        text=True,
        timeout=40,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    log = (work_dir / "process.log").read_text(encoding="utf-8")
    assert json.loads(log.splitlines()[-1]) == [
        str(Path(runner.__file__).resolve()),
        str(Path(active_torchference.__file__).resolve()),
        str(work_dir.resolve()),
    ]


@pytest.mark.parametrize(
    ("source", "returncode", "error"),
    [
        ("raise SystemExit(7)\n", 7, "child exited with status 7"),
        ("import time\nprint('started')\ntime.sleep(60)\n", None, "child timed out after 1s"),
    ],
)
def test_child_failures(tmp_path, source, returncode, error):
    script = tmp_path / "child.py"
    script.write_text(source, encoding="utf-8")
    result = runner._run_example(script, tmp_path / "new", runner._Example("demo", 1))
    assert result["success"] is False
    assert result["returncode"] == returncode
    assert result["errors"] == [error]
    if returncode is None:
        assert Path(result["log"]).read_text(encoding="utf-8") == "started\n"


def test_existing_output_root_is_not_reused(tmp_path):
    report = tmp_path / "report.json"
    report.write_text("saved report\n", encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        runner.main(["--output-root", str(tmp_path), "--example", "complete_analysis_demo"])
    assert error.value.code != 0
    assert report.read_text(encoding="utf-8") == "saved report\n"


_COLLECTION_EXAMPLE = "complete_analysis_demo"
_COLLECTION_OUTPUT = Path(_COLLECTION_EXAMPLE) / "output/complete_analysis"
_COLLECTION_EXTRA = _COLLECTION_OUTPUT / "logs/extra.bin"


@pytest.fixture(scope="module")
def moved_demo_collection(tmp_path_factory):
    workspace = tmp_path_factory.mktemp("collection")
    storage = workspace / "storage"
    storage.mkdir()
    parent_link = workspace / "linked-parent"
    parent_link.symlink_to(storage, target_is_directory=True)
    producer = parent_link / "producer"
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MPLCONFIGDIR", str(workspace / "matplotlib"))
        assert runner.main(["--example", _COLLECTION_EXAMPLE, "--output-root", str(producer)]) == 0
    return producer.rename(storage / "moved"), producer


def _declare_extra_output(root):
    extra = root / _COLLECTION_EXTRA
    extra.write_bytes(b"\x00\xff")
    manifest = root / "report.json"
    report = read_object(manifest)
    report["results"][_COLLECTION_EXAMPLE]["artifacts"].append(
        extra.relative_to(root / _COLLECTION_EXAMPLE).as_posix()
    )
    manifest.write_text(json.dumps(report), encoding="utf-8")
    return extra


def _collection_snapshot(root):
    snapshot = {}
    for path in root.rglob("*"):
        state = path.stat()
        snapshot[path.relative_to(root)] = (state.st_ino, state.st_size, state.st_mtime_ns)
    return snapshot


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize(
    "alternate_parent",
    [
        None,
        PurePosixPath("/old/parent/../producer"),
        PureWindowsPath(r"D:\old output\producer"),
        PureWindowsPath(r"\\old-host\old-share\producer"),
    ],
)
def test_verify_moved_demo_collection(
    moved_demo_collection, tmp_path, capsys, legacy, alternate_parent
):
    moved, producer = moved_demo_collection
    rewrite = legacy or alternate_parent is not None
    root = copytree(moved, tmp_path / "moved") if rewrite else moved
    manifest = root / "report.json"
    report = read_object(manifest)
    result = report["results"][_COLLECTION_EXAMPLE]
    assert result["work_dir"] == str(producer / _COLLECTION_EXAMPLE)
    assert result["log"] == str(producer / _COLLECTION_EXAMPLE / "process.log")
    assert not producer.exists()
    assert result["relative_work_dir"] == _COLLECTION_EXAMPLE
    assert result["relative_log"] == f"{_COLLECTION_EXAMPLE}/process.log"
    text = (root / "report.txt").read_text(encoding="utf-8")
    assert f"  Child log: {_COLLECTION_EXAMPLE}/process.log\n" in text
    assert str(producer) not in text
    if legacy:
        del result["relative_work_dir"], result["relative_log"]
    if alternate_parent is not None:
        alternate_dir = alternate_parent / _COLLECTION_EXAMPLE
        result["work_dir"] = str(alternate_dir)
        result["log"] = str(alternate_dir / "process.log")
    if rewrite:
        manifest.write_text(json.dumps(report), encoding="utf-8")

    before = _collection_snapshot(root)
    assert runner.main(["--verify-root", str(root)]) == 0
    captured = capsys.readouterr()
    assert "Verified 1 example" in captured.out
    assert captured.err == ""
    assert _collection_snapshot(root) == before
    assert not producer.exists()


def test_verify_checks_current_artifacts_against_report(moved_demo_collection, tmp_path, capsys):
    root = copytree(moved_demo_collection[0], tmp_path / "verify")
    metrics = root / _COLLECTION_OUTPUT / "logs/metrics.json"
    record = read_object(metrics)
    metrics.write_text(json.dumps({**record, "custom": []}), encoding="utf-8")
    assert runner.main(["--verify-root", str(root)]) == 1
    assert "logs/metrics.json: custom must be a JSON object" in capsys.readouterr().err

    metrics.unlink()
    assert runner.main(["--verify-root", str(root)]) == 1
    errors = capsys.readouterr().err
    assert "logs/metrics.json: missing" in errors
    assert (
        "missing artifact listed in report.json: 'output/complete_analysis/logs/metrics.json'"
        in errors
    )

    metrics.write_text(json.dumps(record), encoding="utf-8")
    (metrics.parent / "undeclared.json").write_text("{}", encoding="utf-8")
    assert runner.main(["--verify-root", str(root)]) == 1
    assert (
        "artifact not listed in report.json: 'output/complete_analysis/logs/undeclared.json'"
        in capsys.readouterr().err
    )


@pytest.mark.parametrize("broken", [False, True])
def test_verify_rejects_symlinked_report_plot(moved_demo_collection, tmp_path, capsys, broken):
    root = copytree(moved_demo_collection[0], tmp_path / "verify")
    plot = root / _COLLECTION_OUTPUT / "visualizations/free_energy.png"
    external = tmp_path / "outside.png"
    if broken:
        plot.unlink()
    else:
        plot.rename(external)
    plot.symlink_to(external)

    assert runner.main(["--verify-root", str(root)]) == 1
    errors = capsys.readouterr().err
    assert "free_energy.png: symbolic links are not allowed" in errors
    assert "visualizations/analysis_report.html:" in errors


@pytest.mark.parametrize(
    "artifact",
    [
        Path("report.json"),
        Path(_COLLECTION_EXAMPLE) / "process.log",
        _COLLECTION_OUTPUT / "visualizations/free_energy.png",
        _COLLECTION_EXTRA,
    ],
)
def test_verify_rejects_hard_linked_evidence(moved_demo_collection, tmp_path, capsys, artifact):
    root = copytree(moved_demo_collection[0], tmp_path / "verify")
    if artifact == _COLLECTION_EXTRA:
        _declare_extra_output(root)
    (tmp_path / "outside").hardlink_to(root / artifact)

    assert runner.main(["--verify-root", str(root)]) == 1
    errors = capsys.readouterr().err
    assert re.search(rf"{re.escape(artifact.as_posix())}: .*hard[- ]link", errors)
    if artifact.name == "free_energy.png":
        assert "visualizations/analysis_report.html:" in errors


def test_verify_requires_readable_extra_output(moved_demo_collection, tmp_path, capsys):
    root = copytree(moved_demo_collection[0], tmp_path / "verify")
    extra = _declare_extra_output(root)
    assert runner.main(["--verify-root", str(root)]) == 0
    capsys.readouterr()

    mode = extra.stat().st_mode
    extra.chmod(0)
    try:
        try:
            with extra.open("rb") as file:
                file.read(1)
        except PermissionError as error:
            expected = f"{_COLLECTION_EXTRA}: {error}"
        else:
            pytest.skip("current user can read mode-000 files")
        assert runner.main(["--verify-root", str(root)]) == 1
        assert expected in capsys.readouterr().err
    finally:
        extra.chmod(mode)


@pytest.mark.parametrize("suffix", ["", f"{_COLLECTION_EXAMPLE}/.."], ids=["direct", "via-child"])
def test_verify_accepts_symlinked_collection_parent(moved_demo_collection, suffix):
    moved, producer = moved_demo_collection
    operand = producer.with_name(moved.name) / suffix
    assert runner.main(["--verify-root", str(operand)]) == 0


@pytest.mark.parametrize("suffix", ["", f"{_COLLECTION_EXAMPLE}/.."], ids=["direct", "via-child"])
def test_verify_accepts_relative_collection_from_sibling(
    moved_demo_collection, tmp_path, monkeypatch, suffix
):
    moved, _ = moved_demo_collection
    sibling = tmp_path / "sibling"
    sibling.mkdir()
    collection = copytree(moved, tmp_path / moved.name)
    monkeypatch.chdir(sibling)
    operand = Path("..") / collection.name / suffix
    assert runner.main(["--verify-root", str(operand)]) == 0


@pytest.mark.parametrize("suffix", ["", f"{_COLLECTION_EXAMPLE}/.."], ids=["direct", "via-child"])
def test_verify_rejects_symlinked_collection_root(moved_demo_collection, tmp_path, capsys, suffix):
    moved, _ = moved_demo_collection
    root_link = tmp_path / "linked-collection"
    root_link.symlink_to(moved, target_is_directory=True)
    operand = root_link / suffix
    assert runner.main(["--verify-root", str(operand)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    _, report_context, diagnostic = captured.err.partition("report.json: ")
    assert report_context
    assert str(operand) in diagnostic
    reason = diagnostic.replace(str(operand), "")
    assert "link" in reason and "not allowed" in reason


@pytest.mark.parametrize(
    ("result_changes", "report_changes", "reason"),
    [
        ({"artifacts": [{"path": "metrics.json"}]}, {}, "artifacts must be a list of strings"),
        ({"relative_log": "../process.log"}, {}, "relative_log must equal"),
        ({"returncode": False}, {}, "returncode must be 0"),
        (
            {"success": False, "returncode": 7, "errors": ["child exited with status 7"]},
            {"successful": 0, "failed": 1},
            "success must be true",
        ),
        ({}, {"total_examples": 2}, "total_examples must equal 1"),
    ],
)
def test_verify_rejects_invalid_manifest(
    moved_demo_collection, tmp_path, capsys, result_changes, report_changes, reason
):
    root = copytree(moved_demo_collection[0], tmp_path / "verify")
    manifest = root / "report.json"
    report = read_object(manifest)
    report["results"][_COLLECTION_EXAMPLE].update(result_changes)
    report.update(report_changes)
    manifest.write_text(json.dumps(report), encoding="utf-8")

    assert runner.main(["--verify-root", str(root)]) == 1
    assert reason in capsys.readouterr().err


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize(
    ("work_dir", "log", "reason"),
    [
        ("/old/other", "/old/other/process.log", f"work_dir must end in {_COLLECTION_EXAMPLE!r}"),
        (
            f"/old/alias/../{_COLLECTION_EXAMPLE}",
            f"/old/{_COLLECTION_EXAMPLE}/process.log",
            "log must equal work_dir/process.log",
        ),
        (
            rf"D:\old\{_COLLECTION_EXAMPLE}",
            rf"D:\old\{_COLLECTION_EXAMPLE}\other.log",
            "log must equal work_dir/process.log",
        ),
    ],
)
def test_verify_rejects_inconsistent_producer_paths(
    moved_demo_collection, tmp_path, capsys, legacy, work_dir, log, reason
):
    root = copytree(moved_demo_collection[0], tmp_path / "verify")
    manifest = root / "report.json"
    report = read_object(manifest)
    result = report["results"][_COLLECTION_EXAMPLE]
    result.update(work_dir=work_dir, log=log)
    if legacy:
        del result["relative_work_dir"], result["relative_log"]
    manifest.write_text(json.dumps(report), encoding="utf-8")

    assert runner.main(["--verify-root", str(root)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines() == [
        f"{root}: report.json: results.{_COLLECTION_EXAMPLE}.{reason}"
    ]


def test_verify_checks_declared_and_present_collection_members(
    moved_demo_collection, tmp_path, capsys
):
    root = copytree(moved_demo_collection[0], tmp_path / "verify")
    (root / "gridworld_exploration").mkdir()
    (root / _COLLECTION_EXAMPLE / "process.log").unlink()
    assert runner.main(["--verify-root", str(root)]) == 1
    errors = capsys.readouterr().err
    assert "gridworld_exploration: directory is not included in report.json results" in errors
    assert f"{_COLLECTION_EXAMPLE}/process.log: missing" in errors


@pytest.mark.parametrize("option", ["--example", "--output-root"])
def test_verify_root_is_exclusive(tmp_path, option):
    fresh = tmp_path / "fresh"
    value = _COLLECTION_EXAMPLE if option == "--example" else str(fresh)
    with pytest.raises(SystemExit) as error:
        runner.main(["--verify-root", str(tmp_path), option, value])
    assert error.value.code == 2
    assert not fresh.exists()
