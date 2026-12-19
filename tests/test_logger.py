"""Tests for persisted experiment metrics and checkpoints."""

import json
from enum import Enum, IntEnum

import pytest
import torch

from active_torchference import ActiveInferenceAgent, Config, OutputManager
from active_torchference.environment import OscillatorEnvironment
from active_torchference.orchestrators import Logger
from active_torchference.orchestrators.runner import ExperimentRunner


@pytest.fixture
def logger(tmp_path):
    return Logger(output_manager=OutputManager(tmp_path, "trial"))


@pytest.fixture
def runner_factory(tmp_path):
    def create():
        config = Config(
            hidden_dim=2,
            num_belief_iterations=1,
            num_policy_iterations=1,
            num_rollouts=2,
            horizon=1,
        )
        agent = ActiveInferenceAgent(config)
        environment = OscillatorEnvironment(config, frequency=0.5, noise_std=0.0)
        return ExperimentRunner(agent, environment, Logger(OutputManager(tmp_path, "trial")))

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        yield create


def _artifact_names(directory):
    return {
        path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()
    }


@pytest.mark.parametrize("operation", ["run", "evaluate", "save_metrics", "save_run_metadata"])
def test_reopened_metadata_only_run_is_preserved(runner_factory, tmp_path, operation):
    previous = runner_factory()
    original = previous.logger.output_manager.experiment_dir
    previous.logger.save_run_metadata({"environment": "oscillator", "episodes": 9})
    original_metadata = original / "metadata" / "run.json"
    original_bytes = original_metadata.read_bytes()

    runner = runner_factory()
    logger = runner.logger
    if operation in ("run", "evaluate"):
        getattr(runner, operation)(num_episodes=1, max_steps_per_episode=1, verbose=False)
        expected_artifacts = {
            "checkpoints/final_checkpoint.pt",
            "config/config.json",
            "data/episode_0000.json",
            "logs/metrics.json",
        }
    else:
        runner.run_episode(max_steps=1, deterministic=True)
        assert set(tmp_path.iterdir()) == {original}
        if operation == "save_metrics":
            logger.save_metrics()
            expected_artifacts = {"logs/metrics.json"}
        else:
            logger.save_run_metadata({"episodes": 1})
            expected_artifacts = {"metadata/run.json"}

    current = logger.output_manager.experiment_dir
    assert current != original
    assert set(tmp_path.iterdir()) == {original, current}
    assert _artifact_names(original) == {"metadata/run.json"}
    assert original_metadata.read_bytes() == original_bytes
    assert _artifact_names(current) == expected_artifacts
    if operation == "save_run_metadata":
        assert json.loads((current / "metadata" / "run.json").read_bytes()) == {"episodes": 1}
    else:
        assert json.loads((current / "logs" / "metrics.json").read_bytes())["timesteps"] == [0]


def test_explicit_metadata_preparation_and_postprocessing_use_the_same_run(runner_factory):
    previous = runner_factory()
    previous.logger.save_run_metadata({"episodes": 9})
    original = previous.logger.output_manager.experiment_dir
    original_metadata = original / "metadata" / "run.json"
    original_bytes = original_metadata.read_bytes()

    runner = runner_factory()
    logger = runner.logger
    logger.save_run_metadata({"episodes": 2})
    prepared = logger.output_manager.experiment_dir
    assert prepared != original

    logger.save_run_metadata({"episodes": 1})
    prepared_metadata = prepared / "metadata" / "run.json"
    prepared_bytes = prepared_metadata.read_bytes()
    assert json.loads(prepared_bytes) == {"episodes": 1}
    runner.run_episode(max_steps=1, deterministic=True)
    runner.run(num_episodes=1, max_steps_per_episode=1, deterministic=True, verbose=False)

    assert logger.output_manager.experiment_dir == prepared
    assert prepared_metadata.read_bytes() == prepared_bytes
    logger.save_run_metadata({"episodes": 1, "reviewed": True})
    assert logger.output_manager.experiment_dir == prepared
    assert json.loads(prepared_metadata.read_bytes()) == {"episodes": 1, "reviewed": True}
    assert _artifact_names(original) == {"metadata/run.json"}
    assert original_metadata.read_bytes() == original_bytes


def test_legacy_logger_writes_to_unified_layout(tmp_path):
    logger = Logger(log_dir=tmp_path, experiment_name="legacy")
    logger.log_custom("success", True)
    logger.save_metrics()

    experiment_dir = tmp_path / "legacy"
    assert {path.name for path in experiment_dir.iterdir() if path.is_dir()} == {
        "animations",
        "checkpoints",
        "config",
        "data",
        "logs",
        "metadata",
        "visualizations",
    }
    metrics = json.loads((experiment_dir / "logs" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["custom"] == {"success": [True]}


def test_metrics_preserve_float64_and_use_population_statistics(logger):
    value = float(2**40) + 0.125
    for step, metric in enumerate((value, value + 0.5)):
        observation = torch.tensor(metric, dtype=torch.float64)
        logger.log_step(
            step, {"vfe": observation, "efe": -observation}, {"distance_to_goal": observation}
        )
        summary = logger.get_summary()
        assert summary["total_steps"] == step + 1
        assert summary["vfe_mean"] == value + 0.25 * step
        assert summary["efe_mean"] == -(value + 0.25 * step)
        assert summary["distance_mean"] == value + 0.25 * step
        assert summary["vfe_std"] == summary["efe_std"] == 0.25 * step
        assert summary["vfe_final"] == summary["distance_final"] == metric

    logger.log_custom("distribution", torch.tensor([value, -value], dtype=torch.float64))
    logger.save_metrics()
    path = logger.output_manager.get_path("logs", "metrics.json")
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "timesteps": [0, 1],
        "vfe": [value, value + 0.5],
        "efe": [-value, -(value + 0.5)],
        "distance_to_goal": [value, value + 0.5],
        "custom": {"distribution": [[value, -value]]},
    }


@pytest.mark.parametrize(
    ("key", "bad_value"),
    [
        pytest.param("timestep", float("nan"), id="nonfinite-timestep"),
        pytest.param("timestep", True, id="boolean-timestep"),
        pytest.param("vfe", torch.tensor([1.0, 2.0]), id="multiple-vfe-values"),
        pytest.param("vfe", 1 + 0j, id="complex-vfe"),
        pytest.param("efe", "1.0", id="string-efe"),
        pytest.param("distance_to_goal", torch.tensor([float("inf")]), id="nonfinite-distance"),
    ],
)
def test_invalid_step_does_not_leave_partial_metrics(logger, key, bad_value):
    logger.log_step(0, {"vfe": 2.0}, {})
    sample = {"timestep": 1, "vfe": 3.0, "efe": 4.0, "distance_to_goal": 0.125}
    sample[key] = bad_value

    with pytest.raises(ValueError, match=rf"'{key}'.*finite real scalar"):
        logger.log_step(
            sample["timestep"],
            {"vfe": sample["vfe"], "efe": sample["efe"]},
            {"distance_to_goal": sample["distance_to_goal"]},
        )

    logger.log_step(
        torch.tensor([1]),
        {"vfe": 1.25, "efe": torch.tensor([-0.5])},
        {"distance_to_goal": torch.tensor(0.75)},
    )
    logger.save_metrics()
    path = logger.output_manager.get_path("logs", "metrics.json")
    assert json.loads(path.read_bytes()) == {
        "timesteps": [0, 1],
        "vfe": [2.0, 1.25],
        "efe": [-0.5],
        "distance_to_goal": [0.75],
        "custom": {},
    }


def test_config_and_episode_are_native_json(logger):
    config = Config(dtype=torch.float64, extra={"enabled": False, "runs": 3, "comment": None})
    logger.save_config(config)
    logger.log_episode(0, {"done": False, "observations": torch.tensor([[0.25, 0.5]])})

    config_path = logger.output_manager.get_path("config", "config.json")
    episode_path = logger.output_manager.get_path("data", "episode_0000.json")
    assert json.loads(config_path.read_text(encoding="utf-8")) == config.to_dict()
    assert json.loads(episode_path.read_text(encoding="utf-8")) == {
        "done": False,
        "observations": [[0.25, 0.5]],
    }


@pytest.mark.parametrize(
    ("bad_value", "error", "message"),
    [
        (float("nan"), ValueError, "Out of range float values"),
        (float("inf"), ValueError, "Out of range float values"),
        (float("-inf"), ValueError, "Out of range float values"),
        ({1}, TypeError, "not JSON serializable"),
    ],
    ids=["nan", "positive-infinity", "negative-infinity", "unsupported-value"],
)
def test_failed_json_serialization_preserves_artifacts(logger, bad_value, error, message):
    logger.save_config({"quality": 0.5})
    logger.save_run_metadata({"quality": 0.5})
    logger.log_custom("quality", 0.5)
    logger.save_metrics()
    logger.log_episode(0, {"quality": 0.5})
    # Strict saves must still reject bad data introduced through the public metrics mapping.
    logger.metrics["custom"]["quality"].append(bad_value)

    manager = logger.output_manager
    for path, write in (
        (
            manager.get_path("config", "config.json"),
            lambda: logger.save_config({"quality": bad_value}),
        ),
        (manager.get_path("logs", "metrics.json"), logger.save_metrics),
        (
            manager.get_path("metadata", "run.json"),
            lambda: logger.save_run_metadata({"quality": bad_value}),
        ),
        (
            manager.get_path("data", "episode_0000.json"),
            lambda: logger.log_episode(0, {"quality": bad_value}),
        ),
    ):
        previous = path.read_bytes()
        with pytest.raises(error, match=message):
            write()
        assert path.read_bytes() == previous
        assert set(path.parent.iterdir()) == {path}

    assert logger.get_summary()["episodes"] == 1


@pytest.mark.parametrize(
    "bad_value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        "1.0",
        {1},
        1 + 0j,
        torch.tensor([1.0, float("nan")]),
        torch.tensor([1 + 0j, 2 + 0j]),
        [0.25, (0.5, torch.tensor(float("-inf")))],
    ],
    ids=[
        "nan",
        "positive-infinity",
        "negative-infinity",
        "string",
        "set",
        "complex",
        "nonfinite-tensor",
        "complex-tensor",
        "nested-nonfinite",
    ],
)
def test_invalid_custom_metric_does_not_mutate_logs(logger, bad_value):
    logger.log_custom("quality", 0.5)

    for key in ("quality", "new"):
        with pytest.raises(ValueError, match=rf"Custom metric '{key}'.*finite real values"):
            logger.log_custom(key, bad_value)

    assert logger.metrics["custom"] == {"quality": [0.5]}
    logger.log_custom("quality", torch.tensor(0.25, dtype=torch.float64))
    logger.save_metrics()
    path = logger.output_manager.get_path("logs", "metrics.json")
    assert json.loads(path.read_bytes())["custom"] == {"quality": [0.5, 0.25]}


def test_custom_metrics_snapshot_nested_values(logger):
    values = [torch.tensor([0.25, -0.5]), (True, 2)]
    logger.log_custom("distribution", values)
    values[0].fill_(float("nan"))
    values.append(float("inf"))

    logger.save_metrics()
    path = logger.output_manager.get_path("logs", "metrics.json")
    assert json.loads(path.read_bytes())["custom"] == {"distribution": [[[0.25, -0.5], [True, 2]]]}


@pytest.mark.parametrize(
    "bad_value", [{1}, (value for value in range(1))], ids=["set", "generator"]
)
def test_config_validation_preserves_saved_config(logger, bad_value):
    config = Config(extra={"quality": 0.5})
    logger.save_config(config)
    path = logger.output_manager.get_path("config", "config.json")
    previous = path.read_bytes()

    config.extra["quality"] = bad_value
    with pytest.raises(ValueError, match="extra must contain only JSON-compatible values"):
        logger.save_config(config)

    assert path.read_bytes() == previous
    assert set(path.parent.iterdir()) == {path}


def test_metrics_do_not_escape_the_logs_directory(logger):
    with pytest.raises(ValueError, match="Output filename"):
        logger.save_metrics("../escaped.json")
    assert not (logger.output_manager.experiment_dir / "escaped.json").exists()


class _MetadataLabel(str, Enum):
    RUN = "run"
    BASELINE = "baseline"

    def __str__(self) -> str:
        return f"metadata:{self.name}"


class _MetadataCount(IntEnum):
    TWO = 2


class _MetadataRatio(float):
    def __float__(self) -> float:
        return 42.0


def test_checkpoint_round_trip_and_failed_replacement(logger):
    config = Config(
        dtype=torch.float64,
        horizon=_MetadataCount.TWO,
        precision_prior=_MetadataRatio(0.75),
        extra={
            _MetadataLabel.RUN: [
                _MetadataLabel.BASELINE,
                _MetadataCount.TWO,
                _MetadataRatio(0.25),
                False,
            ]
        },
    )
    with torch.random.fork_rng(devices=[]):
        agent = ActiveInferenceAgent(config)
    with torch.no_grad():
        next(agent.generative_model.parameters()).fill_(0.625)
        next(agent.transition_model.parameters()).fill_(-0.375)
        agent.beliefs.mean.fill_(0.750000000000125)
        agent.beliefs.prior_mean.fill_(0.125)
        agent.policy_evaluator.action_mean.fill_(-0.25)

    logger.save_config(config)
    logger.save_agent_state(agent)
    path = logger.output_manager.get_path("checkpoints", "final_checkpoint.pt")
    previous = path.read_bytes()

    class ModuleWithUnpicklableState(torch.nn.Module):
        def get_extra_state(self):
            return (value for value in range(1))

        def save_state(self):
            return self.state_dict()

    with pytest.raises(TypeError, match="generator"):
        logger.save_agent_state(ModuleWithUnpicklableState())
    assert path.read_bytes() == previous
    assert set(path.parent.iterdir()) == {path}

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    saved_config = checkpoint["config"]
    config_path = logger.output_manager.get_path("config", "config.json")
    assert saved_config == json.loads(config_path.read_text(encoding="utf-8"))
    assert saved_config["horizon"] == 2
    assert saved_config["precision_prior"] == 0.75
    assert saved_config["extra"] == {"run": ["baseline", 2, 0.25, False]}
    assert saved_config["extra"]["run"][-1] is False

    with torch.random.fork_rng(devices=[]):
        restored = ActiveInferenceAgent(Config.from_dict(saved_config, apply_seed=False))
    restored.load_state(checkpoint)
    for model_name in ("generative_model", "transition_model"):
        torch.testing.assert_close(
            getattr(restored, model_name).state_dict(),
            getattr(agent, model_name).state_dict(),
            rtol=0,
            atol=0,
        )
    assert restored.beliefs.to_dict() == agent.beliefs.to_dict()
    assert restored.policy_evaluator.to_dict() == agent.policy_evaluator.to_dict()

    with pytest.raises(ValueError, match="Checkpoint name"):
        logger.save_agent_state(agent, checkpoint_name="")
