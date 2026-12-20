"""Agent checkpoint compatibility, atomicity, and file verification tests."""

from copy import deepcopy
import json
from math import exp, sqrt
from pathlib import Path

import pytest
import torch

from active_torchference._artifacts import evidence_path
from active_torchference.agent import ActiveInferenceAgent
from active_torchference.cli import main
from active_torchference.config import Config
from active_torchference.environment import ContinuousEnvironment
from active_torchference.orchestrators.logger import Logger
from active_torchference.orchestrators.runner import ExperimentRunner
from active_torchference.output_manager import OutputManager


@pytest.fixture(autouse=True)
def isolated_cpu_rng():
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(23)
        yield


@pytest.fixture
def stepped_agent():
    agent = ActiveInferenceAgent(
        Config(num_belief_iterations=2, num_policy_iterations=2, num_rollouts=3, horizon=2)
    )
    agent.step(torch.tensor([1.0, 2.0]), torch.tensor([1.5, 2.5]))
    with torch.inference_mode():
        agent.beliefs.set_prior(
            -torch.ones_like(agent.beliefs.mean), torch.full_like(agent.beliefs.mean, 1.25)
        )
    return agent


def _state_tensors(agent):
    return (
        *agent.generative_model.parameters(),
        *agent.transition_model.parameters(),
        agent.beliefs.mean,
        agent.beliefs.log_std,
        agent.beliefs.prior_mean,
        agent.beliefs.prior_log_std,
        agent.policy_evaluator.action_mean,
        agent.policy_evaluator.action_log_std,
    )


@pytest.mark.parametrize("inference_prior", [False, True], ids=["regular-prior", "inference-prior"])
def test_checkpoint_restores_models_priors_and_config(tmp_path, inference_prior):
    config = Config(
        dtype=torch.float64,
        num_belief_iterations=7,
        num_policy_iterations=2,
        num_rollouts=3,
        horizon=2,
    )
    agent = ActiveInferenceAgent(config)
    agent.beliefs.set_prior(
        torch.tensor([1.0, -0.25, 0.5, 1.5]), torch.tensor([0.5, 1.5, 2.0, 0.75])
    )
    preferred_obs = torch.tensor([1.5, 2.5])
    agent.step(torch.tensor([1.0, 2.0]), preferred_obs, deterministic=True)
    state = agent.save_state()

    models = (agent.generative_model, agent.transition_model)
    expected_weights = [
        {key: weight.clone() for key, weight in model.state_dict().items()} for model in models
    ]
    # A saved checkpoint must not reference the live model parameters.
    with torch.no_grad():
        for model in models:
            for parameter in model.parameters():
                parameter.zero_()
    checkpoint = tmp_path / "agent.pt"
    torch.save(state, checkpoint)
    for model, expected in zip(models, expected_weights, strict=True):
        model.load_state_dict(expected)

    loaded = torch.load(checkpoint, weights_only=True)
    restored_config = Config.from_dict(json.loads(json.dumps(loaded["config"])))
    assert restored_config.dtype is torch.float64
    assert restored_config.num_belief_iterations == 7
    restored = ActiveInferenceAgent(restored_config)
    restored.step(torch.tensor([-0.75, 0.5]), preferred_obs)
    with torch.inference_mode(inference_prior):
        restored.beliefs.set_prior(
            -torch.ones_like(restored.beliefs.mean), torch.full_like(restored.beliefs.mean, 1.25)
        )
    tensors = _state_tensors(restored)
    tensors[0].requires_grad_(False)
    restored.beliefs.log_std.requires_grad_(False)
    restored.policy_evaluator.action_mean.requires_grad_(False)
    requires_grad = tuple(tensor.requires_grad for tensor in tensors)
    live_config = restored_config.to_dict()
    loaded["config"].update(seed=99, num_belief_iterations=1)
    rng_state = torch.get_rng_state()

    restored.load_state(loaded)

    assert restored.config is restored_config
    assert restored.config.to_dict() == live_config
    assert torch.equal(torch.get_rng_state(), rng_state)
    assert all(not values for values in restored.get_history().values())
    for actual, original, enabled in zip(
        _state_tensors(restored), tensors, requires_grad, strict=True
    ):
        assert actual is original
        assert actual.requires_grad is enabled
    for model, expected in zip(
        (restored.generative_model, restored.transition_model), expected_weights, strict=True
    ):
        torch.testing.assert_close(model.state_dict(), expected, rtol=0, atol=0)
    for name in ("mean", "log_std", "prior_mean", "prior_log_std"):
        torch.testing.assert_close(
            getattr(restored.beliefs, name), getattr(agent.beliefs, name), rtol=0, atol=0
        )
    for name in ("action_mean", "action_log_std"):
        torch.testing.assert_close(
            getattr(restored.policy_evaluator, name),
            getattr(agent.policy_evaluator, name),
            rtol=0,
            atol=0,
        )

    observation = torch.tensor([-1.0, 1.5])
    expected_action, expected_info = agent.step(observation, preferred_obs, deterministic=True)
    torch.set_rng_state(rng_state)
    actual_action, actual_info = restored.step(observation, preferred_obs, deterministic=True)
    torch.testing.assert_close(actual_action, expected_action, rtol=0, atol=0)
    torch.testing.assert_close(actual_info, expected_info, rtol=0, atol=0)

    restored.reset()
    torch.testing.assert_close(restored.beliefs.mean, agent.beliefs.prior_mean, rtol=0, atol=0)
    torch.testing.assert_close(
        restored.beliefs.log_std, agent.beliefs.prior_log_std, rtol=0, atol=0
    )


def test_load_legacy_checkpoint_preserves_model_weights_and_unspecified_priors(stepped_agent):
    state = stepped_agent.save_state()
    del state["models"]
    del state["config"]["num_belief_iterations"]
    del state["beliefs"]["prior_mean"]
    del state["beliefs"]["prior_log_std"]

    legacy = ActiveInferenceAgent(Config.from_dict(state["config"]))
    assert legacy.config.num_belief_iterations == Config().num_belief_iterations
    legacy.beliefs.set_prior(torch.ones(4), torch.full((4,), 2.0))
    models = (legacy.generative_model, legacy.transition_model)
    expected_weights = [
        {key: weight.clone() for key, weight in model.state_dict().items()} for model in models
    ]
    legacy.load_state(state)

    for model, expected in zip(models, expected_weights, strict=True):
        torch.testing.assert_close(model.state_dict(), expected, rtol=0, atol=0)
    torch.testing.assert_close(legacy.beliefs.mean, stepped_agent.beliefs.mean, rtol=0, atol=0)
    torch.testing.assert_close(
        legacy.beliefs.log_std, stepped_agent.beliefs.log_std, rtol=0, atol=0
    )
    assert legacy.policy_evaluator.to_dict() == stepped_agent.policy_evaluator.to_dict()
    legacy.reset()
    torch.testing.assert_close(legacy.beliefs.mean, torch.ones(4))
    torch.testing.assert_close(legacy.beliefs.std, torch.full((4,), 2.0))


_MISSING = object()
_TRANSITION_BIAS = ("models", "transition", "transition_net.0.bias")


@pytest.mark.parametrize(
    ("path", "replacement", "message"),
    [
        pytest.param(("models", "transition"), _MISSING, r"models.*missing", id="missing-model"),
        pytest.param(
            ("models", "transition", "unexpected"),
            0,
            r"models\.transition.*unexpected",
            id="unexpected-model-key",
        ),
        pytest.param(_TRANSITION_BIAS, _MISSING, r"models\.transition.*missing", id="missing-key"),
        pytest.param(
            _TRANSITION_BIAS, torch.zeros(1), r"transition_net\.0\.bias.*shape", id="shape"
        ),
        pytest.param(
            _TRANSITION_BIAS,
            torch.zeros(8, dtype=torch.complex64),
            r"transition_net\.0\.bias.*real values",
            id="complex",
        ),
        pytest.param(
            _TRANSITION_BIAS,
            torch.full((8,), float("nan")),
            r"transition_net\.0\.bias.*finite values",
            id="nonfinite",
        ),
        pytest.param(
            _TRANSITION_BIAS,
            torch.full((8,), 1e40, dtype=torch.float64),
            r"transition_net\.0\.bias.*finite values",
            id="overflow-after-conversion",
        ),
        pytest.param(("beliefs", "mean"), [0.0], r"beliefs\.mean.*shape", id="posterior-shape"),
        pytest.param(
            ("beliefs", "log_std"), _MISSING, r"beliefs\.log_std.*required", id="posterior-pair"
        ),
        pytest.param(("beliefs", "prior_mean"), _MISSING, r"prior_mean.*together", id="prior-pair"),
        pytest.param(
            ("beliefs", "prior_log_std"),
            [-1000.0] * 4,
            r"prior_log_std.*finite positive",
            id="underflowed-prior-spread",
        ),
        pytest.param(
            ("beliefs", "log_std"),
            [1000.0] * 4,
            r"beliefs\.log_std.*finite positive",
            id="overflowed-posterior-spread",
        ),
        pytest.param(
            ("policy", "action_mean"),
            [0.0, float("inf")],
            r"action_mean.*finite values",
            id="nonfinite-policy",
        ),
        pytest.param(
            ("policy", "action_log_std"),
            [float("-inf"), 0.0],
            r"action_log_std.*finite values",
            id="nonfinite-policy-log-spread",
        ),
        pytest.param(
            ("policy", "action_log_std"),
            [1000.0, 0.0],
            r"action_log_std.*finite tempered action standard deviation",
            id="overflowed-policy-spread",
        ),
    ],
)
def test_malformed_checkpoint_leaves_agent_intact(stepped_agent, path, replacement, message):
    agent = stepped_agent
    checkpoint = ActiveInferenceAgent(agent.config).save_state()
    source = checkpoint
    for part in path[:-1]:
        source = source[part]
    if replacement is _MISSING:
        del source[path[-1]]
    else:
        source[path[-1]] = replacement
    before = agent.save_state()
    tensors = _state_tensors(agent)
    history = agent.get_history()
    history_before = deepcopy(history)
    rng_state = torch.get_rng_state()

    with pytest.raises(ValueError, match=message):
        agent.load_state(checkpoint)

    after = agent.save_state()
    torch.testing.assert_close(after["models"], before["models"], rtol=0, atol=0)
    assert after["beliefs"] == before["beliefs"]
    assert after["policy"] == before["policy"]
    assert all(a is b for a, b in zip(_state_tensors(agent), tensors, strict=True))
    assert agent.get_history() is history
    torch.testing.assert_close(history, history_before, rtol=0, atol=0)
    assert torch.equal(torch.get_rng_state(), rng_state)


@pytest.mark.parametrize(
    ("dtype", "temperature", "log_std"),
    [
        pytest.param(torch.float16, 1e-4, 12.0, id="float16"),
        pytest.param(torch.float32, 1e-8, 90.0, id="float32"),
    ],
)
def test_checkpoint_restores_finite_tempered_action_scale(dtype, temperature, log_std):
    agent = ActiveInferenceAgent(Config(dtype=dtype, temperature=temperature, action_dim=1))
    state = agent.save_state()
    state["policy"]["action_log_std"] = [log_std]
    state["config"]["temperature"] = 1.0

    agent.load_state(state)

    rng_state = torch.get_rng_state()
    actions = agent.policy_evaluator.sample_actions(8)
    torch.set_rng_state(rng_state)
    noise = torch.randn_like(actions)
    expected = (noise.double() * (exp(log_std) * sqrt(temperature))).to(dtype)

    assert agent.policy_evaluator.action_log_std.item() == log_std
    assert torch.isfinite(actions).all()
    torch.testing.assert_close(actions, expected, rtol=max(torch.finfo(dtype).eps, 4e-6), atol=0)


@pytest.mark.parametrize("temperature", [1e-20, 1e-100], ids=["half-underflow", "float-underflow"])
def test_verify_and_sample_tiny_temperature_checkpoint(tmp_path, capsys, temperature):
    settings = tmp_path / "input.json"
    settings.write_text(
        json.dumps(
            {
                "seed": 19,
                "device": "cpu",
                "dtype": "float16",
                "hidden_dim": 1,
                "num_belief_iterations": 1,
                "num_policy_iterations": 1,
                "num_rollouts": 1,
                "horizon": 1,
                "learning_rate_policy": 0,
                "temperature": temperature,
            }
        ),
        encoding="utf-8",
    )
    assert (
        main(
            [
                "--config",
                str(settings),
                "--environment",
                "oscillator",
                "--steps",
                "1",
                "--output-root",
                str(tmp_path),
                "--name",
                "oscillator",
            ]
        )
        == 0
    )
    streams = capsys.readouterr()
    assert not streams.err
    generated = json.loads(streams.out)
    assert generated["environment"] == "oscillator" and generated["total_steps"] == 1
    root = Path(generated["experiment_dir"])

    rng_before = torch.get_rng_state()
    assert main(["--verify", str(root)]) == 0
    streams = capsys.readouterr()
    assert not streams.err
    assert json.loads(streams.out) == {**generated, "verified": True}
    assert torch.equal(torch.get_rng_state(), rng_before)

    state = torch.load(
        root / "checkpoints/final_checkpoint.pt", map_location="cpu", weights_only=True
    )
    assert state["config"]["temperature"] == temperature
    assert state["policy"]["action_log_std"] == [0.0] * state["config"]["action_dim"]
    # A float32 recipient exposes the noise that can be lost when sampled
    # actions are cast to float16, or lost in float32 itself at 1e-100.
    for dtype in (torch.float16, torch.float32):
        config = Config.from_dict({**state["config"], "dtype": dtype}, apply_seed=False)
        agent = ActiveInferenceAgent(config)
        rng_before = torch.get_rng_state()
        agent.load_state(state)
        assert torch.equal(torch.get_rng_state(), rng_before)
        actions = agent.policy_evaluator.sample_actions(8)

        generator = torch.Generator().set_state(rng_before)
        noise = torch.randn(8, config.action_dim, dtype=dtype, generator=generator)
        expected = torch.tensor(state["policy"]["action_mean"]) + noise.double() * sqrt(temperature)
        torch.testing.assert_close(actions, expected.to(dtype), rtol=4e-6, atol=0)
        assert torch.equal(torch.get_rng_state(), generator.get_state())


@pytest.fixture
def saved_experiment(tmp_path):
    config = Config(
        hidden_dim=1, num_belief_iterations=1, num_policy_iterations=1, num_rollouts=1, horizon=1
    )
    config.seed = torch.initial_seed()
    output = OutputManager(output_root=tmp_path, experiment_name="run")
    logger = Logger(output_manager=output)
    logger.save_run_metadata(
        {
            "environment": "continuous",
            "seed": config.seed,
            "episodes": 1,
            "max_steps_per_episode": 1,
            "deterministic": True,
        }
    )
    runner = ExperimentRunner(ActiveInferenceAgent(config), ContinuousEnvironment(config), logger)
    runner.run(num_episodes=1, max_steps_per_episode=1, deterministic=True, verbose=False)
    return output.experiment_dir


@pytest.mark.parametrize(
    ("replace", "reason"),
    [
        pytest.param(lambda bias: bias[:1], "must have shape", id="wrong-shape"),
        pytest.param(torch.Tensor.double, "must have dtype", id="finite-castable-dtype"),
        pytest.param(torch.Tensor.tolist, "must be a tensor", id="castable-list"),
        pytest.param(torch.Tensor.to_sparse, "must be a dense, materialized tensor", id="sparse"),
        pytest.param(
            lambda bias: bias[:1].clone().expand_as(bias),
            "must have materialized storage",
            id="broadcast-storage",
        ),
    ],
)
def test_verify_rejects_malformed_saved_model_tensor(saved_experiment, replace, reason, capsys):
    checkpoint = saved_experiment / "checkpoints/final_checkpoint.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    weights = state["models"]["transition"]
    key = "transition_net.0.bias"
    weights[key] = replace(weights[key])
    torch.save(state, checkpoint)
    rng_before = torch.get_rng_state()

    with pytest.raises(SystemExit) as failure:
        main(["--verify", str(saved_experiment)])
    assert failure.value.code == 1
    streams = capsys.readouterr()
    assert not streams.out
    diagnostic = f"could not restore checkpoint: checkpoint models.transition.{key} {reason}"
    assert f"{checkpoint}: {diagnostic}" in streams.err
    assert torch.equal(torch.get_rng_state(), rng_before)


def test_evidence_distinguishes_lexical_root_from_artifact_traversal(
    saved_experiment, monkeypatch, capsys
):
    caller = saved_experiment.parent / "caller"
    caller.mkdir()
    monkeypatch.chdir(caller)
    root = Path("..") / saved_experiment.name

    assert main(["--verify", str(root)]) == 0
    streams = capsys.readouterr()
    assert not streams.err
    summary = json.loads(streams.out)
    assert summary["verified"] is True
    assert saved_experiment.samefile(summary["experiment_dir"])

    artifact = root / "data" / ".." / "checkpoints" / "final_checkpoint.pt"
    with pytest.raises(ValueError, match=r"evidence path cannot contain '\.\.'"):
        evidence_path(root, artifact)
