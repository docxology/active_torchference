"""Tests for configuration system."""

import json

import pytest
import torch

from active_torchference.agent import ActiveInferenceAgent
from active_torchference.config import Config


def test_config_initialization():
    config = Config()
    assert config.hidden_dim == 4
    assert config.obs_dim == 2
    assert config.action_dim == 2
    assert config.device == torch.device("cpu")


def test_config_round_trip():
    extra = {"labels": ["training", {"name": "baseline"}], "enabled": True}
    with torch.random.fork_rng(devices=[]):
        config = Config(
            hidden_dim=3,
            obs_dim=3,
            action_dim=1,
            learning_rate_beliefs=0,
            learning_rate_policy=0,
            num_belief_iterations=2,
            num_policy_iterations=2,
            num_rollouts=3,
            horizon=2,
            temperature=0.5,
            device=torch.device("cpu:0"),
            dtype=torch.float64,
            precision_obs=2.0,
            precision_state=3.0,
            precision_prior=0.75,
            epistemic_weight=-0.25,
            pragmatic_weight=1.5,
            seed=123,
            extra=extra,
        )
        snapshot = config.to_dict()
        payload = json.loads(json.dumps(snapshot))
        restored = Config.from_dict(payload)

        agent = ActiveInferenceAgent(restored)
        action, _ = agent.step(
            torch.zeros(restored.obs_dim),
            torch.ones(restored.obs_dim),
            deterministic=True,
        )

    assert restored == config
    assert payload == snapshot
    assert action.shape == (config.action_dim,)
    assert action.dtype == torch.float64

    extra["labels"][1]["name"] = "caller mutation"
    snapshot["extra"]["labels"][1]["name"] = "snapshot mutation"
    payload["extra"]["labels"][1]["name"] = "payload mutation"
    assert (
        restored.extra
        == config.extra
        == {
            "labels": ["training", {"name": "baseline"}],
            "enabled": True,
        }
    )


def test_config_from_legacy_dict_uses_defaults_for_missing_fields():
    payload = {"hidden_dim": 10, "obs_dim": 5, "learning_rate_beliefs": 0.2}
    assert Config.from_dict(payload) == Config(**payload)


@pytest.mark.parametrize(
    ("name", "dtype"),
    [
        ("float16", torch.float16),
        ("torch.bfloat16", torch.bfloat16),
        ("torch.float", torch.float32),
    ],
)
def test_config_accepts_floating_dtype_names(name, dtype):
    assert Config.from_dict({"dtype": name}).dtype == dtype


@pytest.mark.parametrize(
    "dtype", ["torch.nonexistent", "torch.Tensor", "torch.int64", "torch.complex64"]
)
def test_config_rejects_invalid_dtype_names(dtype):
    with pytest.raises(ValueError, match="dtype"):
        Config.from_dict({"dtype": dtype})


@pytest.mark.parametrize("dtype", [torch.int64, torch.bool, torch.complex64, None])
def test_config_rejects_unsupported_computational_dtypes(dtype):
    with pytest.raises(ValueError, match="dtype"):
        Config(dtype=dtype)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("hidden_dim", 0),
        ("obs_dim", -1),
        ("action_dim", True),
        ("num_belief_iterations", 1.0),
        ("num_policy_iterations", 0),
        ("num_rollouts", -1),
        ("horizon", "2"),
        ("precision_obs", 0),
        ("precision_state", -1),
        ("precision_prior", float("inf")),
        ("precision_prior", None),
        ("temperature", 0),
        ("temperature", -1),
        ("temperature", float("nan")),
        ("temperature", float("inf")),
        ("learning_rate_beliefs", -0.1),
        ("learning_rate_beliefs", float("-inf")),
        ("learning_rate_policy", True),
        ("learning_rate_policy", float("nan")),
        ("epistemic_weight", float("inf")),
        ("epistemic_weight", "1.0"),
        ("pragmatic_weight", 10**400),
        ("seed", True),
        ("seed", 42.0),
        ("seed", -(2**63) - 1),
        ("seed", 2**64),
    ],
)
def test_config_rejects_invalid_numeric_parameters(field, value):
    with pytest.raises(ValueError, match=field):
        Config(**{field: value})
    with pytest.raises(ValueError):
        Config.from_dict({field: value}, apply_seed=False)


@pytest.mark.parametrize(
    "extra",
    [
        None,
        [],
        {"nested": [{1: "would become a string key"}]},
        {"nested": [(1, 2)]},
        {"nested": [float("nan")]},
    ],
)
def test_config_rejects_non_json_extra(extra):
    with pytest.raises(ValueError, match="extra"):
        Config.from_dict({"extra": extra})


def test_config_rejects_circular_extra():
    extra = {}
    extra["self"] = extra
    with pytest.raises(ValueError, match="circular"):
        Config(extra=extra)


@pytest.mark.parametrize("seed", [-(2**63), 42, 2**64 - 1])
def test_config_seed_reproducibility(seed):
    expected = torch.rand(10, generator=torch.Generator().manual_seed(seed))
    with torch.random.fork_rng(devices=[]):
        Config(seed=seed)
        assert torch.equal(torch.rand(10), expected)
        Config.from_dict({"seed": seed})
        assert torch.equal(torch.rand(10), expected)


@pytest.mark.parametrize("seed", [-(2**63), 42, 2**64 - 1])
def test_config_from_dict_can_preserve_seed_without_touching_rng(seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(654)
        state = torch.random.get_rng_state()

        config = Config.from_dict({"seed": seed, "dtype": "float64"}, apply_seed=False)

        assert torch.equal(torch.random.get_rng_state(), state)
        assert config.seed == seed
        assert config.dtype == torch.float64


def test_invalid_config_does_not_seed_torch():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        state = torch.random.get_rng_state()
        with pytest.raises(ValueError, match="temperature"):
            Config(seed=123, temperature=0)
        assert torch.equal(torch.random.get_rng_state(), state)
