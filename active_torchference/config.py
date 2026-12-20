"""Configuration system for Active Inference models."""

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from sys import float_info
from typing import Any

import torch

_COMPUTATIONAL_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _json_primitive(value: Any) -> Any:
    # Use the underlying JSON value, not a subclass's conversion or display method.
    if isinstance(value, str):
        return str.__str__(value)
    if isinstance(value, int) and not isinstance(value, bool):
        return int.__int__(value)
    if isinstance(value, float):
        return float.__float__(value)
    return value


def _is_finite_number(value: object) -> bool:
    # A direct comparison also rejects integers too large to convert to float.
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and -float_info.max <= value <= float_info.max
    )


def _validate_seed(seed: object) -> int | None:
    seed = _json_primitive(seed)
    if seed is None:
        return None
    if not isinstance(seed, int) or isinstance(seed, bool) or not -(2**63) <= seed <= 2**64 - 1:
        raise ValueError("seed must be an integer in [-2**63, 2**64 - 1] or None")
    return seed


def _snapshot_extra(extra: dict[str, Any], *, serialize: bool = False) -> dict[str, Any]:
    if not isinstance(extra, dict):
        raise ValueError("extra must be a dictionary")
    if not extra:
        return {}

    ancestors: set[int] = set()

    def copy_value(value: Any) -> Any:
        primitive = _json_primitive(value)
        if primitive is None or isinstance(primitive, (str, int)) or _is_finite_number(primitive):
            return primitive if serialize else value
        if not isinstance(value, (dict, list)):
            raise ValueError("extra must contain only JSON-compatible values")

        identity = id(value)
        if identity in ancestors:
            raise ValueError("extra must not contain circular references")
        ancestors.add(identity)
        try:
            if isinstance(value, list):
                return [copy_value(item) for item in value]

            result = {}
            for key, item in value.items():
                if not isinstance(key, str):
                    raise ValueError("extra dictionary keys must be strings")
                result[str.__str__(key) if serialize else key] = copy_value(item)
            return result
        finally:
            ancestors.remove(identity)

    return copy_value(extra)


@dataclass
class Config:
    """
    Configuration for Active Inference agent and environment.

    Attributes:
        hidden_dim: Dimensionality of hidden states.
        obs_dim: Dimensionality of observations.
        action_dim: Dimensionality of actions.
        learning_rate_beliefs: Learning rate for belief updates; zero freezes them.
        learning_rate_policy: Learning rate for policy updates; zero freezes them.
        num_belief_iterations: Number of iterations for belief updates.
        num_policy_iterations: Number of iterations for policy optimization.
        num_rollouts: Number of candidate policies evaluated per policy iteration.
        horizon: Planning horizon for policy evaluation.
        temperature: Multiplier on the Gaussian action variance during sampling.
            The deterministic action mean is unchanged.
        device: PyTorch device (e.g. 'cpu' or 'cuda').
        dtype: Floating-point PyTorch dtype for computations.
        precision_obs: Precision (inverse variance) of the observation likelihood.
        precision_state: Reserved for state-transition precision; currently unused.
        precision_prior: Scalar weight on the prior KL divergence, not an inverse variance.
        epistemic_weight: Weight for epistemic value in expected free energy.
        pragmatic_weight: Weight for pragmatic value in expected free energy.
        seed: Optional seed for PyTorch's global random generators.
        extra: Additional JSON-compatible metadata.
    """

    # Dimensionality
    hidden_dim: int = 4
    obs_dim: int = 2
    action_dim: int = 2

    # Learning rates
    learning_rate_beliefs: float = 0.1
    learning_rate_policy: float = 0.05

    # Belief updating
    num_belief_iterations: int = 5

    # Policy evaluation
    num_policy_iterations: int = 10
    num_rollouts: int = 5
    horizon: int = 3
    temperature: float = 1.0

    # Device configuration
    device: str | torch.device = "cpu"
    dtype: torch.dtype = torch.float32

    # Precision parameters
    precision_obs: float = 1.0
    precision_state: float = 1.0
    precision_prior: float = 1.0

    # Expected free energy weights
    epistemic_weight: float = 1.0
    pragmatic_weight: float = 1.0

    # Reproducibility
    seed: int | None = None

    # Additional parameters
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate and normalize fields before setting the global seed."""
        for name in (
            "hidden_dim",
            "obs_dim",
            "action_dim",
            "num_belief_iterations",
            "num_policy_iterations",
            "num_rollouts",
            "horizon",
        ):
            value = _json_primitive(getattr(self, name))
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")

        for name in ("precision_obs", "precision_state", "precision_prior", "temperature"):
            value = _json_primitive(getattr(self, name))
            if not _is_finite_number(value) or value <= 0:
                raise ValueError(f"{name} must be a finite positive number")

        for name in ("learning_rate_beliefs", "learning_rate_policy"):
            value = _json_primitive(getattr(self, name))
            if not _is_finite_number(value) or value < 0:
                raise ValueError(f"{name} must be a finite nonnegative number")

        for name in ("epistemic_weight", "pragmatic_weight"):
            if not _is_finite_number(_json_primitive(getattr(self, name))):
                raise ValueError(f"{name} must be a finite number")

        if not isinstance(self.dtype, torch.dtype) or self.dtype not in _COMPUTATIONAL_DTYPES:
            raise ValueError(
                "dtype must be torch.float16, torch.bfloat16, torch.float32, "
                f"or torch.float64; got {self.dtype!r}"
            )

        seed = _validate_seed(self.seed)

        if isinstance(self.device, str):
            try:
                self.device = torch.device(self.device)
            except RuntimeError as exc:
                raise ValueError(f"invalid device {self.device!r}: {exc}") from exc
        elif not isinstance(self.device, torch.device):
            raise ValueError("device must be a PyTorch device or device string")
        if self.device.type == "meta":
            raise ValueError("device 'meta' cannot run inference")

        self.extra = _snapshot_extra(self.extra)
        if seed is not None:
            torch.manual_seed(seed)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible snapshot of the constructor fields."""
        values = {
            item.name: _json_primitive(getattr(self, item.name))
            for item in fields(self)
            if item.init
        }
        values["device"] = str(self.device)
        values["dtype"] = str(self.dtype)
        values["extra"] = _snapshot_extra(self.extra, serialize=True)
        return values

    @classmethod
    def from_dict(cls, config_dict: Mapping[str, Any], *, apply_seed: bool = True) -> "Config":
        """Restore a configuration, optionally retaining its seed without applying it."""
        dtype = config_dict.get("dtype")
        if isinstance(dtype, str):
            resolved_dtype = getattr(torch, str.removeprefix(dtype, "torch."), None)
            if not isinstance(resolved_dtype, torch.dtype):
                raise ValueError(f"Unknown torch dtype: {dtype!r}")
            config_dict = {**config_dict, "dtype": resolved_dtype}

        if not apply_seed and (seed := config_dict.get("seed")) is not None:
            _validate_seed(seed)
            config = cls(**{**config_dict, "seed": None})
            config.seed = seed
            return config
        return cls(**config_dict)
