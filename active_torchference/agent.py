"""Active Inference agent with action-perception loop."""

from collections.abc import Mapping
from math import isfinite

import torch
from typing import Any, Dict, Optional, Tuple
from active_torchference.config import Config
from active_torchference.beliefs import BeliefState, GenerativeModel
from active_torchference.policy import PolicyEvaluator, TransitionModel, _tempered_action_std
from active_torchference.free_energy import VariationalFreeEnergy, ExpectedFreeEnergy


def _new_history() -> Dict[str, list]:
    return {
        "observations": [],
        "actions": [],
        "beliefs": [],
        "belief_stds": [],
        "vfe": [],
        "efe": [],  # Mean EFE for backward compatibility
        "efe_per_policy": [],
        "efe_per_policy_per_timestep": [],
        "efe_components": [],
        "action_samples": [],
        "best_policy_idx": [],
    }


def _cpu_snapshot(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, list):
        return [_cpu_snapshot(item) for item in value]
    if isinstance(value, tuple):
        items = tuple(_cpu_snapshot(item) for item in value)
        record_type = type(value)
        if record_type.__module__ == "torch.return_types":
            return record_type(items)
        if hasattr(record_type, "_fields"):
            return record_type(*items)
        return items
    if isinstance(value, dict):
        return {key: _cpu_snapshot(item) for key, item in value.items()}
    return value


def _reject_inference_mode() -> None:
    if torch.is_inference_mode_enabled():
        raise RuntimeError(
            "agent optimization is not supported in torch.inference_mode(); "
            "use torch.no_grad() instead"
        )


def _require_finite_gradients(gradients: tuple[torch.Tensor | None, ...], objective: str) -> None:
    finite = None
    for gradient in gradients:
        if gradient is not None:
            check = gradient.isfinite().all()
            finite = check if finite is None else finite & check
    if finite is not None and not finite.item():
        raise FloatingPointError(f"{objective} gradients became non-finite")


def _checkpoint_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"checkpoint {name} must be a mapping")
    return value


def _require_checkpoint_keys(
    values: Mapping[str, Any], targets: Mapping[str, Any], name: str
) -> None:
    missing = targets.keys() - values.keys()
    unexpected = values.keys() - targets.keys()
    if missing or unexpected:
        raise ValueError(
            f"checkpoint {name} has incorrect keys: "
            f"missing {sorted(missing)}, unexpected {sorted(unexpected, key=repr)}"
        )


def _checkpoint_tensor(value: Any, target: torch.Tensor, name: str) -> torch.Tensor:
    try:
        source = torch.as_tensor(value)
    except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
        raise ValueError(f"checkpoint {name} must be a real numeric tensor") from exc
    if source.is_complex():
        raise ValueError(f"checkpoint {name} must contain only real values")
    if source.shape != target.shape:
        raise ValueError(
            f"checkpoint {name} must have shape {tuple(target.shape)}, got {tuple(source.shape)}"
        )
    if source.layout != torch.strided:
        raise ValueError(f"checkpoint {name} must be a dense tensor")

    try:
        if isinstance(value, (list, tuple)):
            # Parse serialized vectors directly in the target dtype when it
            # differs from the inferred dtype, without rounding through it.
            restored = (
                source.to(device=target.device)
                if source.dtype == target.dtype
                else torch.as_tensor(value, dtype=target.dtype, device=target.device)
            )
        else:
            # A tensor supplied in memory may share storage with live state.
            restored = source.to(target, copy=True)
        finite = restored.isfinite().all().item()
    except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
        raise ValueError(f"checkpoint {name} could not be read as {target.dtype}") from exc
    if not finite:
        raise ValueError(f"checkpoint {name} must contain only finite values in {target.dtype}")
    return restored


class ActiveInferenceAgent:
    """
    Active Inference agent implementing perception-action loop.

    Action-Perception Loop:
    1. Receive new observation from environment
    2. Update beliefs by minimizing variational free energy
    3. Evaluate policies using expected free energy
    4. Select action from updated policy posterior
    """

    def __init__(self, config: Config):
        """
        Initialize Active Inference agent.

        Args:
            config: Configuration object.
        """
        self.config = config

        # Initialize belief state
        self.beliefs = BeliefState(config)

        # Initialize models
        self.generative_model = GenerativeModel(config)
        self.transition_model = TransitionModel(config)

        # Initialize free energy calculators
        self.vfe_calculator = VariationalFreeEnergy(
            precision_obs=config.precision_obs, precision_prior=config.precision_prior
        )

        self.efe_calculator = ExpectedFreeEnergy(
            epistemic_weight=config.epistemic_weight,
            pragmatic_weight=config.pragmatic_weight,
            precision_obs=config.precision_obs,
        )

        # Initialize policy evaluator
        self.policy_evaluator = PolicyEvaluator(
            config=config,
            transition_model=self.transition_model,
            generative_model=self.generative_model,
            efe_calculator=self.efe_calculator,
        )

        self.history = _new_history()

    def _observation_vector(self, value: torch.Tensor) -> torch.Tensor:
        return value.unsqueeze(0) if value.ndim == 0 and self.config.obs_dim == 1 else value

    def _prepare_observation(self, value: torch.Tensor, name: str) -> torch.Tensor:
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        value = self._observation_vector(value)
        expected_shape = (self.config.obs_dim,)
        if value.shape != expected_shape:
            raise ValueError(f"{name} must have shape {expected_shape}, got {tuple(value.shape)}")
        if value.is_complex():
            raise ValueError(f"{name} must contain only real values")

        value = value.detach().to(self.config.device, self.config.dtype)
        if not torch.isfinite(value).all().item():
            raise ValueError(f"{name} must contain only finite values in {self.config.dtype}")
        return value

    @torch.enable_grad()
    def perceive(
        self, observation: torch.Tensor, num_iterations: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Step 1: Process new observation and update beliefs via VFE minimization.

        Iteratively minimizes VFE to update belief state distribution.

        Args:
            observation: New observation vector, or a scalar if obs_dim is one.
            num_iterations: Number of VFE minimization iterations (uses config default if None).

        Returns:
            Dictionary with perception info. VFE uses float32 for low-precision beliefs.
        """
        _reject_inference_mode()
        observation = self._prepare_observation(observation, "observation")
        if num_iterations is None:
            num_iterations = self.config.num_belief_iterations
        if (
            not isinstance(num_iterations, int)
            or isinstance(num_iterations, bool)
            or num_iterations <= 0
        ):
            raise ValueError("num_iterations must be a positive integer")

        belief_mean = self.beliefs.mean.requires_grad_()
        belief_log_std = self.beliefs.log_std.requires_grad_()
        # Widen before exponentiation so the std gradient need not fit in the
        # storage dtype before the exp backward computes the log-std gradient.
        dtype = belief_log_std.dtype
        vfe_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
        observation = observation.to(dtype=vfe_dtype)
        prior_mean = self.beliefs.prior_mean.to(dtype=vfe_dtype)
        prior_std = self.beliefs.prior_log_std.to(dtype=vfe_dtype).exp()
        vfe_history = []

        for _ in range(num_iterations):
            vfe, vfe_components = self.vfe_calculator.compute(
                observation=observation,
                belief_mean=belief_mean.to(dtype=vfe_dtype),
                belief_std=belief_log_std.to(dtype=vfe_dtype).exp(),
                predicted_obs=self.generative_model(belief_mean).to(dtype=vfe_dtype),
                prior_mean=prior_mean,
                prior_std=prior_std,
            )
            objective = vfe.item()
            if not isfinite(objective):
                raise FloatingPointError("variational free energy became non-finite")
            vfe_history.append(objective)
            gradients = torch.autograd.grad(vfe, (belief_mean, belief_log_std))
            _require_finite_gradients(gradients, "variational free energy")
            self.beliefs.update(gradients)

        with torch.no_grad():
            final_predicted_obs = self.generative_model(self.beliefs.mean)
        belief_mean, belief_std = self.beliefs.detach()

        return {
            "vfe": vfe.detach(),
            "vfe_initial": vfe_history[0],
            "vfe_final": vfe_history[-1],
            "vfe_history": vfe_history,
            "vfe_likelihood": vfe_components["likelihood"],
            "vfe_complexity": vfe_components["complexity"],
            "predicted_obs": final_predicted_obs,
            "belief_mean": belief_mean,
            "belief_std": belief_std,
        }

    def plan(self, preferred_obs: torch.Tensor) -> Dict[str, Any]:
        """
        Step 2: Evaluate policies using expected free energy.

        Updates the action distribution by minimizing mean EFE over sampled
        policies. The minimum-EFE candidate is reported only as a diagnostic.

        Args:
            preferred_obs: Goal vector, or a scalar if obs_dim is one.

        Returns:
            Dictionary with planning info.
        """
        _reject_inference_mode()
        return self._plan(self._prepare_observation(preferred_obs, "preferred_obs"))

    @torch.enable_grad()
    def _plan(self, preferred_obs: torch.Tensor) -> Dict[str, Any]:
        current_belief_mean = self.beliefs.mean.detach()
        with torch.no_grad():
            current_belief_std = self.beliefs.std

        policy = self.policy_evaluator
        policy_params = (
            policy.action_mean.requires_grad_(),
            policy.action_log_std.requires_grad_(),
        )
        efe_history = []

        for _ in range(self.config.num_policy_iterations):
            efe_per_policy, _, eval_info = policy.evaluate_policy(
                current_belief_mean=current_belief_mean,
                current_belief_std=current_belief_std,
                preferred_obs=preferred_obs,
            )
            mean_efe = efe_per_policy.mean()
            objective = mean_efe.item()
            if not isfinite(objective):
                raise FloatingPointError("expected free energy became non-finite")
            efe_history.append(objective)
            if not mean_efe.requires_grad:
                continue

            gradients = torch.autograd.grad(mean_efe, policy_params, allow_unused=True)
            grad_mean, grad_log_std = gradients
            if grad_mean is None and grad_log_std is None:
                continue
            _require_finite_gradients(gradients, "expected free energy")
            policy.update_policy(
                (
                    grad_mean if grad_mean is not None else torch.zeros_like(policy_params[0]),
                    (
                        grad_log_std
                        if grad_log_std is not None
                        else torch.zeros_like(policy_params[1])
                    ),
                )
            )

        with torch.no_grad():
            action_mean = policy.action_mean.clone()
            action_std = policy.action_std
        return {
            "efe": mean_efe.detach(),
            "efe_per_policy": eval_info["efe_per_policy"],
            "efe_per_policy_per_timestep": eval_info["efe_per_policy_per_timestep"],
            "efe_components": eval_info["efe_components"],
            "efe_history": efe_history,
            "best_policy_idx": eval_info["best_policy_idx"],
            "min_efe": eval_info["min_efe"],
            "max_efe": eval_info["max_efe"],
            "action_mean": action_mean,
            "action_std": action_std,
            "predicted_obs": eval_info["predicted_observations"],
            "action_samples": eval_info["action_samples"],
        }

    def act(self, deterministic: bool = False) -> torch.Tensor:
        """
        Step 3: Select action from updated policy posterior.

        Args:
            deterministic: If True, return mean action.

        Returns:
            Selected action.
        """
        return self.policy_evaluator.select_action(deterministic=deterministic)

    def step(
        self, observation: torch.Tensor, preferred_obs: torch.Tensor, deterministic: bool = False
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Execute full action-perception loop step.

        Args:
            observation: New observation vector, or a scalar if obs_dim is one.
            preferred_obs: Goal vector, or a scalar if obs_dim is one.
            deterministic: If True, select mean action.

        Returns:
            Tuple of (action, info_dict).
        """
        _reject_inference_mode()
        plan = self.plan
        if getattr(plan, "__func__", None) is _STOCK_PLAN:
            # Fail before perception for the base planner. Overrides own
            # preprocessing and must see the original goal.
            preferred_obs = self._prepare_observation(preferred_obs, "preferred_obs")
            plan = self._plan
        perception_info = self.perceive(observation)
        planning_info = plan(preferred_obs)
        action = self.act(deterministic=deterministic)
        info = {**perception_info, **planning_info, "action": action}
        # Reserve posterior estimates and VFE diagnostics for perception.
        for key in (
            "belief_mean",
            "belief_std",
            "vfe",
            "vfe_initial",
            "vfe_final",
            "vfe_history",
            "vfe_likelihood",
            "vfe_complexity",
        ):
            if key in planning_info and key in perception_info:
                info[key] = perception_info[key]
        if isinstance(observation, torch.Tensor):
            observation = self._observation_vector(observation)

        for key, value in (
            ("observations", observation),
            ("actions", action),
            ("beliefs", perception_info["belief_mean"]),
            ("belief_stds", perception_info["belief_std"]),
            ("vfe", perception_info["vfe"]),
            ("efe", planning_info["efe"]),
            ("efe_per_policy", planning_info["efe_per_policy"]),
            ("efe_per_policy_per_timestep", planning_info["efe_per_policy_per_timestep"]),
            ("efe_components", planning_info["efe_components"]),
            ("action_samples", planning_info["action_samples"]),
            ("best_policy_idx", planning_info["best_policy_idx"]),
        ):
            self.history[key].append(_cpu_snapshot(value))

        return action, info

    def reset(self):
        """Reset agent state."""
        self.beliefs.reset()
        self.policy_evaluator.reset()

        self.history = _new_history()

    def get_history(self) -> Dict[str, list]:
        """Get agent history."""
        return self.history

    def save_state(self) -> Dict:
        """
        Save agent state to dictionary.

        Returns:
            Dictionary with agent state.
        """
        return {
            "models": {
                name: {
                    key: tensor.to("cpu", copy=True) for key, tensor in model.state_dict().items()
                }
                for name, model in (
                    ("generative", self.generative_model),
                    ("transition", self.transition_model),
                )
            },
            "beliefs": self.beliefs.to_dict(),
            "policy": self.policy_evaluator.to_dict(),
            "config": self.config.to_dict(),
        }

    @torch.no_grad()
    def load_state(self, state_dict: Dict):
        """
        Restore a checkpoint into this agent and start a fresh history.

        The live configuration is unchanged. Legacy checkpoints may omit the
        model weights or both prior vectors, leaving those live values intact.
        """
        checkpoint = _checkpoint_mapping(state_dict, "state")
        beliefs = _checkpoint_mapping(checkpoint.get("beliefs"), "beliefs")
        policy = _checkpoint_mapping(checkpoint.get("policy"), "policy")
        updates = []

        prior_keys = ("prior_mean", "prior_log_std")
        has_prior = "prior_mean" in beliefs
        if has_prior != ("prior_log_std" in beliefs):
            raise ValueError(
                "checkpoint beliefs.prior_mean and beliefs.prior_log_std must be provided together"
            )
        belief_keys = ("mean", "log_std") + (prior_keys if has_prior else ())
        for owner, values, name, keys in (
            (self.beliefs, beliefs, "beliefs", belief_keys),
            (self.policy_evaluator, policy, "policy", ("action_mean", "action_log_std")),
        ):
            for key in keys:
                field = f"{name}.{key}"
                if key not in values:
                    raise ValueError(f"checkpoint {field} is required")
                target = getattr(owner, key)
                restored = _checkpoint_tensor(values[key], target, field)
                if key == "action_log_std":
                    # Validate in the sampler's working dtype. An underflowed
                    # spread contributes no noise, even with finite parameters.
                    spread = _tempered_action_std(restored, self.config.temperature)
                    if not spread.isfinite().all().item():
                        raise ValueError(
                            f"checkpoint {field} must encode a finite tempered "
                            f"action standard deviation in {spread.dtype}"
                        )
                elif key.endswith("log_std"):
                    spread = restored.exp()
                    if not (spread.isfinite() & (spread > 0)).all().item():
                        raise ValueError(
                            f"checkpoint {field} must encode a finite positive "
                            f"standard deviation in {target.dtype}"
                        )
                updates.append((target, restored))

        if "models" in checkpoint:
            models = {"generative": self.generative_model, "transition": self.transition_model}
            weights = _checkpoint_mapping(checkpoint["models"], "models")
            _require_checkpoint_keys(weights, models, "models")
            for name, model in models.items():
                field = f"models.{name}"
                values = _checkpoint_mapping(weights[name], field)
                targets = model.state_dict()
                _require_checkpoint_keys(values, targets, field)
                updates.extend(
                    (target, _checkpoint_tensor(values[key], target, f"{field}.{key}"))
                    for key, target in targets.items()
                )

        # Commit only after both models and every supplied vector are validated.
        for target, restored in updates:
            if target.is_inference():
                # set_prior may have created this tensor inside inference mode.
                with torch.inference_mode():
                    target.copy_(restored)
            else:
                target.copy_(restored)
        self.history = _new_history()


# Preserve the original method so class-level wrappers are also overrides.
_STOCK_PLAN = ActiveInferenceAgent.plan
