"""Active Inference agent with action-perception loop."""

from math import isfinite

import torch
from typing import Any, Dict, Optional, Tuple
from active_torchference.config import Config
from active_torchference.beliefs import BeliefState, GenerativeModel
from active_torchference.policy import PolicyEvaluator, TransitionModel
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
    if isinstance(value, dict):
        return {key: _cpu_snapshot(item) for key, item in value.items()}
    return value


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

    def _prepare_observation(self, value: torch.Tensor, name: str) -> torch.Tensor:
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        expected_shape = (self.config.obs_dim,)
        if value.shape != expected_shape:
            raise ValueError(f"{name} must have shape {expected_shape}, got {tuple(value.shape)}")
        if value.is_complex():
            raise ValueError(f"{name} must contain only real values")

        value = value.detach().to(self.config.device, self.config.dtype)
        if not torch.isfinite(value).all().item():
            raise ValueError(f"{name} must contain only finite values in {self.config.dtype}")
        return value

    def perceive(
        self, observation: torch.Tensor, num_iterations: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Step 1: Process new observation and update beliefs via VFE minimization.

        Iteratively minimizes VFE to update belief state distribution.

        Args:
            observation: New observation from environment.
            num_iterations: Number of VFE minimization iterations (uses config default if None).

        Returns:
            Dictionary with perception info.
        """
        observation = self._prepare_observation(observation, "observation")
        if num_iterations is None:
            num_iterations = self.config.num_belief_iterations
        if (
            not isinstance(num_iterations, int)
            or isinstance(num_iterations, bool)
            or num_iterations <= 0
        ):
            raise ValueError("num_iterations must be a positive integer")

        belief_params = (self.beliefs.mean.requires_grad_(), self.beliefs.log_std.requires_grad_())
        prior_std = self.beliefs.prior_std
        vfe_history = []

        for _ in range(num_iterations):
            vfe, vfe_components = self.vfe_calculator.compute(
                observation=observation,
                belief_mean=self.beliefs.mean,
                belief_std=self.beliefs.std,
                predicted_obs=self.generative_model(self.beliefs.mean),
                prior_mean=self.beliefs.prior_mean,
                prior_std=prior_std,
            )
            objective = vfe.item()
            if not isfinite(objective):
                raise FloatingPointError("variational free energy became non-finite")
            vfe_history.append(objective)
            self.beliefs.update(torch.autograd.grad(vfe, belief_params))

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
            preferred_obs: Goal/preferred observations.

        Returns:
            Dictionary with planning info.
        """
        preferred_obs = self._prepare_observation(preferred_obs, "preferred_obs")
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

            grad_mean, grad_log_std = torch.autograd.grad(
                mean_efe, policy_params, allow_unused=True
            )
            if grad_mean is None and grad_log_std is None:
                continue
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
            observation: New observation from environment.
            preferred_obs: Goal/preferred observations.
            deterministic: If True, select mean action.

        Returns:
            Tuple of (action, info_dict).
        """
        # Validate before perception mutates beliefs, but let plan overrides see the original goal.
        self._prepare_observation(preferred_obs, "preferred_obs")
        perception_info = self.perceive(observation)
        planning_info = self.plan(preferred_obs)
        action = self.act(deterministic=deterministic)
        info = {**perception_info, **planning_info, "action": action}

        for key, value in (
            ("observations", observation),
            ("actions", action),
            ("beliefs", info["belief_mean"]),
            ("belief_stds", info["belief_std"]),
            ("vfe", info["vfe"]),
            ("efe", info["efe"]),
            ("efe_per_policy", info["efe_per_policy"]),
            ("efe_per_policy_per_timestep", info["efe_per_policy_per_timestep"]),
            ("efe_components", info["efe_components"]),
            ("action_samples", info["action_samples"]),
            ("best_policy_idx", info["best_policy_idx"]),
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

    def load_state(self, state_dict: Dict):
        """
        Load agent state from dictionary.

        Args:
            state_dict: Dictionary with agent state.
        """
        # Legacy checkpoints have no weights. Keep the target agent's models in that case.
        if "models" in state_dict:
            self.generative_model.load_state_dict(state_dict["models"]["generative"])
            self.transition_model.load_state_dict(state_dict["models"]["transition"])

        # Load beliefs
        beliefs_dict = state_dict["beliefs"]
        self.beliefs.mean = torch.tensor(
            beliefs_dict["mean"],
            device=self.config.device,
            dtype=self.config.dtype,
            requires_grad=True,
        )
        self.beliefs.log_std = torch.tensor(
            beliefs_dict["log_std"],
            device=self.config.device,
            dtype=self.config.dtype,
            requires_grad=True,
        )

        for key in ("prior_mean", "prior_log_std"):
            if key in beliefs_dict:
                prior = getattr(self.beliefs, key)
                prior.copy_(
                    torch.as_tensor(beliefs_dict[key], dtype=prior.dtype, device=prior.device)
                )

        # Load policy
        policy_dict = state_dict["policy"]
        self.policy_evaluator.action_mean = torch.tensor(
            policy_dict["action_mean"],
            device=self.config.device,
            dtype=self.config.dtype,
            requires_grad=True,
        )
        self.policy_evaluator.action_log_std = torch.tensor(
            policy_dict["action_log_std"],
            device=self.config.device,
            dtype=self.config.dtype,
            requires_grad=True,
        )
