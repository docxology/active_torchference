"""Policy evaluation and selection for Active Inference."""

import math
from typing import Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
from active_torchference.config import Config
from active_torchference.utils import _LOW_PRECISION_DTYPES


def _tempered_action_std(log_std: torch.Tensor, temperature: float) -> torch.Tensor:
    """Apply temperature in log space before exponentiation in working precision."""
    if log_std.dtype in _LOW_PRECISION_DTYPES:
        return log_std.float().add_(0.5 * math.log(temperature)).exp_()
    if temperature == 1.0:
        return log_std.exp()
    return log_std.add(0.5 * math.log(temperature)).exp_()


class TransitionModel(nn.Module):
    """
    Transition model p(s'|s,a) for predicting state transitions.

    Maps current state and action to next state prediction.
    """

    def __init__(self, config: Config):
        """
        Initialize transition model.

        Args:
            config: Configuration object.
        """
        super().__init__()
        self.config = config

        input_dim = config.hidden_dim + config.action_dim

        self.transition_net = nn.Sequential(
            nn.Linear(input_dim, config.hidden_dim * 2),
            nn.Tanh(),
            nn.Linear(config.hidden_dim * 2, config.hidden_dim * 2),
            nn.Tanh(),
            nn.Linear(config.hidden_dim * 2, config.hidden_dim),
        )

        self.to(config.device, config.dtype)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        Predict next state given current state and action.

        Args:
            state: Current state.
            action: Action to take.

        Returns:
            Predicted next state.
        """
        state_action = torch.cat([state, action], dim=-1)
        next_state = self.transition_net(state_action)
        return next_state


class PolicyEvaluator:
    """
    Evaluates policies using expected free energy and selects actions.

    Performs rollouts of candidate actions, evaluates them with EFE,
    and selects actions without reinforcement learning.
    """

    def __init__(
        self,
        config: Config,
        transition_model: TransitionModel,
        generative_model: nn.Module,
        efe_calculator,
    ):
        """
        Initialize policy evaluator.

        Args:
            config: Configuration object.
            transition_model: Model for state transitions.
            generative_model: Model for observations.
            efe_calculator: Expected free energy calculator.
        """
        self.config = config
        self.transition_model = transition_model
        self.generative_model = generative_model
        self.efe_calculator = efe_calculator

        # Action distribution parameters
        self.action_mean = torch.zeros(
            config.action_dim, device=config.device, dtype=config.dtype, requires_grad=True
        )

        self.action_log_std = torch.zeros(
            config.action_dim, device=config.device, dtype=config.dtype, requires_grad=True
        )

    @property
    def action_std(self) -> torch.Tensor:
        """Get the untempered action standard deviation."""
        return torch.exp(self.action_log_std)

    def _actions_from_noise(self, noise: torch.Tensor) -> torch.Tensor:
        scale = _tempered_action_std(self.action_log_std, self.config.temperature)
        return torch.addcmul(self.action_mean, scale, noise).to(dtype=self.action_mean.dtype)

    def sample_actions(self, num_samples: int) -> torch.Tensor:
        """
        Sample candidate actions with Gaussian variance scaled by temperature.

        Args:
            num_samples: Number of action samples.

        Returns:
            Action samples.
        """
        if not isinstance(num_samples, int) or isinstance(num_samples, bool) or num_samples <= 0:
            raise ValueError("num_samples must be a positive integer")

        eps = torch.randn(
            num_samples, self.config.action_dim, device=self.config.device, dtype=self.config.dtype
        )
        return self._actions_from_noise(eps)

    def _rollout_steps(
        self, state: torch.Tensor, actions: torch.Tensor, horizon: int
    ) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        """Propagate one batch of states along aligned action sequences."""
        last_action = actions.shape[1] - 1
        for t in range(horizon):
            state = self.transition_model(state, actions[:, min(t, last_action), :])
            yield state, self.generative_model(state)

    def rollout(
        self, initial_state: torch.Tensor, actions: torch.Tensor, horizon: Optional[int] = None
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Perform policy rollout from initial state.

        Args:
            initial_state: Starting state of shape (hidden_dim,), or a scalar
                if hidden_dim is one.
            actions: One nonempty sequence (timesteps, action_dim) or a nonempty
                batch (num_rollouts, timesteps, action_dim). Repeat the last
                action if the planning horizon exceeds the sequence.
            horizon: Positive integer planning horizon (uses config default if None).

        Returns:
            Tuple of (predicted_states, predicted_observations).
        """
        if horizon is None:
            horizon = self.config.horizon
        if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon <= 0:
            raise ValueError("horizon must be a positive integer")

        if actions.ndim not in (2, 3) or actions.shape[-1] != self.config.action_dim:
            raise ValueError(
                "actions must have shape (timesteps, action_dim) or "
                "(num_rollouts, timesteps, action_dim)"
            )
        if actions.shape[0] == 0 or actions.shape[-2] == 0:
            raise ValueError("actions must contain at least one nonempty sequence")
        if initial_state.ndim > 1 or initial_state.numel() != self.config.hidden_dim:
            raise ValueError(
                "initial_state must have shape (hidden_dim,), or be scalar if hidden_dim is one"
            )

        if actions.ndim == 2:
            actions = actions.unsqueeze(0)

        initial_states = initial_state.reshape(1, -1).expand(actions.shape[0], -1)
        states = []
        observations = []
        for state, observation in self._rollout_steps(initial_states, actions, horizon):
            states.append(state)
            observations.append(observation)

        return states, observations

    def evaluate_policy(
        self,
        current_belief_mean: torch.Tensor,
        current_belief_std: torch.Tensor,
        preferred_obs: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        """
        Evaluate multiple policies using expected free energy.

        Each policy repeats one sampled action over the planning horizon. Use
        equally weighted symmetric cubature points to propagate the current
        diagonal belief through both models and score the resulting observation
        mean and population standard deviation at each step. Lower EFE is better.

        Args:
            current_belief_mean: Latent mean vector, or scalar if hidden_dim is one.
            current_belief_std: Latent spread vector, or shared scalar/length-one spread.
            preferred_obs: Goal/preferred observations. Nonfloating dtypes are
                preserved for the EFE calculator.

        Returns:
            Tuple of (efe_per_policy, efe_per_policy_per_timestep, info_dict).
            - efe_per_policy: [num_rollouts] - total EFE for each policy
            - efe_per_policy_per_timestep: [horizon, num_rollouts] - EFE per timestep per policy

            Scores and EFE diagnostics use at least float32; action samples and
            predicted observation snapshots retain their original dtypes.
        """
        dim = self.config.hidden_dim
        if current_belief_mean.ndim > 1 or current_belief_mean.numel() != dim:
            raise ValueError(
                "current_belief_mean must have shape (hidden_dim,), or be scalar if hidden_dim is one"
            )
        if current_belief_std.ndim > 1 or current_belief_std.numel() not in (1, dim):
            raise ValueError(
                "current_belief_std must be scalar or have shape (1,) or (hidden_dim,)"
            )

        # A diagonal d-dimensional belief has 2d points at mu ± sqrt(d) * sigma_i * e_i.
        offsets = torch.diag((math.sqrt(dim) * current_belief_std).expand(dim))
        points = torch.cat((current_belief_mean + offsets, current_belief_mean - offsets), dim=0)

        action_samples = self.sample_actions(self.config.num_rollouts)
        num_policies, num_points = action_samples.shape[0], points.shape[0]
        # Model inputs have one batch axis. Pack each policy's constant action
        # with its points once, then reuse that action batch across the horizon.
        initial_states = points.expand(num_policies, -1, -1).flatten(0, 1)
        actions = action_samples[:, None, :].expand(-1, num_points, -1).flatten(0, 1).unsqueeze(1)

        efe_per_timestep = []
        efe_components_history = []
        floating_goal = preferred_obs.is_floating_point()
        score_goal = preferred_obs
        for _, observations in self._rollout_steps(initial_states, actions, self.config.horizon):
            observations = observations.unflatten(0, (num_policies, num_points))
            observation_dtype = observations.dtype
            score_dtype = observation_dtype
            if floating_goal:
                score_dtype = torch.promote_types(score_dtype, preferred_obs.dtype)
            if score_dtype in _LOW_PRECISION_DTYPES:
                score_dtype = torch.float32
            # Promote before expanding so the broadcast gradient reduces before narrowing.
            if floating_goal and score_goal.dtype != score_dtype:
                score_goal = preferred_obs.to(dtype=score_dtype)
            predicted_obs_std, predicted_obs = torch.std_mean(
                observations.to(dtype=score_dtype), dim=1, correction=0
            )
            efe_t, components = self.efe_calculator.compute(
                predicted_obs, predicted_obs_std, score_goal.expand_as(predicted_obs)
            )
            efe_per_timestep.append(efe_t.to(dtype=torch.promote_types(efe_t.dtype, score_dtype)))
            # Snapshot the mapping before an injected calculator can replace its entries.
            efe_components_history.append(
                {
                    key: (
                        value.to(dtype=torch.promote_types(value.dtype, score_dtype))
                        if isinstance(value, torch.Tensor) and value.is_floating_point()
                        else value
                    )
                    for key, value in components.items()
                }
            )

        # Stack to get [horizon, num_rollouts]
        efe_per_policy_per_timestep = torch.stack(efe_per_timestep, dim=0)

        # Sum across horizon to get total EFE per policy [num_rollouts]
        efe_per_policy = efe_per_policy_per_timestep.sum(dim=0)

        info = {
            "action_samples": action_samples.detach(),
            "efe_per_policy": efe_per_policy.detach(),
            "efe_per_policy_per_timestep": efe_per_policy_per_timestep.detach(),
            "mean_efe": efe_per_policy.mean().detach(),
            "min_efe": efe_per_policy.min().detach(),
            "max_efe": efe_per_policy.max().detach(),
            "best_policy_idx": efe_per_policy.argmin().item(),
            "predicted_observations": predicted_obs.detach().to(dtype=observation_dtype),
            "efe_components": efe_components_history,
        }

        return efe_per_policy, efe_per_policy_per_timestep, info

    def update_policy(
        self, gradient: Tuple[torch.Tensor, torch.Tensor], learning_rate: Optional[float] = None
    ):
        """
        Update policy parameters using gradient descent on EFE.

        Args:
            gradient: Tuple of (grad_mean, grad_log_std).
            learning_rate: Learning rate (uses config default if None).

        Raises:
            FloatingPointError: The update would produce non-finite parameters
                or a non-finite tempered scale; neither parameter is changed.
        """
        if learning_rate is None:
            learning_rate = self.config.learning_rate_policy

        grad_mean, grad_log_std = gradient
        # An out-of-range alpha can fail before PyTorch returns a proposal.
        if not math.isfinite(learning_rate) or (
            abs(learning_rate) > torch.finfo(torch.float32).max
            and (
                torch.result_type(self.action_mean, grad_mean) != torch.float64
                or torch.result_type(self.action_log_std, grad_log_std) != torch.float64
            )
        ):
            raise FloatingPointError("policy update learning rate exceeds working precision")

        with torch.no_grad():
            mean = self.action_mean.clone().add_(grad_mean, alpha=-learning_rate)
            log_std = self.action_log_std.clone().add_(grad_log_std, alpha=-learning_rate)
            scale = _tempered_action_std(log_std, self.config.temperature)
            if not (mean.isfinite() & log_std.isfinite() & scale.isfinite()).all().item():
                raise FloatingPointError(
                    "policy update would produce non-finite parameters or "
                    "tempered action standard deviation"
                )
            self.action_mean.copy_(mean)
            self.action_log_std.copy_(log_std)

    def select_action(self, deterministic: bool = False) -> torch.Tensor:
        """
        Select an action from the updated policy posterior.

        Args:
            deterministic: If True, return a snapshot of the mean action.
                Otherwise sample with Gaussian variance scaled by temperature.

        Returns:
            Selected action.
        """
        if deterministic:
            return self.action_mean.detach().clone()
        with torch.no_grad():
            return self._actions_from_noise(torch.randn_like(self.action_mean))

    def reset(self):
        """Reset policy to default distribution."""
        with torch.no_grad():
            self.action_mean.zero_()
            self.action_log_std.zero_()

    def to_dict(self) -> dict:
        """Convert policy to dictionary."""
        return {
            "action_mean": self.action_mean.tolist(),
            "action_log_std": self.action_log_std.tolist(),
        }
