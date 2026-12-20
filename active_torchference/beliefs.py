"""Belief state management for Active Inference."""

import torch
import torch.nn as nn
from typing import Optional, Tuple
from active_torchference.config import Config


def _validate_num_samples(num_samples: int) -> None:
    if not isinstance(num_samples, int) or isinstance(num_samples, bool) or num_samples <= 0:
        raise ValueError("num_samples must be a positive integer")


class BeliefState:
    """
    Manages belief states (hidden states) for Active Inference agent.

    Represents approximate posterior q(s) over hidden states.
    """

    def __init__(self, config: Config):
        """
        Initialize belief state.

        Args:
            config: Configuration object.
        """
        self.config = config
        self.device = config.device
        self.dtype = config.dtype

        # Initialize belief mean and log std
        self.mean = torch.zeros(
            config.hidden_dim, device=self.device, dtype=self.dtype, requires_grad=True
        )

        # Log std for numerical stability
        self.log_std = torch.zeros(
            config.hidden_dim, device=self.device, dtype=self.dtype, requires_grad=True
        )

        # Prior parameters
        self.prior_mean = torch.zeros(config.hidden_dim, device=self.device, dtype=self.dtype)

        self.prior_log_std = torch.zeros(config.hidden_dim, device=self.device, dtype=self.dtype)

    @property
    def std(self) -> torch.Tensor:
        """Get standard deviation from log_std."""
        return torch.exp(self.log_std)

    @property
    def prior_std(self) -> torch.Tensor:
        """Get prior standard deviation."""
        return torch.exp(self.prior_log_std)

    def sample(self, num_samples: int = 1) -> torch.Tensor:
        """
        Sample from belief distribution.

        Args:
            num_samples: Number of samples to draw.

        Returns:
            Samples from q(s).
        """
        _validate_num_samples(num_samples)
        eps = torch.randn(num_samples, self.config.hidden_dim, device=self.device, dtype=self.dtype)
        return self.mean + self.std * eps

    def update(
        self, gradient: Tuple[torch.Tensor, torch.Tensor], learning_rate: Optional[float] = None
    ):
        """
        Update belief state using gradient descent.

        Args:
            gradient: Tuple of (grad_mean, grad_log_std).
            learning_rate: Learning rate (uses config default if None).

        Raises:
            FloatingPointError: The update would produce an invalid Gaussian.
        """
        if learning_rate is None:
            learning_rate = self.config.learning_rate_beliefs

        grad_mean, grad_log_std = gradient

        with torch.no_grad():
            # Keep the in-place add's casting and rounding without touching the live tensors.
            mean = self.mean.clone().add_(grad_mean, alpha=-learning_rate)
            log_std = self.log_std.clone().add_(grad_log_std, alpha=-learning_rate)
            std = log_std.exp()
            valid = (
                mean.isfinite().all()
                & log_std.isfinite().all()
                & (std.isfinite() & (std > 0)).all()
            )
            if not valid:
                raise FloatingPointError(
                    "belief update must produce a finite mean and log std and a finite positive std"
                )
            self.mean.copy_(mean)
            self.log_std.copy_(log_std)

    def reset(self):
        """Reset belief state to prior."""
        with torch.no_grad():
            self.mean.copy_(self.prior_mean)
            self.log_std.copy_(self.prior_log_std)

    def set_prior(self, mean: torch.Tensor, std: torch.Tensor):
        """
        Set prior distribution parameters.

        Args:
            mean: Prior mean.
            std: Prior standard deviation.

        Raises:
            ValueError: The prior is not real, has the wrong shape, or is invalid in its stored
                representation.
        """
        expected_shape = (self.config.hidden_dim,)
        if mean.shape != expected_shape:
            raise ValueError(
                f"prior mean must have shape {expected_shape}, got {tuple(mean.shape)}"
            )
        if std.shape != expected_shape:
            raise ValueError(f"prior std must have shape {expected_shape}, got {tuple(std.shape)}")
        if mean.is_complex():
            raise ValueError("prior mean must contain only real values")
        if std.is_complex():
            raise ValueError("prior std must contain only real values")

        with torch.no_grad():
            prior_mean = mean.to(self.device, self.dtype, copy=True)
            if not prior_mean.isfinite().all():
                raise ValueError("prior mean must be finite")
            prior_log_std = std.to(self.device, self.dtype).log()
            prior_std = prior_log_std.exp()
            if not (prior_std.isfinite() & (prior_std > 0)).all():
                raise ValueError("prior std must be finite and positive after log encoding")
            self.prior_mean = prior_mean
            self.prior_log_std = prior_log_std

    def detach(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get detached copy of belief parameters.

        Returns:
            Tuple of (mean, std) without gradients.
        """
        with torch.no_grad():
            return self.mean.clone(), self.std

    def to_dict(self) -> dict:
        """Convert belief state to dictionary."""
        return {
            "mean": self.mean.tolist(),
            "log_std": self.log_std.tolist(),
            "prior_mean": self.prior_mean.tolist(),
            "prior_log_std": self.prior_log_std.tolist(),
        }


class GenerativeModel(nn.Module):
    """
    Generative model p(o|s) for Active Inference.

    Maps hidden states to predicted observations.
    """

    def __init__(self, config: Config):
        """
        Initialize generative model.

        Args:
            config: Configuration object.
        """
        super().__init__()
        self.config = config

        # Simple linear generative model
        self.observation_model = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim * 2),
            nn.Tanh(),
            nn.Linear(config.hidden_dim * 2, config.obs_dim),
        )

        self.to(config.device, config.dtype)

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        """
        Generate predicted observation from hidden state.

        Args:
            hidden_state: Hidden state tensor.

        Returns:
            Predicted observation.
        """
        return self.observation_model(hidden_state)

    def predict_with_uncertainty(
        self, belief_mean: torch.Tensor, belief_std: torch.Tensor, num_samples: int = 10
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict observation with uncertainty propagation.

        Args:
            belief_mean: Mean of belief distribution.
            belief_std: Std of belief distribution.
            num_samples: Number of samples for Monte Carlo estimate.

        Returns:
            Tuple of (predicted_obs_mean, predicted_obs_std).
        """
        _validate_num_samples(num_samples)
        # Sample from belief distribution
        eps = torch.randn(
            num_samples, self.config.hidden_dim, device=self.config.device, dtype=self.config.dtype
        )
        state_samples = belief_mean.unsqueeze(0) + belief_std.unsqueeze(0) * eps

        # Forward pass through generative model
        obs_samples = self(state_samples)

        # Preserve the sample correction when there is more than one draw.
        obs_std, obs_mean = torch.std_mean(obs_samples, dim=0, correction=int(num_samples > 1))

        return obs_mean, obs_std
