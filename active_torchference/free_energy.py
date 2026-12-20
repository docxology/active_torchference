"""Free energy computations for Active Inference."""

import math
from typing import Optional, Tuple

import torch
from torch.nn.functional import softplus

from active_torchference.utils import (
    _LOW_PRECISION_DTYPES,
    _gaussian_log_likelihood_working,
    _kl_divergence_gaussian_working,
    entropy_categorical,
)


class VariationalFreeEnergy:
    """
    Computes a variational free-energy objective for belief updating.

    VFE = -log p(o|mu_q) + precision_prior * KL[q(s) || p(s)],
    where mu_q is the posterior mean. The prior distribution is specified by
    its own mean and standard deviation; precision_prior only weights the KL.
    """

    def __init__(self, precision_obs: float = 1.0, precision_prior: float = 1.0):
        """
        Initialize variational free energy calculator.

        Args:
            precision_obs: Precision of observation likelihood.
            precision_prior: Scalar weight on the prior KL (larger values favor
                a posterior closer to the prior).
        """
        self.precision_obs = precision_obs
        self.precision_prior = precision_prior

    def compute(
        self,
        observation: torch.Tensor,
        belief_mean: torch.Tensor,
        belief_std: torch.Tensor,
        predicted_obs: torch.Tensor,
        prior_mean: torch.Tensor,
        prior_std: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute variational free energy.

        Args:
            observation: Actual observation from environment.
            belief_mean: Mean of current belief state q(s).
            belief_std: Std deviation of current belief state.
            predicted_obs: Predicted observation from generative model p(o|s).
            prior_mean: Mean of prior p(s).
            prior_std: Std deviation of prior.

        Returns:
            Tuple of (total_vfe, components_dict), where likelihood and weighted
            complexity are the contributions to the total. Mixed-precision
            contributions retain working precision when the total is wider.
        """
        # Likelihood term: -E_q[log p(o|s)], approximated as -log p(o|mu_q).
        log_likelihood, likelihood_dtype = _gaussian_log_likelihood_working(
            observation, predicted_obs, self.precision_obs
        )
        likelihood_term = -log_likelihood

        # Complexity term: weighted KL[q(s)||p(s)]
        kl, complexity_dtype = _kl_divergence_gaussian_working(
            belief_mean, belief_std, prior_mean, prior_std
        )
        complexity_term = self.precision_prior * kl

        vfe = likelihood_term + complexity_term
        likelihood = likelihood_term.detach()
        complexity = complexity_term.detach()
        if (
            likelihood_dtype is not None or complexity_dtype is not None
        ) and vfe.is_floating_point():
            # Restore public dtype promotion without narrowing either term
            # before the sum. A dimensioned float takes precedence over a scalar.
            public_likelihood_dtype = likelihood_dtype or likelihood.dtype
            public_complexity_dtype = complexity_dtype or complexity.dtype
            if likelihood.ndim and not complexity.ndim:
                vfe_dtype = public_likelihood_dtype
            elif complexity.ndim and not likelihood.ndim:
                vfe_dtype = public_complexity_dtype
            else:
                vfe_dtype = torch.promote_types(public_likelihood_dtype, public_complexity_dtype)
            vfe = vfe.to(dtype=vfe_dtype)

            if likelihood_dtype == vfe_dtype:
                likelihood = likelihood.to(dtype=vfe_dtype)
            if complexity_dtype == vfe_dtype:
                complexity = complexity.to(dtype=vfe_dtype)

        components = {
            "likelihood": likelihood,
            "complexity": complexity,
            "vfe": vfe.detach(),
        }

        return vfe, components


def _predictive_information(std: torch.Tensor, precision: float) -> torch.Tensor:
    if precision <= 0.0:
        scaled = std * precision
        if precision == 0.0:
            return scaled.sum(dim=-1)
        return 0.5 * torch.log1p(scaled * std).sum(dim=-1)

    magnitude = std.abs()
    scale = math.sqrt(precision)
    use_log = magnitude > min(1.0, 1.0 / scale)

    # Keep the squared argument bounded near zero and use the log of the
    # variance for large spreads. Mask the inputs before evaluating either path.
    scaled_small = std.masked_fill(use_log, 0.0) * scale
    log_variance = 2.0 * torch.where(use_log, magnitude, 1.0).log() + math.log(precision)
    information = torch.where(
        use_log, softplus(log_variance, threshold=40.0), scaled_small.square().log1p()
    )
    return 0.5 * information.sum(dim=-1)


class ExpectedFreeEnergy:
    """
    Scores policies by combining epistemic and pragmatic values.

    EFE is the negative weighted sum of both values, so lower is better.
    For Gaussian predictions, the pragmatic value is log preference evaluated
    at the predictive observation mean. The epistemic value is either a
    diagonal observation information proxy or the negative of an explicit
    state-entropy cost.
    """

    def __init__(
        self,
        epistemic_weight: float = 1.0,
        pragmatic_weight: float = 1.0,
        precision_obs: float = 1.0,
    ):
        """
        Initialize expected free energy calculator.

        Args:
            epistemic_weight: Weight for the information reward or explicit
                state-entropy penalty.
            pragmatic_weight: Weight for matching preferred observations.
            precision_obs: Observation precision (inverse variance), used for
                both the Gaussian preference and the information proxy.
        """
        self.epistemic_weight = epistemic_weight
        self.pragmatic_weight = pragmatic_weight
        self.precision_obs = precision_obs

    def compute(
        self,
        predicted_obs: torch.Tensor,
        predicted_obs_std: torch.Tensor,
        preferred_obs: torch.Tensor,
        state_entropy: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute expected free energy for a policy.

        Args:
            predicted_obs: Predictive observation mean under the policy.
            predicted_obs_std: Predictive observation standard deviation. When
                state_entropy is omitted, the epistemic value is the diagonal
                proxy 0.5 * sum(log1p(precision_obs * predicted_obs_std**2)).
                More information lowers EFE.
            preferred_obs: Goal observations. A larger precision-weighted
                squared error at the predictive mean raises EFE.
            state_entropy: Optional precomputed cost instead of the information
                proxy. Higher state entropy raises EFE; predicted_obs_std is
                not used in this mode.

        Returns:
            Tuple of (total_efe, components_dict). The epistemic and pragmatic
            diagnostics are unweighted values; the corresponding weights
            multiply them before the sum is negated.
        """
        # Log preference at the predictive mean (negative goal cost).
        pragmatic_value, pragmatic_dtype = _gaussian_log_likelihood_working(
            preferred_obs, predicted_obs, self.precision_obs
        )

        epistemic_dtype = None
        if state_entropy is None:
            std = predicted_obs_std
            # Promote before squaring. A scalar preference does not promote a
            # batch of information values, even if it is float64.
            if (
                pragmatic_value.dtype == torch.float64
                and (pragmatic_value.ndim > 0 or std.ndim <= 1)
                and std.dtype != torch.float64
                and std.is_floating_point()
            ):
                std = std.double()
            elif std.dtype in _LOW_PRECISION_DTYPES:
                std = std.float()
            if std.dtype != predicted_obs_std.dtype:
                epistemic_dtype = predicted_obs_std.dtype
            epistemic_value = _predictive_information(std, self.precision_obs)
        else:
            epistemic_value = -state_entropy

        # Weight before narrowing so subnormal contributions can still affect EFE.
        weighted_epistemic = self.epistemic_weight * epistemic_value
        efe = -(weighted_epistemic + self.pragmatic_weight * pragmatic_value)
        epistemic = epistemic_value.detach()
        pragmatic = pragmatic_value.detach()
        if epistemic_dtype is not None:
            epistemic = epistemic.to(dtype=epistemic_dtype)
        if pragmatic_dtype is not None:
            pragmatic = pragmatic.to(dtype=pragmatic_dtype)
        if epistemic_dtype is not None or pragmatic_dtype is not None:
            public_epistemic = epistemic if epistemic_dtype is not None else weighted_epistemic
            efe = efe.to(dtype=torch.result_type(public_epistemic, pragmatic))

        components = {
            "epistemic": epistemic,
            "pragmatic": pragmatic,
            "efe": efe.detach(),
        }

        return efe, components

    def compute_categorical(
        self, predicted_obs_probs: torch.Tensor, preferred_obs_probs: torch.Tensor
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute expected free energy for categorical observations.

        Args:
            predicted_obs_probs: Predicted observation probabilities.
            preferred_obs_probs: Preferred observation probabilities.

        Returns:
            Tuple of (total_efe, components_dict).
        """
        # Epistemic value: expected information gain
        epistemic_value = entropy_categorical(predicted_obs_probs)

        # The offset is smaller than any positive float16 preference, so apply
        # it to zero entries in float32 before taking the logarithm.
        if preferred_obs_probs.dtype == torch.float16:
            preferences = preferred_obs_probs.float()
            log_preferences = (
                preferences.masked_fill(preferences == 0, 1e-8)
                .log()
                .to(dtype=preferred_obs_probs.dtype)
            )
        else:
            log_preferences = (preferred_obs_probs + 1e-8).log()
        pragmatic_value = (predicted_obs_probs * log_preferences).sum(dim=-1)

        # Total expected free energy
        efe = -(self.epistemic_weight * epistemic_value + self.pragmatic_weight * pragmatic_value)

        components = {
            "epistemic": epistemic_value.detach(),
            "pragmatic": pragmatic_value.detach(),
            "efe": efe.detach(),
        }

        return efe, components
