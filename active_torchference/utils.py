"""Utility functions for Active Inference computations."""

import math
from functools import reduce

import torch

_LOW_PRECISION_DTYPES = (torch.float16, torch.bfloat16)


def ensure_tensor(
    x: torch.Tensor,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """
    Ensure input is a tensor with correct device and dtype.

    Args:
        x: Input tensor or array-like.
        device: Target device.
        dtype: Target dtype.

    Returns:
        Tensor with correct device and dtype.
    """
    return torch.as_tensor(x, device=device, dtype=dtype)


def gaussian_log_likelihood(x: torch.Tensor, mu: torch.Tensor, precision: float) -> torch.Tensor:
    """
    Compute Gaussian log-likelihood with precision parameterization.

    Args:
        x: Observations.
        mu: Mean predictions.
        precision: Precision (inverse variance).

    Returns:
        Log-likelihood values.
    """
    squared_error = torch.sum((x - mu) ** 2, dim=-1)
    log_likelihood = -0.5 * precision * squared_error
    return log_likelihood


def softmax(x: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """
    Temperature-scaled softmax for action selection.

    Args:
        x: Input logits (negative free energies).
        temperature: Finite positive scale for the logits (lower gives a more
            peaked distribution). This does not scale Gaussian variances.

    Returns:
        Probabilities over the last axis.
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if not x.is_floating_point() and not x.is_complex():
        x = x.to(dtype=torch.get_default_dtype())
    if temperature != 1.0:
        if temperature < 1.0 and x.numel():
            # Shift before magnifying so finite maxima cannot overflow.
            x = x - x.detach().amax(dim=-1, keepdim=True)
        x = x / temperature
    return torch.softmax(x, dim=-1)


def kl_divergence_gaussian(
    mu_q: torch.Tensor, sigma_q: torch.Tensor, mu_p: torch.Tensor, sigma_p: torch.Tensor
) -> torch.Tensor:
    """
    Compute KL(q || p) for diagonal Gaussians over the last axis.

    Args:
        mu_q: Mean of q distribution.
        sigma_q: Positive standard deviation of q distribution.
        mu_p: Mean of p distribution.
        sigma_p: Positive standard deviation of p distribution.

    Returns:
        KL divergence with the broadcast batch axes preserved.
    """
    result_dtype = None
    dtype = mu_q.dtype
    if dtype == sigma_q.dtype == mu_p.dtype == sigma_p.dtype:
        if dtype in _LOW_PRECISION_DTYPES:
            result_dtype = dtype
    else:
        inputs = (mu_q, sigma_q, mu_p, sigma_p)
        if any(tensor.dtype in _LOW_PRECISION_DTYPES for tensor in inputs) and all(
            tensor.is_floating_point() for tensor in inputs
        ):
            # Dimensioned floating tensors take precedence over scalars.
            dtypes = [tensor.dtype for tensor in inputs if tensor.ndim] or [
                tensor.dtype for tensor in inputs
            ]
            result_dtype = reduce(torch.promote_types, dtypes)

    if result_dtype is not None:
        # Widen before the logs, squares, and reduction can round or overflow.
        work_dtype = torch.float64 if result_dtype == torch.float64 else torch.float32
        mu_q, sigma_q, mu_p, sigma_p = (
            tensor.to(dtype=work_dtype) if tensor.dtype in _LOW_PRECISION_DTYPES else tensor
            for tensor in (mu_q, sigma_q, mu_p, sigma_p)
        )

    standardized_mean = (mu_q - mu_p) / sigma_p
    # Work in p's units without forming either variance. Subtracting the
    # logs also keeps the log ratio finite if sigma_q / sigma_p underflows.
    log_variance_ratio = 2 * (sigma_q.log() - sigma_p.log())
    variance_term = log_variance_ratio.expm1() - log_variance_ratio
    kl = (0.5 * (standardized_mean.square() + variance_term)).sum(dim=-1)
    return kl.to(dtype=result_dtype) if result_dtype is not None else kl


def entropy_categorical(probs: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Compute entropy of categorical distribution.

    Args:
        probs: Probability distribution.
        eps: Offset added inside the logarithm.

    Returns:
        Entropy over the last axis, with zero-mass terms contributing zero.
    """
    zero_mass = probs == 0
    log_input = torch.where(zero_mass, 1.0, probs + eps if eps else probs)
    log_probs = log_input.log()
    if eps > 0:
        # Only the log's value contributes to the slope at zero. Compute it
        # directly so that eps need not be representable in the tensor dtype.
        log_probs = log_probs.masked_fill(zero_mass, math.log(eps))
    return -(probs * log_probs).sum(dim=-1)
