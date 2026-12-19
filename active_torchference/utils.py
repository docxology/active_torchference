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
    log_likelihood, result_dtype = _gaussian_log_likelihood_working(x, mu, precision)
    return log_likelihood.to(dtype=result_dtype) if result_dtype is not None else log_likelihood


def _gaussian_log_likelihood_working(
    x: torch.Tensor, mu: torch.Tensor, precision: float
) -> tuple[torch.Tensor, torch.dtype | None]:
    result_dtype = None
    if x.dtype in _LOW_PRECISION_DTYPES or mu.dtype in _LOW_PRECISION_DTYPES:
        dtype = torch.result_type(x, mu)
        if dtype in _LOW_PRECISION_DTYPES:
            result_dtype = dtype
            x = x.float() if x.dtype in _LOW_PRECISION_DTYPES else x
            mu = mu.float() if mu.dtype in _LOW_PRECISION_DTYPES else mu

    squared_error = (x - mu).square().sum(dim=-1)
    return -0.5 * precision * squared_error, result_dtype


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
    needs_grad = x.requires_grad and torch.is_grad_enabled()
    result_dtype = x.dtype
    widen = result_dtype in _LOW_PRECISION_DTYPES
    if temperature == 1.0 and not needs_grad and not widen:
        return torch.softmax(x, dim=-1, dtype=result_dtype)

    # Forward-mode tangents also need working precision, even without reverse-mode gradients.
    if widen:
        x = x.float()

    if temperature > 1.0:
        # Scale first so subtracting opposite extremes cannot discard a tail
        # that becomes representable at high temperature.
        x = x / temperature
    maximum = None
    if (needs_grad or temperature < 1.0) and x.numel():
        # Center before sharpening, but don't center the forward tangent: doing so
        # can overflow even when the softmax derivative is representable.
        shift_logits = torch.autograd.forward_ad.unpack_dual(x).primal if needs_grad else x.detach()
        maximum = shift_logits.amax(dim=-1, keepdim=True)
        x = x - maximum
    if temperature < 1.0:
        x = x / temperature

    probabilities = torch.softmax(x, dim=-1)
    result = probabilities.to(dtype=result_dtype) if widen else probabilities
    if needs_grad and maximum is not None:
        # Correct the winner gradient only if the maxima have the same rounded
        # probabilities they would have without a nonzero tail. Otherwise the
        # native backward's rounding residual should not reach the maximum.
        with torch.no_grad():
            winners = x == 0
            winner_count = winners.sum(dim=-1, keepdim=True, dtype=probabilities.dtype)
            peak_without_tail = winner_count.reciprocal().to(dtype=result_dtype)
            peak = result.amax(dim=-1, keepdim=True)
            has_tail = (~winners & (probabilities > 0)).any(dim=-1, keepdim=True)
            detach_maximum = (peak != peak_without_tail) | ~has_tail
        maximum.register_hook(lambda gradient: gradient.masked_fill(detach_maximum, 0.0))
    return result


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
    kl, result_dtype = _kl_divergence_gaussian_working(mu_q, sigma_q, mu_p, sigma_p)
    return kl.to(dtype=result_dtype) if result_dtype is not None else kl


def _kl_divergence_gaussian_working(
    mu_q: torch.Tensor, sigma_q: torch.Tensor, mu_p: torch.Tensor, sigma_p: torch.Tensor
) -> tuple[torch.Tensor, torch.dtype | None]:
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
    mean_kl = (0.5 * standardized_mean) * standardized_mean

    # Near equal scales, use the relative offset to avoid subtracting logs.
    std_difference = sigma_q - sigma_p
    near_scale = std_difference.abs() <= 0.5 * sigma_p
    ratio_or_offset = torch.where(near_scale, std_difference, sigma_q) / sigma_p
    near_log_variance = 2 * ratio_or_offset.masked_fill(~near_scale, 0.0).log1p()
    near_kl = 0.5 * (near_log_variance.expm1() - near_log_variance)

    # Otherwise form half the squared ratio directly. Putting the half before
    # the square avoids overflow in both the value and the derivative through
    # the ratio. Separate logs still work when the ratio underflows to zero.
    half_squared_ratio = (0.5 * ratio_or_offset) * ratio_or_offset
    far_kl = half_squared_ratio - 0.5 - (sigma_q.log() - sigma_p.log())
    kl = (mean_kl + torch.where(near_scale, near_kl, far_kl)).sum(dim=-1)
    return kl, result_dtype if result_dtype != kl.dtype else None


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
