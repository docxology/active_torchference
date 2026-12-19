"""Tests for utility functions."""

import math

import numpy as np
import pytest
import torch
from active_torchference.utils import (
    ensure_tensor,
    gaussian_log_likelihood,
    softmax,
    kl_divergence_gaussian,
    entropy_categorical,
)


def test_ensure_tensor():
    """Test tensor conversion utility."""
    x = [1.0, 2.0, 3.0]
    tensor = ensure_tensor(x)
    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (3,)


def test_ensure_tensor_device_dtype():
    """Test tensor conversion with device and dtype."""
    x = torch.tensor([1.0, 2.0])
    tensor = ensure_tensor(x, dtype=torch.float64)
    assert tensor.dtype == torch.float64


def test_ensure_tensor_reuses_storage():
    values = np.array([1.0 + 2**-40], dtype=np.float64)
    tensor = ensure_tensor(values)

    assert tensor.dtype == torch.float64
    assert tensor.item() == 1.0 + 2**-40
    values[0] = 2.0
    assert tensor.item() == 2.0


def test_ensure_tensor_preserves_autograd_and_requested_precision():
    value = 1.0 + 2**-40
    converted = ensure_tensor([value], dtype=torch.float64)
    assert converted.item() == value

    source = torch.tensor([2.0], requires_grad=True)
    converted = ensure_tensor(source, device=source.device, dtype=torch.float64)
    assert ensure_tensor(source) is source
    converted.square().sum().backward()
    torch.testing.assert_close(source.grad, torch.tensor([4.0]))


def test_gaussian_log_likelihood():
    """Test Gaussian log-likelihood computation."""
    x = torch.tensor([1.0, 2.0])
    mu = torch.tensor([1.1, 2.1])
    precision = 1.0

    log_like = gaussian_log_likelihood(x, mu, precision)
    assert log_like.shape == ()
    assert log_like < 0  # Negative due to prediction error


def test_gaussian_log_likelihood_perfect():
    """Test log-likelihood with perfect prediction."""
    x = torch.tensor([1.0, 2.0])
    mu = torch.tensor([1.0, 2.0])
    precision = 1.0

    log_like = gaussian_log_likelihood(x, mu, precision)
    assert torch.isclose(log_like, torch.tensor(0.0))


@pytest.mark.parametrize(
    ("x", "mu", "precision"),
    [
        ([256.0], [0.0], 1 / 256),
        ([192.0, 192.0], [0.0, 0.0], 1 / 256),
        ([65504.0], [-65504.0], 2.0**-18),
    ],
)
def test_gaussian_log_likelihood_preserves_float16_values_and_gradients(x, mu, precision):
    observation = torch.tensor(x, dtype=torch.float16, requires_grad=True)
    mean = torch.tensor(mu, dtype=torch.float16, requires_grad=True)

    log_likelihood = gaussian_log_likelihood(observation, mean, precision)
    grad_observation, grad_mean = torch.autograd.grad(log_likelihood, (observation, mean))

    difference = observation.detach().double() - mean.detach().double()
    expected = (-0.5 * precision * difference.square().sum()).half()
    gradient = (-precision * difference).half()
    torch.testing.assert_close(log_likelihood, expected, rtol=0.0, atol=0.0)
    torch.testing.assert_close(grad_observation, gradient, rtol=0.0, atol=0.0)
    torch.testing.assert_close(grad_mean, -gradient, rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    ("mean_shape", "mean_dtype", "result_dtype"),
    [
        ((1,), torch.bfloat16, torch.float32),
        ((1,), torch.float64, torch.float64),
        ((), torch.float64, torch.float16),
    ],
)
def test_gaussian_log_likelihood_retains_mixed_dtype_promotion(
    mean_shape, mean_dtype, result_dtype
):
    observation = torch.tensor([256.0], dtype=torch.float16)
    mean = torch.zeros(mean_shape, dtype=mean_dtype)

    actual = gaussian_log_likelihood(observation, mean, precision=1 / 256)

    torch.testing.assert_close(actual, torch.tensor(-128.0, dtype=result_dtype))


def test_softmax():
    """Test temperature-scaled softmax."""
    x = torch.tensor([1.0, 2.0, 3.0])
    probs = softmax(x, temperature=1.0)

    assert probs.shape == x.shape
    assert torch.isclose(probs.sum(), torch.tensor(1.0))
    assert torch.all(probs >= 0)
    assert torch.all(probs <= 1)


@pytest.mark.parametrize("values", [[1, 2], [False, True]])
def test_softmax_accepts_discrete_logits_at_default_temperature(values):
    upper = 1 / (1 + math.exp(-1))
    expected = torch.tensor([1 - upper, upper], dtype=torch.get_default_dtype())
    torch.testing.assert_close(softmax(torch.tensor(values)), expected)


def test_softmax_widens_integer_logits_before_shifting():
    logits = torch.tensor([[-128, 127], [-128, -127]], dtype=torch.int8)
    upper = 1 / (1 + math.exp(-2))
    expected = torch.tensor([[0.0, 1.0], [1 - upper, upper]], dtype=torch.get_default_dtype())
    torch.testing.assert_close(softmax(logits, temperature=0.5), expected)


def test_softmax_rejects_complex_logits():
    with pytest.raises(RuntimeError):
        softmax(torch.tensor([1 + 2j, 3 + 4j]))


def test_softmax_temperature():
    """Test softmax with different temperatures."""
    x = torch.tensor([1.0, 2.0, 3.0])

    probs_low = softmax(x, temperature=0.1)  # More deterministic
    probs_high = softmax(x, temperature=10.0)  # More uniform

    # Low temperature should be more peaked
    assert probs_low.max() > probs_high.max()


@pytest.mark.parametrize("temperature", [0.0, -0.5, math.nan, math.inf, -math.inf])
def test_softmax_rejects_invalid_temperature(temperature):
    with pytest.raises(ValueError, match="temperature must be finite and positive"):
        softmax(torch.tensor([1.0, 2.0]), temperature=temperature)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_softmax_handles_finite_logits_that_overflow_when_scaled_directly(dtype):
    maximum = torch.finfo(dtype).max
    logits = torch.tensor([[maximum, maximum], [-maximum, maximum]], dtype=dtype)
    expected = logits.new_tensor([[0.5, 0.5], [0.0, 1.0]])
    torch.testing.assert_close(softmax(logits, temperature=0.25), expected)


def test_softmax_preserves_winning_float16_logit_gradient():
    logits = torch.tensor([0.0, -1.125], dtype=torch.float16, requires_grad=True)
    temperature = 0.125

    probabilities = softmax(logits, temperature=temperature)
    (gradient,) = torch.autograd.grad(probabilities[0], logits)

    ratio = math.exp(-1.125 / temperature)
    winning = 1 / (1 + ratio)
    derivative = ratio / (1 + ratio) ** 2 / temperature
    torch.testing.assert_close(probabilities, logits.new_tensor([winning, 1 - winning]))
    torch.testing.assert_close(
        gradient, logits.new_tensor([derivative, -derivative]), rtol=1e-3, atol=0.0
    )


def test_kl_divergence_gaussian():
    """Test KL divergence between Gaussians."""
    mu_q = torch.tensor([0.0, 0.0])
    sigma_q = torch.tensor([1.0, 1.0])
    mu_p = torch.tensor([0.0, 0.0])
    sigma_p = torch.tensor([1.0, 1.0])

    kl = kl_divergence_gaussian(mu_q, sigma_q, mu_p, sigma_p)

    # KL divergence should be zero for identical distributions
    assert torch.isclose(kl, torch.tensor(0.0), atol=1e-5)


def test_kl_divergence_different_distributions():
    """Test KL divergence for different distributions."""
    mu_q = torch.tensor([1.0])
    sigma_q = torch.tensor([1.0])
    mu_p = torch.tensor([0.0])
    sigma_p = torch.tensor([1.0])

    kl = kl_divergence_gaussian(mu_q, sigma_q, mu_p, sigma_p)

    # KL should be positive for different distributions
    assert kl > 0


@pytest.mark.parametrize(
    ("dtype", "scale"),
    [
        (torch.float32, 1e-25),
        (torch.float32, 1e25),
        (torch.float64, 1e-200),
        (torch.float64, 1e200),
    ],
)
def test_kl_divergence_is_scale_invariant_with_batched_gradients(dtype, scale):
    mean_q = torch.tensor([[1.0, 2.0], [-1.0, 0.0]], dtype=dtype, requires_grad=True)
    std_q = torch.tensor([[2.0, 1.0], [1.0, 2.0]], dtype=dtype, requires_grad=True)
    mean_p = torch.tensor([0.0, 0.0], dtype=dtype, requires_grad=True)
    std_p = torch.tensor([1.0, 2.0], dtype=dtype, requires_grad=True)

    kl = kl_divergence_gaussian(mean_q * scale, std_q * scale, mean_p * scale, std_p * scale)
    kl.sum().backward()

    torch.testing.assert_close(kl, kl.new_tensor([2.125, 0.5]), rtol=2e-5, atol=2e-5)
    for parameter, expected in (
        (mean_q, [[1.0, 0.5], [-1.0, 0.0]]),
        (std_q, [[1.5, -0.75], [0.0, 0.0]]),
        (mean_p, [0.0, -0.5]),
        (std_p, [-5.0, -0.125]),
    ):
        torch.testing.assert_close(
            parameter.grad, parameter.new_tensor(expected), rtol=2e-5, atol=2e-5
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_kl_divergence_is_finite_when_standard_deviation_ratio_underflows(dtype):
    mean = torch.zeros(1, dtype=dtype)
    narrow = mean.new_tensor([1e-30], requires_grad=True)
    broad = mean.new_tensor([1e30], requires_grad=True)

    kl = kl_divergence_gaussian(mean, narrow, mean, broad)
    grad_narrow, grad_broad = torch.autograd.grad(kl, (narrow, broad))

    torch.testing.assert_close(kl, mean.new_tensor(60 * math.log(10) - 0.5))
    rtol = torch.finfo(dtype).eps
    torch.testing.assert_close(
        grad_narrow, narrow.new_tensor([-1 / narrow.item()]), rtol=rtol, atol=0.0
    )
    torch.testing.assert_close(
        grad_broad, broad.new_tensor([1 / broad.item()]), rtol=rtol, atol=0.0
    )


@pytest.mark.parametrize("prior_scale", [2.0**-4, 2.0**4])
def test_kl_divergence_remains_finite_above_float32_variance_ratio_limit(prior_scale):
    ratio = 1.25 * 2.0**64
    mean = torch.zeros(1, dtype=torch.float32)
    std_q = mean.new_tensor([ratio * prior_scale], requires_grad=True)
    std_p = mean.new_tensor([prior_scale], requires_grad=True)

    kl = kl_divergence_gaussian(mean, std_q, mean, std_p)
    grad_q, grad_p = torch.autograd.grad(kl, (std_q, std_p))

    variance_ratio = ratio**2  # Python float64 can represent the unscaled ratio.
    torch.testing.assert_close(
        kl, mean.new_tensor(0.5 * (variance_ratio - 1) - math.log(ratio)), rtol=1e-6, atol=0.0
    )
    torch.testing.assert_close(
        grad_q, mean.new_tensor([(ratio - 1 / ratio) / prior_scale]), rtol=1e-6, atol=0.0
    )
    expected_grad_p = torch.tensor([(1 - variance_ratio) / prior_scale], dtype=torch.float64)
    torch.testing.assert_close(grad_p, expected_grad_p.float(), rtol=1e-6, atol=0.0)


def test_kl_divergence_preserves_nearly_equal_float32_scales():
    scale = 2.0**-16
    ratio = 1 + 2.0**-22
    mean = torch.zeros(1, dtype=torch.float32)
    std_q = mean.new_tensor([scale * ratio], requires_grad=True)
    std_p = mean.new_tensor([scale], requires_grad=True)

    kl = kl_divergence_gaussian(mean, std_q, mean, std_p)
    grad_q, grad_p = torch.autograd.grad(kl, (std_q, std_p))

    # Python floats provide a float64 reference for the float32 inputs.
    expected = 0.5 * (ratio**2 - 1.0) - math.log(ratio)
    torch.testing.assert_close(kl, mean.new_tensor(expected), rtol=1e-6, atol=0.0)
    torch.testing.assert_close(
        grad_q, mean.new_tensor([(ratio - 1 / ratio) / scale]), rtol=1e-6, atol=0.0
    )
    torch.testing.assert_close(
        grad_p, mean.new_tensor([(1 - ratio**2) / scale]), rtol=1e-6, atol=0.0
    )


def test_kl_divergence_preserves_bfloat16_variance_signal_and_gradients():
    ratio = 17 / 16
    scale = 2**31
    std_q = torch.tensor([ratio], dtype=torch.bfloat16, requires_grad=True)
    std_p = torch.tensor([1.0], dtype=torch.bfloat16, requires_grad=True)
    mean = torch.zeros_like(std_p)

    kl = kl_divergence_gaussian(mean, std_q * scale, mean, std_p * scale)
    kl.backward()

    torch.testing.assert_close(kl, mean.new_tensor(0.5 * (ratio**2 - 1) - math.log(ratio)))
    torch.testing.assert_close(std_q.grad, std_q.new_tensor([ratio - 1 / ratio]))
    torch.testing.assert_close(std_p.grad, std_p.new_tensor([1 - ratio**2]))


def test_kl_divergence_preserves_finite_float16_values_and_gradients():
    mean_q = torch.tensor([200.0, 200.0], dtype=torch.float16, requires_grad=True)
    mean_p = torch.zeros_like(mean_q, requires_grad=True)
    std_q = torch.ones_like(mean_q, requires_grad=True)
    std_p = torch.ones_like(mean_q, requires_grad=True)

    kl = kl_divergence_gaussian(mean_q, std_q, mean_p, std_p)
    kl.backward()

    torch.testing.assert_close(kl, mean_q.new_tensor(40000.0))
    for parameter, expected in (
        (mean_q, [200.0, 200.0]),
        (mean_p, [-200.0, -200.0]),
        (std_q, [0.0, 0.0]),
        (std_p, [-40000.0, -40000.0]),
    ):
        torch.testing.assert_close(parameter.grad, parameter.new_tensor(expected))


@pytest.mark.parametrize(
    ("std_shape", "std_dtype", "result_dtype"),
    [
        ((1,), torch.bfloat16, torch.float32),
        ((1,), torch.float64, torch.float64),
        ((), torch.float64, torch.float16),
    ],
)
def test_kl_divergence_retains_mixed_dtype_promotion(std_shape, std_dtype, result_dtype):
    mean_q = torch.tensor([[2.0], [3.0]], dtype=torch.float16)
    mean_p = torch.zeros(1, dtype=torch.float16)
    std = torch.ones(std_shape, dtype=std_dtype)

    kl = kl_divergence_gaussian(mean_q, std, mean_p, std)

    torch.testing.assert_close(kl, torch.tensor([2.0, 4.5], dtype=result_dtype))


def test_entropy_categorical():
    """Test categorical entropy."""
    # Uniform distribution has maximum entropy
    probs_uniform = torch.tensor([0.25, 0.25, 0.25, 0.25])
    entropy_uniform = entropy_categorical(probs_uniform)

    # Deterministic distribution has zero entropy
    probs_det = torch.tensor([1.0, 0.0, 0.0, 0.0])
    entropy_det = entropy_categorical(probs_det)

    assert entropy_uniform > entropy_det
    assert torch.isclose(entropy_det, torch.tensor(0.0), atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("eps", [0.0, 1e-8, 1e-50])
def test_entropy_categorical_zero_mass_values_and_gradients(dtype, eps):
    values = [[1.0, 0.0, 0.0], [0.0, 0.5, 0.5]]
    probs = torch.tensor(values, dtype=dtype, requires_grad=True)

    entropy = entropy_categorical(probs, eps=eps)
    entropy.sum().backward()

    torch.testing.assert_close(
        entropy, probs.new_tensor([-math.log(1 + eps), -math.log(0.5 + eps)])
    )
    torch.testing.assert_close(probs.detach(), probs.new_tensor(values), rtol=0.0, atol=0.0)
    assert torch.isfinite(probs.grad).all()
    if eps > 0:
        zero_slope = -math.log(eps)
        p1_slope = -math.log(1 + eps) - 1 / (1 + eps)
        phalf_slope = -math.log(0.5 + eps) - 0.5 / (0.5 + eps)
        expected = [[p1_slope, zero_slope, zero_slope], [zero_slope, phalf_slope, phalf_slope]]
        torch.testing.assert_close(probs.grad, probs.new_tensor(expected))
    else:
        assert entropy[0].item() == 0.0


def test_entropy_categorical_preserves_float64_and_explicit_epsilon():
    probs = torch.tensor([0.25, 0.75], dtype=torch.float64)
    expected = -0.25 * math.log(0.375) - 0.75 * math.log(0.875)

    torch.testing.assert_close(
        entropy_categorical(probs, eps=0.125),
        probs.new_tensor(expected),
        atol=1e-14,
        rtol=1e-14,
    )
