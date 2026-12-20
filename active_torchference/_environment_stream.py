"""Versioned CPU environment streams, independent of the model's generator."""

import torch

ENVIRONMENT_RNG = "cpu-episode-v1"


def validate_episode_seed(device: torch.device, seed: int | None) -> None:
    if device.type != "cpu":
        raise ValueError("isolated environment randomness requires a CPU configuration")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("isolated environment seed must be an integer in [0, 4294967295]")


def episode_key(seed: int, index: int) -> int:
    """Map a trial seed and zero-based episode index to the exact CPU generator seed."""
    if not 0 <= index < 2**32:
        raise ValueError("exhausted the 32-bit environment episode sequence")
    # For a fixed index, XOR preserves distinct root seeds. The same key
    # may occur across different indices and different roots (see comparison).
    return (seed ^ (0x9E3779B9 * (index + 1))) & 0xFFFFFFFF


def episode_normal(size: int, dtype: torch.dtype, generator: torch.Generator) -> torch.Tensor:
    """Choose a common sampling precision across model dtypes, then cast for storage."""
    return torch.randn(size, device="cpu", dtype=torch.float64, generator=generator).to(dtype)
