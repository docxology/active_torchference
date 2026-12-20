"""Convert recorded values for Matplotlib renderers."""

import numpy as np
import torch


def _as_numpy(value) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        dtype = torch.float32 if value.dtype in (torch.bfloat16, torch.float16) else value.dtype
        return value.detach().to(device="cpu", dtype=dtype).numpy()
    return np.asarray(value)
