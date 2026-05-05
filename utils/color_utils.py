"""Single source of truth for color/contrast/posterize/color-pop helpers.

NumPy paths are always available; Torch paths require torch and run on the
caller-supplied device.
"""

from typing import List, Optional, Sequence

import numpy as np
import torch

from utils.tensor_utils import (
    to_float_numpy,
    to_float_torch,
    to_uint8_numpy,
    to_uint8_torch,
)

EPSILON = 1e-6


def _torch_quantile_safe(flat: "torch.Tensor", q: float) -> "torch.Tensor":
    """torch.quantile with a NumPy fallback when tensors exceed torch's capacity."""
    try:
        return torch.quantile(flat, q, dim=1, keepdim=True)
    except RuntimeError as exc:
        if "too large" not in str(exc):
            raise
    flat_np = flat.detach().cpu().numpy()
    quantiles = np.quantile(flat_np, q, axis=1, keepdims=True)
    return torch.from_numpy(quantiles).to(device=flat.device, dtype=flat.dtype)


def contrast_clip_numpy(
    x: np.ndarray, low_perc: float = 2.0, high_perc: float = 98.0
) -> np.ndarray:
    """Linear contrast stretch for float32 images of any shape."""
    low, high = np.percentile(x, (low_perc, high_perc))
    dist = max(high - low, EPSILON)
    return np.clip((x - low) / dist, 0.0, 1.0)


def contrast_clip_torch(
    x: "torch.Tensor", low_perc: float = 2.0, high_perc: float = 98.0
) -> "torch.Tensor":
    """Per-batch linear contrast stretch on (N,C,H,W) or (C,H,W) tensors."""
    squeeze_back = False
    original_shape = x.shape
    if x.ndim < 4:
        x = x.reshape(1, *original_shape)
        squeeze_back = True

    batch = x.shape[0]
    flat = x.reshape(batch, -1)
    low = _torch_quantile_safe(flat, low_perc / 100.0)
    high = _torch_quantile_safe(flat, high_perc / 100.0)
    dist = torch.clamp(high - low, min=EPSILON)

    view_shape = (batch,) + (1,) * (x.ndim - 1)
    x_norm = torch.clamp((x - low.view(view_shape)) / dist.view(view_shape), 0.0, 1.0)
    return x_norm.reshape(original_shape) if squeeze_back else x_norm


def posterize_numpy(x: np.ndarray, levels: int) -> np.ndarray:
    """Posterize a float image in [0,1]."""
    if levels <= 1:
        return np.clip(x, 0.0, 1.0)
    step = 1.0 / float(levels - 1)
    return np.clip(np.round(x / step) * step, 0.0, 1.0)


def posterize_torch(x: "torch.Tensor", levels: int) -> "torch.Tensor":
    """Posterize a float tensor in [0,1]."""
    if levels <= 1:
        return torch.clamp(x, 0.0, 1.0)
    step = 1.0 / float(levels - 1)
    return torch.clamp(torch.round(x / step) * step, 0.0, 1.0)


def color_pop_numpy(frames: Sequence[np.ndarray]) -> List[np.ndarray]:
    """Color-pop effect: blends squared and inverted-squared response, then contrast-stretches."""
    x = to_float_numpy(frames)
    combined = contrast_clip_numpy(x * x + 1.0 - (1.0 - x) ** 2)
    return list(to_uint8_numpy(combined))


def color_pop_torch(
    frames: Sequence[np.ndarray], device: Optional["torch.device"]
) -> List[np.ndarray]:
    """Torch-side color-pop on (N,C,H,W) tensors."""
    x = to_float_torch(frames, device)
    combined = contrast_clip_torch(x * x + 1.0 - (1.0 - x) ** 2)
    out = to_uint8_torch(combined)
    return [out[i] for i in range(out.shape[0])]


def bgr_to_yuv_torch(bgr: "torch.Tensor") -> "torch.Tensor":
    """Convert a BGR tensor (3,H,W) to YUV (3,H,W) using float math."""
    B, G, R = bgr[0], bgr[1], bgr[2]
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    U = 0.492 * (B - Y)
    V = 0.877 * (R - Y)
    return torch.stack([Y, U, V], dim=0)


def yuv_to_bgr_torch(yuv: "torch.Tensor") -> "torch.Tensor":
    """Convert a YUV tensor (3,H,W) back to BGR (3,H,W)."""
    Y, U, V = yuv[0], yuv[1], yuv[2]
    R = Y + 1.140 * V
    G = Y - 0.395 * U - 0.581 * V
    B = Y + 2.032 * U
    return torch.stack([B, G, R], dim=0)
