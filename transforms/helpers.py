from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    import torch
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - torch optional
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

from utils.tensor_utils import (
    detect_torch_device,
    to_float_numpy,
    to_float_torch,
    to_uint8_numpy,
    to_uint8_torch,
)

EPSILON = 1e-6


def _torch_quantile_safe(
    flat: "torch.Tensor", q: float
) -> "torch.Tensor":  # pragma: no cover - torch optional
    try:
        return torch.quantile(flat, q, dim=1, keepdim=True)
    except RuntimeError as exc:
        # Torch raises this when tensors exceed internal quantile capacity.
        if "too large" not in str(exc):
            raise
    flat_np = flat.detach().cpu().numpy()
    quantiles = np.quantile(flat_np, q, axis=1, keepdims=True)
    return torch.from_numpy(quantiles).to(device=flat.device, dtype=flat.dtype)


def freq_radius_numpy(h: int, w: int) -> np.ndarray:
    """Pixel-domain normalized radius grid in [0,1], centered at the image midpoint."""
    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0
    y = np.arange(h, dtype=np.float32)[:, None]
    x = np.arange(w, dtype=np.float32)[None, :]
    r = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
    r /= r.max() + 1e-12
    return r.astype(np.float32)


def freq_radius_torch(
    h: int, w: int, device: Optional["torch.device"] = None, dtype=None
) -> "torch.Tensor":
    """Torch version of the normalized radius grid."""
    if dtype is None and TORCH_AVAILABLE:
        dtype = torch.float32
    device = device or detect_torch_device()

    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0

    y = torch.arange(h, device=device, dtype=dtype).unsqueeze(1)
    x = torch.arange(w, device=device, dtype=dtype).unsqueeze(0)
    r = torch.sqrt((y - cy) ** 2 + (x - cx) ** 2)
    r = r / (r.max() + 1e-12)
    return r


def bandstop_mask_numpy(
    radius_grid: np.ndarray,
    low_perc: float,
    high_perc: float,
    edge_boost: float = 1.0,
    softness: float = 0.0,
) -> np.ndarray:
    """Create a band-stop mask for the given radius grid."""
    r_flat = radius_grid.reshape(-1)
    low_r = np.percentile(r_flat, low_perc)
    high_r = np.percentile(r_flat, high_perc)

    band = (radius_grid >= low_r) & (radius_grid <= high_r)
    keep = (~band).astype(np.float32)
    keep += edge_boost * (radius_grid > high_r)
    keep = keep / (keep.max() + EPSILON)

    if softness and softness > 0.0:
        ksize = max(1, int(softness))
        ksize = ksize + 1 if ksize % 2 == 0 else ksize
        keep = cv2.GaussianBlur(keep, (ksize, ksize), 0)
        keep = keep / (keep.max() + EPSILON)
    return keep


def bandstop_mask_torch(
    radius_grid: "torch.Tensor",
    low_perc: float,
    high_perc: float,
    edge_boost: float = 1.0,
    softness: float = 0.0,
) -> "torch.Tensor":
    """Torch band-stop mask that mirrors the NumPy version."""
    flat = radius_grid.reshape(-1)
    low_r = torch.quantile(flat, low_perc / 100.0)
    high_r = torch.quantile(flat, high_perc / 100.0)

    band = (radius_grid >= low_r) & (radius_grid <= high_r)
    keep = (~band).float()
    keep = keep + edge_boost * (radius_grid > high_r).float()
    keep = keep / (keep.max() + EPSILON)

    if softness and softness > 0.0:
        ksize = max(1, int(softness))
        ksize = ksize + 1 if ksize % 2 == 0 else ksize
        kernel = torch.ones(
            (1, 1, ksize, ksize),
            device=radius_grid.device,
            dtype=radius_grid.dtype,
        )
        kernel = kernel / kernel.numel()
        keep = F.conv2d(
            keep.unsqueeze(0).unsqueeze(0),
            kernel,
            padding=ksize // 2,
        ).squeeze(0).squeeze(0)
        keep = keep / (keep.max() + EPSILON)
    return keep


def contrast_clip_numpy(
    x: np.ndarray, low_perc: float = 2.0, high_perc: float = 98.0
) -> np.ndarray:
    """Dynamic linear contrast stretching for float32 images on (N,H,W,C)."""
    low, high = np.percentile(x, (low_perc, high_perc))
    dist = max(high - low, EPSILON)
    x_norm = (x - low) / dist
    return np.clip(x_norm, 0.0, 1.0)


def contrast_clip_torch(
    x: "torch.Tensor", low_perc: float = 2.0, high_perc: float = 98.0
) -> "torch.Tensor":
    """Dynamic contrast stretching for torch tensors on (N,C,H,W)."""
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
    x_norm = (x - low.view(view_shape)) / dist.view(view_shape)
    x_norm = torch.clamp(x_norm, 0.0, 1.0)

    if squeeze_back:
        return x_norm.reshape(original_shape)
    return x_norm


def posterize_numpy(x: np.ndarray, levels: int) -> np.ndarray:
    """Posterize float image in [0,1]."""
    if levels <= 1:
        return np.clip(x, 0.0, 1.0)
    step = 1.0 / float(levels - 1)
    x = np.round(x / step) * step
    return np.clip(x, 0.0, 1.0)


def posterize_torch(x: "torch.Tensor", levels: int) -> "torch.Tensor":
    """Posterize float tensor in [0,1]."""
    if levels <= 1:
        return torch.clamp(x, 0.0, 1.0)
    step = 1.0 / float(levels - 1)
    x = torch.round(x / step) * step
    return torch.clamp(x, 0.0, 1.0)


def color_pop_numpy(frames: Sequence[np.ndarray]) -> List[np.ndarray]:
    """Color-pop effect implemented in NumPy."""
    x = to_float_numpy(frames)
    sq = x * x
    sqinv = 1.0 - (1.0 - x) ** 2
    combined = contrast_clip_numpy(sq + sqinv)
    return list(to_uint8_numpy(combined))


def color_pop_torch(
    frames: Sequence[np.ndarray], device: Optional["torch.device"]
) -> List[np.ndarray]:
    """Color-pop effect implemented in torch."""
    x = to_float_torch(frames, device)
    sq = x * x
    sqinv = 1.0 - (1.0 - x) ** 2
    combined = contrast_clip_torch(sq + sqinv)
    out = to_uint8_torch(combined)
    return [out[i] for i in range(out.shape[0])]


def bgr_to_yuv_torch(bgr: "torch.Tensor") -> "torch.Tensor":
    """Convert a BGR tensor (3,H,W) to YUV (3,H,W)."""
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

# Legacy aliases to keep call-sites stable.
_freq_radius_numpy = freq_radius_numpy
_freq_radius_torch = freq_radius_torch
contrast_clip_f32_numpy = contrast_clip_numpy
contrast_clip_f32_torch = contrast_clip_torch
