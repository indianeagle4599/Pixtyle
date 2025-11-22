"""Color-space and intensity primitives shared across transforms."""

from __future__ import annotations

from typing import Tuple, Union

import numpy as np

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

ArrayLike = Union[np.ndarray, "torch.Tensor"]

EPSILON = 1e-6


def _as_numpy(image: ArrayLike) -> np.ndarray:
    if TORCH_AVAILABLE and isinstance(image, torch.Tensor):
        return image.detach().cpu().numpy()
    return image


def _from_numpy(array: np.ndarray, template: ArrayLike) -> ArrayLike:
    if TORCH_AVAILABLE and isinstance(template, torch.Tensor):
        return torch.from_numpy(array).to(device=template.device, dtype=template.dtype)
    return array


def rgb_to_yuv(image: ArrayLike) -> ArrayLike:
    arr = _as_numpy(image).astype(np.float32)
    yuv = np.empty_like(arr)
    yuv[..., 0] = 0.299 * arr[..., 2] + 0.587 * arr[..., 1] + 0.114 * arr[..., 0]
    yuv[..., 1] = 0.492 * (arr[..., 0] - yuv[..., 0])
    yuv[..., 2] = 0.877 * (arr[..., 2] - yuv[..., 0])
    return _from_numpy(yuv, image)


def yuv_to_rgb(image: ArrayLike) -> ArrayLike:
    arr = _as_numpy(image).astype(np.float32)
    rgb = np.empty_like(arr)
    Y, U, V = arr[..., 0], arr[..., 1], arr[..., 2]
    rgb[..., 2] = Y + 1.140 * V
    rgb[..., 1] = Y - 0.395 * U - 0.581 * V
    rgb[..., 0] = Y + 2.032 * U
    return _from_numpy(rgb, image)


def contrast_stretch(
    image: ArrayLike, low_perc: float = 2.0, high_perc: float = 98.0
) -> ArrayLike:
    arr = _as_numpy(image).astype(np.float32)
    flat = arr.reshape(arr.shape[0], -1) if arr.ndim == 4 else arr.reshape(-1)
    if arr.ndim == 4:
        lows = np.percentile(flat, low_perc, axis=1, keepdims=True)
        highs = np.percentile(flat, high_perc, axis=1, keepdims=True)
        span = np.maximum(highs - lows, EPSILON)
        norm = (arr.reshape(arr.shape[0], -1) - lows) / span
        stretched = norm.reshape(arr.shape)
    else:
        low = np.percentile(flat, low_perc)
        high = np.percentile(flat, high_perc)
        span = max(high - low, EPSILON)
        stretched = (arr - low) / span
    stretched = np.clip(stretched, 0.0, 1.0)
    return _from_numpy(stretched.astype(np.float32), image)


def color_pop_core(image: ArrayLike) -> ArrayLike:
    arr = _as_numpy(image).astype(np.float32)
    sq = arr * arr
    sqinv = 1.0 - (1.0 - arr) ** 2
    combined = np.clip(sq + sqinv, 0.0, 1.0)
    return _from_numpy(combined.astype(np.float32), image)


def posterize(image: ArrayLike, levels: int) -> ArrayLike:
    if levels <= 1:
        return np.clip(_as_numpy(image), 0.0, 1.0)
    arr = _as_numpy(image).astype(np.float32)
    step = 1.0 / float(levels - 1)
    poster = np.round(arr / step) * step
    poster = np.clip(poster, 0.0, 1.0)
    return _from_numpy(poster.astype(np.float32), image)


def apply_palette(
    labels: np.ndarray,
    centroids: np.ndarray,
    shape: Tuple[int, int, int],
) -> np.ndarray:
    """Map cluster labels back to image layout."""
    h, w, c = shape
    mapped = centroids[labels].reshape(h, w, c)
    return np.clip(mapped, 0.0, 1.0)


__all__ = [
    "rgb_to_yuv",
    "yuv_to_rgb",
    "contrast_stretch",
    "color_pop_core",
    "posterize",
    "apply_palette",
]
