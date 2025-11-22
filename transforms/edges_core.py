"""Low-level edge-extraction primitives shared across transforms."""

from __future__ import annotations

from typing import Optional, Union

import cv2
import numpy as np

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

ArrayLike = Union[np.ndarray, "torch.Tensor"]


def _to_numpy_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def _ensure_float32(x: np.ndarray) -> np.ndarray:
    if x.dtype != np.float32:
        x = x.astype(np.float32)
    return np.clip(x, 0.0, 1.0)


def _torch_to_numpy(image: "torch.Tensor") -> np.ndarray:
    return image.detach().cpu().numpy()


def _numpy_to_torch(arr: np.ndarray, template: "torch.Tensor") -> "torch.Tensor":
    tensor = torch.from_numpy(arr).to(device=template.device)
    return tensor.type_as(template)


def sobel_edges_gray(image: ArrayLike, ksize: int = 3) -> ArrayLike:
    """Compute Sobel magnitude on grayscale input, returning float32 in [0,1]."""
    if TORCH_AVAILABLE and isinstance(image, torch.Tensor):
        np_result = sobel_edges_gray(_torch_to_numpy(image), ksize=ksize)
        return _numpy_to_torch(np_result, image)

    gray = _to_numpy_gray(image)
    gray = gray.astype(np.float32) / 255.0 if gray.dtype != np.float32 else gray

    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=ksize)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=ksize)
    mag = cv2.magnitude(grad_x, grad_y)
    mag = mag / (mag.max() + 1e-8)
    return _ensure_float32(mag)


def canny_edges_gray(
    image: ArrayLike, low_thresh: float = 100, high_thresh: float = 200
) -> ArrayLike:
    """Canny edge detector returning float32 mask."""
    if TORCH_AVAILABLE and isinstance(image, torch.Tensor):
        np_result = canny_edges_gray(
            _torch_to_numpy(image), low_thresh=low_thresh, high_thresh=high_thresh
        )
        return _numpy_to_torch(np_result, image)

    gray = _to_numpy_gray(image)
    gray = gray.astype(np.uint8) if gray.dtype != np.uint8 else gray
    edges = cv2.Canny(gray, low_thresh, high_thresh).astype(np.float32) / 255.0
    return _ensure_float32(edges)


def label_boundary_edges(labels: ArrayLike) -> ArrayLike:
    """Return edges along label boundaries (expects integer mask)."""
    if TORCH_AVAILABLE and isinstance(labels, torch.Tensor):
        np_result = label_boundary_edges(_torch_to_numpy(labels))
        return _numpy_to_torch(np_result, labels)

    lbl = labels.astype(np.int32)
    up = np.roll(lbl, 1, axis=0)
    down = np.roll(lbl, -1, axis=0)
    left = np.roll(lbl, 1, axis=1)
    right = np.roll(lbl, -1, axis=1)
    edges = (
        (lbl != up) | (lbl != down) | (lbl != left) | (lbl != right)
    ).astype(np.float32)
    return _ensure_float32(edges)


def fft_highfreq_edges(
    image: ArrayLike, keep_ratio: float = 0.1, eps: float = 1e-8
) -> ArrayLike:
    """High-frequency emphasis via FFT magnitude."""
    if TORCH_AVAILABLE and isinstance(image, torch.Tensor):
        np_result = fft_highfreq_edges(
            _torch_to_numpy(image), keep_ratio=keep_ratio, eps=eps
        )
        return _numpy_to_torch(np_result, image)

    gray = _to_numpy_gray(image).astype(np.float32) / 255.0
    h, w = gray.shape
    fy = np.fft.fft2(gray)
    fshift = np.fft.fftshift(fy)
    cy, cx = h // 2, w // 2
    radius = int(min(h, w) * keep_ratio)
    mask = np.ones_like(fshift)
    mask[cy - radius : cy + radius, cx - radius : cx + radius] = 0.0
    high = fshift * mask
    inv = np.fft.ifft2(np.fft.ifftshift(high))
    mag = np.abs(inv)
    mag = mag / (mag.max() + eps)
    return _ensure_float32(mag)


__all__ = [
    "sobel_edges_gray",
    "canny_edges_gray",
    "label_boundary_edges",
    "fft_highfreq_edges",
]
