"""Edge extractors with NumPy + Torch backends.

NumPy paths use OpenCV. Torch paths run on the input tensor's device — no
host/device round-trips. Canny on torch is an approximation (Gaussian blur +
Sobel + 4-direction NMS + double-threshold hysteresis); not bit-exact to
cv2.Canny but visually equivalent for the cartoon pipeline.
"""

from __future__ import annotations

import math
from typing import Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ArrayLike = Union[np.ndarray, "torch.Tensor"]
EPS = 1e-8


# --------------------------- shared helpers --------------------------- #
def _to_numpy_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def _ensure_float32(x: np.ndarray) -> np.ndarray:
    if x.dtype != np.float32:
        x = x.astype(np.float32)
    return np.clip(x, 0.0, 1.0)


def _to_gray_torch(image: "torch.Tensor") -> "torch.Tensor":
    """Return a (H,W) float32 grayscale tensor in [0,1] on image.device.

    Accepts (H,W), (3,H,W), or (H,W,3). Caller-responsibility to pass float
    or uint8; uint8 gets divided by 255.
    """
    x = image
    if x.dtype == torch.uint8:
        x = x.float() / 255.0
    elif not x.is_floating_point():
        x = x.float()

    if x.ndim == 2:
        return x
    if x.ndim == 3:
        # Heuristic: channel-first if first dim is 3, channel-last if last dim is 3.
        if x.shape[0] == 3:
            B, G, R = x[0], x[1], x[2]
        elif x.shape[-1] == 3:
            B, G, R = x[..., 0], x[..., 1], x[..., 2]
        else:
            return x.mean(dim=0)
        return 0.114 * B + 0.587 * G + 0.299 * R
    raise ValueError(f"Unsupported tensor shape for grayscale: {tuple(x.shape)}")


def _sobel_xy_torch(gray: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor"]:
    """Sobel gradients on a (H,W) tensor → (gx, gy) of the same shape."""
    kx = torch.tensor(
        [[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]],
        device=gray.device,
        dtype=gray.dtype,
    ).view(1, 1, 3, 3)
    ky = kx.transpose(2, 3)
    g4 = gray.unsqueeze(0).unsqueeze(0)
    gx = F.conv2d(g4, kx, padding=1).squeeze(0).squeeze(0)
    gy = F.conv2d(g4, ky, padding=1).squeeze(0).squeeze(0)
    return gx, gy


def _gaussian_blur_torch(
    gray: "torch.Tensor", kernel_size: int = 5, sigma: float = 1.0
) -> "torch.Tensor":
    """Separable Gaussian blur on (H,W). Kernel size must be odd."""
    if kernel_size % 2 == 0:
        kernel_size += 1
    half = kernel_size // 2
    coords = torch.arange(kernel_size, device=gray.device, dtype=gray.dtype) - half
    g = torch.exp(-(coords**2) / (2.0 * sigma * sigma))
    g = g / g.sum()
    kx = g.view(1, 1, 1, kernel_size)
    ky = g.view(1, 1, kernel_size, 1)
    g4 = gray.unsqueeze(0).unsqueeze(0)
    out = F.conv2d(g4, kx, padding=(0, half))
    out = F.conv2d(out, ky, padding=(half, 0))
    return out.squeeze(0).squeeze(0)


# ------------------------------ Sobel ------------------------------ #
def sobel_edges_gray(image: ArrayLike, ksize: int = 3) -> ArrayLike:
    """Sobel magnitude on grayscale, returning float32 in [0,1]. Tensor in → tensor out."""
    if isinstance(image, torch.Tensor):
        gray = _to_gray_torch(image)
        gx, gy = _sobel_xy_torch(gray)
        mag = torch.sqrt(gx * gx + gy * gy)
        mag = mag / (mag.max() + EPS)
        return mag.clamp_(0.0, 1.0)

    gray = _to_numpy_gray(image)
    gray = gray.astype(np.float32) / 255.0 if gray.dtype != np.float32 else gray
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=ksize)
    mag = cv2.magnitude(gx, gy)
    mag = mag / (mag.max() + EPS)
    return _ensure_float32(mag)


# ------------------------------ Canny ------------------------------ #
def canny_edges_gray(
    image: ArrayLike, low_thresh: float = 100, high_thresh: float = 200
) -> ArrayLike:
    """Canny edge detector returning a float32 mask in [0,1].

    NumPy path uses ``cv2.Canny`` exactly. The Torch path is an
    *approximation*: Gaussian blur (5×5, σ=1.4) → Sobel → 4-direction NMS →
    double-threshold hysteresis via ``F.max_pool2d`` dilation. Output is
    typically **2-3× denser** than ``cv2.Canny`` because (a) magnitude uses
    L1 (matching cv2's default) but the NMS only checks 4 neighbour pairs
    instead of cv2's interpolated check, and (b) hysteresis uses 8-step
    bounded dilation instead of cv2's connected-component flood fill.

    For the cartoon pipeline this thicker output is acceptable / preferable.
    If you need bit-exact cv2 behaviour, pass a NumPy array.
    """
    if isinstance(image, torch.Tensor):
        return _canny_torch(image, low_thresh, high_thresh)

    gray = _to_numpy_gray(image)
    gray = gray.astype(np.uint8) if gray.dtype != np.uint8 else gray
    edges = cv2.Canny(gray, low_thresh, high_thresh).astype(np.float32) / 255.0
    return _ensure_float32(edges)


def _canny_torch(
    image: "torch.Tensor", low_thresh: float, high_thresh: float
) -> "torch.Tensor":
    """Torch-native Canny approximation. See ``canny_edges_gray`` docstring
    for fidelity caveats. Thresholds are on the same 0..255 scale as cv2."""
    gray = _to_gray_torch(image)
    blurred = _gaussian_blur_torch(gray, kernel_size=5, sigma=1.4)
    gx, gy = _sobel_xy_torch(blurred)
    # cv2.Canny defaults to L1 magnitude on uint8 input. Our gray is in [0,1],
    # so scale by 255 to land in the same numeric range as cv2.
    mag = (gx.abs() + gy.abs()) * 255.0

    # Quantize gradient direction to one of 4 bins (0°, 45°, 90°, 135°)
    angle = torch.atan2(gy, gx) * (180.0 / math.pi)
    angle = (angle + 180.0) % 180.0  # → [0, 180)
    sector = torch.zeros_like(angle, dtype=torch.long)
    sector[(angle >= 22.5) & (angle < 67.5)] = 1  # 45°  (NE-SW)
    sector[(angle >= 67.5) & (angle < 112.5)] = 2  # 90°  (N-S)
    sector[(angle >= 112.5) & (angle < 157.5)] = 3  # 135° (NW-SE)

    # Non-maximum suppression — for each pixel, compare against the 2 neighbours
    # along its quantised direction and zero it out if it's not the local max.
    pad = F.pad(mag.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="replicate").squeeze()
    n_e = pad[1:-1, 2:]  # right
    n_w = pad[1:-1, :-2]  # left
    n_n = pad[:-2, 1:-1]  # up
    n_s = pad[2:, 1:-1]  # down
    n_ne = pad[:-2, 2:]  # upper-right
    n_sw = pad[2:, :-2]  # lower-left
    n_nw = pad[:-2, :-2]  # upper-left
    n_se = pad[2:, 2:]  # lower-right

    is_max = torch.ones_like(mag, dtype=torch.bool)
    # 0° (E-W): compare against E and W
    s0 = sector == 0
    is_max &= ~s0 | ((mag >= n_e) & (mag >= n_w))
    # 45° (NE-SW)
    s1 = sector == 1
    is_max &= ~s1 | ((mag >= n_ne) & (mag >= n_sw))
    # 90° (N-S)
    s2 = sector == 2
    is_max &= ~s2 | ((mag >= n_n) & (mag >= n_s))
    # 135° (NW-SE)
    s3 = sector == 3
    is_max &= ~s3 | ((mag >= n_nw) & (mag >= n_se))
    suppressed = mag * is_max.to(mag.dtype)

    # Double threshold + hysteresis: strong pixels grow into weak pixels via
    # bounded max-pool dilation.
    strong = (suppressed >= high_thresh).to(mag.dtype)
    weak = (suppressed >= low_thresh).to(mag.dtype)
    final = strong.clone()
    for _ in range(8):
        dilated = (
            F.max_pool2d(final.unsqueeze(0).unsqueeze(0), 3, stride=1, padding=1)
            .squeeze(0)
            .squeeze(0)
        )
        new = torch.minimum(dilated, weak)
        if torch.equal(new, final):
            break
        final = new
    return final.clamp_(0.0, 1.0)


# --------------------------- Label boundary --------------------------- #
def label_boundary_edges(labels: ArrayLike) -> ArrayLike:
    """Edges along label boundaries (expects integer mask)."""
    if isinstance(labels, torch.Tensor):
        up = torch.roll(labels, 1, dims=0)
        down = torch.roll(labels, -1, dims=0)
        left = torch.roll(labels, 1, dims=1)
        right = torch.roll(labels, -1, dims=1)
        edges = (
            (labels != up) | (labels != down) | (labels != left) | (labels != right)
        ).float()
        return edges.clamp_(0.0, 1.0)

    lbl = labels.astype(np.int32)
    up = np.roll(lbl, 1, axis=0)
    down = np.roll(lbl, -1, axis=0)
    left = np.roll(lbl, 1, axis=1)
    right = np.roll(lbl, -1, axis=1)
    edges = ((lbl != up) | (lbl != down) | (lbl != left) | (lbl != right)).astype(
        np.float32
    )
    return _ensure_float32(edges)


# ------------------------- FFT high-frequency ------------------------- #
def fft_highfreq_edges(
    image: ArrayLike, keep_ratio: float = 0.1, eps: float = 1e-8
) -> ArrayLike:
    """High-frequency emphasis via FFT magnitude."""
    if isinstance(image, torch.Tensor):
        gray = _to_gray_torch(image)
        h, w = gray.shape
        f = torch.fft.fftshift(torch.fft.fft2(gray))
        cy, cx = h // 2, w // 2
        radius = int(min(h, w) * keep_ratio)
        mask = torch.ones_like(f, dtype=gray.dtype)
        mask[cy - radius : cy + radius, cx - radius : cx + radius] = 0.0
        high = f * mask
        inv = torch.fft.ifft2(torch.fft.ifftshift(high))
        mag = inv.abs()
        return (mag / (mag.max() + eps)).clamp_(0.0, 1.0)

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
