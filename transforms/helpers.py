"""Fourier-domain helpers (radius grid, band-stop mask) for fourier_animate."""

from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from utils.tensor_utils import detect_torch_device

EPSILON = 1e-6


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
    dtype = dtype or torch.float32
    device = device or detect_torch_device()

    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0
    y = torch.arange(h, device=device, dtype=dtype).unsqueeze(1)
    x = torch.arange(w, device=device, dtype=dtype).unsqueeze(0)
    r = torch.sqrt((y - cy) ** 2 + (x - cx) ** 2)
    return r / (r.max() + 1e-12)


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
    keep = (~band).astype(np.float32) + edge_boost * (radius_grid > high_r)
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
    keep = (~band).float() + edge_boost * (radius_grid > high_r).float()
    keep = keep / (keep.max() + EPSILON)

    if softness and softness > 0.0:
        ksize = max(1, int(softness))
        ksize = ksize + 1 if ksize % 2 == 0 else ksize
        kernel = torch.ones(
            (1, 1, ksize, ksize),
            device=radius_grid.device,
            dtype=radius_grid.dtype,
        ) / float(ksize * ksize)
        keep = (
            F.conv2d(
                keep.unsqueeze(0).unsqueeze(0),
                kernel,
                padding=ksize // 2,
            )
            .squeeze(0)
            .squeeze(0)
        )
        keep = keep / (keep.max() + EPSILON)
    return keep
