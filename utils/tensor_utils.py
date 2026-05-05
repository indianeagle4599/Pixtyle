from typing import Optional, Sequence

import numpy as np

import torch

TORCH_AVAILABLE = True


def assure_float32(x: np.ndarray) -> np.ndarray:
    """Ensure a NumPy array is float32 without changing values."""
    return x if x.dtype == np.float32 else x.astype(np.float32)


def normalize_range(
    x: np.ndarray, min_val: float = 0.0, max_val: float = 1.0
) -> np.ndarray:
    """Linearly normalize array into [min_val, max_val]."""
    xmin = np.min(x)
    xmax = np.max(x)
    denom = xmax - xmin if xmax != xmin else 1.0
    norm = (x - xmin) / denom
    return np.clip(norm * (max_val - min_val) + min_val, min_val, max_val)


def to_float_numpy(frames: Sequence[np.ndarray]) -> np.ndarray:
    """Stack frames into float32 tensor in [0,1]."""
    return np.stack(frames).astype(np.float32) / 255.0


def to_uint8_numpy(x: np.ndarray) -> np.ndarray:
    """Convert float array in [0,1] to uint8."""
    return (np.clip(x, 0.0, 1.0) * 255.0).astype(np.uint8)


def to_float_torch(
    frames: Sequence[np.ndarray],
    device: Optional["torch.device"] = None,
) -> "torch.Tensor":
    """Stack frames to torch tensor (N,C,H,W) float in [0,1] on the given device."""
    device = device or detect_torch_device()
    x = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float()
    if device is not None:
        x = x.to(device=device)
    return x / 255.0


def to_uint8_torch(x: "torch.Tensor") -> np.ndarray:
    """Convert torch tensor (N,C,H,W) in [0,1] to uint8 NumPy array (N,H,W,C)."""
    return (torch.clamp(x, 0.0, 1.0) * 255.0).byte().permute(0, 2, 3, 1).cpu().numpy()


def detect_device(prefer_gpu: bool = True) -> Optional["torch.device"]:
    """Return a preferred torch device if available."""
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# Backward compatibility shim
def detect_torch_device(prefer_gpu: bool = True) -> Optional["torch.device"]:
    """Deprecated: use detect_device instead."""
    return detect_device(prefer_gpu=prefer_gpu)


def is_tensor_on_gpu(x: "torch.Tensor") -> bool:
    """Return True if tensor is on a CUDA device."""
    return x.is_cuda
