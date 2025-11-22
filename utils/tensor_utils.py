from typing import Optional, Sequence

import numpy as np

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - torch optional
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


def to_float_numpy(frames: Sequence[np.ndarray]) -> np.ndarray:
    return np.stack(frames).astype(np.float32) / 255.0


def to_uint8_numpy(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, 0.0, 1.0) * 255.0).astype(np.uint8)


def to_float_torch(frames: Sequence[np.ndarray], device: "torch.device") -> "torch.Tensor":
    if not TORCH_AVAILABLE:
        raise RuntimeError("Torch is not available.")
    x = torch.from_numpy(np.stack(frames)).to(device=device).permute(0, 3, 1, 2).float()
    return x / 255.0


def to_uint8_torch(x: "torch.Tensor") -> np.ndarray:
    if not TORCH_AVAILABLE:
        raise RuntimeError("Torch is not available.")
    return (torch.clamp(x, 0.0, 1.0) * 255.0).byte().permute(0, 2, 3, 1).cpu().numpy()


def detect_torch_device(prefer_gpu: bool = True) -> Optional["torch.device"]:
    """Return a preferred torch device if torch is available."""
    if not TORCH_AVAILABLE:
        return None
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
