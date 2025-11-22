from typing import Union

import numpy as np

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - torch optional
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

ArrayLike = Union[np.ndarray, "torch.Tensor"]


def _to_numpy(x: ArrayLike) -> np.ndarray:
    if TORCH_AVAILABLE and isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def l1_distance(a: ArrayLike, b: ArrayLike) -> float:
    aa, bb = _to_numpy(a), _to_numpy(b)
    return float(np.mean(np.abs(aa - bb)))


def l2_distance(a: ArrayLike, b: ArrayLike) -> float:
    aa, bb = _to_numpy(a), _to_numpy(b)
    return float(np.sqrt(np.sum((aa - bb) ** 2)))


def rmsd(a: ArrayLike, b: ArrayLike) -> float:
    aa, bb = _to_numpy(a), _to_numpy(b)
    return float(np.sqrt(np.mean((aa - bb) ** 2)))


def cosine_distance(a: ArrayLike, b: ArrayLike) -> float:
    aa, bb = _to_numpy(a).reshape(-1), _to_numpy(b).reshape(-1)
    denom = (np.linalg.norm(aa) * np.linalg.norm(bb)) + 1e-12
    return float(1.0 - float(np.dot(aa, bb) / denom))
