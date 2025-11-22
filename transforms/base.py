from typing import List, Optional, Sequence

import numpy as np

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - torch optional
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


class TransformBase:
    """Base interface for all transforms."""

    def __init__(self, **kwargs) -> None:
        self.params = kwargs

    def process_numpy(self, frames: Sequence[np.ndarray]) -> List[np.ndarray]:
        raise NotImplementedError

    def process_torch(
        self, frames: Sequence[np.ndarray], device: Optional["torch.device"]
    ) -> List[np.ndarray]:
        raise NotImplementedError

    def process(
        self, frames: Sequence[np.ndarray], device: Optional["torch.device"] = None
    ) -> List[np.ndarray]:
        """Dispatch to torch or numpy backend depending on availability."""
        if device is not None and TORCH_AVAILABLE:
            return self.process_torch(frames, device)
        return self.process_numpy(frames)
