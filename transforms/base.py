from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from utils.tensor_utils import detect_device


@dataclass
class TransformConfig:
    """Uniform container for per-transform configuration."""

    name: str = "transform"
    params: Dict[str, Any] = field(default_factory=dict)


class TransformBase:
    """Unified base interface for all transforms.

    Required overrides in subclasses:
        - process_numpy(self, frames: Sequence[np.ndarray]) -> List[np.ndarray]
        - process_torch(self, frames: Sequence[np.ndarray], device) -> List[np.ndarray]
        - reset_state(self) -> None
        - handle_scene_change(self, prev_frame, curr_frame, detector) -> bool
        - describe(self) -> Dict[str, Any]

    The default implementations provided here are no-ops for reset/scene handling
    and a dispatcher for process(). Subclasses should override as needed.
    """

    def __init__(self, **kwargs) -> None:
        self.params = kwargs
        self.config = TransformConfig(name=self.__class__.__name__, params=dict(kwargs))

    # --------- Required overrides --------- #
    def process_numpy(self, frames: Sequence[np.ndarray]) -> List[np.ndarray]:
        raise NotImplementedError

    def process_torch(
        self, frames: Sequence[np.ndarray], device: Optional["torch.device"]
    ) -> List[np.ndarray]:
        raise NotImplementedError

    # --------- Default behaviors --------- #
    def process(
        self, frames: Sequence[np.ndarray], device: Optional["torch.device"] = None
    ) -> List[np.ndarray]:
        """Dispatch to torch or numpy backend depending on availability."""
        runtime_device = device or detect_device()
        if runtime_device is not None:
            return self.process_torch(frames, runtime_device)
        return self.process_numpy(frames)

    def reset_state(self) -> None:
        """Reset any internal state. Default is a no-op."""
        return None

    def handle_scene_change(self, prev_frame, curr_frame, detector) -> bool:
        """Handle scene-change detection. Default returns False (no reset)."""
        return False

    def describe(self) -> Dict[str, Any]:
        """Return configuration/runtime info for inspection."""
        return {"name": self.config.name, "params": dict(self.config.params)}


# Backward-compatible alias
Transform = TransformBase
