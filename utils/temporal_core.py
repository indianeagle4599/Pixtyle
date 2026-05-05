"""Temporal helpers for scene-change detection and smoothing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class SceneChangeDetector:
    method: str = "hist"
    threshold: float = 0.3
    hysteresis: float = 0.05
    num_bins: int = 32

    def __post_init__(self) -> None:
        if self.method != "hist":
            raise ValueError("Only 'hist' scene detection is currently supported.")
        self._state = False
        self._hist_prev: Optional[np.ndarray] = None

    def _compute_hist(self, frame: np.ndarray) -> np.ndarray:
        hist_channels = []
        for ch in range(frame.shape[2]):
            hist = cv2.calcHist([frame], [ch], None, [self.num_bins], [0, 256]).astype(
                np.float32
            )
            hist = hist / (hist.sum() + 1e-8)
            hist_channels.append(hist)
        return np.concatenate(hist_channels, axis=0)

    def _distance(self, prev: np.ndarray, curr: np.ndarray) -> float:
        return float(np.linalg.norm(prev - curr, ord=1))

    def is_change(self, prev_frame: Optional[np.ndarray], frame: np.ndarray) -> bool:
        if prev_frame is None:
            self._hist_prev = self._compute_hist(frame)
            self._state = False
            return False

        prev_hist = self._hist_prev
        if prev_hist is None:
            prev_hist = self._compute_hist(prev_frame)

        curr_hist = self._compute_hist(frame)
        dist = self._distance(prev_hist, curr_hist)
        high = self.threshold + self.hysteresis
        low = max(0.0, self.threshold - self.hysteresis)

        if dist >= high:
            self._state = True
        elif dist <= low:
            self._state = False

        self._hist_prev = curr_hist
        return self._state

    def reset(self) -> None:
        self._hist_prev = None
        self._state = False


def reset_if_scene_change(
    obj,
    prev_frame: Optional[np.ndarray],
    curr_frame: Optional[np.ndarray],
    detector: SceneChangeDetector,
) -> bool:
    """Utility to reset stateful transforms when a scene cut is detected."""
    if curr_frame is None:
        return False
    if prev_frame is None:
        return False
    if detector.is_change(prev_frame, curr_frame):
        reset_fn = getattr(obj, "reset_state", None)
        if callable(reset_fn):
            reset_fn()
        return True
    return False


__all__ = ["SceneChangeDetector", "reset_if_scene_change"]
