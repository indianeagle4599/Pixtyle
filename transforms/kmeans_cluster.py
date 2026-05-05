from typing import List, Optional, Sequence, Tuple

import numpy as np

import torch

from transforms.base import TransformBase
from utils.temporal_core import SceneChangeDetector, reset_if_scene_change
from utils.tensor_utils import detect_torch_device, to_float_torch
from utils.cluster_utils import (
    apply_temporal_smoothing_numpy,
    apply_temporal_smoothing_torch,
    compute_distance_numpy,
    compute_distance_torch,
    ensure_population_numpy,
    ensure_population_torch,
    init_centroids_numpy,
    init_centroids_torch,
    prepare_pixels_numpy,
    prepare_pixels_torch,
    recompute_centroids_numpy,
    recompute_centroids_torch,
)

EPSILON = 1e-6


class KMeansClusteringTransform(TransformBase):
    """Vectorized K-Means based clustering transform for images/videos."""

    def __init__(
        self,
        k: int = 9,
        metric: str = "euclidean",
        max_iter: int = 50,
        tolerance: float = 1e-2,
        init: str = "kmeans++",
        temporal_smoothing: bool = True,
        smoothing_alpha: float = 0.05,
        spatial_weight: float = 0.2,
        color_weight: float = 1.0,
        preserve_luminance: bool = False,
        device: Optional["torch.device"] = None,
        **kwargs,
    ) -> None:
        params = {
            **kwargs,
            "k": int(k),
            "metric": metric.lower(),
            "max_iter": int(max_iter),
            "tolerance": float(tolerance),
            "init": init.lower(),
            "temporal_smoothing": bool(temporal_smoothing),
            "smoothing_alpha": float(smoothing_alpha),
            "spatial_weight": float(spatial_weight),
            "color_weight": float(color_weight),
            "preserve_luminance": bool(preserve_luminance),
            "device": device,
        }
        super().__init__(**params)
        self.prev_centroids_numpy: Optional[np.ndarray] = None
        self.prev_centroids_torch: Optional["torch.Tensor"] = None
        self._rng = np.random.default_rng()
        self.scene_detector: Optional[SceneChangeDetector] = None
        self.spatial_weight = float(self.params.get("spatial_weight", 0.0))
        self.color_weight = float(self.params.get("color_weight", 1.0))
        self.preserve_luminance = bool(self.params.get("preserve_luminance", False))

    # ------------------------------------------------------------------ #
    #                           NumPy Backend                           #
    # ------------------------------------------------------------------ #
    def process_numpy(self, frames: Sequence[np.ndarray]) -> List[np.ndarray]:
        if not frames:
            return []

        outputs: List[np.ndarray] = []
        spatial_weight = self.spatial_weight
        color_weight = self.color_weight if self.color_weight != 0 else 1.0
        alpha = float(self.params.get("smoothing_alpha", 0.2))
        smoothing = bool(self.params.get("temporal_smoothing", True))

        for frame in frames:
            safe_frame = self._ensure_three_channels_numpy(frame)
            pixels, shp, color_dims = prepare_pixels_numpy(
                safe_frame, spatial_weight, color_weight
            )
            prev = self._validate_previous_numpy(self.prev_centroids_numpy, pixels)

            centroids, labels = self._run_kmeans_numpy(pixels, prev)
            centroids = apply_temporal_smoothing_numpy(
                prev, centroids, alpha, smoothing
            )
            segmented = self._reconstruct_frame_numpy(
                labels, centroids, shp, color_dims, color_weight
            )
            if self.preserve_luminance:
                segmented = self._restore_luminance_numpy(safe_frame, segmented)

            outputs.append(segmented)
            self.prev_centroids_numpy = centroids

        return outputs

    def _run_kmeans_numpy(
        self, pixels: np.ndarray, prev_centroids: Optional[np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        k = int(self.params.get("k", 4))
        metric = self.params.get("metric", "euclidean")
        max_iter = int(self.params.get("max_iter", 20))
        tolerance = float(self.params.get("tolerance", 1e-4))
        init = self.params.get("init", "kmeans++")
        distance_kwargs = self._distance_kwargs()

        centroids = (
            prev_centroids.copy()
            if prev_centroids is not None
            else init_centroids_numpy(pixels, k, init, self._rng)
        )
        for _ in range(max_iter):
            distances = compute_distance_numpy(
                pixels, centroids, metric, **distance_kwargs
            )
            labels = np.argmin(distances, axis=1)
            new_centroids = recompute_centroids_numpy(pixels, labels, centroids)
            shift = np.max(np.linalg.norm(new_centroids - centroids, axis=1))
            centroids = new_centroids
            if shift < tolerance:
                break
        return ensure_population_numpy(pixels, centroids, labels)

    def _reconstruct_frame_numpy(
        self,
        labels: np.ndarray,
        centroids: np.ndarray,
        shape: Tuple[int, int, int],
        color_dims: int,
        color_weight: float,
    ) -> np.ndarray:
        h, w, c = shape
        scale = color_weight if color_weight != 0 else 1.0
        pixels = (centroids[:, :color_dims] / scale)[labels].reshape(h, w, c)
        return (np.clip(pixels, 0.0, 1.0) * 255.0).astype(np.uint8)

    def _validate_previous_numpy(
        self, prev: Optional[np.ndarray], pixels: np.ndarray
    ) -> Optional[np.ndarray]:
        if prev is None:
            return None
        if prev.shape[0] != int(self.params.get("k", 4)):
            return None
        if prev.shape[1] != pixels.shape[1]:
            return None
        return prev.astype(np.float32, copy=False)

    # ------------------------------------------------------------------ #
    #                           Torch Backend                           #
    # ------------------------------------------------------------------ #
    def process_torch(
        self, frames: Sequence[np.ndarray], device: Optional["torch.device"]
    ) -> List[np.ndarray]:
        if not frames:
            return []

        runtime_device = (
            device or self.params.get("device") or detect_torch_device(prefer_gpu=True)
        )
        if runtime_device is None:
            raise RuntimeError("No valid torch device available.")

        safe_frames = [self._ensure_three_channels_numpy(frame) for frame in frames]
        spatial_weight = self.spatial_weight
        color_weight = self.color_weight if self.color_weight != 0 else 1.0
        alpha = float(self.params.get("smoothing_alpha", 0.2))
        smoothing = bool(self.params.get("temporal_smoothing", True))
        batch = to_float_torch(safe_frames, runtime_device)

        outputs: List[np.ndarray] = []
        prev = self.prev_centroids_torch
        for tensor, original_frame in zip(batch, safe_frames):
            pixels, color_dims = prepare_pixels_torch(
                tensor, spatial_weight, color_weight
            )
            prev_valid = self._validate_previous_torch(prev, pixels)

            centroids, labels = self._run_kmeans_torch(
                pixels, prev_valid, runtime_device
            )
            centroids = apply_temporal_smoothing_torch(
                prev_valid, centroids, alpha, smoothing
            )
            segmented = self._reconstruct_frame_torch(
                labels,
                centroids,
                tensor.shape[1],
                tensor.shape[2],
                color_dims,
                color_weight,
            )
            if self.preserve_luminance:
                segmented = self._restore_luminance_numpy(original_frame, segmented)

            outputs.append(segmented)
            prev = centroids
            self.prev_centroids_torch = centroids

        return outputs

    def _run_kmeans_torch(
        self,
        pixels: "torch.Tensor",
        prev_centroids: Optional["torch.Tensor"],
        device: "torch.device",
    ) -> Tuple["torch.Tensor", "torch.Tensor"]:
        k = int(self.params.get("k", 4))
        metric = self.params.get("metric", "euclidean")
        max_iter = int(self.params.get("max_iter", 20))
        tolerance = float(self.params.get("tolerance", 1e-4))
        init = self.params.get("init", "kmeans++")
        distance_kwargs = self._distance_kwargs()

        centroids = (
            prev_centroids.clone()
            if prev_centroids is not None
            else init_centroids_torch(pixels, k, init, device)
        )
        for _ in range(max_iter):
            distances = compute_distance_torch(
                pixels, centroids, metric, **distance_kwargs
            )
            labels = torch.argmin(distances, dim=1)
            new_centroids = recompute_centroids_torch(pixels, labels, k, device)
            shift = torch.max(torch.norm(new_centroids - centroids, dim=1))
            centroids = new_centroids
            if shift.item() < tolerance:
                break
        return ensure_population_torch(pixels, centroids, labels, device)

    def _distance_kwargs(self) -> dict:
        """Extract metric-specific kwargs from self.params (used only by 'blended')."""
        return {
            "euclidean_weight": float(self.params.get("euclidean_weight", 0.8)),
            "angular_weight": float(self.params.get("angular_weight", 0.2)),
        }

    def _reconstruct_frame_torch(
        self,
        labels: "torch.Tensor",
        centroids: "torch.Tensor",
        height: int,
        width: int,
        color_dims: int,
        color_weight: float,
    ) -> np.ndarray:
        scale = color_weight if color_weight != 0 else 1.0
        pixels = (centroids[:, :color_dims] / scale).index_select(0, labels)
        frame = pixels.view(height, width, color_dims)
        clamped = torch.clamp(frame, 0.0, 1.0).cpu().numpy()
        return (clamped * 255.0).astype(np.uint8)

    def _validate_previous_torch(
        self, prev: Optional["torch.Tensor"], pixels: "torch.Tensor"
    ) -> Optional["torch.Tensor"]:
        if prev is None:
            return None
        if prev.shape[0] != int(self.params.get("k", 4)):
            return None
        if prev.shape[1] != pixels.shape[1]:
            return None
        return prev.to(device=pixels.device, dtype=pixels.dtype)

    # ------------------------------------------------------------------ #
    #                          Shared Helpers                           #
    # ------------------------------------------------------------------ #
    def _restore_luminance_numpy(
        self, original: np.ndarray, clustered: np.ndarray, original_weight: float = 0.4
    ) -> np.ndarray:
        """Blend original luminance back into the clustered image."""
        import cv2

        orig_yuv = cv2.cvtColor(original, cv2.COLOR_BGR2YUV)
        clus_yuv = cv2.cvtColor(clustered, cv2.COLOR_BGR2YUV)
        alpha = np.clip(original_weight, 0.0, 1.0)
        clus_yuv[..., 0] = (1.0 - alpha) * clus_yuv[..., 0] + alpha * orig_yuv[..., 0]
        return cv2.cvtColor(clus_yuv, cv2.COLOR_YUV2BGR)

    def _ensure_three_channels_numpy(self, frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 2:
            frame = np.repeat(frame[:, :, None], 3, axis=2)
        elif frame.ndim == 3 and frame.shape[2] == 1:
            frame = np.repeat(frame, 3, axis=2)
        return frame

    def reset_state(self) -> None:
        """Clear cached centroids so new videos do not inherit state."""
        self.prev_centroids_numpy = None
        self.prev_centroids_torch = None
        if self.scene_detector is not None:
            self.scene_detector.reset()

    def handle_scene_change(
        self,
        prev_frame: Optional[np.ndarray],
        curr_frame: Optional[np.ndarray],
        detector: SceneChangeDetector,
    ) -> bool:
        self.scene_detector = detector
        return reset_if_scene_change(self, prev_frame, curr_frame, detector)
