"""Enhanced clustering preset: KMeans with blended distance, downscale, and edge overlay."""

from __future__ import annotations

from typing import List, Optional, Sequence

import cv2
import numpy as np
import torch

from transforms.kmeans_cluster import KMeansClusteringTransform
from utils.cluster_utils import downscale_for_clustering
from utils.color_utils import color_pop_numpy, contrast_clip_numpy
from utils.edges_utils import sobel_edges_gray

EPS = 1e-6


class EnhancedClusterTransform(KMeansClusteringTransform):
    """Cluster colors at reduced resolution with a blended Euclidean+angular metric,
    then re-project, blend with the original, and overlay an inverted Sobel edge map."""

    def __init__(
        self,
        k: int = 10,
        downscale_factor: float = 0.5,
        min_cluster_size: int = 160,
        max_iter: int = 40,
        tolerance: float = 1e-3,
        euclidean_weight: float = 0.8,
        angular_weight: float = 0.2,
        edge_strength: float = 0.35,
        blend_with_original: float = 0.15,
        use_color_pop: bool = True,
        use_contrast_clip: bool = False,
        contrast_low: float = 2.0,
        contrast_high: float = 98.0,
        **kwargs,
    ) -> None:
        # The pre-downscale + post edge overlay live on the wrapper; the
        # clustering loop itself runs through the parent's NumPy/Torch path.
        super().__init__(
            k=k,
            metric="blended",
            max_iter=max_iter,
            tolerance=tolerance,
            init=kwargs.pop("init", "kmeans++"),
            temporal_smoothing=kwargs.pop("temporal_smoothing", False),
            spatial_weight=kwargs.pop("spatial_weight", 0.0),
            color_weight=kwargs.pop("color_weight", 1.0),
            preserve_luminance=kwargs.pop("preserve_luminance", False),
            euclidean_weight=euclidean_weight,
            angular_weight=angular_weight,
            **kwargs,
        )
        self.downscale_factor = float(downscale_factor)
        self.min_cluster_size = max(32, int(min_cluster_size))
        self.edge_strength = float(edge_strength)
        self.blend_with_original = float(np.clip(blend_with_original, 0.0, 0.5))
        self.use_color_pop = bool(use_color_pop)
        self.use_contrast_clip = bool(use_contrast_clip)
        self.contrast_low = float(contrast_low)
        self.contrast_high = float(contrast_high)

    # ------------------------------------------------------------------ #
    def process_numpy(self, frames: Sequence[np.ndarray]) -> List[np.ndarray]:
        if not frames:
            return []
        small_frames = [self._downscale(f) for f in frames]
        clustered_small = super().process_numpy(small_frames)
        return [
            self._postprocess(orig, clus) for orig, clus in zip(frames, clustered_small)
        ]

    def process_torch(
        self, frames: Sequence[np.ndarray], device: Optional["torch.device"]
    ) -> List[np.ndarray]:
        if not frames:
            return []
        small_frames = [self._downscale(f) for f in frames]
        clustered_small = super().process_torch(small_frames, device)
        return [
            self._postprocess(orig, clus, device=device)
            for orig, clus in zip(frames, clustered_small)
        ]

    # ------------------------------------------------------------------ #
    def _downscale(self, frame: np.ndarray) -> np.ndarray:
        small, _ = downscale_for_clustering(
            frame, self.downscale_factor, self.min_cluster_size
        )
        return small

    def _postprocess(
        self,
        original: np.ndarray,
        clustered_small: np.ndarray,
        device: Optional["torch.device"] = None,
    ) -> np.ndarray:
        h, w = original.shape[:2]
        if clustered_small.shape[:2] != (h, w):
            clustered = cv2.resize(
                clustered_small, (w, h), interpolation=cv2.INTER_LINEAR
            )
        else:
            clustered = clustered_small

        orig_f = original.astype(np.float32) / 255.0
        clus_f = clustered.astype(np.float32) / 255.0
        blended = (
            clus_f * (1.0 - self.blend_with_original)
            + orig_f * self.blend_with_original
        )
        edge_mask = self._edge_mask(original, device=device)
        enhanced = np.clip(
            blended * (1.0 - self.edge_strength) + edge_mask * self.edge_strength,
            0.0,
            1.0,
        )

        if self.use_color_pop:
            return color_pop_numpy([(enhanced * 255.0).astype(np.uint8)])[0]
        if self.use_contrast_clip:
            stretched = contrast_clip_numpy(
                enhanced, self.contrast_low, self.contrast_high
            )
            return (stretched * 255.0).astype(np.uint8)
        return (enhanced * 255.0).astype(np.uint8)

    def _edge_mask(
        self, frame: np.ndarray, device: Optional["torch.device"] = None
    ) -> np.ndarray:
        """Inverted Sobel magnitude — dark cells where edges are strong.

        When ``device`` is given the Sobel runs on GPU via the torch path of
        ``sobel_edges_gray``; we still pull back to NumPy for the final
        Gaussian blur + inversion (negligible 3×3 ops).
        """
        if device is not None:
            tensor = torch.from_numpy(frame).to(device=device)
            edges = sobel_edges_gray(tensor).detach().cpu().numpy()
        else:
            edges = np.asarray(sobel_edges_gray(frame))
        edges = cv2.GaussianBlur(edges, (3, 3), 0)
        edges = edges / (edges.max() + EPS)
        return np.repeat((1.0 - edges)[..., None], 3, axis=2)
