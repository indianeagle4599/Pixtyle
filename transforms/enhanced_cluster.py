from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from transforms.base import TransformBase
from transforms.helpers import color_pop_numpy, contrast_clip_numpy

EPS = 1e-6


class EnhancedClusterTransform(TransformBase):
    """
    Cluster colors on a reduced resolution using a blended Euclidean+angular
    distance, then project results back to the full frame and enhance edges.
    """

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
        super().__init__(
            k=int(k),
            downscale_factor=float(downscale_factor),
            min_cluster_size=int(min_cluster_size),
            max_iter=int(max_iter),
            tolerance=float(tolerance),
            euclidean_weight=float(euclidean_weight),
            angular_weight=float(angular_weight),
            edge_strength=float(edge_strength),
            blend_with_original=float(blend_with_original),
            use_color_pop=bool(use_color_pop),
            use_contrast_clip=bool(use_contrast_clip),
            contrast_low=float(contrast_low),
            contrast_high=float(contrast_high),
            **kwargs,
        )
        self.k = int(k)
        self.downscale_factor = float(downscale_factor)
        self.min_cluster_size = max(32, int(min_cluster_size))
        self.max_iter = int(max_iter)
        self.tolerance = float(tolerance)
        self.euclidean_weight = float(euclidean_weight)
        self.angular_weight = float(angular_weight)
        self.edge_strength = float(edge_strength)
        self.blend_with_original = float(np.clip(blend_with_original, 0.0, 0.5))
        self.use_color_pop = bool(use_color_pop)
        self.use_contrast_clip = bool(use_contrast_clip)
        self.contrast_low = float(contrast_low)
        self.contrast_high = float(contrast_high)

    def process_numpy(self, frames: Sequence[np.ndarray]) -> List[np.ndarray]:
        outputs: List[np.ndarray] = []
        for frame in frames:
            outputs.append(self._process_frame(frame))
        return outputs

    def process_torch(
        self, frames: Sequence[np.ndarray], device: Optional["torch.device"]
    ) -> List[np.ndarray]:
        # Torch path defers to numpy implementation to avoid host/device churn.
        return self.process_numpy(frames)

    # ------------------------------------------------------------------ #
    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        original = frame.astype(np.float32) / 255.0
        small, scale = self._downscale_for_clustering(original)
        flat = small.reshape(-1, 3)

        centroids, labels = self._run_kmeans(flat)
        clustered_small = centroids[labels].reshape(small.shape)
        clustered_full = cv2.resize(
            clustered_small, (original.shape[1], original.shape[0]), interpolation=cv2.INTER_LINEAR
        )

        blended = (
            clustered_full * (1.0 - self.blend_with_original)
            + original * self.blend_with_original
        )
        edge_mask = self._edge_mask(original)
        enhanced = np.clip(
            blended * (1.0 - self.edge_strength) + edge_mask * self.edge_strength,
            0.0,
            1.0,
        )

        if self.use_color_pop:
            out = color_pop_numpy([(enhanced * 255.0).astype(np.uint8)])[0]
        elif self.use_contrast_clip:
            arr = contrast_clip_numpy(
                enhanced[None, ...], self.contrast_low, self.contrast_high
            )[0]
            out = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            out = (np.clip(enhanced, 0.0, 1.0) * 255.0).astype(np.uint8)
        return out

    # ------------------------------------------------------------------ #
    def _downscale_for_clustering(
        self, frame: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        h, w = frame.shape[:2]
        min_dim = min(h, w)
        target_scale = min(1.0, max(self.downscale_factor, self.min_cluster_size / max(min_dim, 1)))
        if target_scale >= 0.999:
            return frame, 1.0
        new_h = max(8, int(h * target_scale))
        new_w = max(8, int(w * target_scale))
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return resized, target_scale

    def _run_kmeans(self, pixels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        k = min(self.k, pixels.shape[0])
        centroids = self._init_centroids(pixels, k)
        for _ in range(self.max_iter):
            distances = self._blended_distance(pixels, centroids)
            labels = np.argmin(distances, axis=1)
            new_centroids = self._recompute_centroids(pixels, labels, k)
            shift = np.max(np.linalg.norm(new_centroids - centroids, axis=1))
            centroids = new_centroids
            if shift < self.tolerance:
                break
        centroids, labels = self._ensure_cluster_population(pixels, centroids, labels)
        return centroids, labels

    def _init_centroids(self, pixels: np.ndarray, k: int) -> np.ndarray:
        rng = np.random.default_rng()
        centroids = np.empty((k, pixels.shape[1]), dtype=np.float32)
        idx = rng.integers(0, pixels.shape[0])
        centroids[0] = pixels[idx]
        distances = np.full(pixels.shape[0], np.inf, dtype=np.float32)
        for i in range(1, k):
            dist = np.sum((pixels - centroids[i - 1]) ** 2, axis=1)
            distances = np.minimum(distances, dist)
            probs = distances / (distances.sum() + EPS)
            next_idx = rng.choice(pixels.shape[0], p=probs)
            centroids[i] = pixels[next_idx]
        return centroids

    def _blended_distance(self, pixels: np.ndarray, centroids: np.ndarray) -> np.ndarray:
        diff = pixels[:, None, :] - centroids[None, :, :]
        euclid = np.sum(diff * diff, axis=2)

        p_norm = pixels / (np.linalg.norm(pixels, axis=1, keepdims=True) + EPS)
        c_norm = centroids / (np.linalg.norm(centroids, axis=1, keepdims=True) + EPS)
        cosine = np.clip(p_norm @ c_norm.T, -1.0, 1.0)
        angular = np.arccos(cosine)

        return self.euclidean_weight * euclid + self.angular_weight * angular

    def _recompute_centroids(
        self, pixels: np.ndarray, labels: np.ndarray, k: int
    ) -> np.ndarray:
        centroids = np.zeros((k, pixels.shape[1]), dtype=np.float32)
        for idx in range(k):
            members = pixels[labels == idx]
            if members.size == 0:
                centroids[idx] = pixels[np.random.randint(0, pixels.shape[0])]
            else:
                centroids[idx] = members.mean(axis=0)
        return centroids

    def _edge_mask(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor((frame * 255.0).astype(np.uint8), cv2.COLOR_BGR2GRAY)
        gray = gray.astype(np.float32) / 255.0
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        mag = cv2.GaussianBlur(mag, (3, 3), 0)
        norm = mag / (mag.max() + EPS)
        edges = 1.0 - norm
        return np.repeat(edges[..., None], 3, axis=2)

    def _ensure_cluster_population(
        self,
        pixels: np.ndarray,
        centroids: np.ndarray,
        labels: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Guarantee that exactly k clusters are represented by moving samples from large groups."""
        k = centroids.shape[0]
        counts = np.bincount(labels, minlength=k).astype(int)
        for missing in np.where(counts == 0)[0]:
            largest = int(np.argmax(counts))
            if counts[largest] <= 1:
                centroids[missing] = centroids[largest]
                counts[missing] = 1
                continue
            large_idx = np.where(labels == largest)[0]
            large_pixels = pixels[large_idx]
            diffs = large_pixels - centroids[largest]
            dist = np.sum(diffs * diffs, axis=1)
            move_idx = large_idx[int(np.argmax(dist))]
            labels[move_idx] = missing
            centroids[missing] = pixels[move_idx]
            counts[missing] = 1
            counts[largest] -= 1
        return centroids, labels
