from typing import List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - torch optional
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

from transforms.base import TransformBase
from utils.temporal_core import SceneChangeDetector, reset_if_scene_change
from utils.tensor_utils import detect_torch_device, to_float_torch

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
        for frame in frames:
            safe_frame = self._ensure_three_channels_numpy(frame)
            pixels, shp, color_dims = self._prepare_numpy_pixels(
                safe_frame, spatial_weight, color_weight
            )
            prev = self._validate_previous_numpy(self.prev_centroids_numpy, pixels)

            centroids, labels = self._run_kmeans_numpy(pixels, prev)
            centroids = self._apply_temporal_smoothing_numpy(prev, centroids)
            segmented = self._reconstruct_frame_numpy(
                labels, centroids, shp, color_dims, color_weight
            )
            if self.preserve_luminance:
                segmented = self._restore_luminance_numpy(safe_frame, segmented)

            outputs.append(segmented)
            self.prev_centroids_numpy = centroids

        return outputs

    def _prepare_numpy_pixels(
        self, frame: np.ndarray, spatial_weight: float, color_weight: float
    ) -> Tuple[np.ndarray, Tuple[int, int, int], int]:
        h, w, c = frame.shape
        normalized = frame.astype(np.float32) / 255.0
        color = normalized.reshape(-1, c) * (color_weight if color_weight != 0 else 1.0)
        if spatial_weight > 0.0:
            yy, xx = np.meshgrid(
                np.linspace(0.0, 1.0, h, dtype=np.float32),
                np.linspace(0.0, 1.0, w, dtype=np.float32),
                indexing="ij",
            )
            coords = np.stack([yy, xx], axis=-1).reshape(-1, 2)
            pixels = np.concatenate(
                [color, coords * spatial_weight], axis=1
            )
        else:
            pixels = color
        return pixels, (h, w, c), c

    def _run_kmeans_numpy(
        self, pixels: np.ndarray, prev_centroids: Optional[np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        k = int(self.params.get("k", 4))
        metric = self.params.get("metric", "euclidean")
        max_iter = int(self.params.get("max_iter", 20))
        tolerance = float(self.params.get("tolerance", 1e-4))
        init = self.params.get("init", "kmeans++")

        if prev_centroids is not None:
            centroids = prev_centroids.copy()
        else:
            centroids = self._init_centroids_numpy(pixels, k, init)

        for _ in range(max_iter):
            distances = self._compute_distance_numpy(pixels, centroids, metric)
            labels = np.argmin(distances, axis=1)
            new_centroids = self._recompute_centroids_numpy(pixels, labels, centroids)
            shift = np.max(np.linalg.norm(new_centroids - centroids, axis=1))
            centroids = new_centroids
            if shift < tolerance:
                break
        centroids, labels = self._ensure_population_numpy(pixels, centroids, labels)
        return centroids, labels

    def _recompute_centroids_numpy(
        self, pixels: np.ndarray, labels: np.ndarray, centroids: np.ndarray
    ) -> np.ndarray:
        k = centroids.shape[0]
        c = centroids.shape[1]
        new_centroids = np.zeros((k, c), dtype=np.float32)

        for idx in range(k):
            members = pixels[labels == idx]
            if members.size == 0:
                rand_idx = self._rng.integers(0, pixels.shape[0])
                new_centroids[idx] = pixels[rand_idx]
            else:
                new_centroids[idx] = members.mean(axis=0)

        return np.clip(new_centroids, 0.0, 1.0)

    def _init_centroids_numpy(
        self, pixels: np.ndarray, k: int, init: str
    ) -> np.ndarray:
        n_samples, c = pixels.shape
        replace = n_samples < k
        if init == "random":
            indices = self._rng.choice(n_samples, size=k, replace=replace)
            return pixels[indices].copy()

        centroids = np.empty((k, c), dtype=np.float32)
        first = self._rng.integers(0, n_samples)
        centroids[0] = pixels[first]

        closest = np.full(n_samples, np.inf, dtype=np.float32)
        for idx in range(1, k):
            diff = pixels[:, None, :] - centroids[:idx][None, :, :]
            dist_sq = np.sum(diff * diff, axis=2)
            closest = np.minimum(closest, dist_sq.min(axis=1))
            probs = closest / (closest.sum() + EPSILON)
            next_idx = self._rng.choice(n_samples, p=probs)
            centroids[idx] = pixels[next_idx]

        return centroids

    def _compute_distance_numpy(
        self, pixels: np.ndarray, centroids: np.ndarray, metric: str
    ) -> np.ndarray:
        metric = metric.lower()
        diff = pixels[:, None, :] - centroids[None, :, :]

        if metric == "euclidean":
            return np.sqrt(np.sum(diff * diff, axis=2))
        if metric == "manhattan":
            return np.sum(np.abs(diff), axis=2)
        if metric == "rmsd":
            return np.sqrt(np.mean(diff * diff, axis=2))
        if metric == "mad":
            return np.mean(np.abs(diff), axis=2)

        dot = pixels @ centroids.T
        norm_pixels = np.linalg.norm(pixels, axis=1, keepdims=True) + EPSILON
        norm_centroids = np.linalg.norm(centroids, axis=1, keepdims=True).T + EPSILON
        cosine = dot / (norm_pixels * norm_centroids)
        cosine = np.clip(cosine, -1.0, 1.0)

        if metric == "cosine":
            return 1.0 - cosine
        if metric == "angular":
            return np.arccos(cosine)

        raise ValueError(f"Unsupported distance metric: '{metric}'")

    def _apply_temporal_smoothing_numpy(
        self, prev: Optional[np.ndarray], centroids: np.ndarray
    ) -> np.ndarray:
        if (
            prev is None
            or not self.params.get("temporal_smoothing", True)
            or prev.shape != centroids.shape
        ):
            return centroids
        alpha = float(self.params.get("smoothing_alpha", 0.2))
        blended = (1.0 - alpha) * prev + alpha * centroids
        return np.clip(blended, 0.0, 1.0)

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
        if not TORCH_AVAILABLE:
            raise RuntimeError("Torch is required for torch backend processing.")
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
        batch = to_float_torch(safe_frames, runtime_device)

        outputs: List[np.ndarray] = []
        prev = self.prev_centroids_torch
        for tensor, original_frame in zip(batch, safe_frames):
            c, h, w = tensor.shape
            pixels = tensor.permute(1, 2, 0).reshape(-1, c).contiguous()
            color_dims = c
            if spatial_weight > 0.0:
                ys = torch.linspace(0.0, 1.0, h, device=tensor.device)
                xs = torch.linspace(0.0, 1.0, w, device=tensor.device)
                grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
                coords = torch.stack([grid_y, grid_x], dim=-1).reshape(-1, 2)
                coords = coords * spatial_weight
                pixels = torch.cat([pixels * color_weight, coords], dim=1)
            else:
                pixels = pixels * color_weight
            prev_valid = self._validate_previous_torch(prev, pixels)

            centroids, labels = self._run_kmeans_torch(
                pixels, prev_valid, runtime_device
            )
            centroids = self._apply_temporal_smoothing_torch(prev_valid, centroids)
            segmented = self._reconstruct_frame_torch(
                labels, centroids, h, w, color_dims, color_weight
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

        if prev_centroids is not None:
            centroids = prev_centroids.clone()
        else:
            centroids = self._init_centroids_torch(pixels, k, init, device)

        for _ in range(max_iter):
            distances = self._compute_distance_torch(pixels, centroids, metric)
            labels = torch.argmin(distances, dim=1)
            new_centroids = self._recompute_centroids_torch(pixels, labels, k, device)
            shift = torch.max(torch.norm(new_centroids - centroids, dim=1))
            centroids = new_centroids
            if shift.item() < tolerance:
                break
        centroids, labels = self._ensure_population_torch(pixels, centroids, labels, device)
        return centroids, labels

    def _init_centroids_torch(
        self,
        pixels: "torch.Tensor",
        k: int,
        init: str,
        device: "torch.device",
    ) -> "torch.Tensor":
        n_samples, c = pixels.shape
        if init == "random" or n_samples == 0:
            idx = torch.randint(
                0, max(1, n_samples), (k,), device=device, dtype=torch.long
            )
            return pixels[idx % max(1, n_samples)].clone()

        centroids = torch.empty((k, c), device=device, dtype=pixels.dtype)
        first = torch.randint(0, n_samples, (1,), device=device)
        centroids[0] = pixels[first]
        closest = torch.full((n_samples,), float("inf"), device=device, dtype=pixels.dtype)

        for idx in range(1, k):
            diff = pixels.unsqueeze(1) - centroids[:idx].unsqueeze(0)
            dist_sq = torch.sum(diff * diff, dim=2)
            closest = torch.minimum(closest, dist_sq.min(dim=1).values)
            total = torch.sum(closest)
            if total.item() <= 0:
                rand_idx = torch.randint(0, n_samples, (1,), device=device)
                centroids[idx] = pixels[rand_idx]
                continue
            probs = closest / total
            next_idx = torch.multinomial(probs, 1)
            centroids[idx] = pixels[next_idx]

        return centroids

    def _recompute_centroids_torch(
        self,
        pixels: "torch.Tensor",
        labels: "torch.Tensor",
        k: int,
        device: "torch.device",
    ) -> "torch.Tensor":
        c = pixels.shape[1]
        sums = torch.zeros((k, c), device=device, dtype=pixels.dtype)
        sums = sums.index_add(0, labels, pixels)
        counts = torch.bincount(labels, minlength=k).to(pixels.dtype).unsqueeze(1)
        zero_mask = counts.squeeze(1) == 0
        counts = counts.clamp_min(1.0)
        centroids = sums / counts

        if zero_mask.any():
            rand_idx = torch.randint(
                0, pixels.shape[0], (int(zero_mask.sum().item()),), device=device
            )
            centroids[zero_mask] = pixels[rand_idx]

        return torch.clamp(centroids, 0.0, 1.0)

    def _compute_distance_torch(
        self,
        pixels: "torch.Tensor",
        centroids: "torch.Tensor",
        metric: str,
    ) -> "torch.Tensor":
        metric = metric.lower()
        diff = pixels.unsqueeze(1) - centroids.unsqueeze(0)

        if metric == "euclidean":
            return torch.sqrt(torch.sum(diff * diff, dim=2) + EPSILON)
        if metric == "manhattan":
            return torch.sum(diff.abs(), dim=2)
        if metric == "rmsd":
            return torch.sqrt(torch.mean(diff * diff, dim=2) + EPSILON)
        if metric == "mad":
            return torch.mean(diff.abs(), dim=2)

        dot = pixels @ centroids.t()
        norm_pixels = torch.norm(pixels, dim=1, keepdim=True) + EPSILON
        norm_centroids = torch.norm(centroids, dim=1, keepdim=True).t() + EPSILON
        cosine = torch.clamp(dot / (norm_pixels * norm_centroids), -1.0, 1.0)

        if metric == "cosine":
            return 1.0 - cosine
        if metric == "angular":
            return torch.acos(cosine)

        raise ValueError(f"Unsupported distance metric: '{metric}'")

    def _apply_temporal_smoothing_torch(
        self,
        prev: Optional["torch.Tensor"],
        centroids: "torch.Tensor",
    ) -> "torch.Tensor":
        if (
            prev is None
            or not self.params.get("temporal_smoothing", True)
            or prev.shape != centroids.shape
        ):
            return centroids
        alpha = float(self.params.get("smoothing_alpha", 0.2))
        blended = (1.0 - alpha) * prev + alpha * centroids
        return torch.clamp(blended, 0.0, 1.0)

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

    def _ensure_population_numpy(
        self,
        pixels: np.ndarray,
        centroids: np.ndarray,
        labels: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        k = centroids.shape[0]
        counts = np.bincount(labels, minlength=k)
        for missing in np.where(counts == 0)[0]:
            largest = int(np.argmax(counts))
            if counts[largest] <= 1:
                centroids[missing] = centroids[largest]
                counts[missing] = 1
                continue
            large_idx = np.where(labels == largest)[0]
            group = pixels[large_idx]
            dist = np.sum((group - centroids[largest]) ** 2, axis=1)
            move_idx = large_idx[int(np.argmax(dist))]
            labels[move_idx] = missing
            centroids[missing] = pixels[move_idx]
            counts[missing] = 1
            counts[largest] -= 1
        return centroids, labels

    def _ensure_population_torch(
        self,
        pixels: "torch.Tensor",
        centroids: "torch.Tensor",
        labels: "torch.Tensor",
        device: "torch.device",
    ) -> Tuple["torch.Tensor", "torch.Tensor"]:
        k = centroids.shape[0]
        counts = torch.bincount(labels, minlength=k).clone()
        for missing in torch.where(counts == 0)[0]:
            largest = int(torch.argmax(counts).item())
            missing_idx = int(missing.item())
            if counts[largest] <= 1:
                centroids[missing_idx] = centroids[largest]
                counts[missing_idx] = 1
                continue
            large_indices = torch.nonzero(labels == largest, as_tuple=False).squeeze(1)
            large_pixels = pixels[large_indices]
            diffs = large_pixels - centroids[largest]
            dists = torch.sum(diffs * diffs, dim=1)
            move_rel = int(torch.argmax(dists).item())
            move_idx = int(large_indices[move_rel].item())
            labels[move_idx] = missing_idx
            centroids[missing_idx] = pixels[move_idx]
            counts[missing_idx] = 1
            counts[largest] -= 1
        return centroids, labels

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

    # ------------------------------------------------------------------ #
    #                          Shared Helpers                           #
    # ------------------------------------------------------------------ #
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
