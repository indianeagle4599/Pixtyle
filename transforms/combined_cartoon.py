from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

from transforms.base import TransformBase
from transforms.edge_pop import EdgePopTransform
from transforms.fourier_animate import FourierAnimateTransform
from transforms.helpers import (
    color_pop_numpy,
    color_pop_torch,
    contrast_clip_numpy,
    contrast_clip_torch,
)
from transforms.clustering_kmeans import KMeansClusteringTransform


class CombinedCartoonTransform(TransformBase):
    """
    Combined cartoon pipeline that:
        - Uses KMeans to create flat color regions
        - Uses EdgePop to add stylized edges
        - (Optionally) Uses Fourier ONLY as an AUXILIARY extractor
          → NOT as a destructive precursor step
        - Applies optional color pop or contrast clip

    IMPORTANT:
        Fourier no longer modifies the frame directly.
        It is used ONLY to extract detail maps (highfreq masks)
        if explicitly enabled via use_fourier=True.

        Main cartoon look is KMeans (color) + EdgePop (lines).
    """

    def __init__(
        self,
        use_fourier: bool = False,
        use_kmeans: bool = True,
        use_edge_pop: bool = True,
        use_color_pop: bool = True,
        use_contrast_clip: bool = False,
        fourier_params: Optional[Dict] = None,
        kmeans_params: Optional[Dict] = None,
        edge_pop_params: Optional[Dict] = None,
        contrast_low: float = 2.0,
        contrast_high: float = 98.0,
        edge_alpha: float = 0.35,
        fade_to_original: float = 0.1,
        edge_mask_ema: float = 0.25,
        **kwargs,
    ) -> None:

        super().__init__(
            use_fourier=use_fourier,
            use_kmeans=use_kmeans,
            use_edge_pop=use_edge_pop,
            use_color_pop=use_color_pop,
            use_contrast_clip=use_contrast_clip,
            contrast_low=contrast_low,
            contrast_high=contrast_high,
            fourier_params=fourier_params or {},
            kmeans_params=kmeans_params or {},
            edge_pop_params=edge_pop_params or {},
            edge_alpha=edge_alpha,
            fade_to_original=fade_to_original,
            edge_mask_ema=edge_mask_ema,
            **kwargs,
        )

        self.use_fourier = use_fourier
        self.use_kmeans = use_kmeans
        self.use_edge_pop = use_edge_pop
        self.use_color_pop = use_color_pop
        self.use_contrast_clip = use_contrast_clip
        self.contrast_low = contrast_low
        self.contrast_high = contrast_high
        self.edge_alpha = float(np.clip(edge_alpha, 0.0, 1.0))
        self.fade_to_original = float(np.clip(fade_to_original, 0.0, 0.5))
        self.edge_mask_ema = float(np.clip(edge_mask_ema, 0.0, 1.0))
        self._edge_mask_cache: Optional[np.ndarray] = None

        # Components (Fourier is now extract-only)
        self.fourier = (
            FourierAnimateTransform(extract_only=True, **(fourier_params or {}))
            if use_fourier
            else None
        )
        self.kmeans = (
            KMeansClusteringTransform(**(kmeans_params or {}))
            if use_kmeans
            else None
        )
        self.edge_pop = (
            EdgePopTransform(**(edge_pop_params or {}))
            if use_edge_pop
            else None
        )

    # ------------------------------------------------------------------ #
    def process_numpy(self, frames: Sequence[np.ndarray]) -> List[np.ndarray]:
        if not frames:
            return []

        originals = list(frames)
        fourier_maps = (
            self.fourier.extract_features_numpy(originals)
            if self.use_fourier and self.fourier
            else [None] * len(originals)
        )
        edge_masks = self._generate_edge_masks_numpy(originals, fourier_maps)
        clustered = (
            self.kmeans.process_numpy(originals)
            if self.use_kmeans and self.kmeans
            else originals
        )
        blended = self._apply_post_pipeline_numpy(clustered, edge_masks, originals)
        outputs = self._finalize_numpy(blended, originals)
        return outputs

    # ------------------------------------------------------------------ #
    def process_torch(
        self, frames: Sequence[np.ndarray], device: Optional["torch.device"]
    ) -> List[np.ndarray]:
        if not frames:
            return []

        originals = list(frames)
        fourier_maps = (
            self.fourier.extract_features_torch(originals, device)
            if self.use_fourier and self.fourier
            else [None] * len(originals)
        )
        edge_masks = self._generate_edge_masks_numpy(originals, fourier_maps)
        clustered = (
            self.kmeans.process_torch(originals, device)
            if self.use_kmeans and self.kmeans
            else originals
        )
        blended = self._apply_post_pipeline_numpy(clustered, edge_masks, originals)
        outputs = self._finalize_torch(blended, device, originals)
        return outputs

    # ------------------------------------------------------------------ #
    def _generate_edge_masks_numpy(
        self,
        frames: Sequence[np.ndarray],
        fourier_maps: Sequence[Optional[np.ndarray]],
    ) -> List[np.ndarray]:
        if self.use_edge_pop and self.edge_pop:
            return self.edge_pop.generate_edge_mask_numpy(
                frames, auxiliary=fourier_maps
            )
        return [np.ones_like(frame, dtype=np.float32) for frame in frames]

    def _apply_post_pipeline_numpy(
        self,
        clustered: Sequence[np.ndarray],
        edge_masks: Sequence[np.ndarray],
        originals: Sequence[np.ndarray],
    ) -> List[np.ndarray]:
        results: List[np.ndarray] = []
        for cluster, edge_mask, original in zip(clustered, edge_masks, originals):
            smoothed_mask = self._apply_edge_mask_ema(edge_mask)
            restored = self._restore_luminance(original, cluster)
            blended = self._blend_edges_numpy(restored, smoothed_mask)
            results.append(blended)
        return results

    def _restore_luminance(
        self, original: np.ndarray, clustered: np.ndarray
    ) -> np.ndarray:
        orig_yuv = cv2.cvtColor(original, cv2.COLOR_BGR2YUV)
        clus_yuv = cv2.cvtColor(clustered, cv2.COLOR_BGR2YUV)
        clus_yuv[..., 0] = 0.6 * clus_yuv[..., 0] + 0.4 * orig_yuv[..., 0]
        return cv2.cvtColor(clus_yuv, cv2.COLOR_YUV2BGR)

    def _apply_edge_mask_ema(self, mask: np.ndarray) -> np.ndarray:
        if self.edge_mask_ema <= 0.0:
            return mask.astype(np.float32)
        if self._edge_mask_cache is None:
            self._edge_mask_cache = mask.astype(np.float32)
            return self._edge_mask_cache
        smoothed = (
            (1.0 - self.edge_mask_ema) * self._edge_mask_cache
            + self.edge_mask_ema * mask
        )
        self._edge_mask_cache = smoothed
        return smoothed

    def _blend_edges_numpy(
        self, frame: np.ndarray, edge_mask: np.ndarray
    ) -> np.ndarray:
        frame_f = frame.astype(np.float32) / 255.0
        mask = edge_mask.astype(np.float32)
        if mask.ndim == 2:
            mask = mask[..., None]
        if mask.shape[2] == 1:
            mask = np.repeat(mask, 3, axis=2)
        if mask.shape != frame_f.shape:
            mask = cv2.resize(mask, (frame_f.shape[1], frame_f.shape[0]))
        blended = frame_f * (1.0 - self.edge_alpha) + mask * self.edge_alpha
        return (np.clip(blended, 0.0, 1.0) * 255.0).astype(np.uint8)

    def _finalize_numpy(
        self,
        frames: List[np.ndarray],
        originals: Sequence[np.ndarray],
    ) -> List[np.ndarray]:
        processed = frames
        if self.use_color_pop:
            processed = color_pop_numpy(processed)
        elif self.use_contrast_clip:
            arr = np.stack(processed).astype(np.float32) / 255.0
            arr = contrast_clip_numpy(arr, self.contrast_low, self.contrast_high)
            processed = list((arr * 255.0).astype(np.uint8))
        processed = self._apply_fade(processed, originals)
        return processed

    def _finalize_torch(
        self,
        frames: List[np.ndarray],
        device: Optional["torch.device"],
        originals: Sequence[np.ndarray],
    ) -> List[np.ndarray]:
        processed = frames
        if self.use_color_pop:
            processed = color_pop_torch(processed, device)
        elif self.use_contrast_clip:
            if torch is None:
                processed = self._finalize_numpy(processed, originals)
                return processed
            tensor = (
                torch.from_numpy(np.stack(processed))
                .permute(0, 3, 1, 2)
                .float()
                / 255.0
            )
            tensor = tensor.to(device=device) if device else tensor
            tensor = contrast_clip_torch(
                tensor, self.contrast_low, self.contrast_high
            )
            arr = (tensor.clamp(0.0, 1.0) * 255.0).byte().permute(0, 2, 3, 1)
            processed = [arr[i].cpu().numpy() for i in range(arr.shape[0])]
        processed = self._apply_fade(processed, originals)
        return processed

    def _apply_fade(
        self, frames: Sequence[np.ndarray], originals: Sequence[np.ndarray]
    ) -> List[np.ndarray]:
        if self.fade_to_original <= 0.0:
            return list(frames)
        fade = self.fade_to_original
        blended: List[np.ndarray] = []
        for frame, original in zip(frames, originals):
            f = frame.astype(np.float32) / 255.0
            o = original.astype(np.float32) / 255.0
            mix = f * (1.0 - fade) + o * fade
            blended.append((np.clip(mix, 0.0, 1.0) * 255.0).astype(np.uint8))
        return blended

    # ------------------------------------------------------------------ #
    def reset_state(self) -> None:
        for component in (self.fourier, self.kmeans, self.edge_pop):
            reset_fn = getattr(component, "reset_state", None)
            if callable(reset_fn):
                reset_fn()
        self._edge_mask_cache = None

    def handle_scene_change(self, prev_frame, curr_frame, detector) -> bool:
        change = False
        for component in (self.fourier, self.kmeans, self.edge_pop):
            handler = getattr(component, "handle_scene_change", None)
            if callable(handler) and handler(prev_frame, curr_frame, detector):
                change = True
        if change:
            self._edge_mask_cache = None
        return change


__all__ = ["CombinedCartoonTransform"]
