from __future__ import annotations

from typing import List, Optional, Sequence

import cv2
import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from transforms.base import TransformBase
from transforms.color_core import contrast_stretch
from transforms.edges_core import (
    canny_edges_gray,
    fft_highfreq_edges,
    label_boundary_edges,
    sobel_edges_gray,
)
from utils.tensor_utils import to_uint8_numpy


class EdgePopTransform(TransformBase):
    """Stylized edge enhancement with multiple extraction strategies."""

    def __init__(
        self,
        mode: str = "ink",
        strength: float = 0.8,
        smoothness: float = 3.0,
        threshold: float = 0.2,
        glow_blur: int = 9,
        apply_contrast: bool = True,
        edge_operator: str = "sobel",
        thin_iters: int = 1,
        dilate_iters: int = 0,
        edge_blur: int = 0,
        **kwargs,
    ) -> None:
        super().__init__(
            mode=mode,
            strength=float(strength),
            smoothness=float(smoothness),
            threshold=float(threshold),
            glow_blur=int(glow_blur),
            apply_contrast=bool(apply_contrast),
            edge_operator=edge_operator,
            thin_iters=int(thin_iters),
            dilate_iters=int(dilate_iters),
            edge_blur=int(edge_blur),
            **kwargs,
        )
        self.mode = mode
        self.strength = float(strength)
        self.smoothness = float(smoothness)
        self.threshold = float(threshold)
        self.glow_blur = int(glow_blur)
        self.apply_contrast = bool(apply_contrast)
        self.edge_operator = edge_operator.lower()
        self.thin_iters = max(0, int(thin_iters))
        self.dilate_iters = max(0, int(dilate_iters))
        self.edge_blur = edge_blur if edge_blur % 2 == 1 else max(0, edge_blur - 1)

    # ------------------------------------------------------------------ #
    def process_numpy(
        self,
        frames: Sequence[np.ndarray],
        auxiliary: Optional[Sequence[Optional[np.ndarray]]] = None,
    ) -> List[np.ndarray]:
        aux_iter = auxiliary if auxiliary is not None else [None] * len(frames)
        outputs: List[np.ndarray] = []
        for frame, aux in zip(frames, aux_iter):
            outputs.append(self._process_frame(frame, aux))
        return outputs

    def process_torch(
        self,
        frames: Sequence[np.ndarray],
        device: Optional["torch.device"],
        auxiliary: Optional[Sequence[Optional[np.ndarray]]] = None,
    ) -> List[np.ndarray]:
        # Operations require OpenCV; fall back to numpy implementation.
        return self.process_numpy(frames, auxiliary=auxiliary)

    # ------------------------------------------------------------------ #
    def generate_edge_mask_numpy(
        self,
        frames: Sequence[np.ndarray],
        auxiliary: Optional[Sequence[Optional[np.ndarray]]] = None,
        operator: Optional[str] = None,
    ) -> List[np.ndarray]:
        aux_iter = auxiliary if auxiliary is not None else [None] * len(frames)
        op = (operator or self.edge_operator).lower()
        masks: List[np.ndarray] = []
        for frame, aux in zip(frames, aux_iter):
            response = self._compute_edge_response(frame, op, aux)
            edge_rgb = self._response_to_rgb_mask(response)
            masks.append(edge_rgb)
        return masks

    def generate_edge_mask_torch(
        self,
        frames: Sequence[np.ndarray],
        auxiliary: Optional[Sequence[Optional[np.ndarray]]] = None,
        operator: Optional[str] = None,
    ) -> List[np.ndarray]:
        return self.generate_edge_mask_numpy(frames, auxiliary=auxiliary, operator=operator)

    # ------------------------------------------------------------------ #
    def _process_frame(
        self, frame: np.ndarray, aux_map: Optional[np.ndarray]
    ) -> np.ndarray:
        frame = self._ensure_three_channels(frame)
        base = frame.astype(np.float32) / 255.0
        edge_map = self._extract_edges(frame, aux_map)
        softened = self._smooth_edges(edge_map)
        mask = self._threshold_edges(softened)
        stylized = self._blend_edges(base, mask)
        if self.apply_contrast:
            stylized = contrast_stretch(stylized)
        return to_uint8_numpy(stylized)

    def _extract_edges(
        self, frame: np.ndarray, aux_map: Optional[np.ndarray]
    ) -> np.ndarray:
        return self._compute_edge_response(frame, self.edge_operator, aux_map)

    def _compute_edge_response(
        self, frame: np.ndarray, operator: str, aux_map: Optional[np.ndarray]
    ) -> np.ndarray:
        if frame.ndim == 2:
            gray = frame.astype(np.float32) / 255.0
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        op = operator.lower()
        if op == "sobel":
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            response = cv2.magnitude(gx, gy)
        elif op == "scharr":
            gx = cv2.Scharr(gray, cv2.CV_32F, 1, 0)
            gy = cv2.Scharr(gray, cv2.CV_32F, 0, 1)
            response = cv2.magnitude(gx, gy)
        elif op == "prewitt":
            kernelx = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=np.float32)
            kernely = kernelx.T
            gx = cv2.filter2D(gray, cv2.CV_32F, kernelx)
            gy = cv2.filter2D(gray, cv2.CV_32F, kernely)
            response = cv2.magnitude(gx, gy)
        elif op == "laplacian":
            response = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
            response = np.abs(response)
        elif op == "canny":
            response = cv2.Canny((gray * 255).astype(np.uint8), 100, 200).astype(
                np.float32
            ) / 255.0
        else:
            response = np.asarray(sobel_edges_gray(frame))

        if aux_map is not None:
            aux = aux_map.astype(np.float32)
            if aux.shape != response.shape:
                aux = cv2.resize(aux, (response.shape[1], response.shape[0]))
            aux = aux / (aux.max() + 1e-6)
            response = np.clip(0.7 * response + 0.3 * aux, 0.0, 1.0)

        response = self._postprocess_edges(response)
        return response

    def _postprocess_edges(self, edge_map: np.ndarray) -> np.ndarray:
        edge = edge_map / (edge_map.max() + 1e-6)
        kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        if self.thin_iters > 0:
            edge = cv2.erode(edge, kernel, iterations=self.thin_iters)
        if self.dilate_iters > 0:
            edge = cv2.dilate(edge, kernel, iterations=self.dilate_iters)
        if self.edge_blur and self.edge_blur > 1:
            k = self.edge_blur if self.edge_blur % 2 == 1 else self.edge_blur + 1
            edge = cv2.GaussianBlur(edge, (k, k), 0)
        return np.clip(edge, 0.0, 1.0)

    def _response_to_rgb_mask(self, response: np.ndarray) -> np.ndarray:
        mask = 1.0 - np.clip(response, 0.0, 1.0)
        return np.repeat(mask[..., None], 3, axis=2).astype(np.float32)

    def _ensure_mask_shape(self, mask: np.ndarray, base: np.ndarray) -> np.ndarray:
        mask = mask.astype(np.float32)
        if mask.shape != base.shape[:2]:
            mask = cv2.resize(mask, (base.shape[1], base.shape[0]))
        mask = mask[..., None]
        if mask.ndim == 3 and mask.shape[2] == 1:
            mask = np.repeat(mask, 3, axis=2)
        return mask

    def _ensure_three_channels(self, frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 2:
            return np.repeat(frame[:, :, None], 3, axis=2)
        if frame.ndim == 3 and frame.shape[2] == 1:
            return np.repeat(frame, 3, axis=2)
        return frame

    def _smooth_edges(self, edge_map: np.ndarray) -> np.ndarray:
        ksize = max(1, int(self.smoothness))
        ksize = ksize + 1 if ksize % 2 == 0 else ksize
        if ksize <= 1:
            return edge_map
        return cv2.GaussianBlur(edge_map, (ksize, ksize), 0)

    def _threshold_edges(self, edge_map: np.ndarray) -> np.ndarray:
        mask = edge_map - self.threshold
        mask = mask / max(1e-6, 1.0 - self.threshold)
        return np.clip(mask, 0.0, 1.0)

    def _blend_edges(self, base: np.ndarray, mask: np.ndarray) -> np.ndarray:
        mode = self.mode.lower()
        mask_3 = self._ensure_mask_shape(mask, base)
        if mode == "glow":
            blur = self.glow_blur if self.glow_blur % 2 == 1 else self.glow_blur + 1
            if blur > 1:
                mask_3 = cv2.GaussianBlur(mask_3, (blur, blur), 0)
            glow = mask_3 * self.strength
            if base.ndim == 2:
                base = np.repeat(base[..., None], 3, axis=2)
            term = glow * (1.0 - base)
            return np.clip(base + term, 0.0, 1.0)
        darkness = 1.0 - (mask_3 * self.strength)
        if base.ndim == 2:
            base = np.repeat(base[..., None], 3, axis=2)
        return np.clip(base * darkness, 0.0, 1.0)


__all__ = ["EdgePopTransform"]
