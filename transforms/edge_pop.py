from __future__ import annotations

from typing import List, Optional, Sequence

import cv2
import numpy as np
import torch

from transforms.base import TransformBase
from utils.color_utils import contrast_clip_numpy
from utils.edges_utils import canny_edges_gray, sobel_edges_gray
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
        return self._run_frames(frames, auxiliary, device=None)

    def process_torch(
        self,
        frames: Sequence[np.ndarray],
        device: Optional["torch.device"],
        auxiliary: Optional[Sequence[Optional[np.ndarray]]] = None,
    ) -> List[np.ndarray]:
        # GPU only helps the gradient/Canny step; downstream morphology +
        # blur stay on CPU via cv2. Other operators (scharr/prewitt/laplacian)
        # have no torch counterpart and silently use the cv2 path.
        return self._run_frames(frames, auxiliary, device=device)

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
            response = self._compute_edge_response(frame, op, aux, device=None)
            masks.append(self._response_to_rgb_mask(response))
        return masks

    def generate_edge_mask_torch(
        self,
        frames: Sequence[np.ndarray],
        auxiliary: Optional[Sequence[Optional[np.ndarray]]] = None,
        operator: Optional[str] = None,
    ) -> List[np.ndarray]:
        return self.generate_edge_mask_numpy(
            frames, auxiliary=auxiliary, operator=operator
        )

    # ------------------------------------------------------------------ #
    def _run_frames(
        self,
        frames: Sequence[np.ndarray],
        auxiliary: Optional[Sequence[Optional[np.ndarray]]],
        device: Optional["torch.device"],
    ) -> List[np.ndarray]:
        aux_iter = auxiliary if auxiliary is not None else [None] * len(frames)
        return [self._process_frame(f, a, device) for f, a in zip(frames, aux_iter)]

    def _process_frame(
        self,
        frame: np.ndarray,
        aux_map: Optional[np.ndarray],
        device: Optional["torch.device"],
    ) -> np.ndarray:
        frame = self._ensure_three_channels(frame)
        base = frame.astype(np.float32) / 255.0
        edge_map = self._compute_edge_response(
            frame, self.edge_operator, aux_map, device=device
        )
        softened = self._smooth_edges(edge_map)
        mask = self._threshold_edges(softened)
        stylized = self._blend_edges(base, mask)
        if self.apply_contrast:
            stylized = contrast_clip_numpy(stylized)
        return to_uint8_numpy(stylized)

    def _compute_edge_response(
        self,
        frame: np.ndarray,
        operator: str,
        aux_map: Optional[np.ndarray],
        device: Optional["torch.device"],
    ) -> np.ndarray:
        op = operator.lower()
        if op == "sobel":
            response = self._dispatch_edges(sobel_edges_gray, frame, device)
        elif op == "canny":
            response = self._dispatch_edges(canny_edges_gray, frame, device)
        elif op == "scharr":
            gray = self._gray_float(frame)
            gx = cv2.Scharr(gray, cv2.CV_32F, 1, 0)
            gy = cv2.Scharr(gray, cv2.CV_32F, 0, 1)
            response = cv2.magnitude(gx, gy)
        elif op == "prewitt":
            gray = self._gray_float(frame)
            kx = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=np.float32)
            gx = cv2.filter2D(gray, cv2.CV_32F, kx)
            gy = cv2.filter2D(gray, cv2.CV_32F, kx.T)
            response = cv2.magnitude(gx, gy)
        elif op == "laplacian":
            gray = self._gray_float(frame)
            response = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
        else:
            response = self._dispatch_edges(sobel_edges_gray, frame, device)

        if aux_map is not None:
            aux = aux_map.astype(np.float32)
            if aux.shape != response.shape:
                aux = cv2.resize(aux, (response.shape[1], response.shape[0]))
            aux = aux / (aux.max() + 1e-6)
            response = np.clip(0.7 * response + 0.3 * aux, 0.0, 1.0)

        return self._postprocess_edges(response)

    def _gray_float(self, frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 2:
            return frame.astype(np.float32) / 255.0
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    def _dispatch_edges(self, fn, frame: np.ndarray, device) -> np.ndarray:
        """Run a torch-aware edge fn on GPU when device is given, else NumPy."""
        if device is not None:
            tensor = torch.from_numpy(frame).to(device=device)
            return fn(tensor).detach().cpu().numpy()
        return np.asarray(fn(frame))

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
