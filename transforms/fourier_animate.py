from typing import List, Optional, Sequence

import cv2
import numpy as np

import torch

from transforms.base import TransformBase
from transforms.helpers import (
    bandstop_mask_numpy,
    bandstop_mask_torch,
    freq_radius_numpy,
    freq_radius_torch,
)
from utils.color_utils import (
    bgr_to_yuv_torch,
    color_pop_numpy,
    color_pop_torch,
    contrast_clip_numpy,
    contrast_clip_torch,
    posterize_numpy,
    posterize_torch,
    yuv_to_bgr_torch,
)
from utils.tensor_utils import (
    detect_torch_device,
    to_float_numpy,
    to_float_torch,
    to_uint8_numpy,
    to_uint8_torch,
)

STYLE_PRESETS = {
    "anime_soft": {
        "low_perc": 15.0,
        "high_perc": 65.0,
        "posterize_levels": 6,
        "edge_boost": 1.4,
        "use_color_pop": True,
        "use_contrast_clip": False,
        "contrast_low": 2.0,
        "contrast_high": 98.0,
    },
    "anime_bold": {
        "low_perc": 10.0,
        "high_perc": 60.0,
        "posterize_levels": 4,
        "edge_boost": 1.8,
        "use_color_pop": True,
        "use_contrast_clip": False,
        "contrast_low": 2.0,
        "contrast_high": 98.0,
    },
    "cartoon": {
        "low_perc": 15.0,
        "high_perc": 70.0,
        "posterize_levels": 6,
        "edge_boost": 1.3,
        "use_color_pop": False,
        "use_contrast_clip": True,
        "contrast_low": 5.0,
        "contrast_high": 95.0,
    },
    "watercolor": {
        "low_perc": 25.0,
        "high_perc": 70.0,
        "posterize_levels": 0,
        "edge_boost": 1.0,
        "use_color_pop": False,
        "use_contrast_clip": True,
        "contrast_low": 10.0,
        "contrast_high": 90.0,
    },
    "graphic_novel": {
        "low_perc": 8.0,
        "high_perc": 50.0,
        "posterize_levels": 3,
        "edge_boost": 2.2,
        "use_color_pop": True,
        "use_contrast_clip": False,
        "contrast_low": 2.0,
        "contrast_high": 98.0,
    },
}

DEFAULT_STYLE = "anime_soft"


def _stabilize_ifft_luma_numpy(rec: np.ndarray, ref_luma_01: np.ndarray) -> np.ndarray:
    """Map band-limited IFFT output into a sensible [0,1] range before posterize.

    Masking the spectrum (especially ``edge_boost > 1``) does **not** preserve
    per-pixel bounds: the inverse transform is real-valued but can swing well
    outside [0,1]. Hard-clipping alone crushes luminance while original chroma
    is re-applied → extreme, posterized colours. We match mean/std of the
    input luma then clip; if variance collapses, fall back to min–max stretch.
    """
    r = rec.astype(np.float32)
    ref = ref_luma_01.astype(np.float32)
    m0, s0 = float(ref.mean()), float(ref.std() + 1e-8)
    m1, s1 = float(r.mean()), float(r.std() + 1e-8)
    if s1 < 1e-6:
        lo, hi = float(r.min()), float(r.max())
        out = (r - lo) / (hi - lo + 1e-12)
    else:
        out = (r - m1) / s1 * s0 + m0
    return np.clip(out, 0.0, 1.0)


def _stabilize_ifft_luma_torch(
    rec: "torch.Tensor", ref_luma_01: "torch.Tensor"
) -> "torch.Tensor":
    r = rec.float()
    ref = ref_luma_01.float()
    m0, s0 = ref.mean(), ref.std() + 1e-8
    m1, s1 = r.mean(), r.std() + 1e-8
    if s1.item() < 1e-6:
        lo, hi = r.min(), r.max()
        out = (r - lo) / (hi - lo + 1e-12)
    else:
        out = (r - m1) / s1 * s0 + m0
    return torch.clamp(out, 0.0, 1.0)


class FourierAnimateTransform(TransformBase):
    """Cartoon-like Fourier filter implemented as a transform."""

    def __init__(self, style: str = DEFAULT_STYLE, **kwargs) -> None:
        if style not in STYLE_PRESETS:
            raise KeyError(f"Unknown style preset: '{style}'")
        params = {**STYLE_PRESETS[style], **kwargs}
        super().__init__(style=style, **params)
        self.style = style
        self.params = params
        self.extract_only = kwargs.get("extract_only", False)

    # ------------------------------ NumPy ------------------------------ #
    def extract_features_numpy(self, frames):
        """
        Extract high-frequency magnitude maps from each frame.
        Does NOT alter the frame — only returns auxiliary maps.
        Useful for edge enhancement or guiding clustering.
        """
        features = []
        for f in frames:
            f32 = f.astype(np.float32) / 255.0

            # Luminance channel for stable frequency read
            y = 0.299 * f32[..., 2] + 0.587 * f32[..., 1] + 0.114 * f32[..., 0]

            F = np.fft.fftshift(np.fft.fft2(y, norm="ortho"))
            mag = np.abs(F)

            # Normalize magnitude
            mag = mag / (mag.max() + 1e-12)

            # Optional smoothing
            mag = cv2.GaussianBlur(mag, (5, 5), 0)

            features.append(mag.astype(np.float32))
        return features

    def process_numpy(self, frames: Sequence[np.ndarray]) -> List[np.ndarray]:
        """Apply the Fourier-based stylization using the NumPy backend."""
        if not frames:
            return []
        if self.extract_only:
            return list(frames)

        H, W = frames[0].shape[:2]
        radius = freq_radius_numpy(H, W)
        processed = [self._process_single_numpy(frame, radius) for frame in frames]
        return self._post_process_numpy(processed)

    def _process_single_numpy(
        self, frame: np.ndarray, radius: np.ndarray
    ) -> np.ndarray:
        p = self.params
        mask = bandstop_mask_numpy(
            radius,
            p.get("low_perc", 15.0),
            p.get("high_perc", 65.0),
            edge_boost=p.get("edge_boost", 1.4),
            softness=p.get("softness", 0.0),
        )
        posterize_levels = int(p.get("posterize_levels", 6))

        if frame.ndim == 2 or (frame.ndim == 3 and frame.shape[2] == 1):
            y = frame.astype(np.float32) / 255.0
            Fy = np.fft.fftshift(np.fft.fft2(y, norm="ortho"))
            Fy *= mask
            rec = np.fft.ifft2(np.fft.ifftshift(Fy), norm="ortho").real
            rec = _stabilize_ifft_luma_numpy(rec, y)
            rec = posterize_numpy(rec, posterize_levels)
            return (np.clip(rec, 0.0, 1.0) * 255.0).astype(np.uint8)

        yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
        y, u, v = cv2.split(yuv)
        y_f32 = y.astype(np.float32) / 255.0

        Fy = np.fft.fftshift(np.fft.fft2(y_f32, norm="ortho"))
        Fy *= mask
        rec_y = np.fft.ifft2(np.fft.ifftshift(Fy), norm="ortho").real
        rec_y = _stabilize_ifft_luma_numpy(rec_y, y_f32)
        rec_y = posterize_numpy(rec_y, posterize_levels)

        y_proc = (np.clip(rec_y, 0.0, 1.0) * 255.0).astype(np.uint8)
        yuv_proc = cv2.merge([y_proc, u, v])
        return cv2.cvtColor(yuv_proc, cv2.COLOR_YUV2BGR)

    def _post_process_numpy(self, frames: List[np.ndarray]) -> List[np.ndarray]:
        p = self.params
        if p.get("use_color_pop", True):
            return color_pop_numpy(frames)
        if p.get("use_contrast_clip", False):
            x = to_float_numpy(frames)
            x = contrast_clip_numpy(
                x,
                p.get("contrast_low", 2.0),
                p.get("contrast_high", 98.0),
            )
            return list(to_uint8_numpy(x))
        return frames

    # ------------------------------ Torch ------------------------------ #
    def extract_features_torch(self, frames, device):
        """
        Same idea as NumPy version but batched on GPU.
        Returns high-frequency magnitude maps.
        """
        import torch

        x = (
            torch.from_numpy(np.stack(frames)).to(device=device).float() / 255.0
        )  # (N,H,W,C)

        x = x.permute(0, 3, 1, 2)  # (N,C,H,W)

        # luminance
        R, G, B = x[:, 2], x[:, 1], x[:, 0]
        y = 0.299 * R + 0.587 * G + 0.114 * B  # (N,H,W)

        # FFT
        F = torch.fft.fftshift(torch.fft.fft2(y, norm="ortho"))
        mag = torch.abs(F)

        # normalize
        mag = mag / (mag.amax(dim=(1, 2), keepdim=True) + 1e-12)

        # smooth optional
        mag = torch.nn.functional.avg_pool2d(
            mag.unsqueeze(1), kernel_size=5, stride=1, padding=2
        ).squeeze(1)

        # return as numpy list
        return [
            mag[i].detach().cpu().numpy().astype(np.float32) for i in range(mag.size(0))
        ]

    def process_torch(
        self, frames: Sequence[np.ndarray], device: Optional["torch.device"]
    ) -> List[np.ndarray]:
        if not frames:
            return []

        if self.extract_only:
            return frames

        device = device or detect_torch_device()
        x0 = to_float_torch(frames, device)
        _, _, H, W = x0.shape
        radius = freq_radius_torch(H, W, device=device, dtype=x0.dtype)

        processed: List[np.ndarray] = []
        for i in range(x0.shape[0]):
            processed.append(self._process_single_torch(x0[i], radius))

        processed = self._post_process_torch(processed, device)
        return processed

    def _process_single_torch(
        self, frame: "torch.Tensor", radius: "torch.Tensor"
    ) -> np.ndarray:
        p = self.params
        mask = bandstop_mask_torch(
            radius,
            p.get("low_perc", 15.0),
            p.get("high_perc", 65.0),
            edge_boost=p.get("edge_boost", 1.4),
            softness=p.get("softness", 0.0),
        )
        posterize_levels = int(p.get("posterize_levels", 6))

        if frame.shape[0] != 3:
            y = frame[0]
            Fy = torch.fft.fftshift(torch.fft.fft2(y, norm="ortho"), (-2, -1))
            Fy = Fy * mask
            Fy = torch.fft.ifftshift(Fy, (-2, -1))
            rec = torch.fft.ifft2(Fy, norm="ortho").real
            rec = _stabilize_ifft_luma_torch(rec, y)
            rec = posterize_torch(rec, posterize_levels)
            rec = torch.clamp(rec, 0.0, 1.0).unsqueeze(0)
            return to_uint8_torch(rec.unsqueeze(0))[0]

        yuv = bgr_to_yuv_torch(frame)
        y = yuv[0]

        Fy = torch.fft.fftshift(torch.fft.fft2(y, norm="ortho"), (-2, -1))
        Fy = Fy * mask
        Fy = torch.fft.ifftshift(Fy, (-2, -1))
        rec_y = torch.fft.ifft2(Fy, norm="ortho").real
        rec_y = _stabilize_ifft_luma_torch(rec_y, y)
        rec_y = posterize_torch(rec_y, posterize_levels)
        rec_y = torch.clamp(rec_y, 0.0, 1.0)

        yuv_proc = torch.stack([rec_y, yuv[1], yuv[2]], dim=0)
        bgr_proc = yuv_to_bgr_torch(yuv_proc)
        bgr_proc = torch.clamp(bgr_proc, 0.0, 1.0)
        return to_uint8_torch(bgr_proc.unsqueeze(0))[0]

    def _post_process_torch(
        self, frames: List[np.ndarray], device: Optional["torch.device"]
    ) -> List[np.ndarray]:
        p = self.params
        if p.get("use_color_pop", True):
            return color_pop_torch(frames, device)
        if p.get("use_contrast_clip", False):
            x = to_float_torch(frames, device)
            x = contrast_clip_torch(
                x,
                p.get("contrast_low", 2.0),
                p.get("contrast_high", 98.0),
            )
            return [to_uint8_torch(x)[i] for i in range(x.shape[0])]
        return frames
