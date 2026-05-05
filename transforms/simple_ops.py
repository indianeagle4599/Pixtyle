from typing import List, Optional, Sequence

import cv2
import numpy as np

import torch
import torch.nn.functional as F

from transforms.base import TransformBase
from utils.color_utils import color_pop_numpy, color_pop_torch
from utils.tensor_utils import (
    detect_torch_device,
    to_float_numpy,
    to_float_torch,
    to_uint8_numpy,
    to_uint8_torch,
)


def _blur_float_numpy(x: np.ndarray, ksize: int) -> np.ndarray:
    out = np.empty_like(x)
    for i in range(x.shape[0]):
        tmp = (x[i] * 255).astype(np.uint8)
        tmp = cv2.GaussianBlur(tmp, (ksize, ksize), 0)
        out[i] = tmp.astype(np.float32) / 255.0
    return out


def _blur_float_torch(x: "torch.Tensor", ksize: int) -> "torch.Tensor":
    kernel = torch.ones((1, 1, ksize, ksize), device=x.device, dtype=x.dtype)
    kernel = kernel / (ksize * ksize)
    kernel = kernel.repeat(x.shape[1], 1, 1, 1)
    padding = ksize // 2
    return F.conv2d(x, kernel, padding=padding, groups=x.shape[1])


class InvertTransform(TransformBase):
    def process_numpy(self, frames: Sequence[np.ndarray]) -> List[np.ndarray]:
        x = to_float_numpy(frames)
        return list(to_uint8_numpy(1.0 - x))

    def process_torch(
        self, frames: Sequence[np.ndarray], device: Optional["torch.device"]
    ) -> List[np.ndarray]:
        device = device or detect_torch_device()
        x = to_float_torch(frames, device)
        out = to_uint8_torch(1.0 - x)
        return [out[i] for i in range(out.shape[0])]


class BlurTransform(TransformBase):
    def __init__(self, ksize: int = 5, **kwargs) -> None:
        super().__init__(ksize=ksize, **kwargs)
        self.ksize = ksize

    def process_numpy(self, frames: Sequence[np.ndarray]) -> List[np.ndarray]:
        x = to_float_numpy(frames)
        blurred = _blur_float_numpy(x, self.ksize)
        return list(to_uint8_numpy(blurred))

    def process_torch(
        self, frames: Sequence[np.ndarray], device: Optional["torch.device"]
    ) -> List[np.ndarray]:
        device = device or detect_torch_device()
        x = to_float_torch(frames, device)
        blurred = _blur_float_torch(x, self.ksize)
        out = to_uint8_torch(blurred)
        return [out[i] for i in range(out.shape[0])]


class ClipTransform(TransformBase):
    def __init__(self, low: float = 0.0, high: float = 1.0, **kwargs) -> None:
        super().__init__(low=low, high=high, **kwargs)
        self.low = low
        self.high = high

    def process_numpy(self, frames: Sequence[np.ndarray]) -> List[np.ndarray]:
        x = to_float_numpy(frames)
        x = np.clip(x, self.low, self.high)
        return list(to_uint8_numpy(x))

    def process_torch(
        self, frames: Sequence[np.ndarray], device: Optional["torch.device"]
    ) -> List[np.ndarray]:
        device = device or detect_torch_device()
        x = to_float_torch(frames, device)
        x = torch.clamp(x, self.low, self.high)
        out = to_uint8_torch(x)
        return [out[i] for i in range(out.shape[0])]


class SharpenTransform(TransformBase):
    def __init__(self, ksize: int = 5, amount: float = 1.0, **kwargs) -> None:
        super().__init__(ksize=ksize, amount=amount, **kwargs)
        self.ksize = ksize
        self.amount = amount

    def process_numpy(self, frames: Sequence[np.ndarray]) -> List[np.ndarray]:
        x = to_float_numpy(frames)
        blurred = _blur_float_numpy(x, self.ksize)
        sharpened = np.clip(x + self.amount * (x - blurred), 0.0, 1.0)
        return list(to_uint8_numpy(sharpened))

    def process_torch(
        self, frames: Sequence[np.ndarray], device: Optional["torch.device"]
    ) -> List[np.ndarray]:
        device = device or detect_torch_device()
        x = to_float_torch(frames, device)
        blurred = _blur_float_torch(x, self.ksize)
        sharpened = torch.clamp(x + self.amount * (x - blurred), 0.0, 1.0)
        out = to_uint8_torch(sharpened)
        return [out[i] for i in range(out.shape[0])]


class ColorPopTransform(TransformBase):
    def process_numpy(self, frames: Sequence[np.ndarray]) -> List[np.ndarray]:
        return color_pop_numpy(frames)

    def process_torch(
        self, frames: Sequence[np.ndarray], device: Optional["torch.device"]
    ) -> List[np.ndarray]:
        device = device or detect_torch_device()
        return color_pop_torch(frames, device)
