"""Video utilities that process frames with OpenCV and save new mp4 files."""

import queue
import random
import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from tqdm import tqdm

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - torch optional
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False


DEFAULT_PREVIEW_HEIGHT = 480
EPSILON = 1e-6

# ---------------------------------------------------------
# Float-domain transform primitives (NumPy)
# ---------------------------------------------------------

def invert_f32_numpy(x: np.ndarray) -> np.ndarray:
    return 1.0 - x


def blur_f32_numpy(x: np.ndarray, ksize: int = 5) -> np.ndarray:
    # x: (N,H,W,C), OpenCV expects uint8, so convert internally
    out = np.empty_like(x)
    for i in range(x.shape[0]):
        tmp = (x[i] * 255).astype(np.uint8)
        tmp = cv2.GaussianBlur(tmp, (ksize, ksize), 0)
        out[i] = tmp.astype(np.float32) / 255.0
    return out


def clip_f32_numpy(x: np.ndarray, low=0.0, high=1.0) -> np.ndarray:
    return np.clip(x, low, high)


def sharpen_f32_numpy(x: np.ndarray) -> np.ndarray:
    # unsharp_mask: sharp = x + amount*(x - blur(x))
    blurred = blur_f32_numpy(x, ksize=5)
    amount = 1.0
    return clip_f32_numpy(x + amount * (x - blurred))

# ---------------------------------------------------------
# Float-domain transform primitives (Torch)
# ---------------------------------------------------------

def invert_f32_torch(x: "torch.Tensor") -> "torch.Tensor":
    return 1.0 - x


def blur_f32_torch(x: "torch.Tensor", ksize: int = 5) -> "torch.Tensor":
    # naive box blur for now (torch conv), no OpenCV
    N, C, H, W = x.shape
    kernel = torch.ones((1, 1, ksize, ksize), device=x.device, dtype=x.dtype)
    kernel = kernel / (ksize * ksize)

    # apply same kernel per channel
    kernel = kernel.repeat(C, 1, 1, 1)

    padding = ksize // 2
    return torch.nn.functional.conv2d(x, kernel, padding=padding, groups=C)


def clip_f32_torch(x: "torch.Tensor", low=0.0, high=1.0) -> "torch.Tensor":
    return torch.clamp(x, low, high)


def sharpen_f32_torch(x: "torch.Tensor") -> "torch.Tensor":
    blurred = blur_f32_torch(x, ksize=5)
    amount = 1.0
    return clip_f32_torch(x + amount * (x - blurred))

# ---------------------------------------------------------
# U8 wrappers (NumPy)
# ---------------------------------------------------------

def to_float_numpy(frames: Sequence[np.ndarray]) -> np.ndarray:
    return np.stack(frames).astype(np.float32) / 255.0


def to_uint8_numpy(x: np.ndarray) -> np.ndarray:
    return (clip_f32_numpy(x) * 255.0).astype(np.uint8)


def invert_numpy_u8(frames: Sequence[np.ndarray]) -> List[np.ndarray]:
    x = to_float_numpy(frames)
    return list(to_uint8_numpy(invert_f32_numpy(x)))


def blur_numpy_u8(frames: Sequence[np.ndarray], ksize: int = 5) -> List[np.ndarray]:
    x = to_float_numpy(frames)
    return list(to_uint8_numpy(blur_f32_numpy(x, ksize)))


def clip_numpy_u8(frames: Sequence[np.ndarray], low=0.0, high=1.0) -> List[np.ndarray]:
    x = to_float_numpy(frames)
    return list(to_uint8_numpy(clip_f32_numpy(x, low, high)))


def sharpen_numpy_u8(frames: Sequence[np.ndarray]) -> List[np.ndarray]:
    x = to_float_numpy(frames)
    return list(to_uint8_numpy(sharpen_f32_numpy(x)))

# ---------------------------------------------------------
# U8 wrappers (Torch)
# ---------------------------------------------------------

def to_float_torch(frames: Sequence[np.ndarray], device: "torch.device") -> "torch.Tensor":
    x = torch.from_numpy(np.stack(frames)).to(device=device).permute(0, 3, 1, 2).float()
    return x / 255.0


def to_uint8_torch(x: "torch.Tensor") -> np.ndarray:
    return (clip_f32_torch(x) * 255.0).byte().permute(0, 2, 3, 1).cpu().numpy()


def invert_torch_u8(frames: Sequence[np.ndarray], device: "torch.device") -> List[np.ndarray]:
    x = to_float_torch(frames, device)
    return [to_uint8_torch(invert_f32_torch(x))[i] for i in range(x.size(0))]


def blur_torch_u8(frames: Sequence[np.ndarray], device: "torch.device", ksize: int = 5) -> List[np.ndarray]:
    x = to_float_torch(frames, device)
    return [to_uint8_torch(blur_f32_torch(x, ksize))[i] for i in range(x.size(0))]


def clip_torch_u8(frames: Sequence[np.ndarray], device: "torch.device", low=0.0, high=1.0) -> List[np.ndarray]:
    x = to_float_torch(frames, device)
    return [to_uint8_torch(clip_f32_torch(x, low, high))[i] for i in range(x.size(0))]


def sharpen_torch_u8(frames: Sequence[np.ndarray], device: "torch.device") -> List[np.ndarray]:
    x = to_float_torch(frames, device)
    return [to_uint8_torch(sharpen_f32_torch(x))[i] for i in range(x.size(0))]

# ---------------------------------------------------------
# Contrast helpers
# ---------------------------------------------------------

def contrast_clip_f32_numpy(
    x: np.ndarray,
    low_perc: float = 2.0,
    high_perc: float = 98.0,
) -> np.ndarray:
    """
    Dynamic linear contrast stretching for float32 images.
    Works on (N,H,W,C) batched data.
    """

    low, high = np.percentile(x, (low_perc, high_perc))
    dist = max(high - low, EPSILON)
    x_norm = (x - low) / dist

    return np.clip(x_norm, 0.0, 1.0)


def contrast_clip_f32_torch(
    x: "torch.Tensor",
    low_perc: float = 2.0,
    high_perc: float = 98.0,
) -> "torch.Tensor":
    """
    Dynamic linear contrast stretching for float32 tensors.
    Works on (N,C,H,W).
    """

    flat = x.detach().flatten().float().cpu().numpy()
    low = np.percentile(flat, low_perc)
    high = np.percentile(flat, high_perc)

    dist = max(high - low, EPSILON)

    x_norm = (x - low) / dist
    return torch.clamp(x_norm, 0.0, 1.0)

# ---------------------------------------------------------
# Torch device detection
# ---------------------------------------------------------

def _detect_torch_device() -> Optional["torch.device"]:
    """Return the preferred torch device if available."""
    if not TORCH_AVAILABLE:
        return None
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

# ---------------------------------------------------------
# Fourier helpers
# ---------------------------------------------------------

def _freq_radius_numpy(h: int, w: int) -> np.ndarray:
    """
    Pixel-domain normalized radius grid in [0,1].
    Centered at the image midpoint.
    """
    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0
    y = np.arange(h, dtype=np.float32)[:, None]
    x = np.arange(w, dtype=np.float32)[None, :]
    r = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
    r /= r.max() + 1e-12
    return r.astype(np.float32)


def _freq_radius_torch(h: int, w: int, device: "torch.device", dtype=None) -> "torch.Tensor":
    """
    Pixel-domain normalized radius grid in [0,1] for Torch.
    Matches NumPy version exactly.
    """
    if dtype is None:
        dtype = torch.float32

    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0

    y = torch.arange(h, device=device, dtype=dtype).unsqueeze(1)
    x = torch.arange(w, device=device, dtype=dtype).unsqueeze(0)
    r = torch.sqrt((y - cy) ** 2 + (x - cx) ** 2)
    r = r / (r.max() + 1e-12)
    return r

# ---------------------------------------------------------
# Color-pop
# ---------------------------------------------------------

def color_pop_numpy(frames: Sequence[np.ndarray]) -> List[np.ndarray]:
    x = to_float_numpy(frames)

    sq = x * x
    sqinv = invert_f32_numpy(invert_f32_numpy(x) ** 2)
    combined = sq + sqinv

    combined = contrast_clip_f32_numpy(combined)
    return list(to_uint8_numpy(combined))


def color_pop_torch(frames: Sequence[np.ndarray], device: "torch.device") -> List[np.ndarray]:
    x = to_float_torch(frames, device)

    sq = x * x
    sqinv = invert_f32_torch(invert_f32_torch(x) ** 2)
    combined = sq + sqinv

    combined = contrast_clip_f32_torch(combined)
    out = to_uint8_torch(combined)
    return [out[i] for i in range(out.shape[0])]

# ---------------------------------------------------------
# Fourier band-stop with YUV color preservation + presets
# ---------------------------------------------------------

def fourier_animate_numpy(
    frames: Sequence[np.ndarray],
    low_perc: float = 15.0,
    high_perc: float = 65.0,
    posterize_levels: int = 6,
    edge_boost: float = 1.4,
    use_color_pop: bool = True,
    use_contrast_clip: bool = True,   # Only used if color_pop=False
    contrast_low: float = 2.0,
    contrast_high: float = 98.0,
) -> List[np.ndarray]:
    """
    Cartoon-like Fourier filter:
    - Works in YUV: only Y (luminance) is Fourier-filtered and posterized.
    - U/V (chroma) preserved to keep colors natural.
    - Optional Color Pop or Contrast Clip applied AFTER the Fourier toon step.
    """

    if not frames:
        return []

    H, W = frames[0].shape[:2]
    r = _freq_radius_numpy(H, W)
    r_flat = r.reshape(-1)

    processed: List[np.ndarray] = []

    for f in frames:
        if f.ndim == 2 or (f.ndim == 3 and f.shape[2] == 1):
            # Fallback: grayscale — just treat as single-channel
            f_gray = f.astype(np.float32) / 255.0
            low_r = np.percentile(r_flat, low_perc)
            high_r = np.percentile(r_flat, high_perc)

            band = (r >= low_r) & (r <= high_r)
            keep = (~band).astype(np.float32)
            keep += edge_boost * (r > high_r)
            keep = keep / (keep.max() + 1e-12)

            F = np.fft.fftshift(np.fft.fft2(f_gray, norm="ortho"))
            F *= keep
            rec = np.fft.ifft2(np.fft.ifftshift(F), norm="ortho").real
            rec = np.clip(rec, 0.0, 1.0)

            if posterize_levels > 1:
                step = 1.0 / (posterize_levels - 1)
                rec = np.round(rec / step) * step
                rec = np.clip(rec, 0.0, 1.0)

            processed.append((rec * 255.0).astype(np.uint8))
            continue

        # BGR -> YUV
        yuv = cv2.cvtColor(f, cv2.COLOR_BGR2YUV)
        y, u, v = cv2.split(yuv)

        y_f32 = y.astype(np.float32) / 255.0

        low_r = np.percentile(r_flat, low_perc)
        high_r = np.percentile(r_flat, high_perc)

        band = (r >= low_r) & (r <= high_r)
        keep = (~band).astype(np.float32)
        keep += edge_boost * (r > high_r)
        keep = keep / (keep.max() + 1e-12)

        Fy = np.fft.fftshift(np.fft.fft2(y_f32, norm="ortho"))
        Fy *= keep
        rec_y = np.fft.ifft2(np.fft.ifftshift(Fy), norm="ortho").real
        rec_y = np.clip(rec_y, 0.0, 1.0)

        if posterize_levels > 1:
            step = 1.0 / (posterize_levels - 1)
            rec_y = np.round(rec_y / step) * step
            rec_y = np.clip(rec_y, 0.0, 1.0)

        y_proc = (rec_y * 255.0).astype(np.uint8)
        yuv_proc = cv2.merge([y_proc, u, v])
        bgr_proc = cv2.cvtColor(yuv_proc, cv2.COLOR_YUV2BGR)

        processed.append(bgr_proc)

    # Post-processing (after Fourier toonification)
    if use_color_pop:
        processed = color_pop_numpy(processed)
    elif use_contrast_clip:
        x = to_float_numpy(processed)
        x = contrast_clip_f32_numpy(x, contrast_low, contrast_high)
        processed = list(to_uint8_numpy(x))

    return processed


def fourier_animate_torch(
    frames: Sequence[np.ndarray],
    device: "torch.device",
    low_perc: float = 15.0,
    high_perc: float = 65.0,
    posterize_levels: int = 6,
    edge_boost: float = 1.4,
    use_color_pop: bool = True,
    use_contrast_clip: bool = True,  # Only used if color_pop=False
    contrast_low: float = 2.0,
    contrast_high: float = 98.0,
) -> List[np.ndarray]:
    """
    Torch version of cartoon-like Fourier:
    - Convert BGR -> RGB -> YUV (mathematically).
    - Apply Fourier only on Y (luma).
    - Recombine with original U/V for color preservation.
    """

    if not frames:
        return []

    x0 = to_float_torch(frames, device)  # (N,C,H,W), BGR in [0,1]
    N, C, H, W = x0.shape

    r = _freq_radius_torch(H, W, device=device, dtype=x0.dtype)
    r_flat = r.reshape(-1)

    processed: List[np.ndarray] = []

    for i in range(N):
        xi_bgr = x0[i]  # (3,H,W), BGR
        if xi_bgr.shape[0] != 3:
            # Fallback single-channel treatment
            xi = xi_bgr[0:1, ...]  # (1,H,W)
            xi_sq = xi.squeeze(0)  # (H,W)
            low_r = torch.quantile(r_flat, low_perc / 100.0)
            high_r = torch.quantile(r_flat, high_perc / 100.0)

            band = (r >= low_r) & (r <= high_r)
            keep = (~band).float()
            keep = keep + edge_boost * (r > high_r).float()
            keep = keep / keep.max()

            Fy = torch.fft.fft2(xi_sq, norm="ortho")
            Fy = torch.fft.fftshift(Fy, (-2, -1))
            Fy = Fy * keep
            Fy = torch.fft.ifftshift(Fy, (-2, -1))
            rec_y = torch.fft.ifft2(Fy, norm="ortho").real
            rec_y = torch.clamp(rec_y, 0.0, 1.0)

            if posterize_levels > 1:
                step = 1.0 / (posterize_levels - 1)
                rec_y = torch.round(rec_y / step) * step
                rec_y = torch.clamp(rec_y, 0.0, 1.0)

            rec_y = rec_y.unsqueeze(0)  # (1,H,W)
            out_np = to_uint8_torch(rec_y.unsqueeze(0))[0]
            processed.append(out_np)
            continue

        # BGR -> RGB
        xi_rgb = xi_bgr[[2, 1, 0], ...]  # (3,H,W)
        R = xi_rgb[0]
        G = xi_rgb[1]
        B = xi_rgb[2]

        # RGB -> YUV (BT.601-like)
        Y = 0.299 * R + 0.587 * G + 0.114 * B
        U = 0.492 * (B - Y)
        V = 0.877 * (R - Y)

        low_r = torch.quantile(r_flat, low_perc / 100.0)
        high_r = torch.quantile(r_flat, high_perc / 100.0)

        band = (r >= low_r) & (r <= high_r)
        keep = (~band).float()
        keep = keep + edge_boost * (r > high_r).float()
        keep = keep / keep.max()

        Fy = torch.fft.fft2(Y, norm="ortho")
        Fy = torch.fft.fftshift(Fy, (-2, -1))
        Fy = Fy * keep
        Fy = torch.fft.ifftshift(Fy, (-2, -1))
        rec_y = torch.fft.ifft2(Fy, norm="ortho").real
        rec_y = torch.clamp(rec_y, 0.0, 1.0)

        if posterize_levels > 1:
            step = 1.0 / (posterize_levels - 1)
            rec_y = torch.round(rec_y / step) * step
            rec_y = torch.clamp(rec_y, 0.0, 1.0)

        # YUV -> RGB
        R_rec = rec_y + 1.140 * V
        G_rec = rec_y - 0.395 * U - 0.581 * V
        B_rec = rec_y + 2.032 * U

        x_rgb_rec = torch.stack([R_rec, G_rec, B_rec], dim=0)
        x_rgb_rec = torch.clamp(x_rgb_rec, 0.0, 1.0)

        # RGB -> BGR
        x_bgr_rec = x_rgb_rec[[2, 1, 0], ...].unsqueeze(0)  # (1,3,H,W)
        out_np = to_uint8_torch(x_bgr_rec)[0]
        processed.append(out_np)

    # Post-processing (after Fourier toonification)
    if use_color_pop:
        processed = color_pop_torch(processed, device)
    elif use_contrast_clip:
        x = to_float_torch(processed, device)
        x = contrast_clip_f32_torch(x, contrast_low, contrast_high)
        processed = [to_uint8_torch(x)[i] for i in range(N)]

    return processed

# ---------------------------------------------------------
# Style presets for fourier_animate
# ---------------------------------------------------------

STYLE_PRESETS: Dict[str, Dict[str, object]] = {
    # softer anime toon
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
    # stronger outlines, fewer tones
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
    # general cartoon style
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
    # watercolor / softer shading
    "watercolor": {
        "low_perc": 25.0,
        "high_perc": 70.0,
        "posterize_levels": 0,   # disable posterize
        "edge_boost": 1.0,
        "use_color_pop": False,
        "use_contrast_clip": True,
        "contrast_low": 10.0,
        "contrast_high": 90.0,
    },
    # high-contrast graphic/ comic look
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

# ---------------------------------------------------------
# Transform registry
# ---------------------------------------------------------

TRANSFORM_REGISTRY = {
    "fourier_animate": {
        "numpy": fourier_animate_numpy,
        "torch": fourier_animate_torch,
    },
    "color_pop": {
        "numpy": color_pop_numpy,
        "torch": color_pop_torch,
    },
    "invert": {
        "numpy": invert_numpy_u8,
        "torch": invert_torch_u8,
    },
    "blur": {
        "numpy": blur_numpy_u8,
        "torch": blur_torch_u8,
    },
    "clip": {
        "numpy": clip_numpy_u8,
        "torch": clip_torch_u8,
    },
    "sharpen": {
        "numpy": sharpen_numpy_u8,
        "torch": sharpen_torch_u8,
    },
}

# ---------------------------------------------------------
# FrameProcessor
# ---------------------------------------------------------

class FrameProcessor:
    """Select GPU or NumPy backend but leave transforms pluggable."""

    def __init__(
        self,
        device: Optional["torch.device"] = None,
        transform_name: str = "fourier_animate",
        style: str = DEFAULT_STYLE,
    ) -> None:
        self.device = device
        self._use_torch = bool(device is not None and TORCH_AVAILABLE)

        if transform_name not in TRANSFORM_REGISTRY:
            raise KeyError(f"Unknown transform: '{transform_name}'")

        entry = TRANSFORM_REGISTRY[transform_name]

        # For fourier_animate, we bind a style preset into the callable
        if transform_name == "fourier_animate":
            if style not in STYLE_PRESETS:
                raise KeyError(f"Unknown style preset: '{style}'")
            params = STYLE_PRESETS[style]

            def numpy_wrapper(frames: Sequence[np.ndarray]) -> List[np.ndarray]:
                return entry["numpy"](frames, **params)

            def torch_wrapper(frames: Sequence[np.ndarray], device: "torch.device") -> List[np.ndarray]:
                return entry["torch"](frames, device, **params)

            self.numpy_transform = numpy_wrapper
            self.torch_transform = torch_wrapper
        else:
            self.numpy_transform = entry["numpy"]
            self.torch_transform = entry["torch"]

    def process(self, frame: np.ndarray) -> np.ndarray:
        """Process a single frame via the preferred backend."""
        return self.process_batch([frame])[0]

    def process_batch(self, frames: Sequence[np.ndarray]) -> List[np.ndarray]:
        if self._use_torch and self.device is not None:
            return self.torch_transform(frames, self.device)
        return self.numpy_transform(frames)

# Global default processor
FRAME_PROCESSOR = FrameProcessor(
    device=_detect_torch_device(),
    transform_name="fourier_animate",
    style="anime_bold",
)

# ---------------------------------------------------------
# High-level helpers
# ---------------------------------------------------------

def list_transforms() -> List[str]:
    return list(TRANSFORM_REGISTRY.keys())


def placeholder_process_frame(frame: np.ndarray) -> np.ndarray:
    """High-level entry point so real processing logic can be injected later."""
    return FRAME_PROCESSOR.process(frame)


def placeholder_process_batch(frames: Sequence[np.ndarray]) -> List[np.ndarray]:
    """Process multiple frames via the shared processor."""
    return FRAME_PROCESSOR.process_batch(frames)

# ---------------------------------------------------------
# Video writers
# ---------------------------------------------------------

class AsyncVideoWriter:
    """Write frames in a background thread so the main loop can stay responsive."""

    def __init__(
        self,
        path: Union[str, Path],
        fourcc: int,
        fps: float,
        size: Tuple[int, int],
        max_queue_size: int = 64,
    ) -> None:
        self._queue: queue.Queue = queue.Queue(max_queue_size)
        self._writer = cv2.VideoWriter(str(path), fourcc, fps, size)
        self._thread = threading.Thread(target=self._write_loop, daemon=True)
        self._closed = False
        self._thread.start()

    def write_batch(self, frames: Sequence[np.ndarray]) -> None:
        for frame in frames:
            self._queue.put(frame)

    def _write_loop(self) -> None:
        while True:
            frame = self._queue.get()
            if frame is None:  # sentinel
                break
            self._writer.write(frame)
        self._writer.release()

    def wait(self) -> None:
        if self._closed:
            return
        self._queue.put(None)
        self._thread.join()
        self._closed = True


class DirectVideoWriter:
    """Simple writer that writes frames on the caller thread."""

    def __init__(
        self,
        path: Union[str, Path],
        fourcc: int,
        fps: float,
        size: Tuple[int, int],
        **_,
    ) -> None:
        self._writer = cv2.VideoWriter(str(path), fourcc, fps, size)

    def write_batch(self, frames: Sequence[np.ndarray]) -> None:
        for frame in frames:
            self._writer.write(frame)

    def wait(self) -> None:
        self._writer.release()

# ---------------------------------------------------------
# Preview / processing utilities
# ---------------------------------------------------------

def _resize_to_height(frame: np.ndarray, target_height: int = 720) -> np.ndarray:
    """Resize a frame while keeping the aspect ratio anchored to target height."""
    height, width = frame.shape[:2]
    scale = target_height / float(height)
    new_width = max(1, int(width * scale))
    return cv2.resize(frame, (new_width, target_height), interpolation=cv2.INTER_AREA)


def _label_frame(frame: np.ndarray, label: str) -> np.ndarray:
    """Draw a simple label on a frame for preview comparison."""
    labeled = frame.copy()
    cv2.putText(
        labeled,
        label,
        (8, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return labeled


def _prepare_display_frame(
    frame: np.ndarray,
    target_height: int = DEFAULT_PREVIEW_HEIGHT,
    label: Optional[str] = None,
) -> np.ndarray:
    """Resize and optionally annotate a frame before showing it in a window."""
    resized = _resize_to_height(frame, target_height)
    if label:
        resized = _label_frame(resized, label)
    return resized


def _capture_random_frame(video_path: Union[str, Path]) -> Optional[np.ndarray]:
    """Return a random frame from the video or None if the capture fails."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return None

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if frame_count:
        position = random.randrange(frame_count)
    else:
        position = 0

    capture.set(cv2.CAP_PROP_POS_FRAMES, float(position))
    success, frame = capture.read()
    capture.release()
    if not success:
        return None
    return frame


def preview_random_frames(
    video_paths: Sequence[Union[str, Path]],
    target_height: int = DEFAULT_PREVIEW_HEIGHT // 2,
    window_name: str = "Preview Random Frame",
    sample_batch_size: int = 2,
) -> None:
    candidates = [Path(p) for p in video_paths if Path(p).exists()]
    if not candidates:
        raise ValueError("No readable video paths supplied for preview.")
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    try:
        while True:
            batch_frames: List[np.ndarray] = []
            for _ in range(sample_batch_size):
                frame = None
                for _ in range(len(candidates)):
                    frame = _capture_random_frame(random.choice(candidates))
                    if frame is not None:
                        break
                if frame is not None:
                    batch_frames.append(frame)
            if not batch_frames:
                break

            processed_batch = placeholder_process_batch(batch_frames)

            for original, processed in zip(batch_frames, processed_batch):
                diff = cv2.absdiff(processed, original)

                dmin, dmax = float(diff.min()), float(diff.max())
                print(f"Difference range: {dmin} → {dmax}")

                if dmax > dmin:
                    diff_norm = ((diff - dmin) / (dmax - dmin) * 255).astype(np.uint8)
                else:
                    diff_norm = np.zeros_like(diff, dtype=np.uint8)

                od = _prepare_display_frame(original, target_height, label="Original")
                pd = _prepare_display_frame(processed, target_height, label="Processed")
                dd = _prepare_display_frame(diff_norm, target_height, label="Difference")

                stacked = np.hstack((od, pd, dd))
                cv2.imshow(window_name, stacked)

                key = cv2.waitKey(0) & 0xFF
                if key in {ord("q"), 27} or cv2.getWindowProperty(
                    window_name, cv2.WND_PROP_VISIBLE
                ) < 1:
                    return
    finally:
        cv2.destroyWindow(window_name)

# ---------------------------------------------------------
# Main video processing
# ---------------------------------------------------------

def process_video_frames(
    video_path: Union[str, Path],
    output_root: Optional[Union[str, Path]] = None,
    suffix: str = "processed",
    preview: bool = False,
    preview_height: int = DEFAULT_PREVIEW_HEIGHT,
    display: bool = False,
    batch_size: int = 64,
    use_async_writer: bool = True,
    writer_queue_size: int = 64,
) -> Path:
    """Read a video frame by frame, process each image, and save a new mp4."""

    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video path does not exist: {video_path}")

    if preview:
        preview_random_frames([video_path], target_height=preview_height)

    base_output = Path(output_root) if output_root else video_path.parent
    target_root = (base_output / suffix) if suffix else base_output
    target_root.mkdir(parents=True, exist_ok=True)
    output_file = target_root / f"{video_path.stem}.mp4"

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video at {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    display_window = f"Processing {video_path.name}"

    if display:
        cv2.namedWindow(display_window, cv2.WINDOW_AUTOSIZE)

    writer_cls = AsyncVideoWriter if use_async_writer else DirectVideoWriter
    writer: Optional[Union[AsyncVideoWriter, DirectVideoWriter]] = None
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    progress = tqdm(
        total=frame_count if frame_count > 0 else None,
        desc=display_window,
    )
    pending_frames: List[np.ndarray] = []
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    try:
        while True:
            success, frame = capture.read()
            if not success:
                break

            pending_frames.append(frame)
            if len(pending_frames) < batch_size:
                continue

            processed_batch = placeholder_process_batch(pending_frames)
            pending_frames.clear()

            if not processed_batch:
                continue

            if writer is None:
                height, width = processed_batch[0].shape[:2]
                writer = writer_cls(
                    output_file,
                    fourcc,
                    float(fps),
                    (width, height),
                    max_queue_size=writer_queue_size,
                )

            writer.write_batch(processed_batch)
            progress.update(len(processed_batch))

            if display:
                for proc in processed_batch:
                    display_frame = _prepare_display_frame(
                        proc, preview_height, label="Processed"
                    )
                    cv2.imshow(display_window, display_frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        raise KeyboardInterrupt()
    except KeyboardInterrupt:
        pass
    finally:
        if pending_frames:
            processed_batch = placeholder_process_batch(pending_frames)
            if processed_batch:
                if writer is None:
                    height, width = processed_batch[0].shape[:2]
                    writer = writer_cls(
                        output_file,
                        fourcc,
                        float(fps),
                        (width, height),
                        max_queue_size=writer_queue_size,
                    )
                writer.write_batch(processed_batch)
                progress.update(len(processed_batch))
        progress.close()
        capture.release()
        if display:
            cv2.destroyWindow(display_window)
        if writer:
            writer.wait()

    if writer is None:
        raise RuntimeError(f"No frames were written from {video_path}")

    return output_file

# ---------------------------------------------------------
# CLI entry
# ---------------------------------------------------------

if __name__ == "__main__":
    videos = [
        Path("videos/fishes.mp4"),
        Path("videos/luffy.mp4"),
    ]
    output_root = Path("processed_videos")
    suffix = "animated"
    preview = False
    display = False

    if preview:
        preview_random_frames(videos, target_height=DEFAULT_PREVIEW_HEIGHT)

    for video_path in videos:
        processed = process_video_frames(
            video_path=video_path,
            output_root=output_root,
            suffix=suffix,
            preview=False,
            display=display,
        )
        print(f"Processed video saved at: {processed}")
