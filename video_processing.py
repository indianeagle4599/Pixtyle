"""Backward-compatible entrypoints for video processing using the modular pipeline."""

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from processors.registry import list_transforms as registry_list_transforms
from processors.video_processor import VideoProcessor
from transforms.fourier_animate import DEFAULT_STYLE, STYLE_PRESETS
from utils.io_utils import DEFAULT_PREVIEW_HEIGHT
from utils.tensor_utils import detect_torch_device

# ---------------------------------------------------------------------------
# Transform configuration
# ---------------------------------------------------------------------------
# Choose which transform runs in the CLI helpers. Available registry keys:
#   - "fourier_animate": Cartoon/anime filter (STYLE_PRESETS keys below)
#   - "kmeans_cluster": Vectorized K-Means palette reduction with smoothing
#   - "color_pop": Contrast boosted helper-based transform
#   - "invert": Simple color inversion
#   - "blur": Gaussian blur
#   - "sharpen": Unsharp masking style sharpen
#   - "clip": Histogram clipping
ACTIVE_TRANSFORM_NAME = "kmeans_cluster"

# Active preset when using the Fourier-based transform. Available styles are the
# keys in STYLE_PRESETS (keep FOURIER_STYLE in that set to avoid import errors).
FOURIER_STYLE = "anime_bold"
FOURIER_STYLE_OPTIONS = tuple(STYLE_PRESETS.keys())
if FOURIER_STYLE not in STYLE_PRESETS:
    raise KeyError(
        f"FOURIER_STYLE '{FOURIER_STYLE}' must be one of: {', '.join(FOURIER_STYLE_OPTIONS)}"
    )

# Default parameters for the clustering transform. Supported metrics:
# "euclidean", "manhattan", "cosine", "rmsd", "mad", "angular".
KMEANS_DEFAULT_PARAMS: Dict[str, Union[int, float, str, bool]] = {
    "k": 9,
    "metric": "euclidean",
    "max_iter": 25,
    "tolerance": 1e-4,
    "init": "kmeans++",  # or "random"
    "temporal_smoothing": True,
    "smoothing_alpha": 0.2,
}


def _build_transform_params(name: str) -> Dict[str, Union[int, float, str, bool]]:
    if name == "fourier_animate":
        return {"style": FOURIER_STYLE}
    if name == "kmeans_cluster":
        # Copy so edits to FRAME_PROCESSOR do not mutate global defaults.
        return dict(KMEANS_DEFAULT_PARAMS)
    return {}


def _processor_style(name: str) -> str:
    if name == "fourier_animate":
        return FOURIER_STYLE
    return DEFAULT_STYLE


def _resolve_output_suffix(
    custom_suffix: Optional[str],
    transform_name: str,
    transform_params: Dict[str, Union[int, float, str, bool]],
) -> str:
    if custom_suffix:
        return custom_suffix
    params = transform_params or {}
    style = params.get("style")
    if isinstance(style, str) and style:
        token = style.replace(" ", "_").replace("/", "_").replace("\\", "_")
        return f"{transform_name}_{token}"
    return transform_name


# Global default processor mirrors previous behavior but is now configurable.
ACTIVE_TRANSFORM_PARAMS = _build_transform_params(ACTIVE_TRANSFORM_NAME)
FRAME_PROCESSOR = VideoProcessor(
    transform_name=ACTIVE_TRANSFORM_NAME,
    transform_params=dict(ACTIVE_TRANSFORM_PARAMS),
    device=detect_torch_device(),
    style=_processor_style(ACTIVE_TRANSFORM_NAME),
)


def list_available_transforms() -> List[str]:
    """Expose available transforms for backward compatibility."""
    return registry_list_transforms()


def list_transforms() -> List[str]:
    """Alias to the registry for callers expecting the old name."""
    return registry_list_transforms()


def placeholder_process_frame(frame: np.ndarray) -> np.ndarray:
    """Process a single frame via the shared processor."""
    return FRAME_PROCESSOR.process_frame(frame)


def placeholder_process_batch(frames: Sequence[np.ndarray]) -> List[np.ndarray]:
    """Process multiple frames via the shared processor."""
    return FRAME_PROCESSOR.process_batch(frames)


def preview_random_frames(
    video_paths: Sequence[Union[str, Path]],
    target_height: int = DEFAULT_PREVIEW_HEIGHT // 2,
    window_name: str = "Preview Random Frame",
    sample_batch_size: int = 2,
) -> None:
    FRAME_PROCESSOR.preview_random_frames(
        video_paths=video_paths,
        target_height=target_height,
        window_name=window_name,
        sample_batch_size=sample_batch_size,
    )


def process_video_frames(
    video_path: Union[str, Path],
    output_root: Optional[Union[str, Path]] = None,
    suffix: Optional[str] = None,
    preview: bool = False,
    preview_height: int = DEFAULT_PREVIEW_HEIGHT,
    display: bool = False,
    batch_size: int = 16,
    use_async_writer: bool = True,
    writer_queue_size: int = 16,
) -> Path:
    """Read a video frame by frame, process each image, and save a new mp4.

    When suffix is None a compact default is used:
        - "transform_style" if the transform exposes a string "style" param
        - otherwise just "transform".
    Pass a custom string to override this behavior.
    """
    target_suffix = _resolve_output_suffix(
        suffix, FRAME_PROCESSOR.transform_name, FRAME_PROCESSOR.transform_params
    )
    FRAME_PROCESSOR.batch_size = batch_size
    FRAME_PROCESSOR.use_async_writer = use_async_writer
    FRAME_PROCESSOR.writer_queue_size = writer_queue_size
    return FRAME_PROCESSOR.process_video(
        video_path=video_path,
        output_root=output_root,
        suffix=target_suffix,
        preview=preview,
        preview_height=preview_height,
        display=display,
        batch_size=batch_size,
        writer_queue_size=writer_queue_size,
        use_async_writer=use_async_writer,
    )


if __name__ == "__main__":
    videos = [
        Path("videos/fishes.mp4"),
        Path("videos/luffy.mp4"),
    ]
    output_root = Path("processed_videos")
    # Set to None to auto-name folders (e.g. "fourier_animate_anime_bold").
    suffix = None
    preview = False
    display = True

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
