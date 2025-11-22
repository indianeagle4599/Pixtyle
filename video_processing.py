"""Backward-compatible entrypoints for the modular video pipeline with presets.

How to use this module
----------------------

1. Choose a transform by editing ``ACTIVE_TRANSFORM_NAME`` below.
   Valid names are exposed via :func:`list_available_transforms`.
2. Adjust the parameter dictionaries (``*_DEFAULT_PARAMS``) to tweak the look.
3. Optional: flip flags in ``VIDEO_PIPELINE_OPTIONS`` (audio merging,
   temp-folder retention, etc.) and ``SCENE_DETECTOR_OPTIONS``.
4. Run ``python video_processing.py`` to process the hard-coded ``videos`` list
   or set ``process_folder=True`` in ``__main__`` to handle the entire folder.

Use :func:`describe_configuration` (automatically called in ``__main__``) to
inspect the active configuration at runtime.
"""

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from processors.registry import list_transforms as registry_list_transforms
from processors.video_processor import VideoProcessor, process_video_folder
from transforms.fourier_animate import DEFAULT_STYLE, STYLE_PRESETS
from utils.io_utils import DEFAULT_PREVIEW_HEIGHT
from utils.tensor_utils import detect_torch_device

# ---------------------------------------------------------------------------
# Transform configuration
# ---------------------------------------------------------------------------
# Choose which transform runs in the CLI helpers. Available registry keys:
#   - "fourier_animate": Cartoon/anime filter (STYLE_PRESETS keys below)
#   - "kmeans_cluster": Vectorized K-Means palette reduction with smoothing
#   - "edge_pop": Edge-based stylizer (ink/glow/FFT/cluster)
#   - "cartoon_combo": Fourier ➜ KMeans ➜ EdgePop ➜ color finishing
#   - "color_pop", "invert", "blur", "sharpen", "clip": utility transforms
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
    "k": 10,
    "metric": "angular",
    "max_iter": 50,
    "tolerance": 1e-2,
    "init": "kmeans++",  # or "random"
    "temporal_smoothing": True,
    "smoothing_alpha": 0.1,
    "spatial_weight": 0.25,
    "color_weight": 1.0,
    "preserve_luminance": True,
}

EDGE_POP_DEFAULT_PARAMS: Dict[str, Union[int, float, bool, str]] = {
    "mode": "glow",
    "strength": 0.85,
    "smoothness": 5.0,
    "threshold": 0.15,
    "glow_blur": 11,
    "apply_contrast": True,
    "edge_operator": "sobel",
    "thin_iters": 1,
    "dilate_iters": 0,
    "edge_blur": 0,
}

CARTOON_COMBO_DEFAULT_PARAMS: Dict[str, Union[bool, float]] = {
    "use_fourier": True,
    "use_kmeans": True,
    "use_edge_pop": True,
    "use_color_pop": True,
    "use_contrast_clip": False,
    "contrast_low": 2.0,
    "contrast_high": 98.0,
    "edge_alpha": 0.35,
    "fade_to_original": 0.12,
    "edge_mask_ema": 0.25,
}

ENHANCED_CLUSTER_DEFAULT_PARAMS: Dict[str, Union[int, float, bool]] = {
    "k": 12,
    "downscale_factor": 0.45,
    "min_cluster_size": 180,
    "max_iter": 45,
    "tolerance": 1e-3,
    "euclidean_weight": 0.8,
    "angular_weight": 0.2,
    "edge_strength": 0.35,
    "blend_with_original": 0.18,
    "use_color_pop": True,
    "use_contrast_clip": False,
}

SCENE_DETECTOR_OPTIONS: Dict[str, Union[str, float, int]] = {
    "method": "hist",
    "threshold": 0.35,
    "hysteresis": 0.05,
    "num_bins": 48,
}

VIDEO_PIPELINE_OPTIONS: Dict[str, bool] = {
    "save_intermediate": False,
    "keep_temp": False,
    "overwrite_original": True,
    "audio_merge": True,
}


def _build_transform_params(name: str) -> Dict[str, Union[int, float, str, bool]]:
    if name == "fourier_animate":
        return {"style": FOURIER_STYLE}
    if name == "kmeans_cluster":
        # Copy so edits to FRAME_PROCESSOR do not mutate global defaults.
        return dict(KMEANS_DEFAULT_PARAMS)
    if name == "edge_pop":
        return dict(EDGE_POP_DEFAULT_PARAMS)
    if name == "cartoon_combo":
        combo = dict(CARTOON_COMBO_DEFAULT_PARAMS)
        combo.setdefault("fourier_params", {"style": FOURIER_STYLE})
        combo.setdefault("kmeans_params", dict(KMEANS_DEFAULT_PARAMS))
        combo.setdefault("edge_pop_params", dict(EDGE_POP_DEFAULT_PARAMS))
        return combo
    if name == "enhanced_cluster":
        return dict(ENHANCED_CLUSTER_DEFAULT_PARAMS)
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


def _create_frame_processor() -> VideoProcessor:
    params = dict(_build_transform_params(ACTIVE_TRANSFORM_NAME))
    return VideoProcessor(
        transform_name=ACTIVE_TRANSFORM_NAME,
        transform_params=params,
        device=detect_torch_device(),
        style=_processor_style(ACTIVE_TRANSFORM_NAME),
        scene_change_params=dict(SCENE_DETECTOR_OPTIONS),
        save_intermediate=VIDEO_PIPELINE_OPTIONS["save_intermediate"],
        keep_temp=VIDEO_PIPELINE_OPTIONS["keep_temp"],
        overwrite_original=VIDEO_PIPELINE_OPTIONS["overwrite_original"],
        audio_merge=VIDEO_PIPELINE_OPTIONS["audio_merge"],
    )


FRAME_PROCESSOR = _create_frame_processor()


def rebuild_frame_processor() -> VideoProcessor:
    """Rebuild the global processor after editing config constants."""
    global FRAME_PROCESSOR
    FRAME_PROCESSOR = _create_frame_processor()
    return FRAME_PROCESSOR


def describe_configuration() -> None:
    """Print the currently active transform and runtime options."""
    print("=== Video Processing Configuration ===")
    print(f"Active transform: {FRAME_PROCESSOR.transform_name}")
    print("Transform parameters:")
    for key, value in sorted((FRAME_PROCESSOR.transform_params or {}).items()):
        print(f"  • {key}: {value}")
    print("\nScene change detector options:")
    for key, value in SCENE_DETECTOR_OPTIONS.items():
        print(f"  • {key}: {value}")
    print("\nVideo pipeline options:")
    for key, value in VIDEO_PIPELINE_OPTIONS.items():
        print(f"  • {key}: {value}")
    print("\nSet process_folder=True in __main__ to batch entire folders,")
    print("or edit the 'videos' list to process specific files.")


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
    sample_batch_size: int = 16,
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
    """Process a single video using the shared :class:`VideoProcessor`.

    When suffix is None a compact default is used ("transform_style" when
    available, otherwise just "transform"). Output files are always written via
    the safe pipeline in :mod:`processors.video_processor`:
        1. Silent video -> .vid_temp/video_processed/<uuid>.mp4
        2. Optional audio merge -> <uuid>_with_audio.mp4
        3. Atomic replacement of the final output with a .bak backup

    Configure :data:`VIDEO_PIPELINE_OPTIONS` to enable audio passthrough,
    intermediate debug frame dumps, and temp folder retention. Call
    :func:`rebuild_frame_processor` if you edit any of the module-level
    configuration at runtime.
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


def process_video_directory(
    folder_path: Union[str, Path],
    output_root: Optional[Union[str, Path]] = None,
    suffix: Optional[str] = None,
    recurse: bool = True,
    **kwargs,
) -> List[Path]:
    """Batch process an entire folder using the configured transform."""
    target_suffix = _resolve_output_suffix(
        suffix, FRAME_PROCESSOR.transform_name, FRAME_PROCESSOR.transform_params
    )
    processor_options = {
        "device": FRAME_PROCESSOR.device,
        "batch_size": FRAME_PROCESSOR.batch_size,
        "use_async_writer": FRAME_PROCESSOR.use_async_writer,
        "writer_queue_size": FRAME_PROCESSOR.writer_queue_size,
        "style": _processor_style(FRAME_PROCESSOR.transform_name),
        "scene_change_params": dict(SCENE_DETECTOR_OPTIONS),
        **VIDEO_PIPELINE_OPTIONS,
    }
    return process_video_folder(
        folder_path=folder_path,
        transform=FRAME_PROCESSOR.transform_name,
        transform_params=FRAME_PROCESSOR.transform_params,
        processor_options=processor_options,
        output_root=output_root,
        suffix=target_suffix,
        recurse=recurse,
        **kwargs,
    )


if __name__ == "__main__":
    videos = [
        Path("videos/saul.mp4"),
        # Path("videos/fishes.mp4"),
        # Path("videos/luffy.mp4"),
    ]
    output_root = Path("processed_videos")
    # Set to None to auto-name folders (e.g. "fourier_animate_anime_bold").
    suffix = None
    preview = True
    display = False
    process_folder = True
    describe_configuration()

    if process_folder:
        if preview:
            preview_random_frames(videos, target_height=DEFAULT_PREVIEW_HEIGHT)

        folder_outputs = process_video_directory(
            folder_path=Path("videos"),
            output_root=output_root,
            suffix=suffix,
            recurse=True,
        )
        for path in folder_outputs:
            print(f"[Folder] Processed: {path}")
    else:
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
