"""CLI and helpers for the modular video pipeline.

Transform parameters and scene/batch defaults come from **`pixtyle_config`**
only — edit that file to change presets. This module adds batch-only behaviour
(overwrite_original, save_intermediate, random preview) and a ``__main__``
script for folder/single-file processing.

For most users, **`python pixtyle.py`** covers single videos and mixed
folders; use this module when you want overwrite-original batch exports,
``preview_random_frames``, or the historical script interface.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

import pixtyle_config as cfg
from processors.registry import list_transforms as registry_list_transforms
from processors.video_processor import VideoProcessor, process_video_folder
from transforms.fourier_animate import DEFAULT_STYLE
from utils.io_utils import DEFAULT_PREVIEW_HEIGHT
from utils.tensor_utils import detect_torch_device

# Defaults match pixtyle_config.TRANSFORM. Override this string if you want
# batch-only to differ from pixtyle without editing pixtyle_config.
ACTIVE_TRANSFORM_NAME = cfg.TRANSFORM

# Module-local pipeline overrides (merge on top of cfg).
VIDEO_PIPELINE_OPTIONS = {
    **cfg.VIDEO_PIPELINE_OPTIONS,
    "save_intermediate": False,
    "overwrite_original": True,
}

SCENE_DETECTOR_OPTIONS = cfg.SCENE_DETECTOR_OPTIONS


def _build_transform_params(name: str) -> Dict[str, Union[int, float, str, bool]]:
    """Build params for registry transforms from pixtyle_config."""
    p = dict(cfg.TRANSFORM_PARAMS.get(name, {}))
    if name == "fourier_animate" and "style" not in p:
        p["style"] = cfg.FOURIER_PARAMS.get("style", DEFAULT_STYLE)
    if name == "cartoon_combo":
        p.setdefault("fourier_params", dict(cfg.FOURIER_PARAMS))
        p.setdefault("kmeans_params", dict(cfg.KMEANS_PARAMS))
        p.setdefault("edge_pop_params", dict(cfg.EDGE_POP_PARAMS))
    return p


def _processor_style(name: str) -> str:
    if name == "fourier_animate":
        return str(_build_transform_params(name).get("style", DEFAULT_STYLE))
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


def _create_frame_processor() -> VideoProcessor:
    params = dict(_build_transform_params(ACTIVE_TRANSFORM_NAME))
    return VideoProcessor(
        transform_name=ACTIVE_TRANSFORM_NAME,
        transform_params=params,
        **cfg.build_processor_options(
            device=detect_torch_device(),
            overwrite_original=VIDEO_PIPELINE_OPTIONS["overwrite_original"],
            style=_processor_style(ACTIVE_TRANSFORM_NAME),
            save_intermediate=VIDEO_PIPELINE_OPTIONS["save_intermediate"],
        ),
    )


FRAME_PROCESSOR = _create_frame_processor()


def rebuild_frame_processor() -> VideoProcessor:
    global FRAME_PROCESSOR
    FRAME_PROCESSOR = _create_frame_processor()
    return FRAME_PROCESSOR


def describe_configuration() -> None:
    print("=== Video Processing Configuration ===")
    print(f"Active transform: {FRAME_PROCESSOR.transform_name}")
    print("(set ACTIVE_TRANSFORM_NAME here, or cfg.TRANSFORM in pixtyle_config)")
    print("Transform parameters:")
    for key, value in sorted((FRAME_PROCESSOR.transform_params or {}).items()):
        print(f"  • {key}: {value}")
    print("\nScene change detector options:")
    for key, value in SCENE_DETECTOR_OPTIONS.items():
        print(f"  • {key}: {value}")
    print("\nVideo pipeline options:")
    for key, value in VIDEO_PIPELINE_OPTIONS.items():
        print(f"  • {key}: {value}")


def list_available_transforms() -> List[str]:
    return registry_list_transforms()


def list_transforms() -> List[str]:
    return registry_list_transforms()


def placeholder_process_frame(frame: np.ndarray) -> np.ndarray:
    return FRAME_PROCESSOR.process_frame(frame)


def placeholder_process_batch(frames: Sequence[np.ndarray]) -> List[np.ndarray]:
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
    target_suffix = _resolve_output_suffix(
        suffix, FRAME_PROCESSOR.transform_name, FRAME_PROCESSOR.transform_params
    )
    processor_options = cfg.build_processor_options(
        device=FRAME_PROCESSOR.device,
        batch_size=FRAME_PROCESSOR.batch_size,
        overwrite_original=VIDEO_PIPELINE_OPTIONS["overwrite_original"],
        use_async_writer=FRAME_PROCESSOR.use_async_writer,
        writer_queue_size=FRAME_PROCESSOR.writer_queue_size,
        style=_processor_style(FRAME_PROCESSOR.transform_name),
        save_intermediate=VIDEO_PIPELINE_OPTIONS["save_intermediate"],
    )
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
        cfg.INPUT_VIDEOS_DIR / "saul.mp4",
    ]
    output_root = cfg.OUTPUT_VIDEO_BATCH
    suffix = None
    preview = True
    display = False
    process_folder = True
    describe_configuration()

    if process_folder:
        if preview:
            preview_random_frames(videos, target_height=DEFAULT_PREVIEW_HEIGHT)

        folder_outputs = process_video_directory(
            folder_path=cfg.INPUT_VIDEOS_DIR,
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
