"""
pixtyle_config.py — Edit this file to change default processing behaviour.

All settings here are the defaults used by pixtyle.py.
CLI flags (--transform, --sr, --output, --overwrite) override them per-run.
"""

from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────────────────
# All entrypoints (pixtyle, scripts/test_stylizers, video_processing, ytdlp)
# read defaults from these constants — do not scatter "input/..." or "output/..."
# string literals across the codebase.
INPUT_IMAGES_DIR = Path("input/images")
INPUT_VIDEOS_DIR = Path("input/videos")

OUTPUT_ROOT = Path("output")
OUTPUT_STYLED = OUTPUT_ROOT / "styled"
OUTPUT_TEST = OUTPUT_ROOT / "test_stylizers"
OUTPUT_VIDEO_BATCH = OUTPUT_ROOT / "videos"

# ─── Active transform ─────────────────────────────────────────────────────────
# Choose one: kmeans_cluster | enhanced_cluster | cartoon_combo |
#             fourier_animate | edge_pop
TRANSFORM = "kmeans_cluster"

# ─── Per-transform parameter sets ────────────────────────────────────────────

KMEANS_PARAMS = {
    "k": 10,
    "metric": "angular",
    "max_iter": 50,
    "tolerance": 1e-2,
    "init": "kmeans++",
    "temporal_smoothing": True,
    "smoothing_alpha": 0.1,
    "spatial_weight": 0.25,
    "color_weight": 1.0,
    "preserve_luminance": True,
}

ENHANCED_CLUSTER_PARAMS = {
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

CARTOON_COMBO_PARAMS = {
    "use_fourier": True,
    "use_kmeans": True,
    "use_edge_pop": True,
    "use_color_pop": True,
    "use_contrast_clip": False,
    "edge_alpha": 0.35,
    "fade_to_original": 0.12,
    "edge_mask_ema": 0.25,
}

FOURIER_PARAMS = {"style": "anime_bold"}

EDGE_POP_PARAMS = {
    "mode": "glow",
    "strength": 0.85,
    "smoothness": 5.0,
    "threshold": 0.15,
    "glow_blur": 11,
    "apply_contrast": True,
    "edge_operator": "sobel",
}

# Lookup used by pixtyle — add new transforms here alongside their params.
TRANSFORM_PARAMS = {
    "kmeans_cluster": KMEANS_PARAMS,
    "enhanced_cluster": ENHANCED_CLUSTER_PARAMS,
    "cartoon_combo": CARTOON_COMBO_PARAMS,
    "fourier_animate": FOURIER_PARAMS,
    "edge_pop": EDGE_POP_PARAMS,
}

# ─── Super-resolution (images only) ──────────────────────────────────────────
# Requires TensorFlow and a SavedModel at SR_MODEL_PATH.
# Pass --sr at the CLI to enable per-run without changing this default.
APPLY_SR = False
SR_MODEL_PATH = "models/EDSR_x3.pb"

# ─── Video pipeline ──────────────────────────────────────────────────────────
SCENE_DETECTOR_OPTIONS = {
    "method": "hist",
    "threshold": 0.35,
    "hysteresis": 0.05,
    "num_bins": 48,
}

VIDEO_PIPELINE_OPTIONS = {
    "audio_merge": True,
    "keep_temp": False,
}

# Frames fed per forward pass in VideoProcessor (throughput vs GPU memory).
VIDEO_BATCH_SIZE = 64

# ─── File type routing ────────────────────────────────────────────────────────
IMAGE_EXTENSIONS = frozenset([".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"])
VIDEO_EXTENSIONS = frozenset([".mp4", ".mov", ".avi", ".webm", ".mkv"])


def build_processor_options(
    *,
    device=None,
    batch_size=None,
    overwrite_original=False,
    **extra,
):
    """Build the kwargs dict consumed by VideoProcessor / process_video_folder.

    Centralises the (device, batch_size, scene/audio/temp) defaults that were
    previously copied across pixtyle, scripts/test_stylizers, and video_processing.
    Any extra kwargs (e.g. style, use_async_writer) pass through unchanged.
    """
    return {
        "device": device,
        "batch_size": batch_size if batch_size is not None else VIDEO_BATCH_SIZE,
        "scene_change_params": SCENE_DETECTOR_OPTIONS,
        "audio_merge": VIDEO_PIPELINE_OPTIONS.get("audio_merge", True),
        "keep_temp": VIDEO_PIPELINE_OPTIONS.get("keep_temp", False),
        "overwrite_original": overwrite_original,
        **extra,
    }
