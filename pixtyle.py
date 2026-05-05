"""
pixtyle.py — Unified entry point for Pixtyle (image and video stylization).

Accepts an image, video, or directory and applies the selected transform
(clustering, Fourier, edges, combos, etc.). Optionally applies super-resolution
to image outputs (requires TensorFlow + model).

Usage
-----
    python pixtyle.py INPUT
    python pixtyle.py INPUT --output OUTPUT_DIR
    python pixtyle.py INPUT --transform enhanced_cluster
    python pixtyle.py INPUT --sr            # enable super-resolution
    python pixtyle.py INPUT --no-sr         # disable (overrides config)
    python pixtyle.py INPUT --overwrite     # re-process existing outputs

Defaults are read from pixtyle_config.py; CLI flags override them per-run.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import cv2
import numpy as np
from tqdm import tqdm

import pixtyle_config as cfg
from processors.image_processor import ImageProcessor
from processors.video_processor import VideoProcessor, process_video_folder
from utils.tensor_utils import detect_torch_device

# ---------------------------------------------------------------------------
# Super-resolution helpers (TensorFlow optional)
# ---------------------------------------------------------------------------


def _load_sr_model(model_path: Path):
    """Load a TF SavedModel for SR. Returns None on any failure."""
    try:
        import tensorflow as tf  # type: ignore
    except ImportError:
        print("[SR] TensorFlow is not installed — super-resolution disabled.")
        return None
    if not model_path.exists():
        print(f"[SR] Model not found at '{model_path}' — super-resolution disabled.")
        return None
    print(f"[SR] Loading model from {model_path} ...")
    return tf.saved_model.load(str(model_path))


def _apply_sr(model, frame_bgr: np.ndarray) -> np.ndarray:
    """Run SR model on a single BGR uint8 frame; return BGR uint8."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    out = model(np.expand_dims(rgb, 0)).numpy()
    out = (np.clip(np.squeeze(out), 0.0, 1.0) * 255.0).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------------------
# Image processing
# ---------------------------------------------------------------------------


def _make_image_processor(
    transform_name: str, transform_params: dict
) -> ImageProcessor:
    return ImageProcessor(
        transform_name=transform_name,
        transform_params=transform_params,
        device=detect_torch_device(),
    )


def _process_single_image(
    input_path: Path,
    output_path: Path,
    processor: ImageProcessor,
    sr_model,
    overwrite: bool,
) -> bool:
    """Stylize one image. Returns True if written, False if skipped."""
    if output_path.exists() and not overwrite:
        return False
    frame = cv2.imread(str(input_path))
    if frame is None:
        print(f"[WARN] Cannot read {input_path.name}", file=sys.stderr)
        return False
    styled = processor.process_image(frame)
    if sr_model is not None:
        styled = _apply_sr(sr_model, styled)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), styled)
    return True


def _process_image_dir(
    input_dir: Path,
    output_dir: Path,
    processor: ImageProcessor,
    sr_model,
    overwrite: bool,
) -> int:
    """Stylize every image under input_dir, mirroring structure to output_dir.

    Directory images are independent, so stateful transforms reset before each
    file instead of smoothing across neighbouring images.
    """
    images: List[Path] = sorted(
        p for p in input_dir.rglob("*") if p.suffix.lower() in cfg.IMAGE_EXTENSIONS
    )
    todo = []
    skipped = 0
    for img_path in images:
        out_path = output_dir / img_path.relative_to(input_dir)
        if out_path.exists() and not overwrite:
            skipped += 1
            continue
        todo.append((img_path, out_path))

    if skipped:
        print(f"Images: skipped as found ({skipped} existing output(s)).")
    if not todo:
        return 0

    reset_fn = getattr(processor.transform, "reset_state", None)
    written = 0
    bar = tqdm(total=len(todo), desc="Images", unit="img")
    for img_path, out_path in todo:
        frame = cv2.imread(str(img_path))
        if frame is None:
            print(f"[WARN] Cannot read {img_path.name}", file=sys.stderr)
            bar.update(1)
            continue
        if callable(reset_fn):
            reset_fn()
        styled = processor.transform.process([frame], device=processor.device)[0]
        if sr_model is not None:
            styled = _apply_sr(sr_model, styled)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), styled)
        written += 1
        bar.update(1)
    bar.close()
    return written


# ---------------------------------------------------------------------------
# Video processing
# ---------------------------------------------------------------------------


def _make_video_processor(
    transform_name: str, transform_params: dict, overwrite: bool
) -> VideoProcessor:
    return VideoProcessor(
        transform_name=transform_name,
        transform_params=transform_params,
        **cfg.build_processor_options(
            device=detect_torch_device(), overwrite_original=overwrite
        ),
    )


def _process_video_dir(
    input_dir: Path,
    output_dir: Path,
    transform_name: str,
    transform_params: dict,
    overwrite: bool,
) -> int:
    results = process_video_folder(
        folder_path=input_dir,
        transform=transform_name,
        transform_params=transform_params,
        processor_options=cfg.build_processor_options(
            device=detect_torch_device(), overwrite_original=overwrite
        ),
        output_root=output_dir,
        suffix=transform_name,
        recurse=True,
    )
    return len(results)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pixtyle",
        description="Pixtyle — stylize images, videos, or folders.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Defaults come from pixtyle_config.py.\n"
            "Available transforms: kmeans_cluster, enhanced_cluster, cartoon_combo,\n"
            "                     fourier_animate, edge_pop."
        ),
    )
    p.add_argument("input", type=Path, help="Image file, video file, or directory.")
    p.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help=f"Output directory (default: {cfg.OUTPUT_STYLED}).",
    )
    p.add_argument(
        "--transform",
        "-t",
        default=None,
        help=f"Transform to apply (default: {cfg.TRANSFORM}).",
    )
    sr_group = p.add_mutually_exclusive_group()
    sr_group.add_argument(
        "--sr",
        action="store_true",
        default=False,
        help="Enable super-resolution for images (overrides config).",
    )
    sr_group.add_argument(
        "--no-sr",
        dest="no_sr",
        action="store_true",
        help="Disable super-resolution (overrides config APPLY_SR=True).",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-process files that already exist in the output.",
    )
    return p


def main() -> None:
    args = _build_parser().parse_args()

    input_path = args.input.resolve()
    if not input_path.exists():
        print(f"[ERROR] Input not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    transform_name = args.transform or cfg.TRANSFORM
    transform_params = dict(cfg.TRANSFORM_PARAMS.get(transform_name, {}))
    output_root = (args.output or cfg.OUTPUT_STYLED).resolve()

    use_sr = (cfg.APPLY_SR or args.sr) and not args.no_sr
    sr_model = _load_sr_model(Path(cfg.SR_MODEL_PATH)) if use_sr else None

    print(f"Transform : {transform_name}")
    print(f"Output    : {output_root}")
    print(f"SR        : {'on' if sr_model else 'off'}")
    print()

    ext = input_path.suffix.lower()

    if input_path.is_dir():
        processor = _make_image_processor(transform_name, transform_params)
        img_count = _process_image_dir(
            input_path,
            output_root / input_path.name,
            processor,
            sr_model,
            args.overwrite,
        )
        vid_count = _process_video_dir(
            input_path,
            output_root,
            transform_name,
            transform_params,
            args.overwrite,
        )
        print(
            f"\nDone — {img_count} image(s), {vid_count} video(s) written to {output_root}."
        )

    elif ext in cfg.IMAGE_EXTENSIONS:
        processor = _make_image_processor(transform_name, transform_params)
        out_path = output_root / input_path.name
        ok = _process_single_image(
            input_path, out_path, processor, sr_model, args.overwrite
        )
        print(f"Done — {'written to' if ok else 'skipped as found:'} {out_path}")

    elif ext in cfg.VIDEO_EXTENSIONS:
        if use_sr:
            print("[INFO] SR is not applied to videos; processing without SR.")
        vp = _make_video_processor(transform_name, transform_params, args.overwrite)
        result = vp.process_video(
            video_path=input_path, output_root=output_root, suffix=transform_name
        )
        print(f"Done — {result}")

    else:
        print(f"[ERROR] Unrecognised file type: '{ext}'", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
