"""
Run registered transforms on several sample photos and one sample video.

Writes a single output tree (default: cfg.OUTPUT_TEST) with no super-resolution.
Reuses parameter presets from pixtyle_config where defined.

By default skips trivial transforms (blur, invert, sharpen) and processes up
to 10 images from --images-dir. Videos use batched frame processing
(pixtyle_config.VIDEO_BATCH_SIZE).

Examples
--------
    python scripts/test_stylizers.py
    python scripts/test_stylizers.py --photo input/images/foo.jpg --video input/videos/bar.mp4
    python scripts/test_stylizers.py --num-test-images 5 --video-batch-size 32
    python scripts/test_stylizers.py --include-simple
    python scripts/test_stylizers.py --transforms blur,invert
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pixtyle_config as cfg
from processors.image_processor import ImageProcessor
from processors.registry import REGISTRY
from processors.video_processor import VideoProcessor
from utils.tensor_utils import detect_torch_device

DEFAULT_OUTPUT = cfg.OUTPUT_TEST

# Not written in default test runs (simple single-frame ops).
SKIP_DEFAULT_TRANSFORMS: Set[str] = frozenset({"blur", "invert", "sharpen"})


def _first_media(root: Path, extensions: Iterable[str]) -> Optional[Path]:
    if not root.is_dir():
        return None
    exts = {e.lower() for e in extensions}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in exts:
            return p
    return None


def _collect_images(root: Path, extensions: Iterable[str], limit: int) -> List[Path]:
    if not root.is_dir() or limit <= 0:
        return []
    exts = {e.lower() for e in extensions}
    out: List[Path] = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in exts:
            out.append(p)
            if len(out) >= limit:
                break
    return out


def _build_params() -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for name in REGISTRY:
        out[name] = dict(cfg.TRANSFORM_PARAMS.get(name, {}))
    return out


def _parse_transform_subset(arg: str) -> List[str]:
    names = [x.strip() for x in arg.split(",") if x.strip()]
    bad = [n for n in names if n not in REGISTRY]
    if bad:
        print(f"[ERROR] Unknown transform(s): {bad}", file=sys.stderr)
        print(f"        Known: {', '.join(sorted(REGISTRY))}", file=sys.stderr)
        sys.exit(1)
    return names


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch-run transforms for smoke visuals."
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Root folder for photos/ and videos/ (default: {DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "--photo",
        type=Path,
        default=None,
        help="Single image (overrides --num-test-images collection).",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Sample video; default: first under --videos-dir.",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=None,
        help=f"Image search root (default: {cfg.INPUT_IMAGES_DIR}).",
    )
    parser.add_argument(
        "--videos-dir",
        type=Path,
        default=None,
        help=f"Video search root (default: {cfg.INPUT_VIDEOS_DIR}).",
    )
    parser.add_argument(
        "--num-test-images",
        type=int,
        default=10,
        help="Max images to process when --photo is omitted (default: 10).",
    )
    parser.add_argument(
        "--transforms",
        type=str,
        default=None,
        help="Comma-separated registry names; default: all except blur/invert/sharpen.",
    )
    parser.add_argument(
        "--include-simple",
        action="store_true",
        help="Include blur, invert, sharpen in the default transform set.",
    )
    parser.add_argument(
        "--video-batch-size",
        type=int,
        default=None,
        help=f"Frames per batch (default: cfg.VIDEO_BATCH_SIZE = {cfg.VIDEO_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Overwrite existing outputs."
    )
    parser.add_argument("--images-only", action="store_true", help="Skip video passes.")
    parser.add_argument("--videos-only", action="store_true", help="Skip image passes.")
    args = parser.parse_args()

    if args.images_only and args.videos_only:
        print(
            "[ERROR] Cannot combine --images-only and --videos-only.", file=sys.stderr
        )
        sys.exit(1)

    images_dir = (args.images_dir or cfg.INPUT_IMAGES_DIR).resolve()
    videos_dir = (args.videos_dir or cfg.INPUT_VIDEOS_DIR).resolve()

    if args.photo:
        photos: List[Path] = [args.photo.resolve()]
    else:
        photos = _collect_images(images_dir, cfg.IMAGE_EXTENSIONS, args.num_test_images)

    video = (
        args.video.resolve()
        if args.video
        else _first_media(videos_dir, cfg.VIDEO_EXTENSIONS)
    )

    output_root = args.output.resolve()
    photos_root = output_root / "photos"
    videos_root = output_root / "videos"

    if args.transforms:
        transforms = _parse_transform_subset(args.transforms)
    else:
        transforms = sorted(REGISTRY.keys())
        if not args.include_simple:
            transforms = [t for t in transforms if t not in SKIP_DEFAULT_TRANSFORMS]

    params_by_name = _build_params()
    device = detect_torch_device()
    v_batch = (
        args.video_batch_size
        if args.video_batch_size is not None
        else cfg.VIDEO_BATCH_SIZE
    )

    print(f"Output root      : {output_root}")
    print(f"Transforms       : {', '.join(transforms)}")
    print(f"Video batch size : {v_batch}")
    print(f"SR               : off")
    print()

    if not args.videos_only:
        if not photos:
            print("[WARN] No sample images; skipping image passes.", file=sys.stderr)
        else:
            print(
                f"Image sources ({len(photos)}): {[p.name for p in photos[:5]]}{'…' if len(photos) > 5 else ''}"
            )
            for name in transforms:
                for photo in photos:
                    try:
                        rel = photo.relative_to(images_dir)
                    except ValueError:
                        rel = Path(photo.name)
                    out_path = (photos_root / name / rel).with_suffix(
                        photo.suffix.lower()
                    )
                    if out_path.exists() and not args.overwrite:
                        print(f"  skip  {out_path.relative_to(output_root)}")
                        continue
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    proc = ImageProcessor(
                        transform_name=name,
                        transform_params=params_by_name[name],
                        device=device,
                    )
                    proc.process_image(photo, output_path=out_path)
                    print(f"  wrote {out_path.relative_to(output_root)}")

    if not args.images_only:
        if video is None or not video.is_file():
            print("[WARN] No sample video; skipping video passes.", file=sys.stderr)
        else:
            print(f"Video source: {video}")
            for name in transforms:
                out_path = videos_root / name / f"{video.stem}.mp4"
                if out_path.exists() and not args.overwrite:
                    print(f"  skip  {name}/ (exists)")
                    continue
                vp = VideoProcessor(
                    transform_name=name,
                    transform_params=params_by_name[name],
                    **cfg.build_processor_options(device=device, batch_size=v_batch),
                )
                vp.process_video(video_path=video, output_root=videos_root, suffix=name)
                print(f"  wrote {out_path.relative_to(output_root)}")

    print("\nDone.")


if __name__ == "__main__":
    main()
