"""Generate showcase assets for README from committed masters in ``assets/original/``."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from tqdm import tqdm

import pixtyle_config as cfg
from processors.registry import get_transform
from utils.tensor_utils import detect_torch_device

# ─── Masters (committed) ─────────────────────────────────────────────────────
# Look-up order per file: ``original/images/name``, ``original/videos/name``,
# then ``original/name`` (flat layout).

ORIGINAL_ROOT = ROOT / "assets" / "original"
ORIG_IMG = ORIGINAL_ROOT / "images"
ORIG_VID = ORIGINAL_ROOT / "videos"

# (row_tag, basename candidates…) — first existing file wins.
IMAGE_SPECS: List[Tuple[str, Sequence[str]]] = [
    ("day1", ("IMG_6418.JPEG", "IMG_6418.jpg", "day1.jpg", "day1.JPEG")),
    ("day2", ("2252.JPEG", "2252.jpg", "day2.jpg", "day2.JPEG")),
    ("night1", ("IMG_8520.JPEG", "IMG_8520.jpg", "night1.jpg", "night1.JPEG")),
]

VIDEO_SPECS: List[Tuple[str, Sequence[str]]] = [
    ("arch", ("arch.mp4",)),
    ("deer", ("deer.mp4",)),
    ("jungle", ("jungle.mp4",)),
]

# ─── Showcase transforms (registry keys) ───────────────────────────────────────
TRANSFORMS: List[str] = [
    "kmeans_cluster",
    "enhanced_cluster",
    "edge_pop",
    "fourier_animate",
    "cartoon_combo",
]

# Image output: uniform canvas for README table alignment.
IMG_OUT_W = 800
IMG_OUT_H = 600
CENTER_CROP = True  # False → plain resize-to-width (no cropping)

# GIF cells (seven columns × small width keeps README usable).
GIF_CELL_W = 240
GIF_CELL_H = 135
GIF_FPS = 12

# Timeline: originals are assumed pre-trimmed — read entire file from t=0.
# ``GIF_START_S`` lets you skip a leader if needed; kept 0 by default.
GIF_START_S = 0.0
# Guardrail: split long accidental masters (0 = unlimited).
GIF_MAX_SECONDS: float = 0.0

JPEG_QUALITY = 85

ASSETS_IMG = ROOT / "assets" / "images"
ASSETS_VID = ROOT / "assets" / "video"


def _resolve_master(candidates: Sequence[str], *, kind: str) -> Optional[Path]:
    bases: Iterable[Path]
    if kind == "image":
        bases = (ORIG_IMG, ORIGINAL_ROOT)
    elif kind == "video":
        bases = (ORIG_VID, ORIGINAL_ROOT)
    else:
        raise ValueError(kind)
    for name in candidates:
        for base in bases:
            p = base / name
            if p.is_file():
                return p
    return None


def resolve_photos() -> List[Tuple[str, Path]]:
    out: List[Tuple[str, Path]] = []
    for tag, names in IMAGE_SPECS:
        p = _resolve_master(names, kind="image")
        if p is None:
            print(f"[WARN] No image master for '{tag}'. Tried: {names}")
        else:
            out.append((tag, p))
    return out


def resolve_videos() -> List[Tuple[str, Path]]:
    out: List[Tuple[str, Path]] = []
    for tag, names in VIDEO_SPECS:
        p = _resolve_master(names, kind="video")
        if p is None:
            print(f"[WARN] No video master for '{tag}'. Tried: {names}")
        else:
            out.append((tag, p))
    return out


# ─── Helpers ──────────────────────────────────────────────────────────────────


def center_crop_resize(
    img: np.ndarray,
    out_w: int,
    out_h: int,
    do_crop: bool = True,
) -> np.ndarray:
    if not do_crop:
        h, w = img.shape[:2]
        scale = out_w / w
        return cv2.resize(
            img, (out_w, max(1, int(h * scale))), interpolation=cv2.INTER_AREA
        )

    h, w = img.shape[:2]
    target_ratio = out_w / out_h
    src_ratio = w / h

    if src_ratio > target_ratio:
        new_h = out_h
        new_w = max(1, int(w * (out_h / h)))
    else:
        new_w = out_w
        new_h = max(1, int(h * (out_w / w)))

    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    y0 = (new_h - out_h) // 2
    x0 = (new_w - out_w) // 2
    return resized[y0 : y0 + out_h, x0 : x0 + out_w]


def save_jpeg(img: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    size_kb = path.stat().st_size / 1024
    print(f"  {path.name}  ({img.shape[1]}x{img.shape[0]}, {size_kb:.0f} KB)")


def frames_to_gif(
    frames: list[np.ndarray],
    out_path: Path,
    source_fps: float,
    gif_fps: int,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp())
    tmp_mp4 = tmp / "clip.mp4"
    h, w = frames[0].shape[:2]
    sf = max(1.0, float(source_fps))

    writer = cv2.VideoWriter(str(tmp_mp4), cv2.VideoWriter_fourcc(*"mp4v"), sf, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()

    palette = tmp / "palette.png"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(tmp_mp4),
            "-vf",
            f"fps={gif_fps},palettegen=stats_mode=diff",
            str(palette),
        ],
        capture_output=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(tmp_mp4),
            "-i",
            str(palette),
            "-lavfi",
            f"fps={gif_fps}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3",
            str(out_path),
        ],
        capture_output=True,
    )

    if out_path.exists():
        size_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"  {out_path.name}  ({w}x{h}, {gif_fps}fps gif, {size_mb:.1f} MB)")
    else:
        print(f"  WARN: ffmpeg failed for {out_path.name}, using PIL fallback")
        _fallback_gif(frames, out_path, gif_fps)

    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()


def _fallback_gif(frames: list[np.ndarray], out_path: Path, fps: int) -> None:
    from PIL import Image

    pil_frames = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames]
    pil_frames[0].save(
        str(out_path),
        save_all=True,
        append_images=pil_frames[1:],
        duration=int(1000 / fps),
        loop=0,
        optimize=True,
    )
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"  {out_path.name}  (fallback, {size_mb:.1f} MB)")


def _read_clip(
    path: Path, start_s: float, max_seconds: float
) -> Tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return [], 30.0
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_frame = min(int(max(0.0, start_s) * fps), max(0, total - 1))
    remaining = max(0, total - start_frame)
    if max_seconds > 0:
        n_requested = min(remaining, int(max_seconds * fps))
    else:
        n_requested = remaining

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frames: list[np.ndarray] = []
    for _ in range(max(0, n_requested)):
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    return frames, fps


def _transform_params(name: str) -> dict:
    p = dict(cfg.TRANSFORM_PARAMS.get(name, {}))
    if name == "fourier_animate" and "style" not in p:
        p["style"] = cfg.FOURIER_PARAMS.get("style", "anime_bold")
    if name == "cartoon_combo":
        p.setdefault("fourier_params", dict(cfg.FOURIER_PARAMS))
        p.setdefault("kmeans_params", dict(cfg.KMEANS_PARAMS))
        p.setdefault("edge_pop_params", dict(cfg.EDGE_POP_PARAMS))
    return p


# ─── Image showcase ──────────────────────────────────────────────────────────


def build_image_assets(photos: List[Tuple[str, Path]]) -> None:
    print("\n=== Image assets ===\n")
    if not photos:
        print("  No image masters resolved — skipping images.")
        return

    device = detect_torch_device()
    transforms = {
        name: get_transform(name, **_transform_params(name)) for name in TRANSFORMS
    }

    for tag, photo_path in photos:
        frame = cv2.imread(str(photo_path))
        if frame is None:
            print(f"  SKIP unreadable {photo_path}")
            continue

        tile = center_crop_resize(frame, IMG_OUT_W, IMG_OUT_H, do_crop=CENTER_CROP)
        save_jpeg(tile, ASSETS_IMG / f"original_{tag}.jpg")

        for tname, transform in transforms.items():
            animated = transform.process([frame], device=device)[0]
            tile = center_crop_resize(
                animated, IMG_OUT_W, IMG_OUT_H, do_crop=CENTER_CROP
            )
            save_jpeg(tile, ASSETS_IMG / f"{tname}_{tag}.jpg")
            transform.reset_state()


# ─── Video GIF showcase ──────────────────────────────────────────────────────


def build_video_assets(videos: List[Tuple[str, Path]]) -> None:
    print("\n=== Video GIF assets ===\n")
    if not videos:
        print("  No video masters resolved — skipping videos.")
        return

    device = detect_torch_device()

    for tag, video_path in videos:
        raw_frames, fps = _read_clip(video_path, GIF_START_S, GIF_MAX_SECONDS)
        if not raw_frames:
            print(f"  SKIP {video_path} (cannot read)")
            continue
        dur = len(raw_frames) / max(fps, 1e-6)
        print(
            f"  {tag}: {len(raw_frames)} frames, ~{dur:.2f}s @ {fps:.0f}fps — {video_path.name}"
        )

        orig_cells = [
            center_crop_resize(f, GIF_CELL_W, GIF_CELL_H, do_crop=CENTER_CROP)
            for f in raw_frames
        ]
        frames_to_gif(orig_cells, ASSETS_VID / f"{tag}_original.gif", fps, GIF_FPS)

        for tname in TRANSFORMS:
            transform = get_transform(tname, **_transform_params(tname))
            animated: list[np.ndarray] = []
            bs = 16
            for i in tqdm(
                range(0, len(raw_frames), bs),
                desc=f"    {tname}",
                unit="batch",
            ):
                animated.extend(
                    transform.process(raw_frames[i : i + bs], device=device)
                )

            cells = [
                center_crop_resize(a, GIF_CELL_W, GIF_CELL_H, do_crop=CENTER_CROP)
                for a in animated
            ]
            frames_to_gif(cells, ASSETS_VID / f"{tag}_{tname}.gif", fps, GIF_FPS)
            transform.reset_state()


def main() -> None:
    photos = resolve_photos()
    videos = resolve_videos()
    if ORIGINAL_ROOT.is_dir():
        print(f"Masters rooted at {ORIGINAL_ROOT.relative_to(ROOT)}")
    else:
        print(
            f"[WARN] {ORIGINAL_ROOT} missing — copy masters per assets/original/README.md"
        )

    build_image_assets(photos)
    build_video_assets(videos)

    print(
        "\nDone. Outputs:",
        ASSETS_IMG.relative_to(ROOT),
        "&",
        ASSETS_VID.relative_to(ROOT),
    )


if __name__ == "__main__":
    main()
