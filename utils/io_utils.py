import random
from pathlib import Path
from typing import Iterator, Optional, Sequence

import cv2
import numpy as np

DEFAULT_PREVIEW_HEIGHT = 480


def resize_frame(frame: np.ndarray, target_height: int = 720) -> np.ndarray:
    """Resize a frame while preserving aspect ratio."""
    height, width = frame.shape[:2]
    scale = target_height / float(max(height, 1))
    new_width = max(1, int(width * scale))
    return cv2.resize(frame, (new_width, target_height), interpolation=cv2.INTER_AREA)


# Backward compatibility alias
def resize_to_height(frame: np.ndarray, target_height: int = 720) -> np.ndarray:
    """Deprecated: use resize_frame."""
    return resize_frame(frame, target_height)


def label_frame(frame: np.ndarray, label: str) -> np.ndarray:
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


def prepare_display_frame(
    frame: np.ndarray,
    target_height: int = DEFAULT_PREVIEW_HEIGHT,
    label: Optional[str] = None,
) -> np.ndarray:
    resized = resize_frame(frame, target_height)
    if label:
        resized = label_frame(resized, label)
    return resized


def capture_random_frame(video_path: Path) -> Optional[np.ndarray]:
    """Return a random frame from the video or None if capture fails."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return None

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    position = random.randrange(frame_count) if frame_count else 0

    capture.set(cv2.CAP_PROP_POS_FRAMES, float(position))
    success, frame = capture.read()
    capture.release()
    if not success:
        return None
    return frame


def iterate_images_in_folder(folder: Path, extensions: Sequence[str]) -> Iterator[Path]:
    """Yield image paths in a folder matching given extensions."""
    exts = {ext.lower() for ext in extensions}
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() in exts:
            yield p


def iterate_videos_in_folder(folder: Path, extensions: Sequence[str]) -> Iterator[Path]:
    """Yield video paths in a folder matching given extensions."""
    exts = {ext.lower() for ext in extensions}
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() in exts:
            yield p


# Backward compatibility alias
def iter_images_in_folder(folder: Path, extensions: Sequence[str]) -> Sequence[Path]:
    return list(iterate_images_in_folder(folder, extensions))


def safe_mkdir(path: Path) -> None:
    """Create a directory (and parents) if it doesn't exist."""
    path.mkdir(parents=True, exist_ok=True)
