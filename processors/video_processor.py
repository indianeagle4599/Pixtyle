import queue
import random
import threading
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from tqdm import tqdm

from processors.registry import get_transform, list_transforms
from transforms.fourier_animate import DEFAULT_STYLE
from utils.io_utils import (
    DEFAULT_PREVIEW_HEIGHT,
    capture_random_frame,
    prepare_display_frame,
)
from utils.tensor_utils import detect_torch_device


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


class VideoProcessor:
    """Top-level video processor that manages reading, batching, and writing."""

    def __init__(
        self,
        transform_name: str = "fourier_animate",
        transform_params: Optional[dict] = None,
        device: Optional["torch.device"] = None,
        batch_size: int = 64,
        use_async_writer: bool = True,
        writer_queue_size: int = 64,
        style: str = DEFAULT_STYLE,
    ) -> None:
        params = dict(transform_params) if transform_params else {}
        if transform_name == "fourier_animate" and "style" not in params:
            params["style"] = style
        self.transform = get_transform(transform_name, **params)
        self.transform_name = transform_name
        self.transform_params = params
        self.device = device if device is not None else detect_torch_device()
        self.batch_size = batch_size
        self.use_async_writer = use_async_writer
        self.writer_queue_size = writer_queue_size

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        return self.process_batch([frame])[0]

    def process_batch(self, frames: Sequence[np.ndarray]) -> List[np.ndarray]:
        return self.transform.process(frames, device=self.device)

    def preview_random_frames(
        self,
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
                        frame = capture_random_frame(random.choice(candidates))
                        if frame is not None:
                            break
                    if frame is not None:
                        batch_frames.append(frame)
                if not batch_frames:
                    break

                processed_batch = self.process_batch(batch_frames)

                for original, processed in zip(batch_frames, processed_batch):
                    diff = cv2.absdiff(processed, original)

                    dmin, dmax = float(diff.min()), float(diff.max())
                    print(f"Difference range: {dmin} .. {dmax}")
                    if dmax > dmin:
                        diff_norm = ((diff - dmin) / (dmax - dmin) * 255).astype(np.uint8)
                    else:
                        diff_norm = np.zeros_like(diff, dtype=np.uint8)

                    od = prepare_display_frame(
                        original, target_height, label="Original"
                    )
                    pd = prepare_display_frame(
                        processed, target_height, label="Processed"
                    )
                    dd = prepare_display_frame(
                        diff_norm, target_height, label="Difference"
                    )

                    stacked = np.hstack((od, pd, dd))
                    cv2.imshow(window_name, stacked)

                    key = cv2.waitKey(0) & 0xFF
                    if key in {ord("q"), 27} or cv2.getWindowProperty(
                        window_name, cv2.WND_PROP_VISIBLE
                    ) < 1:
                        return
        finally:
            cv2.destroyWindow(window_name)

    def process_video(
        self,
        video_path: Union[str, Path],
        output_root: Optional[Union[str, Path]] = None,
        suffix: str = "processed",
        preview: bool = False,
        preview_height: int = DEFAULT_PREVIEW_HEIGHT,
        display: bool = False,
        batch_size: Optional[int] = None,
        writer_queue_size: Optional[int] = None,
        use_async_writer: Optional[bool] = None,
    ) -> Path:
        """Read a video frame by frame, process each image, and save a new mp4."""

        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video path does not exist: {video_path}")

        reset_fn = getattr(self.transform, "reset_state", None)
        if callable(reset_fn):
            reset_fn()

        if preview:
            self.preview_random_frames([video_path], target_height=preview_height)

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

        writer_flag = self.use_async_writer if use_async_writer is None else use_async_writer
        writer_cls = AsyncVideoWriter if writer_flag else DirectVideoWriter
        writer: Optional[Union[AsyncVideoWriter, DirectVideoWriter]] = None
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        progress = tqdm(
            total=frame_count if frame_count > 0 else None,
            desc=display_window,
        )
        pending_frames: List[np.ndarray] = []
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        batch = batch_size or self.batch_size
        queue_size = writer_queue_size or self.writer_queue_size

        try:
            while True:
                success, frame = capture.read()
                if not success:
                    break

                pending_frames.append(frame)
                if len(pending_frames) < batch:
                    continue

                processed_batch = self.process_batch(pending_frames)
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
                        max_queue_size=queue_size,
                    )

                writer.write_batch(processed_batch)
                progress.update(len(processed_batch))

                if display:
                    for proc in processed_batch:
                        display_frame = prepare_display_frame(
                            proc, preview_height, label="Processed"
                        )
                        cv2.imshow(display_window, display_frame)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            raise KeyboardInterrupt()
        except KeyboardInterrupt:
            pass
        finally:
            if pending_frames:
                processed_batch = self.process_batch(pending_frames)
                if processed_batch:
                    if writer is None:
                        height, width = processed_batch[0].shape[:2]
                        writer = writer_cls(
                            output_file,
                            fourcc,
                            float(fps),
                            (width, height),
                            max_queue_size=queue_size,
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


__all__ = [
    "VideoProcessor",
    "AsyncVideoWriter",
    "DirectVideoWriter",
    "list_transforms",
]
