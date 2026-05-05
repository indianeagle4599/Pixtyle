import json
import queue
import random
import shutil
import subprocess
import threading
import uuid
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from tqdm import tqdm

from processors.registry import get_transform, list_transforms
from transforms import TransformBase
from transforms.fourier_animate import DEFAULT_STYLE
from utils.io_utils import (
    DEFAULT_PREVIEW_HEIGHT,
    capture_random_frame,
    prepare_display_frame,
)
from utils.temporal_core import SceneChangeDetector
from utils.tensor_utils import detect_torch_device

TEMP_ROOT = Path(".vid_temp")
TEMP_AUDIO = TEMP_ROOT / "audio"
TEMP_VIDEO_RAW = TEMP_ROOT / "video_raw"
TEMP_VIDEO_PROCESSED = TEMP_ROOT / "video_processed"
TEMP_SCENE_DATA = TEMP_ROOT / "scene_data"
TEMP_DEBUG_FRAMES = TEMP_ROOT / "debug_frames"


def _ensure_temp_dirs() -> None:
    for path in (
        TEMP_ROOT,
        TEMP_AUDIO,
        TEMP_VIDEO_RAW,
        TEMP_VIDEO_PROCESSED,
        TEMP_SCENE_DATA,
        TEMP_DEBUG_FRAMES,
    ):
        path.mkdir(parents=True, exist_ok=True)


_ensure_temp_dirs()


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
        transform_name: Union[str, TransformBase] = "fourier_animate",
        transform_params: Optional[dict] = None,
        device: Optional["torch.device"] = None,
        batch_size: int = 64,
        use_async_writer: bool = True,
        writer_queue_size: int = 64,
        style: str = DEFAULT_STYLE,
        scene_change_params: Optional[dict] = None,
        save_intermediate: bool = False,
        keep_temp: bool = False,
        overwrite_original: bool = True,
        audio_merge: bool = True,
    ) -> None:
        params = dict(transform_params) if transform_params else {}
        if isinstance(transform_name, TransformBase):
            self.transform = transform_name
            self.transform_name = transform_name.__class__.__name__
            self.transform_params = getattr(transform_name, "params", params)
        else:
            if transform_name == "fourier_animate" and "style" not in params:
                params["style"] = style
            self.transform = get_transform(transform_name, **params)
            self.transform_name = transform_name
            self.transform_params = params
        self.device = device if device is not None else detect_torch_device()
        self.batch_size = batch_size
        self.use_async_writer = use_async_writer
        self.writer_queue_size = writer_queue_size
        detector_kwargs = scene_change_params or {}
        self.scene_detector = SceneChangeDetector(**detector_kwargs)
        self._prev_frame_for_scene: Optional[np.ndarray] = None
        self.save_intermediate = bool(save_intermediate)
        self.keep_temp = bool(keep_temp)
        self.overwrite_original = bool(overwrite_original)
        self.audio_merge = bool(audio_merge)
        self._scene_events: List[dict] = []
        self._current_run_token: Optional[str] = None
        self._temp_artifacts: List[Path] = []

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        return self.process_batch([frame])[0]

    def process_batch(self, frames: Sequence[np.ndarray]) -> List[np.ndarray]:
        return self.transform.process(frames, device=self.device)

    def _maybe_handle_scene_change(
        self, frame_idx: int, fps: float, frame: np.ndarray
    ) -> None:
        handler = getattr(self.transform, "handle_scene_change", None)
        change_detected = False
        if callable(handler):
            change_detected = bool(
                handler(self._prev_frame_for_scene, frame, self.scene_detector)
            )
        else:
            change_detected = self.scene_detector.is_change(
                self._prev_frame_for_scene, frame
            )
        if change_detected:
            event = {
                "frame": frame_idx,
                "time": float(frame_idx / fps) if fps else None,
            }
            self._scene_events.append(event)
            if self.save_intermediate:
                self._write_debug_frame(frame_idx, frame)
        self._prev_frame_for_scene = frame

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
                target_size: Optional[Tuple[int, int]] = None
                for _ in range(sample_batch_size):
                    frame = None
                    for _ in range(len(candidates)):
                        frame = capture_random_frame(random.choice(candidates))
                        if frame is not None:
                            break
                    if frame is not None:
                        if target_size is None:
                            target_size = frame.shape[:2]
                        elif frame.shape[:2] != target_size:
                            frame = cv2.resize(frame, (target_size[1], target_size[0]))
                        batch_frames.append(frame)
                if not batch_frames:
                    break

                processed_batch = self.process_batch(batch_frames)

                for original, processed in zip(batch_frames, processed_batch):
                    diff = cv2.absdiff(processed, original)

                    dmin, dmax = float(diff.min()), float(diff.max())
                    print(f"Difference range: {dmin} .. {dmax}")
                    if dmax > dmin:
                        diff_norm = ((diff - dmin) / (dmax - dmin) * 255).astype(
                            np.uint8
                        )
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
                    if (
                        key in {ord("q"), 27}
                        or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1
                    ):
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
        """Read a video frame by frame, process each image, and save a new mp4.

        Audio is extracted to .vid_temp/audio/, processed frames are rendered
        into .vid_temp/video_processed/<uuid>.mp4, and scene metadata lands in
        .vid_temp/scene_data/. Once audio is re-attached we atomically replace
        the final output so callers never observe partial files. Set
        save_intermediate=True to inspect .vid_temp/debug_frames/ or
        .vid_temp/video_raw/ artifacts after the run, and keep_temp=True to
        skip cleanup of the .vid_temp workspace.
        """

        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video path does not exist: {video_path}")

        base_output = Path(output_root) if output_root else video_path.parent
        target_root = (base_output / suffix) if suffix else base_output
        output_file = target_root / f"{video_path.stem}.mp4"
        if output_file.exists() and not self.overwrite_original:
            print(f"Videos: skipped as found ({output_file}).")
            return output_file

        if not self.keep_temp:
            # Remove artifacts from the previous run so stale audio/video does not linger.
            self._cleanup_temp_root()

        run_token = uuid.uuid4().hex
        self._current_run_token = run_token
        self._scene_events = []
        self._prev_frame_for_scene = None
        self._temp_artifacts = []

        reset_fn = getattr(self.transform, "reset_state", None)
        if callable(reset_fn):
            reset_fn()
        self.scene_detector.reset()

        if preview:
            self.preview_random_frames([video_path], target_height=preview_height)

        target_root.mkdir(parents=True, exist_ok=True)

        temp_silent = TEMP_VIDEO_PROCESSED / f"{run_token}.mp4"
        temp_with_audio = TEMP_VIDEO_PROCESSED / f"{run_token}_with_audio.mp4"
        audio_temp = TEMP_AUDIO / f"{run_token}.mka"
        scene_log_path = TEMP_SCENE_DATA / f"{run_token}.json"
        raw_copy = TEMP_VIDEO_RAW / f"{run_token}{video_path.suffix}"
        self._register_temp_paths(
            temp_silent, temp_with_audio, audio_temp, scene_log_path, raw_copy
        )

        if temp_silent.exists():
            temp_silent.unlink()
        if temp_with_audio.exists():
            temp_with_audio.unlink()
        if audio_temp.exists():
            audio_temp.unlink()
        if scene_log_path.exists():
            scene_log_path.unlink()

        if self.save_intermediate:
            shutil.copy2(video_path, raw_copy)

        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise RuntimeError(f"Unable to open video at {video_path}")

        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        display_window = f"Processing {video_path.name}"

        if self.audio_merge:
            # Extract original audio so we can reattach it after processing.
            self._extract_audio(video_path, audio_temp)

        if display:
            cv2.namedWindow(display_window, cv2.WINDOW_AUTOSIZE)

        writer_flag = (
            self.use_async_writer if use_async_writer is None else use_async_writer
        )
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
        frame_index = 0

        try:
            while True:
                success_read, frame = capture.read()
                if not success_read:
                    break

                self._maybe_handle_scene_change(frame_index, float(fps), frame)
                frame_index += 1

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
                        temp_silent,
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
                            temp_silent,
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

        final_temp = temp_silent
        if self.audio_merge:
            # Merge the preserved audio with the silent processed video.
            self._merge_audio(temp_silent, audio_temp, temp_with_audio)
            final_temp = temp_with_audio

        # Persist scene-cut metadata so users can review detector output.
        self._write_scene_log(scene_log_path, video_path, float(fps), frame_index)

        # Replace the real output only after audio merge + logging succeed.
        self._atomic_replace(final_temp, output_file)
        if not self.keep_temp:
            self._cleanup_temp_root()
        self._prev_frame_for_scene = None
        return output_file

    def _register_temp_paths(self, *paths: Path) -> None:
        for path in paths:
            if path is None:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            self._temp_artifacts.append(path)

    def _write_debug_frame(self, frame_idx: int, frame: np.ndarray) -> None:
        if not self._current_run_token:
            return
        debug_path = (
            TEMP_DEBUG_FRAMES / f"{self._current_run_token}_frame{frame_idx:06d}.png"
        )
        cv2.imwrite(str(debug_path), frame)
        self._temp_artifacts.append(debug_path)

    def _extract_audio(self, video_path: Path, audio_path: Path) -> None:
        """Dump the original audio track into .vid_temp/audio via ffmpeg."""
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-acodec",
            "copy",
            str(audio_path),
        ]
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"Audio extraction failed for {video_path}:\n{result.stderr.decode(errors='ignore')}"
            )

    def _merge_audio(
        self, silent_video: Path, audio_path: Path, output_path: Path
    ) -> None:
        """Re-attach preserved audio to the processed silent video."""
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(silent_video),
            "-i",
            str(audio_path),
            "-c:v",
            "copy",
            "-c:a",
            "copy",
            str(output_path),
        ]
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"Audio merge failed:\n{result.stderr.decode(errors='ignore')}"
            )

    def _write_scene_log(
        self,
        log_path: Path,
        video_path: Path,
        fps: float,
        total_frames: int,
    ) -> None:
        data = {
            "source": str(video_path),
            "fps": fps,
            "frames": total_frames,
            "scene_changes": self._scene_events,
        }
        with log_path.open("w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)

    def _atomic_replace(self, temp_file: Path, destination: Path) -> None:
        """Atomically place the processed file, backing up any previous output."""
        destination.parent.mkdir(parents=True, exist_ok=True)
        backup = destination.with_suffix(destination.suffix + ".bak")
        renamed = False
        if destination.exists():
            if not self.overwrite_original:
                raise FileExistsError(
                    f"Refusing to overwrite existing file: {destination}"
                )
            if backup.exists():
                backup.unlink()
            destination.rename(backup)
            renamed = True
        try:
            shutil.move(str(temp_file), str(destination))
        except Exception as exc:  # pragma: no cover
            if renamed and backup.exists():
                backup.rename(destination)
            raise RuntimeError(f"Failed to finalize output: {exc}") from exc
        else:
            if renamed and backup.exists():
                backup.unlink()

    def _cleanup_temp_root(self) -> None:
        """Remove the .vid_temp workspace so future runs start clean."""
        shutil.rmtree(TEMP_ROOT, ignore_errors=True)
        _ensure_temp_dirs()


__all__ = [
    "VideoProcessor",
    "FolderVideoProcessor",
    "process_video_folder",
    "AsyncVideoWriter",
    "DirectVideoWriter",
    "list_transforms",
]


class FolderVideoProcessor:
    """Batch processor that walks folders and processes every video found."""

    VIDEO_EXTENSIONS: Tuple[str, ...] = (".mp4", ".mov", ".avi", ".mkv", ".webm")

    def __init__(
        self,
        transform: Union[str, TransformBase] = "fourier_animate",
        transform_params: Optional[dict] = None,
        device: Optional["torch.device"] = None,
        **video_kwargs,
    ) -> None:
        self.video_processor = VideoProcessor(
            transform_name=transform,
            transform_params=transform_params,
            device=device,
            **video_kwargs,
        )

    def process(
        self,
        input_folder: Union[str, Path],
        output_root: Optional[Union[str, Path]] = None,
        suffix: Optional[str] = None,
        recurse: bool = True,
        **process_kwargs,
    ) -> List[Path]:
        input_root = Path(input_folder)
        if not input_root.exists():
            raise FileNotFoundError(f"Folder does not exist: {input_root}")
        walker = input_root.rglob("*") if recurse else input_root.glob("*")
        videos = sorted(
            p
            for p in walker
            if p.suffix.lower() in self.VIDEO_EXTENSIONS and p.is_file()
        )
        results: List[Path] = []
        if not videos:
            return results
        base_output = (
            Path(output_root)
            if output_root
            else input_root.parent / f"{input_root.name}_processed"
        )
        progress = tqdm(videos, desc="Videos", unit="video")
        for video_path in progress:
            rel_parent = video_path.parent.relative_to(input_root)
            target_root = base_output / rel_parent
            output_root_for_video = (target_root / suffix) if suffix else target_root
            output_file = output_root_for_video / f"{video_path.stem}.mp4"
            if output_file.exists() and not self.video_processor.overwrite_original:
                print(f"Videos: skipped as found ({output_file}).")
                continue
            processed = self.video_processor.process_video(
                video_path=video_path,
                output_root=target_root,
                suffix=suffix,
                **process_kwargs,
            )
            results.append(processed)
        return results


def process_video_folder(
    folder_path: Union[str, Path],
    transform: Union[str, TransformBase] = "fourier_animate",
    transform_params: Optional[dict] = None,
    processor_options: Optional[dict] = None,
    **kwargs,
) -> List[Path]:
    processor = FolderVideoProcessor(
        transform=transform,
        transform_params=transform_params,
        **(processor_options or {}),
    )
    return processor.process(folder_path, **kwargs)
