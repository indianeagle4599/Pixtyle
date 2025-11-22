from pathlib import Path
from typing import List, Optional, Sequence, Union

import cv2
import numpy as np

from processors.registry import get_transform
from transforms.fourier_animate import DEFAULT_STYLE
from utils.io_utils import iter_images_in_folder
from utils.tensor_utils import detect_torch_device


class ImageProcessor:
    """Processor for single images or folders of images."""

    def __init__(
        self,
        transform_name: str = "fourier_animate",
        transform_params: Optional[dict] = None,
        device: Optional["torch.device"] = None,
        style: str = DEFAULT_STYLE,
    ) -> None:
        params = dict(transform_params) if transform_params else {}
        if transform_name == "fourier_animate" and "style" not in params:
            params["style"] = style
        self.transform = get_transform(transform_name, **params)
        self.transform_name = transform_name
        self.transform_params = params
        self.device = device if device is not None else detect_torch_device()

    def process_image(
        self,
        image: Union[str, Path, np.ndarray],
        output_path: Optional[Union[str, Path]] = None,
    ) -> np.ndarray:
        frame: np.ndarray
        if isinstance(image, np.ndarray):
            frame = image
        else:
            frame = cv2.imread(str(image))
            if frame is None:
                raise FileNotFoundError(f"Unable to read image at {image}")

        processed = self.transform.process([frame], device=self.device)[0]

        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(output_path), processed)

        return processed

    def process_folder(
        self,
        input_dir: Union[str, Path],
        output_dir: Optional[Union[str, Path]] = None,
        batch_size: int = 16,
        extensions: Sequence[str] = (".jpg", ".jpeg", ".png", ".bmp", ".tiff"),
        overwrite: bool = False,
    ) -> List[Path]:
        input_dir = Path(input_dir)
        if not input_dir.exists():
            raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

        target_root = Path(output_dir) if output_dir else input_dir.parent / (
            input_dir.name + "_processed"
        )
        target_root.mkdir(parents=True, exist_ok=True)

        image_paths = iter_images_in_folder(input_dir, extensions)
        written: List[Path] = []

        batch: List[np.ndarray] = []
        batch_targets: List[Path] = []

        for image_path in image_paths:
            target_path = target_root / image_path.name
            if target_path.exists() and not overwrite:
                continue

            frame = cv2.imread(str(image_path))
            if frame is None:
                continue

            batch.append(frame)
            batch_targets.append(target_path)

            if len(batch) >= batch_size:
                written.extend(self._flush_batch(batch, batch_targets))
                batch.clear()
                batch_targets.clear()

        if batch:
            written.extend(self._flush_batch(batch, batch_targets))

        return written

    def _flush_batch(
        self, frames: List[np.ndarray], targets: List[Path]
    ) -> List[Path]:
        outputs = self.transform.process(frames, device=self.device)
        for out, target in zip(outputs, targets):
            target.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(target), out)
        return list(targets)


__all__ = ["ImageProcessor"]
