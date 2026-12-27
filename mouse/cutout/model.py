"""Finds the main object in a photo, offline, with a bundled ONNX model."""

import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from mouse.core.errors import Cancelled, MouseError

INPUT_SIZE = 1024


@dataclass(frozen=True)
class ModelSpec:
    file_name: str
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    needs_sigmoid: bool


MODELS = {
    "birefnet-lite": ModelSpec("birefnet-lite.onnx", (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), True),
    "isnet": ModelSpec("isnet-general-use.onnx", (0.5, 0.5, 0.5), (1.0, 1.0, 1.0), False),
}


class CutoutModel:
    """Keep one of these while cutting out, then drop it to free its memory."""

    def __init__(self, name: str, folder: Path):
        self.spec = MODELS[name]
        path = folder / self.spec.file_name
        if not path.is_file():
            raise MouseError(f"The cut-out model is missing ({path}). Install Mouse again.")
        self._session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self._run_options: ort.RunOptions | None = None
        self._cancelled = threading.Event()

    def cancel(self) -> None:
        """Stop find_object() from another thread."""
        self._cancelled.set()
        options = self._run_options
        if options is not None:
            options.terminate = True

    def find_object(self, rgb: np.ndarray) -> np.ndarray:
        """Return the object's mask: uint8, same size as the photo, 255 is solid."""
        self._cancelled.clear()
        self._run_options = ort.RunOptions()
        small = cv2.resize(rgb, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
        tensor = (small.astype(np.float32) / 255 - np.float32(self.spec.mean)) / np.float32(self.spec.std)
        inputs = {self._session.get_inputs()[0].name: tensor.transpose(2, 0, 1)[None]}
        output = self._session.get_outputs()[0].name
        try:
            result = self._session.run([output], inputs, self._run_options)[0][0, 0]
        except Exception as error:
            if self._cancelled.is_set():
                raise Cancelled from None
            raise MouseError("The object could not be cut out. Close other apps and try again.") from error
        finally:
            self._run_options = None
        if self._cancelled.is_set():
            raise Cancelled
        if self.spec.needs_sigmoid:
            result = 1 / (1 + np.exp(-result))
        height, width = rgb.shape[:2]
        mask = cv2.resize(result, (width, height), interpolation=cv2.INTER_CUBIC)
        return np.rint(np.clip(mask, 0, 1) * 255).astype(np.uint8)


def has_clear_object(mask: np.ndarray) -> bool:
    """False if the model found almost nothing, or was unsure about most of what it found."""
    solid = float((mask > 200).mean())
    maybe = float((mask > 40).mean())
    return solid > 0.005 and solid > 0.5 * maybe
