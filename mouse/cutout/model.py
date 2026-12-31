"""Finds the main object in a photo, offline, with a bundled ONNX model."""

import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from mouse.core.errors import Cancelled, MouseError
from mouse.core.onnx import onnxruntime as ort
from mouse.cutout.find import find_object

INPUT_SIZE = 1024


@dataclass(frozen=True)
class ModelSpec:
    file_name: str
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    needs_sigmoid: bool


MODELS = {
    "birefnet-v2": ModelSpec("birefnet-v2-dis5k.onnx", (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), True),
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
        options = ort.SessionOptions()
        options.enable_cpu_mem_arena = options.enable_mem_pattern = False  # uses less memory at once
        self._session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self._run_options: ort.RunOptions | None = None
        self._cancelled = threading.Event()

    def cancel(self) -> None:
        """Stop find_object() from another thread."""
        self._cancelled.set()
        options = self._run_options
        if options is not None:
            options.terminate = True

    def find_object(self, rgb: np.ndarray) -> np.ndarray:
        """Return the finished mask: uint8, same size as the photo, 255 is solid."""
        self._cancelled.clear()
        return find_object(rgb, self._look, INPUT_SIZE)

    def _look(self, rgb: np.ndarray) -> np.ndarray:
        """One run of the model: how likely each pixel is the object, from 0 to 1."""
        self._run_options = ort.RunOptions()
        if self._cancelled.is_set():
            raise Cancelled
        way = cv2.INTER_AREA if max(rgb.shape) > INPUT_SIZE else cv2.INTER_CUBIC
        small = cv2.resize(rgb, (INPUT_SIZE, INPUT_SIZE), interpolation=way)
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
            result = 1 / (1 + np.exp(-result.astype(np.float32)))
        height, width = rgb.shape[:2]
        return np.clip(cv2.resize(result, (width, height), interpolation=cv2.INTER_CUBIC), 0, 1)


def has_clear_object(mask: np.ndarray) -> bool:
    """False if the model found almost nothing, or was unsure about most of what it found."""
    solid = float((mask > 200).mean())
    maybe = float((mask > 40).mean())
    return solid > 0.005 and solid > 0.5 * maybe
