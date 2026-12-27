"""Photo in, clean cut-out out. The slow part runs once for each photo."""

import hashlib
from pathlib import Path

import cv2
import numpy as np

from mouse.core.errors import MouseError
from mouse.core.paths import MODELS, cache_folder
from mouse.core.photo import Photo
from mouse.cutout.edges import clean_edge_colours
from mouse.cutout.model import CutoutModel, has_clear_object

MODEL = "birefnet-lite"


def cut_out(photo: Photo) -> tuple[np.ndarray, np.ndarray]:
    """Return (colours with clean edges, mask)."""
    if photo.alpha is not None:
        return photo.rgb, photo.alpha
    key = hashlib.sha256(f"{MODEL} v1 {photo.rgb.shape}".encode() + photo.rgb.tobytes()).hexdigest()
    saved = cache_folder("cutout") / f"{key}.png"
    mask = _read(saved)
    if mask is None or mask.shape != photo.rgb.shape[:2]:
        mask = CutoutModel(MODEL, MODELS).find_object(photo.rgb)
        unfinished = saved.with_suffix(".tmp")
        unfinished.write_bytes(cv2.imencode(".png", mask)[1].tobytes())
        unfinished.replace(saved)
    if not has_clear_object(mask):
        raise MouseError("No clear object was found in this photo. Try a photo with one object that stands out.")
    return clean_edge_colours(photo.rgb, mask), mask


def _read(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
