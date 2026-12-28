"""Photo in, clean cut-out out. The slow part runs once for each photo."""

import hashlib
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from mouse.core.errors import Cancelled, MouseError
from mouse.core.paths import ROOT, cache_folder
from mouse.core.photo import Photo
from mouse.core.process import ErrorReader, start, stop
from mouse.cutout.edges import clean_edge_colours
from mouse.cutout.model import has_clear_object

MODEL = "birefnet-v2"
WORKER_FLAG = "--find-object"  # how the packaged app is asked to be the worker


def cut_out(photo: Photo) -> tuple[np.ndarray, np.ndarray]:
    """Return (colours with clean edges, mask)."""
    if photo.alpha is not None:
        return photo.rgb, photo.alpha
    mask = find_mask(photo)
    if not has_clear_object(mask):
        raise MouseError("No clear object was found in this photo. Try a photo with one object that stands out.")
    return clean_edge_colours(photo.rgb, mask), mask


def find_mask(photo: Photo, cancel: threading.Event | None = None) -> np.ndarray:
    """The object's mask, which may be empty. Uses the photo's own transparency if it has any."""
    if photo.alpha is not None:
        return photo.alpha
    key = hashlib.sha256(f"{MODEL} v2 {photo.rgb.shape}".encode() + photo.rgb.tobytes()).hexdigest()
    saved = cache_folder("cutout") / f"{key}.png"
    mask = _read(saved)
    if mask is None or mask.shape != photo.rgb.shape[:2]:
        mask = _run_model(photo.rgb, cancel)
        unfinished = saved.with_suffix(".tmp")
        unfinished.write_bytes(cv2.imencode(".png", mask)[1].tobytes())
        unfinished.replace(saved)
    return mask


def look_closer(rgb: np.ndarray, mask: np.ndarray, cancel: threading.Event | None = None) -> np.ndarray:
    """Search again, only around the area kept in `mask`, so the model sees it bigger.

    If that area is nearly the whole photo, a mirrored copy gives a second opinion instead.
    """
    height, width = mask.shape
    rows, columns = np.flatnonzero((mask > 127).any(axis=1)), np.flatnonzero((mask > 127).any(axis=0))
    if len(rows) == 0:
        top, bottom, left, right = height // 8, height - height // 8, width // 8, width - width // 8
    else:
        extra = max(8, round(0.08 * max(rows[-1] - rows[0], columns[-1] - columns[0])))
        top, bottom = max(0, rows[0] - extra), min(height, rows[-1] + 1 + extra)
        left, right = max(0, columns[0] - extra), min(width, columns[-1] + 1 + extra)
    if (bottom - top) * (right - left) > 0.85 * height * width:
        return _run_model(rgb[:, ::-1].copy(), cancel)[:, ::-1].copy()
    found = np.zeros_like(mask)
    found[top:bottom, left:right] = _run_model(rgb[top:bottom, left:right].copy(), cancel)
    return found


def look_inside(rgb: np.ndarray, box: tuple[int, int, int, int], kept: np.ndarray, cancel: threading.Event | None = None) -> np.ndarray:
    """Search only inside a box the user drew: left, top, right, bottom in photo pixels.

    `kept` is the mask so far. If most of it is outside the box, it is the wrong object, so its part in the box is hidden first.
    """
    height, width = rgb.shape[:2]
    extra = round(0.03 * max(box[2] - box[0], box[3] - box[1]))  # nobody draws exactly along the object
    left, top, right, bottom = max(0, box[0] - extra), max(0, box[1] - extra), min(width, box[2] + extra), min(height, box[3] + extra)
    found = np.zeros((height, width), np.uint8)
    piece, solid = rgb[top:bottom, left:right].copy(), kept > 127
    wrong = solid[top:bottom, left:right]
    if wrong.any() and wrong.sum() < 0.5 * solid.sum():
        side = 2 * round(0.004 * max(height, width)) + 3
        wrong = cv2.dilate(wrong.astype(np.uint8), np.ones((side, side), np.uint8)) > 0  # its soft edge too
        piece = _painted_over(piece, wrong)
    else:
        wrong = np.zeros_like(wrong)
    result = _run_model(piece, cancel)
    result[wrong] = 0
    found[top:bottom, left:right] = result
    return found


def _painted_over(rgb: np.ndarray, hidden: np.ndarray) -> np.ndarray:
    """Fill the hidden area with the blurred colours around it, nearest first."""
    result, missing = rgb.copy(), hidden.copy()
    colours, known = rgb.astype(np.float32) * ~hidden[..., None], (~hidden).astype(np.float32)
    size = 9
    while missing.any() and size < 4 * max(hidden.shape):
        weight = cv2.blur(known, (size, size))
        reached = missing & (weight > 0.02)
        result[reached] = np.rint(cv2.blur(colours, (size, size))[reached] / weight[reached][:, None])
        missing &= ~reached
        size = size * 2 + 1
    return result


def _run_model(rgb: np.ndarray, cancel: threading.Event | None) -> np.ndarray:
    frozen = getattr(sys, "frozen", False)
    program = [sys.executable, WORKER_FLAG] if frozen else [sys.executable, "-m", "mouse.cutout.worker"]
    with tempfile.TemporaryDirectory(prefix="mouse-") as folder:
        photo, target = Path(folder) / "photo.npy", Path(folder) / "mask.png"
        np.save(photo, rgb)
        process = start([*program, MODEL, photo, target], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        errors = ErrorReader(process)
        try:
            while process.poll() is None:
                if cancel is not None and cancel.is_set():
                    raise Cancelled
                time.sleep(0.03)
        finally:
            stop(process)
        mask = _read(target)
        if process.returncode == 0 and mask is not None:
            return mask
        if process.returncode == 3:
            raise MouseError(errors.text())
        raise MouseError("The object could not be cut out. Your computer may be low on memory. Close other apps and try again.")


def _read(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
