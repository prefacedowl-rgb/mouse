"""From photo to finished mask: look at everything, look again up close, tidy up, then fit the edges."""

from collections.abc import Callable

import cv2
import numpy as np

from mouse.cutout.sharpen import sharpen_edges

Look = Callable[[np.ndarray], np.ndarray]  # a photo in, how likely each pixel is the object (0 to 1) out
ROOM = 0.1  # space left around the object when looking closer
WORTH_IT = 0.8  # look closer only if the object fills less of the photo than this
SAME_OBJECT = 0.8  # how much both looks must agree


def find_object(rgb: np.ndarray, look: Look, model_side: int) -> np.ndarray:
    """The object's mask: uint8, same size as the photo, 255 is solid."""
    soft = look(rgb)
    box = _box_around(soft)
    if box is not None:
        top, bottom, left, right = box
        if (bottom - top) * (right - left) < WORTH_IT * soft.size:
            near = look(rgb[top:bottom, left:right])
            if _agreement(near, soft[top:bottom, left:right]) >= SAME_OBJECT:
                near = sharpen_edges(rgb[top:bottom, left:right], tidy(near), model_side)
                result = np.zeros_like(soft)
                result[top:bottom, left:right] = near
                return _to_bytes(result)
    return _to_bytes(sharpen_edges(rgb, tidy(soft), model_side))


def _box_around(soft: np.ndarray) -> tuple[int, int, int, int] | None:
    solid = soft > 0.3
    rows, columns = np.flatnonzero(solid.any(axis=1)), np.flatnonzero(solid.any(axis=0))
    if len(rows) == 0:
        return None
    extra = max(16, round(ROOM * max(rows[-1] - rows[0], columns[-1] - columns[0])))
    height, width = soft.shape
    return max(0, rows[0] - extra), min(height, rows[-1] + 1 + extra), max(0, columns[0] - extra), min(width, columns[-1] + 1 + extra)


def _agreement(a: np.ndarray, b: np.ndarray) -> float:
    either = np.maximum(a, b).sum()
    return float(np.minimum(a, b).sum() / either) if either else 0.0


def tidy(soft: np.ndarray) -> np.ndarray:
    """Make the inside solid and the outside empty. Only a band along the edge may be see-through."""
    solid = (soft > 0.5).astype(np.uint8)
    if not solid.any():
        return soft
    solid = _without_specks(solid)
    band = max(3, round(0.006 * max(soft.shape)))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1, 2 * band + 1))
    inside = cv2.erode(solid, disc, borderType=cv2.BORDER_REPLICATE) > 0
    outside = cv2.dilate(solid, disc) == 0
    result = soft.copy()
    result[inside], result[outside] = 1, 0
    return result


def _without_specks(solid: np.ndarray) -> np.ndarray:
    """Drop loose bits, and close pinholes, that are tiny compared with the object."""
    for value in (1, 0):
        count, labels, stats, _ = cv2.connectedComponentsWithStats((solid == value).astype(np.uint8), connectivity=8 if value else 4)
        sizes = stats[:, cv2.CC_STAT_AREA].copy()
        sizes[0] = 0
        if value:
            whole = sizes.max()
        tiny = sizes < (0.002 if value else 0.0001) * whole
        tiny[0] = False
        solid = np.where(tiny[labels], 1 - value, solid).astype(np.uint8)
    return solid


def _to_bytes(soft: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(soft, 0, 1) * 255).astype(np.uint8)
