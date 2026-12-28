"""Edge controls for a cut-out mask. Sizes are fractions of the photo's shorter side."""

import cv2
import numpy as np


def adjust_edges(mask: np.ndarray, smooth: float = 0, feather: float = 0, grow: float = 0,
                 side: int | None = None) -> np.ndarray:  # fmt: skip
    """Smooth bumps, then grow (or shrink, if negative), then feather. All zero changes nothing.

    When `mask` is only a piece of the photo, `side` is the whole photo's shorter side.
    """
    if not (smooth or feather or grow):
        return mask
    side = side or min(mask.shape)
    soft = mask.astype(np.float32) / 255
    if smooth:
        # Blur away the bumps, then steepen the edge back to about its old sharpness.
        sigma = smooth * side
        soft = np.clip((_blur(soft, sigma) - 0.5) * max(1.0, 2 * sigma) + 0.5, 0, 1)
    if grow:
        radius = max(1, round(abs(grow) * side))
        disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        # Outside the photo counts as "same as the edge", so an object that
        # touches the photo's side is not eaten away there.
        soft = (cv2.dilate if grow > 0 else cv2.erode)(soft, disc, borderType=cv2.BORDER_REPLICATE)
    if feather:
        soft = _blur(soft, feather * side)
    return np.rint(soft * 255).astype(np.uint8)


def _blur(image: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(image, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)


def edge_reach(side: int, smooth: float, feather: float, grow: float) -> int:
    """How many pixels away a change to the mask can still be felt."""
    return int(np.ceil(4 * side * (smooth + feather) + abs(grow) * side)) + 4 if smooth or feather or grow else 0
