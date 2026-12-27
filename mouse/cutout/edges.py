"""Removes leftover background colour from edge pixels, so cut-outs have no halo.

A see-through edge pixel in a photo is a mix of object and background. This
estimates the object's own colour there, using the "blur fusion" method from
Forte, "Approximate Fast Foreground Colour Estimation" (ICIP 2021). One change:
nearly solid and nearly empty pixels count for more, which leaves less tint.
"""

import cv2
import numpy as np

POWER = 3


def clean_edge_colours(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return the photo with object colours at the edges. Solid pixels are unchanged."""
    side = min(mask.shape)
    image = rgb.astype(np.float32) / 255
    alpha = (mask.astype(np.float32) / 255)[..., None]
    wide, narrow = max(3, side // 12) | 1, max(3, side // 170) | 1
    front, back = _estimate(image, image, image, alpha, wide)
    front, _ = _estimate(image, front, back, alpha, narrow)
    cleaned = np.rint(front * 255).astype(np.uint8)
    return np.where(mask[..., None] == 255, rgb, cleaned)


def _estimate(image, front, back, alpha, size):
    def blur(x):
        out = cv2.blur(x, (size, size))
        return out if out.ndim == 3 else out[..., None]

    tiny = 1e-5
    front_weight, back_weight = alpha**POWER, (1 - alpha) ** POWER
    front_blur = blur(front * front_weight) / (blur(front_weight) + tiny)
    back_blur = blur(back * back_weight) / (blur(back_weight) + tiny)
    front = front_blur + alpha * (image - alpha * front_blur - (1 - alpha) * back_blur)
    return np.clip(front, 0, 1), back_blur
