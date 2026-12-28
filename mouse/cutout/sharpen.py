"""Fits a mask to the real edges of the full-size photo.

The model sees a much smaller copy of the photo, so its edges are soft and
stepped once they are enlarged. Near the edge, this explains the mask by the
photo's own colours in small neighbourhoods (He, Sun and Tang, "Guided Image
Filtering", 2010). The result follows wires, handles and fur in the photo.
"""

import cv2
import numpy as np

CALM = 1e-3  # bigger ignores faint colour differences more
REACH = 1.5  # how far around to compare colours, in pixels the model saw
MOVE = 0.75  # how far an edge may move, in the same pixels
CRISP = 1.6


def sharpen_edges(rgb: np.ndarray, soft: np.ndarray, model_side: int) -> np.ndarray:
    """`soft` is the enlarged mask, 0 to 1, and `model_side` is how many pixels the model saw across it."""
    step = max(soft.shape) / model_side  # photo pixels for each pixel the model saw
    radius = max(2, round(REACH * step))
    unsure = ((soft > 0.02) & (soft < 0.98)).astype(np.uint8)
    size = 2 * radius + 1
    near = cv2.dilate(unsure, np.ones((size, size), np.uint8))
    if not near.any():
        return soft
    result, photo_type = soft.copy(), np.float64  # small differences of squares need the precision
    for top, bottom, left, right in _tiles(near, 768):
        reach = 2 * radius
        t, b, l, r = max(0, top - reach), min(soft.shape[0], bottom + reach), max(0, left - reach), min(soft.shape[1], right + reach)
        fitted = _guided(rgb[t:b, l:r].astype(photo_type) / 255, soft[t:b, l:r].astype(photo_type), radius)
        inside = slice(top - t, bottom - t), slice(left - l, right - l)
        part, mark = result[top:bottom, left:right], near[top:bottom, left:right] > 0
        part[mark] = fitted[inside][mark]
    result = np.clip((result - 0.5) * CRISP + 0.5, 0, 1)  # the fit alone is slightly too soft
    # The model knows better than the colours where the object ends, so an edge may only move a little.
    side = 2 * max(1, round(MOVE * step)) + 1
    around = np.ones((side, side), np.uint8)
    return np.clip(result, cv2.erode(soft, around), cv2.dilate(soft, around))


def _tiles(near: np.ndarray, side: int):
    height, width = near.shape
    for top in range(0, height, side):
        for left in range(0, width, side):
            bottom, right = min(height, top + side), min(width, left + side)
            if near[top:bottom, left:right].any():
                yield top, bottom, left, right


def _guided(photo: np.ndarray, soft: np.ndarray, radius: int) -> np.ndarray:
    def mean(x):
        return cv2.boxFilter(x, -1, (2 * radius + 1, 2 * radius + 1), borderType=cv2.BORDER_REFLECT)

    r, g, b = cv2.split(photo)
    mr, mg, mb, average = mean(r), mean(g), mean(b), mean(soft)
    # How the colours vary together in each neighbourhood...
    rr, gg, bb = mean(r * r) - mr * mr + CALM, mean(g * g) - mg * mg + CALM, mean(b * b) - mb * mb + CALM
    rg, rb, gb = mean(r * g) - mr * mg, mean(r * b) - mr * mb, mean(g * b) - mg * mb
    # ...and with the mask. Then solve three equations for each pixel.
    sr, sg, sb = mean(r * soft) - mr * average, mean(g * soft) - mg * average, mean(b * soft) - mb * average
    a, d, e = gg * bb - gb * gb, rb * gb - rg * bb, rg * gb - rb * gg
    f, h, i = rr * bb - rb * rb, rg * rb - rr * gb, rr * gg - rg * rg
    whole = np.maximum(rr * a + rg * d + rb * e, 1e-15)
    kr, kg, kb = (a * sr + d * sg + e * sb) / whole, (d * sr + f * sg + h * sb) / whole, (e * sr + h * sg + i * sb) / whole
    offset = average - kr * mr - kg * mg - kb * mb
    return mean(kr) * r + mean(kg) * g + mean(kb) * b + mean(offset)
