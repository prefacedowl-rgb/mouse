"""Picks the green-screen colour that is least like the object and its face."""

import cv2
import numpy as np

KEY_COLOURS = {"green": (0, 177, 64), "blue": (0, 71, 187), "magenta": (255, 0, 255)}


def _tint(rgb: np.ndarray) -> np.ndarray:
    """Hue and strength only (Lab a and b). Background removers ignore brightness."""
    return cv2.cvtColor(rgb.reshape(-1, 1, 3).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[:, 0, 1:]


def suggest_key_colour(frame: np.ndarray) -> str:
    """`frame` is a drawn RGBA picture of the object with its face."""
    pixels = frame[frame[..., 3] > 200][:, :3]
    if len(pixels) == 0:
        return "green"
    tints = _tint(pixels[:: max(1, len(pixels) // 50000)])

    def closest(name: str) -> float:
        distance = np.linalg.norm(tints - _tint(np.array(KEY_COLOURS[name])), axis=1)
        return float(np.percentile(distance, 1))  # the nearest 1%, so a few odd pixels don't decide

    return max(KEY_COLOURS, key=closest)
