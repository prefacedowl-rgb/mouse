"""Stands in for a webcam: drawn faces at a steady pace, so nobody's camera or photo is needed."""

import time

import cv2
import numpy as np
from drawn_face import draw_face


class PretendCamera:
    def __init__(self, fps: float = 30, size: tuple[int, int] = (1280, 720), gone: tuple[float, float] = (0, 0), unplugged: tuple[float, float] = (0, 0),
                 begin: float | None = None):  # fmt: skip
        self.fps, self.gone, self.unplugged = fps, gone, unplugged
        width, height = size
        scale = height / 720
        self.pictures = []
        for i in range(48):
            at = ((640 + 60 * np.sin(i / 48 * 2 * np.pi)) * scale, 400 * scale)
            face = draw_face(width, height, at=at, size=1.1 * scale, turn=10 * np.sin(i / 48 * 2 * np.pi), mouth=0.5 - 0.5 * np.cos(i / 12 * 2 * np.pi))
            self.pictures.append(cv2.cvtColor(face, cv2.COLOR_RGB2BGR))
        self.empty = np.full((height, width, 3), 90, np.uint8)
        self.count, self.begin = 0, begin or time.monotonic()
        self.start = time.monotonic()

    def isOpened(self) -> bool:
        return not self._is(self.unplugged)

    def _is(self, span: tuple[float, float]) -> bool:
        return span[0] < time.monotonic() - self.begin < span[1]

    def read(self):
        if self._is(self.unplugged):
            return False, None
        self.count = max(self.count + 1, int((time.monotonic() - self.start) * self.fps))
        time.sleep(max(0.0, self.start + self.count / self.fps - time.monotonic()))
        return True, (self.empty if self._is(self.gone) else self.pictures[self.count % len(self.pictures)]).copy()

    def release(self) -> None:
        pass
