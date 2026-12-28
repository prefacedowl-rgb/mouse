"""Lets the video's own drawing code draw straight onto a widget."""

import numpy as np
import skia
from PySide6.QtCore import QPointF
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QWidget

from mouse.render.renderer import screen_canvas


class SkiaLayer:
    """As sharp as the screen allows, and as big as the widget."""

    def __init__(self):
        self.pixels: np.ndarray | None = None

    def begin(self, widget: QWidget) -> tuple[skia.Canvas, float]:
        """An empty canvas in screen pixels, and how many of them one point has."""
        ratio = widget.devicePixelRatioF()
        size = round(widget.width() * ratio), round(widget.height() * ratio)
        if self.pixels is None or self.pixels.shape[:2] != size[::-1]:
            self.pixels = np.zeros((size[1], size[0], 4), np.uint8)
            self._surface = screen_canvas(self.pixels)
            self._image = QImage(self.pixels.data, *size, size[0] * 4, QImage.Format.Format_ARGB32_Premultiplied)
        self._image.setDevicePixelRatio(ratio)
        canvas = self._surface.getCanvas()
        canvas.clear(skia.ColorTRANSPARENT)
        return canvas, ratio

    def paint(self, painter: QPainter) -> None:
        painter.drawImage(QPointF(0, 0), self._image)
