"""Little pictures of the face parts, drawn by the same renderer as the video."""

from functools import lru_cache

import numpy as np
import skia
from PySide6.QtCore import QRectF
from PySide6.QtGui import QImage, QPainter

from mouse.core.project import Part
from mouse.render.face_set import find_face_set
from mouse.render.renderer import draw_art, screen_canvas

# What each picture shows, from the design: left, top, width, height in the art's own units.
VIEW = {"eye": (-60, -66, 120, 132), "ear": (-74, -80, 148, 150), "lips": (-84, -62, 168, 124), "brow": (-62, -34, 124, 68)}
_SET_VIEW = (-130, -128, 260, 226)
_SET = (  # kind, x, y, turn, size, mirrored
    ("ear", -84, -60, -20, 0.72, False), ("ear", 84, -60, 20, 0.72, True), ("brow", -44, -72, 0, 0.62, False), ("brow", 44, -72, 0, 0.62, True),
    ("eye", -44, -14, 0, 0.8, False), ("eye", 44, -14, 0, 0.8, False), ("lips", 0, 60, 0, 0.86, False),
)  # fmt: skip
_SMILE = "C"  # the mouth shape the design uses in its small pictures


def draw_part(painter: QPainter, box: QRectF, kind: str, style: str, colour: str | None = None, shadow: bool = True) -> None:
    _draw(painter, box, VIEW[kind], ((kind, 0, 0, 0, 1, False),), style, colour, shadow)


def draw_set(painter: QPainter, box: QRectF, style: str) -> None:
    _draw(painter, box, _SET_VIEW, _SET, style, None, True)


def _draw(painter: QPainter, box: QRectF, view: tuple, art: tuple, style: str, colour: str | None, shadow: bool) -> None:
    ratio = painter.device().devicePixelRatioF()
    scale = min(box.width() / view[2], box.height() / view[3])
    size = round(view[2] * scale * ratio), round(view[3] * scale * ratio)
    picture = _picture(size, view, art, style, colour, shadow and style != "ink")
    target = QRectF(0, 0, size[0] / ratio, size[1] / ratio)
    target.moveCenter(box.center())
    painter.drawImage(target, picture)


@lru_cache(maxsize=512)
def _picture(size: tuple[int, int], view: tuple, art: tuple, style: str, colour: str | None, shadow: bool) -> QImage:
    pixels = np.zeros((size[1], size[0], 4), np.uint8)
    surface = screen_canvas(pixels)
    canvas = surface.getCanvas()
    canvas.scale(size[0] / view[2], size[1] / view[3])
    canvas.translate(-view[0], -view[1])
    face = find_face_set(style)
    for kind, x, y, turn, scale, mirrored in art:
        matrix = skia.Matrix.Translate(x, y).preConcat(skia.Matrix.RotateDeg(turn)).preScale(-scale if mirrored else scale, scale)
        part = Part(kind, "L", 0, 0, 1, colour=colour, shadow=0.3 if shadow else 0, blend=0)
        draw_art(canvas, face, part, matrix, _SMILE)
    return QImage(pixels.data, *size, size[0] * 4, QImage.Format.Format_ARGB32_Premultiplied).copy()
