"""Little pictures of the face parts, drawn by the same renderer as the video."""

from dataclasses import replace
from functools import lru_cache

import numpy as np
import skia
from PySide6.QtCore import QRectF
from PySide6.QtGui import QImage, QPainter

from mouse.animation.moods import MOODS
from mouse.animation.motion import STILL
from mouse.core.project import Part
from mouse.render.face_set import find_face_set
from mouse.render.renderer import ObjectPicture, Scene, draw_art, screen_canvas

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


def draw_lips(painter: QPainter, box: QRectF, style: str, shape: str, colour: str | None = None) -> None:
    """One mouth shape."""
    _draw(painter, box, VIEW["lips"], (("lips", 0, 0, 0, 1, False),), style, colour, False, shape)


def draw_mood(painter: QPainter, box: QRectF, style: str, mood: str) -> None:
    """A whole face in one mood, exactly as the video draws it."""
    ratio = painter.device().devicePixelRatioF()
    side = round(min(box.width(), box.height()) * ratio)
    target = QRectF(0, 0, side / ratio, side / ratio)
    target.moveCenter(box.center())
    painter.drawImage(target, _mood_picture(side, style, mood))


@lru_cache(maxsize=128)
def _mood_picture(side: int, style: str, name: str) -> QImage:
    room = 260  # of nothing, because only the face should show
    mood, mask = MOODS[name], np.zeros((room, room), np.uint8)
    mask[0, 0] = mask[-1, -1] = 1  # an object can't be completely empty, but nobody can see this
    picture = ObjectPicture(np.zeros((room, room, 3), np.uint8), mask, (1.0,))
    parts = tuple(
        Part(kind, "R" if x > 0 else "L", (x + 130) / room, (y + 142) / room, size * 600 / room, turn, flip=flip, shadow=0, blend=0)
        for kind, x, y, turn, size, flip in _SET
    )
    look = replace(STILL, corner=mood.corner, lid=mood.lid, lid_slant=mood.lid_slant, brow_lift=mood.brow_lift, brow_angle=mood.brow_angle)
    pixels = np.zeros((side, side, 4), np.uint8)
    surface = screen_canvas(pixels)
    Scene(picture, parts, style).draw(surface.getCanvas(), skia.Matrix.Scale(side / room, side / room), side / room, look)
    return QImage(pixels.data, side, side, side * 4, QImage.Format.Format_ARGB32_Premultiplied).copy()


def _draw(painter: QPainter, box: QRectF, view: tuple, art: tuple, style: str, colour: str | None, shadow: bool,
          shape: str = _SMILE) -> None:  # fmt: skip
    ratio = painter.device().devicePixelRatioF()
    scale = min(box.width() / view[2], box.height() / view[3])
    size = round(view[2] * scale * ratio), round(view[3] * scale * ratio)
    picture = _picture(size, view, art, style, colour, shadow and style != "ink", shape)
    target = QRectF(0, 0, size[0] / ratio, size[1] / ratio)
    target.moveCenter(box.center())
    painter.drawImage(target, picture)


@lru_cache(maxsize=512)
def _picture(size: tuple[int, int], view: tuple, art: tuple, style: str, colour: str | None, shadow: bool, shape: str) -> QImage:
    pixels = np.zeros((size[1], size[0], 4), np.uint8)
    surface = screen_canvas(pixels)
    canvas = surface.getCanvas()
    canvas.scale(size[0] / view[2], size[1] / view[3])
    canvas.translate(-view[0], -view[1])
    face = find_face_set(style)
    for kind, x, y, turn, scale, mirrored in art:
        matrix = skia.Matrix.Translate(x, y).preConcat(skia.Matrix.RotateDeg(turn)).preScale(-scale if mirrored else scale, scale)
        part = Part(kind, "L", 0, 0, 1, colour=colour, shadow=0.3 if shadow else 0, blend=0)
        draw_art(canvas, face, part, matrix, shape)
    return QImage(pixels.data, *size, size[0] * 4, QImage.Format.Format_ARGB32_Premultiplied).copy()
