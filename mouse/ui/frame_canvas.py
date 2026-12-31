"""The video's frame, exactly as it will be saved. Drag the object to place it, and a yellow corner to resize it."""

import math
from dataclasses import replace

import numpy as np
import skia
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen

from mouse.animation.motion import STILL, Motion
from mouse.core.project import Framing, Part
from mouse.core.project_file import MOST_SHIFT, ZOOMS
from mouse.render.renderer import Movement, ObjectPicture, Scene, frame_matrix, frame_size
from mouse.ui.skia_layer import SkiaLayer
from mouse.ui.theme import CREAM, INK, MUSTARD
from mouse.ui.widgets import checkerboard, draw_mat
from mouse.ui.zoom_canvas import ZoomCanvas

SNAP = 8  # points
QUALITY = 1080  # only decides the units here; the drawing is as sharp as the screen


class FrameCanvas(ZoomCanvas):
    moving = Signal()  # the object is being moved or resized
    settled = Signal()  # it was let go

    def __init__(self):
        super().__init__("The video’s frame")
        self.motion: Motion | None = None
        self.seconds = 0.0
        self.framing = Framing()
        self.background: tuple[int, int, int] | None = None  # None shows the see-through checkerboard
        self.is_locked = False
        self._scene: Scene | None = None
        self._area: skia.Rect | None = None
        self._pixels: np.ndarray | None = None  # the whole frame, already drawn, for a real face
        self._layer = SkiaLayer()
        self._tool: str | None = None
        self._from, self._press = self.framing, QPointF()
        self._lines: tuple[bool, bool] = (False, False)  # whether it is exactly in the middle, across and down

    def show_scene(self, picture: ObjectPicture, parts: tuple[Part, ...], face_set: str, movement: Movement, area: skia.Rect) -> None:
        self._scene, self._area = Scene(picture, parts, face_set, movement), area
        self.set_framing(self.framing)

    def show_area(self, area: skia.Rect) -> None:
        """For a real face: the picture itself comes from `show_pixels`."""
        self._scene, self._area = None, area
        self.set_framing(self.framing)

    def show_pixels(self, pixels: np.ndarray) -> None:
        self._pixels = pixels
        self.update()

    def clear(self) -> None:
        self._pixels = self._scene = self._area = self.photo_size = self.motion = self._tool = None
        self.seconds = 0.0
        self.fit()

    def set_framing(self, framing: Framing) -> None:
        changed = framing.shape != self.framing.shape
        self.framing = framing
        if self._area is not None:
            self.photo_size = frame_size(self._area, framing.shape, QUALITY)
        if changed:
            self.fit()
        self.update()

    @property
    def can_place(self) -> bool:
        return self._area is not None and self.framing.shape != "fit" and not self.is_locked

    def reach(self) -> QRectF:
        """Everything the object touches while it moves, in frame pixels."""
        matrix, _ = frame_matrix(self._area, *self.photo_size, self.framing)
        box = matrix.mapRect(self._area)
        return QRectF(box.left(), box.top(), box.width(), box.height())

    @property
    def is_cut_off(self) -> bool:
        if self._area is None:
            return False
        return not QRectF(0, 0, *self.photo_size).adjusted(-1, -1, 1, 1).contains(self.reach())

    # Drawing

    def paint_middle(self, painter: QPainter) -> None:
        if self._scene is None and (self._pixels is None or self._area is None):
            super().paint_middle(painter)
            return
        box = self.photo_box()
        draw_mat(painter, box)
        painter.fillRect(box.intersected(QRectF(self.rect())), QColor(*self.background) if self.background else checkerboard())
        if self._scene is None:
            height, width = self._pixels.shape[:2]
            if abs(width / height - self.photo_size[0] / self.photo_size[1]) < 0.02:  # not the one from before another shape was chosen
                painter.drawImage(box, QImage(self._pixels.data, width, height, self._pixels.strides[0], QImage.Format.Format_RGBA8888))
            if self.can_place:
                self._draw_handles(painter, box)
            return
        canvas, ratio = self._layer.begin(self)
        to_frame, scale = frame_matrix(self._area, *self.photo_size, self.framing)
        size = box.width() / self.photo_size[0] * ratio
        canvas.save()
        canvas.clipRect(skia.Rect.MakeXYWH(box.left() * ratio, box.top() * ratio, box.width() * ratio, box.height() * ratio))
        to_canvas = skia.Matrix.Translate(box.left() * ratio, box.top() * ratio).preScale(size, size).preConcat(to_frame)
        self._scene.draw(canvas, to_canvas, scale * size, self.motion.at(self.seconds) if self.motion else STILL)
        canvas.restore()
        self._layer.paint(painter)
        if self.can_place:
            self._draw_handles(painter, box)

    def _draw_handles(self, painter: QPainter, box: QRectF) -> None:
        if self._tool == "move":
            ends = ((QPointF(box.center().x(), box.top()), QPointF(box.center().x(), box.bottom())),
                    (QPointF(box.left(), box.center().y()), QPointF(box.right(), box.center().y())))  # fmt: skip
            for (start, end), shown in zip(ends, self._lines):
                for colour, width in ((CREAM, 4.0), (INK, 1.6)) if shown else ():
                    painter.setPen(QPen(QColor(colour), width))
                    painter.drawLine(start, end)
        corners = self.corners()
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for colour, width in ((CREAM, 4.0), (INK, 1.8)):
            painter.setPen(QPen(QColor(colour), width))
            painter.drawRect(QRectF(corners[0], corners[2]))
        painter.setPen(QPen(QColor(INK), 2))
        painter.setBrush(QColor(MUSTARD))
        for corner in corners:
            painter.drawRoundedRect(QRectF(corner.x() - 7, corner.y() - 7, 14, 14), 2, 2)

    def corners(self) -> list[QPointF]:
        reach = self.reach()
        return [self.stage_point(p) for p in (reach.topLeft(), reach.topRight(), reach.bottomRight(), reach.bottomLeft())]

    # The mouse and the keyboard

    def _tool_at(self, position: QPointF) -> str | None:
        if not self.can_place:
            return None
        corners = self.corners()
        if any(math.hypot(c.x() - position.x(), c.y() - position.y()) < 12 for c in corners):
            return "size"
        return "move" if QRectF(corners[0], corners[2]).contains(position) else None

    def press_tool(self, event) -> None:
        self.finish()
        self._tool, self._press, self._from = self._tool_at(event.position()), event.position(), self.framing

    def move_tool(self, event) -> None:
        if self._tool is None:
            return
        free = bool(event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier))
        if self._tool == "move":
            moved, box = event.position() - self._press, self.photo_box()
            x, y = self._from.shift_x + moved.x() / box.width(), self._from.shift_y + moved.y() / box.height()
            self._lines = not free and abs(x) * box.width() < SNAP, not free and abs(y) * box.height() < SNAP
            self.place(0.0 if self._lines[0] else x, 0.0 if self._lines[1] else y)
        else:
            middle = self.stage_point(self.reach().center())
            before, now = self._press - middle, event.position() - middle
            factor = math.hypot(now.x(), now.y()) / max(1.0, math.hypot(before.x(), before.y()))
            self.resize_object(self._from.zoom * factor)
        self.moving.emit()

    def release_tool(self, event) -> None:
        self.finish()

    @property
    def is_using_tool(self) -> bool:
        return self._tool is not None

    def finish(self) -> None:
        if self._tool is not None:
            self._tool = None
            self.update()
            if self.framing != self._from:
                self.settled.emit()

    def tool_cursor(self) -> Qt.CursorShape:
        tool = self._tool or (self._mouse is not None and self._tool_at(self._mouse))
        return {"move": Qt.CursorShape.SizeAllCursor, "size": Qt.CursorShape.SizeFDiagCursor}.get(tool, Qt.CursorShape.ArrowCursor)

    def place(self, x: float, y: float) -> None:
        """Move the middle of the object, in fractions of the frame from its middle. It always stays inside the frame."""
        x, y = (min(MOST_SHIFT, max(-MOST_SHIFT, value)) for value in (x, y))
        self.set_framing(replace(self.framing, shift_x=x, shift_y=y))

    def resize_object(self, zoom: float) -> None:
        self.set_framing(replace(self.framing, zoom=min(ZOOMS[1], max(ZOOMS[0], zoom))))

    def keyPressEvent(self, event) -> None:
        steps = {Qt.Key.Key_Left: (-1, 0), Qt.Key.Key_Right: (1, 0), Qt.Key.Key_Up: (0, -1), Qt.Key.Key_Down: (0, 1)}
        if event.key() == Qt.Key.Key_Space:
            event.ignore()  # the screen plays or pauses
        elif event.key() in steps and self.can_place:
            by = 0.05 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else 0.01
            x, y = steps[event.key()]
            self.place(self.framing.shift_x + x * by, self.framing.shift_y + y * by)
            self.settled.emit()
        else:
            super().keyPressEvent(event)
