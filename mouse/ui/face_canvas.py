"""The Face Editor's stage: the live face, and the yellow handles that change it."""

import math
from dataclasses import replace
from functools import lru_cache

import numpy as np
import skia
from PySide6.QtCore import QElapsedTimer, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFontMetricsF, QImage, QPainter, QPainterPath, QPen, QPolygonF

from mouse.animation.motion import STILL, Motion
from mouse.core.face_editor import FaceEditor, Guide
from mouse.core.placing import full_matrix
from mouse.render.face_set import find_face_set
from mouse.render.renderer import ObjectPicture, Scene, Touch, screen_canvas
from mouse.ui import theme
from mouse.ui.theme import CREAM, INK, MUSTARD
from mouse.ui.widgets import checkerboard, draw_mat
from mouse.ui.zoom_canvas import ZoomCanvas

SNAP, TURN_SNAP = 6, 3  # points, degrees
DRAG_STARTS = 3  # points, so that a click never moves anything
BLINK_EVERY, BLINK_STEP, BLINK = 3800, 42, (0.47, 1, 1, 0.41, 0)  # milliseconds, and how closed the eyes are; from the design
SPRING = 220  # milliseconds of squash and spring back after a part is dropped
GAZE, GAZE_REACH = 13, 90  # how far eyes follow the mouse, in the design's units


class FaceCanvas(ZoomCanvas):
    selection_changed = Signal()
    moving = Signal()  # something is changing under the mouse
    settled = Signal()  # a change is finished
    touched = Signal()  # the stage was pressed
    colour_picked = Signal(str)  # or nothing, if picking was stopped

    def __init__(self, name: str = "Face on the object"):
        super().__init__(name)
        self.rgb: np.ndarray | None = None
        self.editor: FaceEditor | None = None
        self.face_set = "paper"
        self.motion: Motion | None = None  # while the voice is being tested
        self.seconds = 0.0
        self._scene: Scene | None = None
        self._pixels: np.ndarray | None = None
        self._tool: str | int | None = None  # move, size, turn, choose, or the number of a corner
        self._press = self._at = QPointF()
        self._moved = self._picking = False
        self._guides: list[Guide] = []
        self._look_at: QPointF | None = None
        self._blink = 0.0
        self._blinker = QTimer(self)
        self._blinker.setInterval(BLINK_EVERY)
        self._blinker.timeout.connect(self._start_blink)
        self._spring, self._sprung = QElapsedTimer(), ()
        self._springing = QTimer(self)
        self._springing.setInterval(16)
        self._springing.timeout.connect(self._spring_step)
        self._nudges = QTimer(self)  # a run of arrow keys counts as one change
        self._nudges.setSingleShot(True)
        self._nudges.setInterval(500)
        self._nudges.timeout.connect(self.finish)
        self._nudging, self._nudged = False, QPointF()

    def show_face(self, editor: FaceEditor, picture: ObjectPicture, rgb: np.ndarray) -> None:
        self.editor, self.rgb = editor, rgb
        height, width = picture.mask.shape
        self.photo_size = width, height
        self._scene = Scene(picture, editor.parts)
        self.update()

    def clear(self) -> None:
        self.editor = self._scene = self.photo_size = self.motion = self._tool = None
        self._nudging = False
        self._nudges.stop()
        self.pick_colour(False)
        self.fit()

    # Drawing

    def paint_middle(self, painter: QPainter) -> None:
        if self._scene is None:
            super().paint_middle(painter)
            return
        box = self.photo_box()
        draw_mat(painter, box)
        painter.fillRect(box.intersected(QRectF(self.rect())), checkerboard())
        self._draw_face(painter, box)
        if self.motion is None:
            self._draw_guides(painter, box)
            self._draw_handles(painter)
        if self._picking and self._mouse is not None:
            self._draw_picker(painter)

    def _draw_face(self, painter: QPainter, box: QRectF) -> None:
        ratio = self.devicePixelRatioF()
        size = round(self.width() * ratio), round(self.height() * ratio)
        if self._pixels is None or self._pixels.shape[:2] != size[::-1]:
            self._pixels = np.zeros((size[1], size[0], 4), np.uint8)
            self._surface = screen_canvas(self._pixels)
            self._image = QImage(self._pixels.data, *size, size[0] * 4, QImage.Format.Format_ARGB32_Premultiplied)
            self._image.setDevicePixelRatio(ratio)
        scale = box.width() / self.photo_size[0]
        to_canvas = skia.Matrix.Scale(ratio, ratio).preTranslate(box.left(), box.top()).preScale(scale, scale)
        self._scene.parts, self._scene.face_set = self.editor.parts, self.face_set
        canvas = self._surface.getCanvas()
        canvas.clear(skia.ColorTRANSPARENT)
        look = self.motion.at(self.seconds) if self.motion else replace(STILL, blink=self._blink)
        self._scene.draw(canvas, to_canvas, scale * ratio, look, {} if self.motion else self._touches())
        painter.drawImage(QPointF(0, 0), self._image)

    def _touches(self) -> dict[int, Touch]:
        """Eyes follow the mouse, and a dropped part springs."""
        squash = 0.0
        if self._springing.isActive():
            part = min(1.0, self._spring.elapsed() / SPRING)
            squash = 0.16 * math.cos(part * 7.5) * (1 - part)
        touches = {}
        for index, part in enumerate(self.editor.parts):
            gaze = self._gaze(part) if part.kind == "eye" and self._look_at is not None else None
            if gaze or (squash and index in self._sprung):
                touches[index] = Touch(gaze, squash if index in self._sprung else 0)
        return touches

    def _gaze(self, part) -> tuple[float, float]:
        width, height = self.photo_size
        dx, dy = self._look_at.x() - part.x * width, self._look_at.y() - part.y * height
        distance = math.hypot(dx, dy) or 1
        reach = GAZE_REACH * self.editor.scale * min(width, height) / 600
        strength, turn = GAZE * min(1, distance / reach) / distance, math.radians(part.turn)
        x, y = dx * math.cos(turn) + dy * math.sin(turn), dy * math.cos(turn) - dx * math.sin(turn)
        return x * strength, y * strength

    def _draw_guides(self, painter: QPainter, box: QRectF) -> None:
        for guide in self._guides:
            at = self.stage_point(QPointF(guide.at, guide.at))
            for colour, width in ((CREAM, 4.0), (INK, 1.6)):
                painter.setPen(QPen(QColor(colour), width))
                if guide.axis == "x":
                    painter.drawLine(QPointF(at.x(), box.top()), QPointF(at.x(), box.bottom()))
                else:
                    painter.drawLine(QPointF(box.left(), at.y()), QPointF(box.right(), at.y()))

    def _draw_handles(self, painter: QPainter) -> None:
        if self._tool == "choose" and self._moved:
            painter.setPen(QPen(QColor(INK), 1.8, Qt.PenStyle.DashLine))
            painter.setBrush(theme.colour(MUSTARD, 0.18))
            painter.drawRect(QRectF(self._press, self._at).normalized())
        if not self.editor.selected:
            return
        places = self.handles()
        corners, top, turn, size = [places[i] for i in range(4)], places["top"], places["turn"], places["size"]
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for colour, width in ((CREAM, 4.0), (INK, 1.8)):
            painter.setPen(QPen(QColor(colour), width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap, Qt.PenJoinStyle.RoundJoin))
            painter.drawPolygon(QPolygonF(corners))
            painter.drawLine(top, turn)
        outline = QPen(QColor(INK), 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        for i, corner in enumerate(corners):
            along = corners[(i + 1) % 4] - corner if i % 2 == 0 else corner - corners[i - 1]
            painter.save()
            painter.translate(corner)
            painter.rotate(math.degrees(math.atan2(along.y(), along.x())))
            painter.setPen(outline)
            painter.setBrush(QColor(MUSTARD))
            painter.drawRoundedRect(QRectF(-7, -7, 14, 14), 2, 2)
            painter.restore()
        for middle, icon in ((turn, _turn_icon()), (size, _size_icon())):
            painter.setPen(outline)
            painter.setBrush(QColor(MUSTARD))
            painter.drawEllipse(middle, 13, 13)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.save()
            painter.translate(middle)
            if icon is _size_icon():
                away = size - self.stage_point(QPointF(*self.editor.middle))
                painter.rotate(math.degrees(math.atan2(away.y(), away.x())))
            painter.drawPath(icon)
            painter.restore()
        self._draw_tag(painter, turn)

    def _draw_tag(self, painter: QPainter, turn: QPointF) -> None:
        if self._tool == "size":
            words = f"Size {self.editor.value('size'):.0f}%"
        elif self._tool == "turn":
            words = f"Turn {self.editor.value('turn'):.0f}°".replace("-", "−")
        elif isinstance(self._tool, int):
            words = "Tilt"
        else:
            return
        painter.setFont(theme.font(14, 600))
        width = QFontMetricsF(painter.font()).horizontalAdvance(words) + 20
        left = turn.x() + 20 if turn.x() + 20 + width < self.width() else turn.x() - 20 - width
        box = QRectF(left, turn.y() - 15, width, 26)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(INK))
        painter.drawRoundedRect(box, 6, 6)
        painter.setPen(QColor(CREAM))
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, words)

    def _draw_picker(self, painter: QPainter) -> None:
        colour = self._colour_at(self._mouse)
        painter.setPen(QPen(QColor(INK), 2))
        painter.setBrush(QColor(colour) if colour else Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(QRectF(self._mouse.x() + 14, self._mouse.y() - 40, 30, 30), 8, 8)

    # Finding things under the mouse

    def handles(self) -> dict:
        """Where every handle is on the stage: corners 0 to 3, turn and size."""
        frame = [self.stage_point(QPointF(x, y)) for x, y in self.editor.frame]
        middle = self.stage_point(QPointF(*self.editor.middle))
        top, side = (frame[0] + frame[1]) / 2, (frame[1] + frame[2]) / 2
        up = top - middle
        turn = top + up / (math.hypot(up.x(), up.y()) or 1) * 34
        room = QRectF(self.rect()).adjusted(16, 34, -16, -16)
        turn = QPointF(min(room.right(), max(room.left(), turn.x())), min(room.bottom(), max(room.top(), turn.y())))
        return {**dict(enumerate(frame)), "top": top, "turn": turn, "size": side}

    def _handle_at(self, position: QPointF) -> str | int | None:
        if self.editor is None or not self.editor.selected or self.motion:
            return None
        best, nearest = None, 1.0
        for name, place in self.handles().items():
            if name != "top":
                away = place - position
                distance = math.hypot(away.x(), away.y()) / (11 if isinstance(name, int) else 15)
                if distance < nearest:
                    best, nearest = name, distance
        return best

    def part_at(self, position: QPointF) -> int | None:
        """The part under the mouse. Thin lines can also be picked by their box."""
        point = self.photo_point(position)
        close = None
        for index in reversed(range(len(self.editor.parts))):
            part = self.editor.parts[index]
            x, y, depth = np.linalg.inv(full_matrix(part, *self.photo_size)) @ (point.x(), point.y(), 1)
            if depth <= 0:
                continue
            x, y = float(x / depth), float(y / depth)
            drawing = find_face_set(part.style or self.face_set).drawing(part.kind, STILL.shape)
            if any(layer.path.contains(x - layer.move[0], y - layer.move[1]) for layer in drawing.layers if layer.fill):
                return index
            if close is None and drawing.bounds().makeOutset(6, 6).contains(x, y):
                close = index
        return close

    # The mouse

    def press_tool(self, event) -> None:
        self.touched.emit()
        if self.editor is None:
            return
        position, adding = event.position(), bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        self.finish()
        if self._picking:
            colour = self._colour_at(position)
            if colour:
                self.pick_colour(False)
                self.colour_picked.emit(colour)
            return
        self._press = self._at = position
        self._moved = False
        self._tool = self._handle_at(position)
        if self._tool is None:
            part = self.part_at(position)
            if part is None:
                self._tool = "choose"
                self._kept = self.editor.selected if adding else ()
                self._select(self._kept)
                return
            if adding:
                self._select(set(self.editor.selected) ^ {part})
                return
            if part not in self.editor.selected:
                self._select([part])
            self._tool = "move"
        self.editor.begin()
        self.update()

    def move_tool(self, event) -> None:
        position = event.position()
        if self._tool is None:
            self._look_at = None if self.motion or theme.reduced_motion() else self.photo_point(position)
            return
        self._at = position
        moved = position - self._press
        self._moved = self._moved or math.hypot(moved.x(), moved.y()) > DRAG_STARTS
        if not self._moved:
            return
        if self._tool == "choose":
            area = QRectF(self._press, position).normalized()
            places = (self.stage_point(QPointF(p.x * self.photo_size[0], p.y * self.photo_size[1])) for p in self.editor.parts)
            self._select({*self._kept, *(i for i, place in enumerate(places) if area.contains(place))})
            return
        free = bool(event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier))
        dx, dy = moved.x() * self.pixels_per_point, moved.y() * self.pixels_per_point
        if self._tool == "move":
            self._guides = self.editor.move(dx, dy, 0 if free else SNAP * self.pixels_per_point)
        elif isinstance(self._tool, int):
            self.editor.drag_corner(self._tool, dx, dy)
        else:
            middle = self.stage_point(QPointF(*self.editor.middle))
            before, now = self._press - middle, position - middle
            if self._tool == "size":
                self.editor.size_by(math.hypot(now.x(), now.y()) / (math.hypot(before.x(), before.y()) or 1))
            else:
                turned = math.degrees(math.atan2(now.y(), now.x()) - math.atan2(before.y(), before.x()))
                self.editor.turn_by(turned, 0 if free else TURN_SNAP)
        self.moving.emit()

    def release_tool(self, event) -> None:
        tool, self._tool, self._guides = self._tool, None, []
        if self.editor is not None and self.editor.end():
            if tool == "move" and not theme.reduced_motion():
                self._sprung = self.editor.selected
                self._spring.start()
                self._springing.start()
            self.settled.emit()
        self.update()

    @property
    def is_using_tool(self) -> bool:
        return self._tool is not None

    def tool_cursor(self) -> Qt.CursorShape:
        shapes = Qt.CursorShape
        if self.editor is None or self.motion or self._mouse is None:
            return shapes.ArrowCursor
        if self._picking:
            return shapes.CrossCursor
        tool = self._handle_at(self._mouse) if self._tool is None else self._tool
        if tool in {"move", "turn"} and self._tool is not None:
            return shapes.ClosedHandCursor
        if tool is None:
            return shapes.OpenHandCursor if self.part_at(self._mouse) is not None else shapes.ArrowCursor
        return {"turn": shapes.OpenHandCursor, "size": shapes.SizeAllCursor, "choose": shapes.ArrowCursor}.get(tool, shapes.SizeAllCursor)

    def _select(self, parts) -> None:
        if tuple(sorted(parts)) != self.editor.selected:
            self.editor.select(parts)
            self.selection_changed.emit()
        self.update()

    # The keyboard

    def keyPressEvent(self, event) -> None:
        steps = {Qt.Key.Key_Left: (-1, 0), Qt.Key.Key_Right: (1, 0), Qt.Key.Key_Up: (0, -1), Qt.Key.Key_Down: (0, 1)}
        key = event.key()
        if self.editor is None or self._tool is not None:
            super().keyPressEvent(event)
        elif key == Qt.Key.Key_Escape and (self._picking or self.editor.selected):
            if self._picking:
                self.pick_colour(False)
                self.colour_picked.emit("")
            else:
                self.finish()
                self._select(())
        elif key in {Qt.Key.Key_Delete, Qt.Key.Key_Backspace} and self.editor.selected:
            self.finish()
            self.editor.delete()
            self.settled.emit()
        elif key in steps and self.editor.selected:
            if not self._nudging:
                self._nudging = True
                self.editor.begin()
                self._nudged = QPointF()
            size = (10 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1) * self.pixels_per_point
            self._nudged += QPointF(*steps[key]) * size
            self.editor.move(self._nudged.x(), self._nudged.y())
            self._nudges.start()
            self.moving.emit()
            self.update()
        else:
            super().keyPressEvent(event)

    def finish(self) -> None:
        """Settle an open run of arrow keys."""
        if self._nudging:
            self._nudging = False
            self._nudges.stop()
            if self.editor is not None and self.editor.end():
                self.settled.emit()

    # A colour from the photo

    @property
    def is_picking(self) -> bool:
        return self._picking

    def pick_colour(self, on: bool) -> None:
        self._picking = on
        self.show_cursor()
        self.update()

    def _colour_at(self, position: QPointF) -> str | None:
        """The average of a few pixels, or None outside the object."""
        point = self.photo_point(position)
        x, y, (width, height) = int(point.x()), int(point.y()), self.photo_size
        if not (0 <= x < width and 0 <= y < height) or self._scene.picture.mask[y, x] < 128:
            return None
        r, g, b = self.rgb[max(0, y - 2) : y + 3, max(0, x - 2) : x + 3].reshape(-1, 3).mean(axis=0).round().astype(int)
        return f"#{r:02X}{g:02X}{b:02X}"

    # Small signs of life

    def _start_blink(self) -> None:
        if self.motion or self._tool is not None or self._scene is None or theme.reduced_motion():
            return
        for step, closed in enumerate(BLINK):
            QTimer.singleShot(step * BLINK_STEP, self, lambda closed=closed: self._set_blink(closed))

    def _set_blink(self, closed: float) -> None:
        self._blink = closed
        self.update()

    def _spring_step(self) -> None:
        if self._spring.elapsed() >= SPRING:
            self._springing.stop()
        self.update()

    def leaveEvent(self, event) -> None:
        if self._tool is None:
            self._look_at = None
        super().leaveEvent(event)

    def showEvent(self, event) -> None:
        self._blinker.start()

    def hideEvent(self, event) -> None:
        self._blinker.stop()


@lru_cache(maxsize=1)
def _turn_icon() -> QPainterPath:
    """The design's turning arrow."""
    path = QPainterPath()
    ring = QRectF(-6, -6, 12, 12)
    path.arcMoveTo(ring, 36)
    path.arcTo(ring, 36, 310)
    path.moveTo(6, -6.5)
    path.lineTo(5.4, -3)
    path.lineTo(1.8, -3.2)
    return path


@lru_cache(maxsize=1)
def _size_icon() -> QPainterPath:
    path = QPainterPath()
    path.moveTo(-6.5, 0)
    path.lineTo(6.5, 0)
    for side in (-1, 1):
        path.moveTo(side * 3.2, -3.3)
        path.lineTo(side * 6.5, 0)
        path.lineTo(side * 3.2, 3.3)
    return path
