"""Shows the cut-out, zooms and moves around it, and turns the mouse into brush strokes."""

import cv2
import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen

from mouse.cutout.editor import Area
from mouse.export.key_colour import KEY_COLOURS
from mouse.ui.stage import PREVIEW_SIDE, Stage
from mouse.ui.widgets import checkerboard, draw_mat

SMALLEST_ZOOM, LARGEST_ZOOM = 0.5, 32.0
GHOST = 0.3  # how strongly removed parts show
BACKDROPS = ("checks", "white", "black", "green")


def draw_backdrop(painter: QPainter, box: QRectF, kind: str) -> None:
    if kind == "checks":
        painter.fillRect(box, checkerboard())
    else:
        rgb = {"white": (255, 255, 255), "black": (0, 0, 0), "green": KEY_COLOURS["green"]}[kind]
        painter.fillRect(box, QColor(*rgb))


class CutoutCanvas(Stage):
    stroke_started = Signal(QPointF)
    stroke_moved = Signal(QPointF)
    stroke_ended = Signal()
    zoomed = Signal(int)  # percent; 100 fits the window

    def __init__(self):
        super().__init__("Cut-out")
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAcceptDrops(False)
        self.backdrop, self.ghost, self.brush_size, self.can_paint = "checks", False, 40, False
        self._pixels: np.ndarray | None = None
        self._zoom, self._middle = 1.0, QPointF(0.5, 0.5)  # the part of the photo in the middle of the stage
        self._mouse: QPointF | None = None
        self._painting = self._space = False
        self._drag: QPointF | None = None

    # Pictures

    def show_cutout(self, rgb: np.ndarray, colours: np.ndarray, mask: np.ndarray) -> None:
        """The arrays may be painted on later: call update_area() to show it."""
        self._rgb, self._colours, self._mask = rgb, colours, mask
        height, width = mask.shape
        if self._pixels is None or self._pixels.shape[:2] != mask.shape:
            self._pixels = np.empty((height, width, 4), np.uint8)
            self._image = _wrap(self._pixels)
            self._step = max(1, -(-max(height, width) // PREVIEW_SIDE))
            self._small = np.empty((height // self._step, width // self._step, 4), np.uint8) if self._step > 1 else self._pixels
            self._small_image = _wrap(self._small)
        self.update_area(Area(0, 0, width, height))

    def clear(self) -> None:
        self._pixels = None
        self.can_paint = self._painting = False
        self.fit()

    def refresh(self) -> None:
        if self._pixels is not None:
            self.show_cutout(self._rgb, self._colours, self._mask)

    def update_area(self, area: Area) -> None:
        step, (height, width) = self._step, self._mask.shape
        area = Area(area.left // step * step, area.top // step * step,
                    min(width, -(-area.right // step) * step), min(height, -(-area.bottom // step) * step))  # fmt: skip
        if area.is_empty:
            return
        self._pixels[area.slices] = compose(self._rgb[area.slices], self._colours[area.slices], self._mask[area.slices], self.ghost)
        if step > 1:
            rows = slice(area.top // step, min(area.bottom // step, self._small.shape[0]))
            columns = slice(area.left // step, min(area.right // step, self._small.shape[1]))
            size = columns.stop - columns.start, rows.stop - rows.start
            if min(size) > 0:
                piece = self._pixels[rows.start * step : rows.stop * step, columns.start * step : columns.stop * step]
                self._small[rows, columns] = cv2.resize(piece, size, interpolation=cv2.INTER_AREA)
        self.update()

    # Zooming and moving

    @property
    def zoom_percent(self) -> int:
        return round(self._zoom * 100)

    def fit(self) -> None:
        self._zoom, self._middle = 1.0, QPointF(0.5, 0.5)
        self.zoomed.emit(100)
        self.update()

    def zoom_by(self, factor: float, at: QPointF | None = None) -> None:
        """Zoom, keeping the point under `at` where it is."""
        if self._pixels is None:
            return
        at = at or QRectF(self.rect()).center()
        point = self.photo_point(at)
        self._zoom = min(LARGEST_ZOOM, max(SMALLEST_ZOOM, self._zoom * factor))
        if abs(self._zoom - 1) < 0.02:
            self._zoom = 1.0
        box, height, width = self.photo_box(), *self._mask.shape
        now = QPointF(box.left() + point.x() / width * box.width(), box.top() + point.y() / height * box.height())
        self.move_by(at - now)
        self.zoomed.emit(self.zoom_percent)

    def move_by(self, distance: QPointF) -> None:
        if self._pixels is None:
            return
        box = self.photo_box()
        x = self._middle.x() - distance.x() / box.width()
        y = self._middle.y() - distance.y() / box.height()
        self._middle = QPointF(min(1.0, max(0.0, x)), min(1.0, max(0.0, y)))
        self.update()

    def photo_box(self) -> QRectF:
        """Where the photo is on the stage now."""
        height, width = self._mask.shape
        whole = self.fitted(width, height)
        w, h = whole.width() * self._zoom, whole.height() * self._zoom
        return QRectF(whole.center().x() - self._middle.x() * w, whole.center().y() - self._middle.y() * h, w, h)

    def photo_point(self, position: QPointF) -> QPointF:
        """A place on the stage, in photo pixels."""
        box, (height, width) = self.photo_box(), self._mask.shape
        return QPointF((position.x() - box.left()) / box.width() * width, (position.y() - box.top()) / box.height() * height)

    @property
    def pixels_per_point(self) -> float:
        return self._mask.shape[1] / self.photo_box().width()

    # Drawing

    def paint_middle(self, painter: QPainter) -> None:
        if self._pixels is None:
            super().paint_middle(painter)
            return
        box = self.photo_box()
        draw_mat(painter, box)
        visible = box.intersected(QRectF(self.rect()))
        draw_backdrop(painter, visible, self.backdrop)
        detail = box.width() * self.devicePixelRatioF() / self._mask.shape[1]  # screen pixels for each photo pixel
        step, image = (self._step, self._small_image) if detail * self._step <= 1.5 else (1, self._image)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, detail < 4)  # show real pixels when close
        across, down = self._mask.shape[1] / step / box.width(), self._mask.shape[0] / step / box.height()
        source = QRectF((visible.left() - box.left()) * across, (visible.top() - box.top()) * down, visible.width() * across, visible.height() * down)
        painter.drawImage(visible, image, source)
        if self._mouse is not None and self.can_paint and not self._space and self._drag is None:
            half = self.brush_size / 2
            painter.setBrush(Qt.BrushStyle.NoBrush)
            for colour, width in (("#FFFDF8", 4.0), ("#211D19", 1.8)):
                painter.setPen(QPen(QColor(colour), width))
                painter.drawEllipse(self._mouse, half, half)

    # Mouse, touchpad and keys

    def mousePressEvent(self, event) -> None:
        if self._pixels is None:
            return
        moving = event.button() == Qt.MouseButton.MiddleButton or self._space
        if moving:
            self._drag = event.position()
        elif event.button() == Qt.MouseButton.LeftButton and self.can_paint:
            self._painting = True
            self.stroke_started.emit(self.photo_point(event.position()))
        self._show_cursor()

    def mouseMoveEvent(self, event) -> None:
        self._mouse = event.position()
        if self._drag is not None:
            self.move_by(event.position() - self._drag)
            self._drag = event.position()
        elif self._painting:
            self.stroke_moved.emit(self.photo_point(event.position()))
        self._show_cursor()
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        self._drag = None
        if self._painting and event.button() == Qt.MouseButton.LeftButton:
            self._painting = False
            self.stroke_ended.emit()
        self._show_cursor()

    def leaveEvent(self, event) -> None:
        self._mouse = None
        self.update()

    def _show_cursor(self) -> None:
        shapes = Qt.CursorShape
        if self._drag is not None:
            self.setCursor(shapes.ClosedHandCursor)
        elif self._space:
            self.setCursor(shapes.OpenHandCursor)
        else:
            self.setCursor(shapes.BlankCursor if self.can_paint else shapes.ArrowCursor)

    def wheelEvent(self, event) -> None:
        zooming = event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier)
        if event.pixelDelta().isNull() or zooming:
            self.zoom_by(1.0015 ** event.angleDelta().y(), event.position())
        else:
            self.move_by(QPointF(event.pixelDelta()))

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.NativeGesture and event.gestureType() == Qt.NativeGestureType.ZoomNativeGesture:
            self.zoom_by(1 + event.value(), event.position())
            return True
        return super().event(event)

    def keyPressEvent(self, event) -> None:
        steps = {Qt.Key.Key_Left: (40, 0), Qt.Key.Key_Right: (-40, 0), Qt.Key.Key_Up: (0, 40), Qt.Key.Key_Down: (0, -40)}
        if event.key() == Qt.Key.Key_Space:
            if not event.isAutoRepeat() and not self._painting:
                self._space = True
                self._show_cursor()
                self.update()
        elif event.key() in steps:
            self.move_by(QPointF(*steps[event.key()]))
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space = False
            self._show_cursor()
            self.update()
        else:
            super().keyReleaseEvent(event)

    def enterEvent(self, event) -> None:
        if self.can_paint:
            self.setFocus(Qt.FocusReason.MouseFocusReason)  # so that holding Space works straight away

    def focusOutEvent(self, event) -> None:
        self._space = False
        super().focusOutEvent(event)


def compose(rgb: np.ndarray, colours: np.ndarray, mask: np.ndarray, ghost: bool) -> np.ndarray:
    """Premultiplied BGRA for the screen. With `ghost`, removed parts show faintly."""
    solid = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
    front = cv2.multiply(colours, solid, scale=1 / 255)
    alpha = mask
    if ghost:
        rest = 255 - solid
        front = cv2.add(front, cv2.multiply(rgb, rest, scale=GHOST / 255))
        alpha = cv2.add(mask, cv2.convertScaleAbs(255 - mask, alpha=GHOST))
    return cv2.merge([front[..., 2], front[..., 1], front[..., 0], np.asarray(alpha).reshape(mask.shape)])


def _wrap(pixels: np.ndarray) -> QImage:
    return QImage(pixels.data, pixels.shape[1], pixels.shape[0], pixels.shape[1] * 4, QImage.Format.Format_ARGB32_Premultiplied)
