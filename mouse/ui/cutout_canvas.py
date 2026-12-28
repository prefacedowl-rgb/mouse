"""Shows the cut-out, zooms and moves around it, and turns the mouse into brush strokes."""

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen

from mouse.cutout.editor import Area
from mouse.export.key_colour import KEY_COLOURS
from mouse.ui.stage import PREVIEW_SIDE
from mouse.ui.widgets import checkerboard, draw_mat
from mouse.ui.zoom_canvas import ZoomCanvas

GHOST = 0.3  # how strongly removed parts show
BACKDROPS = ("checks", "white", "black", "green")


def draw_backdrop(painter: QPainter, box: QRectF, kind: str) -> None:
    if kind == "checks":
        painter.fillRect(box, checkerboard())
    else:
        rgb = {"white": (255, 255, 255), "black": (0, 0, 0), "green": KEY_COLOURS["green"]}[kind]
        painter.fillRect(box, QColor(*rgb))


class CutoutCanvas(ZoomCanvas):
    stroke_started = Signal(QPointF)
    stroke_moved = Signal(QPointF)
    stroke_ended = Signal()
    box_drawn = Signal(QRectF)  # in photo pixels

    def __init__(self):
        super().__init__("Cut-out")
        self.backdrop, self.ghost, self.brush_size, self.can_paint = "checks", False, 40, False
        self._pixels: np.ndarray | None = None
        self._painting = False
        self.is_boxing = False  # the mouse draws a box around the object instead of painting
        self._corner: QPointF | None = None  # where the box starts, in photo pixels

    # Pictures

    def show_cutout(self, rgb: np.ndarray, colours: np.ndarray, mask: np.ndarray) -> None:
        """The arrays may be painted on later: call update_area() to show it."""
        self._rgb, self._colours, self._mask = rgb, colours, mask
        height, width = mask.shape
        self.photo_size = width, height
        if self._pixels is None or self._pixels.shape[:2] != mask.shape:
            self._pixels = np.empty((height, width, 4), np.uint8)
            self._image = _wrap(self._pixels)
            self._step = max(1, -(-max(height, width) // PREVIEW_SIDE))
            self._small = np.empty((height // self._step, width // self._step, 4), np.uint8) if self._step > 1 else self._pixels
            self._small_image = _wrap(self._small)
        self.update_area(Area(0, 0, width, height))

    def clear(self) -> None:
        self._pixels = self.photo_size = None
        self.can_paint = self._painting = self.is_boxing = False
        self._corner = None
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
        if self._corner is not None and self._mouse is not None:
            self._draw_box(painter, QRectF(self.stage_point(self._corner), self._mouse).normalized())
        elif self._mouse is not None and self.can_paint and not self.is_boxing and not self._space and self._drag is None:
            half = self.brush_size / 2
            painter.setBrush(Qt.BrushStyle.NoBrush)
            for colour, width in (("#FFFDF8", 4.0), ("#211D19", 1.8)):
                painter.setPen(QPen(QColor(colour), width))
                painter.drawEllipse(self._mouse, half, half)

    def _draw_box(self, painter: QPainter, box: QRectF) -> None:
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for colour, width in (("#FFFDF8", 5.0), ("#211D19", 2.2)):
            painter.setPen(QPen(QColor(colour), width))
            painter.drawRoundedRect(box, 6, 6)

    # The brush and the box

    def start_box(self, on: bool = True) -> None:
        self.is_boxing, self._corner = on and self.can_paint, None
        self.show_cursor()
        self.update()

    def press_tool(self, event) -> None:
        if self.is_boxing and self.can_paint:
            self._corner = self.photo_point(event.position())
        elif self.can_paint:
            self._painting = True
            self.stroke_started.emit(self.photo_point(event.position()))

    def move_tool(self, event) -> None:
        if self._painting:
            self.stroke_moved.emit(self.photo_point(event.position()))
        elif self._corner is not None:
            self.update()

    def release_tool(self, event) -> None:
        if self._painting:
            self._painting = False
            self.stroke_ended.emit()
        elif self._corner is not None:
            box, self._corner = QRectF(self._corner, self.photo_point(event.position())).normalized(), None
            self.update()
            self.box_drawn.emit(box)

    @property
    def is_using_tool(self) -> bool:
        return self._painting or self._corner is not None

    def tool_cursor(self) -> Qt.CursorShape:
        if self.can_paint and self.is_boxing:
            return Qt.CursorShape.CrossCursor
        return Qt.CursorShape.BlankCursor if self.can_paint else Qt.CursorShape.ArrowCursor

    def enterEvent(self, event) -> None:
        if self.can_paint:
            self.setFocus(Qt.FocusReason.MouseFocusReason)  # so that holding Space works straight away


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
