"""The big area in the middle: warm background, scalloped edge, and a framed photo."""

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from mouse.ui import theme
from mouse.ui.widgets import BusyBar, Button, draw_mat, draw_valance, text

AROUND = (0.0365, 0.0592)  # the design leaves this much of the width and height free on each side of the photo
PREVIEW_SIDE = 1600


class Stage(QWidget):
    dropped = Signal(Path)

    def __init__(self, name: str):
        super().__init__()
        self.setAccessibleName(name)
        self.setAcceptDrops(True)
        self.setMinimumSize(300, 200)
        self._picture: QImage | None = None
        self._card: Card | None = None

    def show_photo(self, rgb: np.ndarray | None) -> None:
        self._picture = None
        if rgb is not None:
            step = max(1, -(-max(rgb.shape[:2]) // PREVIEW_SIDE))
            if step > 1:
                rgb = cv2.resize(rgb, (rgb.shape[1] // step, rgb.shape[0] // step), interpolation=cv2.INTER_AREA)
            rgb = np.ascontiguousarray(rgb)
            self._picture = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.shape[1] * 3, QImage.Format.Format_RGB888).copy()
        self.update()

    def show_card(self, card: "Card | None") -> None:
        """Put a card in the middle, on top of everything."""
        if self._card is not None:
            self._card.hide()
            self._card.deleteLater()
        self._card = card
        if card is not None:
            card.setParent(self)
            card.show()
            self._place_card()

    @property
    def card(self) -> "Card | None":
        return self._card

    def _place_card(self) -> None:
        if self._card is not None:
            self._card.setFixedWidth(min(440, self.width() - 40))
            self._card.adjustSize()
            self._card.move((self.width() - self._card.width()) // 2, (self.height() + 18 - self._card.height()) // 2)

    def resizeEvent(self, event) -> None:
        self._place_card()

    def fitted(self, width: float, height: float) -> QRectF:
        """Where a picture of this size goes when it fills the stage."""
        across, down = self.width() * AROUND[0], self.height() * AROUND[1]
        room = QRectF(self.rect()).adjusted(across, down, -across, -down)
        scale = min(room.width() / width, room.height() / height)
        box = QRectF(0, 0, width * scale, height * scale)
        box.moveCenter(room.center())
        return box

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        painter.fillRect(self.rect(), QColor(theme.now().bg))
        self.paint_middle(painter)
        painter.resetTransform()
        draw_valance(painter, self.width())

    def paint_middle(self, painter: QPainter) -> None:
        if self._picture is not None:
            box = self.fitted(self._picture.width(), self._picture.height())
            draw_mat(painter, box)
            painter.drawImage(box, self._picture)

    # Dropping files

    def dragEnterEvent(self, event) -> None:
        if dropped_file(event) is not None:
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        path = dropped_file(event)
        if path is not None:
            event.acceptProposedAction()
            self.dropped.emit(path)


def dropped_file(event) -> Path | None:
    urls = event.mimeData().urls()
    return Path(urls[0].toLocalFile()) if len(urls) == 1 and urls[0].isLocalFile() else None


def draw_camera_sign(painter: QPainter, box: QRectF, words: str = "Camera is on") -> None:
    """Always there while the camera is on, also when its picture is hidden."""
    painter.setFont(theme.font(14, 700))
    place = QRectF(box.left() + 12, box.top() + 12, painter.fontMetrics().horizontalAdvance(words) + 44, 32)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(theme.INK))
    painter.drawRoundedRect(place, 16, 16)
    painter.setBrush(QColor(theme.WARNING))
    painter.drawEllipse(QRectF(place.left() + 12, place.center().y() - 5, 10, 10))
    painter.setPen(QColor(theme.CREAM))
    painter.drawText(place.adjusted(30, 0, 0, 0), Qt.AlignmentFlag.AlignVCenter, words)


class CameraStage(Stage):
    """A stage that can also show what the camera sees."""

    def __init__(self, name: str):
        super().__init__(name)
        self.camera: np.ndarray | None = None
        self.sign = "Camera is on"
        self.is_on = False

    def paint_middle(self, painter: QPainter) -> None:
        if not self.is_on:
            super().paint_middle(painter)
            return
        height, width = self.camera.shape[:2] if self.camera is not None else (720, 1280)
        box = self.fitted(width, height)
        draw_mat(painter, box)
        painter.fillRect(box, QColor(theme.INK))
        if self.camera is not None:
            pixels = np.ascontiguousarray(self.camera)
            painter.drawImage(box, QImage(pixels.data, width, height, width * 3, QImage.Format.Format_RGB888))
        draw_camera_sign(painter, box, self.sign)


class Card(QWidget):
    """A paper card with a title, a line of help, and buttons."""

    def __init__(self, title: str, message: str, *buttons: Button, busy: bool = False):
        super().__init__()
        self.setAccessibleName(title)
        self.title = title
        column = QVBoxLayout(self)
        column.setContentsMargins(28, 26, 28, 28)
        column.setSpacing(6)
        column.addWidget(_centred(text(title, 18, 700, wrap=True)))
        column.addWidget(_centred(text(message, mute=True, wrap=True)))
        column.addSpacing(12)
        if busy:
            column.addWidget(BusyBar())
            column.addSpacing(8)
        for button in buttons:
            row = QHBoxLayout()
            row.addStretch()
            row.addWidget(button)
            row.addStretch()
            column.addLayout(row)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        box = QRectF(self.rect())
        painter.setBrush(theme.colour(theme.INK, 0.16))
        painter.drawRoundedRect(box.adjusted(2, 4, -2, 0), 12, 12)
        painter.setBrush(QColor(theme.now().panel))
        painter.drawRoundedRect(box.adjusted(0, 0, 0, -4), 12, 12)


def _centred(label):
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    return label


class Screen(QWidget):
    """One screen: a toolbar, a stage, and optionally a side panel and a bottom bar."""

    def __init__(self):
        super().__init__()
        self._column = QVBoxLayout(self)
        self._column.setContentsMargins(0, 0, 0, 0)
        self._column.setSpacing(0)

    def build(self, toolbar: QWidget, stage: QWidget, side: QWidget | None = None, bottom: QWidget | None = None,
              left: QWidget | None = None, below: QWidget | None = None) -> None:  # fmt: skip
        self._column.addWidget(toolbar)
        row = QHBoxLayout()
        row.setSpacing(0)
        if left is not None:
            row.addWidget(left)
        middle = QVBoxLayout()
        middle.setSpacing(0)
        middle.addWidget(stage, 1)
        if bottom is not None:
            middle.addWidget(bottom)
        row.addLayout(middle, 1)
        if side is not None:
            row.addWidget(side)
        self._column.addLayout(row, 1)
        if below is not None:
            self._column.addWidget(below)

    undo: Callable[[], None] | None = None
    redo: Callable[[], None] | None = None

    def commit(self) -> None:
        """Put any half-finished change into the project. Called before saving."""

    def leave(self) -> None:
        """Stop anything that should not go on behind another screen, such as sound."""
