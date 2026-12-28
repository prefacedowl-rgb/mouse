"""The opening: the design's mouse says hello, then its yellow lifts like an awning and Home is there."""

import math

from PySide6.QtCore import QElapsedTimer, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath
from PySide6.QtWidgets import QWidget

from mouse.ui import theme
from mouse.ui.icons import draw_logo_body
from mouse.ui.theme import INK, MUSTARD
from mouse.ui.widgets import HINT

ARRIVES, TALKS, LEAVES = 380, 1350, 1900  # milliseconds: when each act ends
BARS = ((37, 9), (48.5, 21), (60, 30), (71.5, 17))  # the logo's sound wave: left edge and height; each is 7.5 wide around y 71
SCALLOP = 40  # as wide as the ones along the top of the stage


class Opening(QWidget):
    """Lies over the whole window. A click or any key ends it at once."""

    ended = Signal()

    def __init__(self, window: QWidget):
        super().__init__(window)
        self.setAccessibleName("Mouse is opening")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setGeometry(window.rect())
        self._before = window.focusWidget()
        self._watch = QElapsedTimer()
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._step)
        window.installEventFilter(self)
        self.moment = 0.0
        self.show()
        self.raise_()
        self.setFocus()

    def start(self) -> None:
        self._watch.start()
        self._timer.start()

    def _step(self) -> None:
        self.moment = self._watch.elapsed()
        if self.moment >= LEAVES:
            self.finish()
        else:
            self.update()

    def finish(self) -> None:
        if self.isHidden():
            return
        self._timer.stop()
        self.parentWidget().removeEventFilter(self)
        self.hide()
        if self._before is not None:
            self._before.setFocus()
        self.ended.emit()
        self.deleteLater()

    def eventFilter(self, watched, event) -> bool:
        if event.type() == event.Type.Resize:
            self.setGeometry(watched.rect())
        return False

    def keyPressEvent(self, event) -> None:
        self.finish()

    def mousePressEvent(self, event) -> None:
        self.finish()

    def paintEvent(self, event) -> None:
        width, height = self.width(), self.height()
        gone = _smooth((self.moment - TALKS) / (LEAVES - TALKS))
        painter = QPainter(self)
        painter.setRenderHint(HINT)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.translate(0, -gone * (height + SCALLOP))
        awning = QPainterPath()
        awning.setFillRule(Qt.FillRule.WindingFill)
        awning.addRect(QRectF(0, 0, width, height + 4))
        for x in range(0, width + SCALLOP, SCALLOP):
            awning.addEllipse(QRectF(x, height - 9, SCALLOP, 26))
        painter.setBrush(QColor(MUSTARD))
        painter.drawPath(awning)

        size = min(300.0, height * 0.36)
        here = _smooth(self.moment / 200)
        painter.setOpacity(here)
        painter.save()
        painter.translate(width / 2, height * 0.42 + size * 0.42)
        pop = _spring(self.moment / ARRIVES)
        talk = self._loudness()
        painter.scale(pop * (1 - 0.025 * talk), pop * (1 + 0.035 * talk))  # it stretches a little as it speaks
        painter.translate(-size / 2, -size * 0.92)
        draw_logo_body(painter, QRectF(0, 0, size, size), INK)
        unit = size / 104
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(MUSTARD))
        painter.drawEllipse(QPointF(58 * unit, 47 * unit), 4.8 * unit, 4.8 * unit)
        for index, (left, tall) in enumerate(BARS):
            tall = max(7.5, tall * (1 + self._bar(index)))
            painter.drawRoundedRect(QRectF(left * unit, (71 - tall / 2) * unit, 7.5 * unit, tall * unit), 3.75 * unit, 3.75 * unit)
        painter.restore()
        shown = _smooth((self.moment - 220) / 320)
        painter.setOpacity(shown)
        painter.setPen(QColor(INK))
        painter.setFont(theme.font(round(size * 0.28), 700, theme.NAME_FONT))
        line = QRectF(0, height * 0.42 + size * 0.5 + (1 - shown) * 18, width, size * 0.4)
        painter.drawText(line, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, "Mouse")

    def _loudness(self) -> float:
        """Two short words, 0 to 1."""
        part = (self.moment - ARRIVES) / (TALKS - ARRIVES)
        return abs(math.sin(part * 2 * math.pi)) if 0 < part < 1 else 0.0

    def _bar(self, index: int) -> float:
        """How much longer (or shorter, below zero) one bar is now. It is the logo exactly before and after speaking."""
        return self._loudness() * 0.55 * math.sin(self.moment / 62 + index * 1.9)


def _smooth(part: float) -> float:
    part = min(1.0, max(0.0, part))
    return part * part * (3 - 2 * part)


def _spring(part: float) -> float:
    """From a bit small to full size, going slightly past it."""
    part = min(1.0, max(0.0, part))
    return 1 - 0.3 * (1 - part) ** 2 * math.cos(part * 7)
