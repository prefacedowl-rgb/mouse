"""Buttons, sliders and other small pieces, drawn as in the design."""

from collections.abc import Callable

from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFontMetricsF, QPainter, QPainterPath, QPen, QPixmap, QValidator
from PySide6.QtWidgets import (
    QAbstractButton, QApplication, QButtonGroup, QComboBox, QDialog, QDoubleSpinBox, QFrame, QHBoxLayout, QLabel, QScrollArea, QSizePolicy, QSlider,
    QVBoxLayout, QWidget,
)  # fmt: skip

from mouse.ui import theme
from mouse.ui.icons import draw_icon, icon_size
from mouse.ui.theme import INK, MUSTARD, colour, font

HINT = QPainter.RenderHint.Antialiasing


class Button(QAbstractButton):
    """quiet: toolbar. primary: dark. hero: big mustard. outline: thin border. field: soft fill."""

    HEIGHTS = {"quiet": 36, "primary": 36, "hero": 52, "outline": 36, "field": 44}

    def __init__(self, text: str = "", icon: str | None = None, kind: str = "quiet", hint: str = "", icon_after: bool = False,
                 name: str = "", on_click: Callable[[], None] | None = None):  # fmt: skip
        super().__init__()
        self.kind, self.icon_name, self.hint, self.icon_after = kind, icon, hint, icon_after
        self.setText(text)
        self.setAccessibleName(name or text)
        if name:
            self.setToolTip(name)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)
        self.setSizePolicy(QSizePolicy.Policy.Fixed if kind in {"quiet", "hero"} else QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        if on_click:
            self.clicked.connect(lambda: on_click())

    def show_hint(self, on: bool) -> None:
        self._hides_hint = not on
        self.updateGeometry()
        self.update()

    _hides_hint = False
    on_field = False  # lies on something already in the field colour

    def _font(self):
        bold = {"hero": 700, "primary": 600, "field": 500}.get(self.kind, 600 if self.icon_name in {"back"} else 400)
        return font(16 if self.kind == "hero" else 14, bold)

    def _parts(self) -> tuple[float, float, float, float, float]:
        """Widths: side padding, icon, gap, text, hint."""
        text = QFontMetricsF(self._font()).horizontalAdvance(self.text()) if self.text() else 0
        hint = QFontMetricsF(font(12)).horizontalAdvance(self.hint) + 5 if self.hint and not self._hides_hint else 0
        icon = {"hero": 20, "field": 20}.get(self.kind, min(18, icon_size(self.icon_name))) if self.icon_name else 0
        gap = (10 if self.kind == "hero" else 7) if icon and text else 0
        return {"hero": 18, "primary": 12, "outline": 12}.get(self.kind, 10), icon, gap, text, hint

    def sizeHint(self) -> QSize:
        padding, *widths = self._parts()
        height = self.HEIGHTS[self.kind]
        return QSize(max(height, round(2 * padding + sum(widths) + 0.5)), height + (3 if self.kind == "hero" else 0))

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def keyPressEvent(self, event) -> None:
        if event.key() in {Qt.Key.Key_Return, Qt.Key.Key_Enter} and not event.isAutoRepeat():
            self.click()
        else:
            super().keyPressEvent(event)

    def changeEvent(self, event: QEvent) -> None:
        self.updateGeometry()
        super().changeEvent(event)

    def paintEvent(self, event) -> None:
        t = theme.now()
        painter = QPainter(self)
        painter.setRenderHint(HINT)
        if not self.isEnabled():
            painter.setOpacity(0.45)
        hover, down = self.underMouse() and self.isEnabled(), self.isDown()
        box = QRectF(0, 0, self.width(), self.HEIGHTS[self.kind])
        ink, radius = t.ink, 9
        painter.setPen(Qt.PenStyle.NoPen)
        if self.kind == "hero":
            ink, radius = INK, 14
            drop = 2 if down else 0
            painter.setBrush(QColor(INK if not t.is_dark else "#000000"))
            painter.drawRoundedRect(box.translated(0, 3), radius, radius)
            box.translate(0, drop)
            painter.setBrush(QColor("#FFD25E" if hover and not down else MUSTARD))
            painter.setPen(QPen(QColor(INK), 2))
            painter.drawRoundedRect(box.adjusted(1, 1, -1, -1), radius - 1, radius - 1)
        elif self.kind == "primary":
            ink = t.panel
            painter.setBrush(colour(t.ink, 0.86 if hover else 1))
            painter.drawRoundedRect(box, radius, radius)
        elif self.kind == "outline":
            painter.setBrush(QColor(t.field) if hover else Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(t.track if hover else t.line), 1))
            painter.drawRoundedRect(box.adjusted(0.5, 0.5, -0.5, -0.5), 10, 10)
        elif self.kind == "field" or hover or down:
            painter.setBrush(QColor(t.line if down or (hover and (self.kind == "field" or self.on_field)) else t.field))
            painter.drawRoundedRect(box, 10 if self.kind == "field" else radius, 10 if self.kind == "field" else radius)
        padding, icon, gap, text, hint = self._parts()
        x = padding if self.kind == "field" else (box.width() - icon - gap - text - hint) / 2
        if icon and not self.icon_after:
            draw_icon(painter, self.icon_name, QRectF(x, box.center().y() - icon / 2, icon, icon), ink)
            x += icon + gap
        if self.text():
            painter.setPen(QColor(ink))
            painter.setFont(self._font())
            painter.drawText(QRectF(x, box.top(), text + 2, box.height()), Qt.AlignmentFlag.AlignVCenter, self.text())
            x += text
        if hint:
            painter.setPen(QColor(t.mute))
            painter.setFont(font(12))
            painter.drawText(QRectF(x + 5, box.top(), hint + 2, box.height()), Qt.AlignmentFlag.AlignVCenter, self.hint)
        if icon and self.icon_after:
            draw_icon(painter, self.icon_name, QRectF(x + gap, box.center().y() - icon / 2, icon, icon), ink)


class Choice(QAbstractButton):
    """One of a few options side by side, marked like the design's face sets."""

    def __init__(self, text: str, icon: str | None = None, paint: Callable[[QPainter, QRectF], None] | None = None, height: int = 44):
        super().__init__()
        self._icon, self._paint = icon, paint
        self.setText(text)
        self.setAccessibleName(text)
        self.setToolTip(text if paint else "")
        self.setCheckable(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)
        self.setFixedHeight(height)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:
        return QSize(48, self.height())

    def focusInEvent(self, event) -> None:
        super().focusInEvent(event)
        chosen = self.group().checkedButton() if self.group() else None
        if event.reason() in {Qt.FocusReason.TabFocusReason, Qt.FocusReason.BacktabFocusReason} and chosen not in {None, self}:
            chosen.setFocus(event.reason())  # Tab goes to the chosen one, and the arrow keys to the others

    def paintEvent(self, event) -> None:
        t = theme.now()
        painter = QPainter(self)
        painter.setRenderHint(HINT)
        if not self.isEnabled():
            painter.setOpacity(0.45)
        box = QRectF(self.rect())
        if self.isChecked():
            painter.setPen(QPen(QColor(MUSTARD if t.is_dark else INK), 2))
            painter.drawRoundedRect(box.adjusted(1, 1, -1, -1), 11, 11)
            box.adjust(4, 4, -4, -4)
        painter.setPen(Qt.PenStyle.NoPen)
        if self._paint:
            shape = QPainterPath()
            shape.addRoundedRect(box, 8, 8)
            painter.save()
            painter.setClipPath(shape)
            self._paint(painter, box)
            painter.restore()
            painter.setPen(QPen(QColor(t.track), 1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(box.adjusted(0.5, 0.5, -0.5, -0.5), 7.5, 7.5)
            return
        painter.setBrush(QColor(t.line if self.underMouse() else t.field))
        painter.drawRoundedRect(box, 8 if self.isChecked() else 10, 8 if self.isChecked() else 10)
        painter.setFont(font(14, 700 if self.isChecked() else 500))
        width = painter.fontMetrics().horizontalAdvance(self.text())
        x = box.center().x() - (width + (25 if self._icon else 0)) / 2
        if self._icon:
            draw_icon(painter, self._icon, QRectF(x, box.center().y() - 9, 18, 18), t.ink)
            x += 25
        painter.setPen(QColor(t.ink))
        painter.drawText(QRectF(x, box.top(), width + 4, box.height()), Qt.AlignmentFlag.AlignVCenter, self.text())


class Choices(QWidget):
    """A row (or, stacked, a column) of Choice buttons where exactly one is on."""

    picked = Signal(str)

    def __init__(self, options: dict[str, Choice], name: str, stacked: bool = False):
        super().__init__()
        self.setAccessibleName(name)
        self._options = options
        row = QVBoxLayout(self) if stacked else QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        group = QButtonGroup(self)
        for key, option in options.items():
            row.addWidget(option)
            group.addButton(option)
            option.clicked.connect(lambda _=False, key=key: self.picked.emit(key))
        next(iter(options.values())).setChecked(True)

    @property
    def value(self) -> str:
        return next(key for key, option in self._options.items() if option.isChecked())

    def pick(self, key: str) -> None:
        self._options[key].setChecked(True)

    def option(self, key: str) -> Choice:
        return self._options[key]


class Tick(QAbstractButton):
    """A tick box with a label."""

    def __init__(self, text: str):
        super().__init__()
        self.setText(text)
        self.setAccessibleName(text)
        self.setCheckable(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:
        return QSize(round(QFontMetricsF(font()).horizontalAdvance(self.text())) + 34, 28)

    def paintEvent(self, event) -> None:
        t = theme.now()
        painter = QPainter(self)
        painter.setRenderHint(HINT)
        box = QRectF(1, self.height() / 2 - 9, 18, 18)
        painter.setPen(QPen(QColor(t.ink), 2))
        painter.setBrush(QColor(t.ink if self.isChecked() else t.panel))
        painter.drawRoundedRect(box, 5, 5)
        if self.isChecked():
            draw_icon(painter, "tick", box.adjusted(2, 2, -2, -2), t.panel)
        painter.setFont(font())
        painter.drawText(QRectF(28, 0, self.width() - 28, self.height()), Qt.AlignmentFlag.AlignVCenter, self.text())


class _Slider(QSlider):
    def __init__(self):
        super().__init__(Qt.Orientation.Horizontal)
        self.setFixedHeight(24)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def _x(self) -> float:
        part = (self.value() - self.minimum()) / max(1, self.maximum() - self.minimum())
        return 9 + part * (self.width() - 18)

    def paintEvent(self, event) -> None:
        t = theme.now()
        painter = QPainter(self)
        painter.setRenderHint(HINT)
        if not self.isEnabled():
            painter.setOpacity(0.45)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(t.track))
        painter.drawRoundedRect(QRectF(0, 10, self.width(), 4), 2, 2)
        painter.drawEllipse(QPointF(self._x(), 14), 9, 9)
        painter.setBrush(QColor(t.panel))
        painter.setPen(QPen(QColor(t.ink), 2))
        painter.drawEllipse(QPointF(self._x(), 12), 8, 8)

    def _move_to(self, x: float) -> None:
        part = min(1.0, max(0.0, (x - 9) / max(1, self.width() - 18)))
        self.setValue(round(self.minimum() + part * (self.maximum() - self.minimum())))

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.setSliderDown(True)
            self._move_to(event.position().x())

    def mouseMoveEvent(self, event) -> None:
        if self.isSliderDown():
            self._move_to(event.position().x())

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.setSliderDown(False)

    def wheelEvent(self, event) -> None:
        event.ignore()  # scrolling the panel must not change a setting


class Slider(QWidget):
    """A named slider. `changed` comes all the time while dragging, `settled` once at the end."""

    changed = Signal(int)
    settled = Signal(int)  # the value from before the change

    def __init__(self, label: str, low: int, high: int, value: int, unit: str = "", signed: bool = False):
        super().__init__()
        self._unit, self._signed, self._before, self._setting = unit, signed, value, False
        self._name, self._text = text(label, weight=600), text("", mute=True)
        self._text.setFont(theme.numbers())
        self.slider = _Slider()
        self.slider.setAccessibleName(label)
        self.slider.setRange(low, high)
        top = QHBoxLayout()
        top.addWidget(self._name)
        top.addStretch()
        top.addWidget(self._text)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(2)
        column.addLayout(top)
        column.addWidget(self.slider)
        self.slider.valueChanged.connect(self._moved)
        self.slider.sliderReleased.connect(self._settle)
        self._keys = QTimer(self)  # a run of arrow keys counts as one change
        self._keys.setSingleShot(True)
        self._keys.setInterval(500)
        self._keys.timeout.connect(self._settle)
        self.set(value)

    @property
    def value(self) -> int:
        return self.slider.value()

    def set(self, value: int) -> None:
        """Show a value without announcing it."""
        self._setting = True
        self.slider.setValue(value)
        self._setting = False
        self._before = self.value
        self._keys.stop()
        self._show()

    def finish(self) -> None:
        """Settle now, if a change is still open."""
        if self._keys.isActive():
            self._settle()

    def _moved(self) -> None:
        self._show()
        if not self._setting:
            self.changed.emit(self.value)
            if not self.slider.isSliderDown():
                self._keys.start()

    def _settle(self) -> None:
        self._keys.stop()
        before, self._before = self._before, self.value
        if before != self.value:
            self.settled.emit(before)

    def _show(self) -> None:
        sign = "+" if self._signed and self.value > 0 else ""
        self._text.setText(f"{sign}{self.value}{self._unit}".replace("-", "−"))


class Wave(QWidget):
    """The design's sound bars. Click or drag to move through the recording."""

    moved = Signal(float)  # 0 to 1

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(42)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setAccessibleName("Recording")
        self._bars, self._part, self.live = [], 0.0, False

    def show_bars(self, bars) -> None:
        self._bars, self._part = list(map(float, bars)), 0.0
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus if self.live else Qt.FocusPolicy.StrongFocus)
        self.update()

    def add_live(self, level: float) -> None:
        self._bars.append(level)
        self.update()

    def set_part(self, part: float) -> None:
        self._part = part
        self.update()

    def paintEvent(self, event) -> None:
        t = theme.now()
        count = max(1, self.width() // 8)
        painter = QPainter(self)
        painter.setRenderHint(HINT)
        middle, tall = self.height() / 2, self.height() - 8
        for i in range(count):
            if self.live:
                index = len(self._bars) - count + i
                level = self._bars[index] if index >= 0 else 0
            elif self._bars:
                first = i * len(self._bars) // count
                level = max(self._bars[first : max(first + 1, (i + 1) * len(self._bars) // count)])
            else:
                level = 0
            played = self.live or (self._part > 0 and (i + 0.5) / count <= self._part)
            painter.setPen(QPen(QColor(t.ink if played else t.track), 4.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            half = max(0.1, level * tall / 2)
            painter.drawLine(QPointF(i * 8 + 4, middle - half), QPointF(i * 8 + 4, middle + half))

    def mousePressEvent(self, event) -> None:
        if not self.live and self._bars:
            self.moved.emit(min(1.0, max(0.0, event.position().x() / self.width())))

    mouseMoveEvent = mousePressEvent

    def keyPressEvent(self, event) -> None:
        step = {Qt.Key.Key_Left: -0.02, Qt.Key.Key_Right: 0.02}.get(event.key())
        if step and not self.live and self._bars:
            self.moved.emit(min(1.0, max(0.0, self._part + step)))
        else:
            super().keyPressEvent(event)


class BusyBar(QWidget):
    """Moves while something is working but can't say how far it is."""

    def __init__(self):
        super().__init__()
        self.setFixedHeight(6)
        self._at = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(30)
        self._timer.timeout.connect(self._step)

    def showEvent(self, event) -> None:
        self._timer.start()

    def hideEvent(self, event) -> None:
        self._timer.stop()

    def _step(self) -> None:
        self._at = (self._at + 0.012) % 1
        self.update()

    def paintEvent(self, event) -> None:
        t = theme.now()
        painter = QPainter(self)
        painter.setRenderHint(HINT)
        painter.setPen(Qt.PenStyle.NoPen)
        path = QPainterPath()
        path.addRoundedRect(QRectF(self.rect()), 3, 3)
        painter.setClipPath(path)
        painter.fillRect(self.rect(), QColor(t.line))
        width = self.width() * 0.3
        painter.setBrush(QColor(MUSTARD if t.is_dark else INK))
        painter.drawRoundedRect(QRectF(-width + self._at * (self.width() + width), 0, width, 6), 3, 3)


class PartBar(QWidget):
    """How far something is."""

    def __init__(self, name: str):
        super().__init__()
        self.setFixedHeight(10)
        self._name, self._part = name, 0.0
        self.show_part(0)

    def show_part(self, part: float) -> None:
        self._part = min(1.0, max(0.0, part))
        self.setAccessibleName(f"{self._name}: {self._part:.0%}")
        self.update()

    def paintEvent(self, event) -> None:
        t = theme.now()
        painter = QPainter(self)
        painter.setRenderHint(HINT)
        painter.setPen(Qt.PenStyle.NoPen)
        box = QRectF(self.rect())
        painter.setBrush(QColor(t.line))
        painter.drawRoundedRect(box, 5, 5)
        if self._part > 0:
            painter.setBrush(QColor(MUSTARD if t.is_dark else INK))
            painter.drawRoundedRect(QRectF(0, 0, max(10.0, box.width() * self._part), 10), 5, 5)


_MOVES = {QEvent.Type.Move, QEvent.Type.Resize, QEvent.Type.Hide, QEvent.Type.Show}


def _holds(watched: QObject, target: QWidget) -> bool:
    """Whether the target moves along with `watched`, as when a column scrolls."""
    try:
        return isinstance(watched, QWidget) and watched.isAncestorOf(target)
    except RuntimeError:  # the widget has been deleted
        return False


class FocusRing(QWidget):
    """Shows where the keyboard is: the design's 3 px ring, 2 px away, only when using the keyboard. Every window needs its own."""

    _by_keyboard = False  # shared, so a window opened with the keyboard shows it at once

    def __init__(self, window: QWidget):
        super().__init__(window)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.hide()
        self._target: QWidget | None = window.focusWidget()
        application = QApplication.instance()
        application.installEventFilter(self)
        application.focusChanged.connect(self._moved)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        kind = event.type()
        if kind == QEvent.Type.KeyPress and event.key() in {Qt.Key.Key_Tab, Qt.Key.Key_Backtab}:
            FocusRing._by_keyboard = True
        elif kind == QEvent.Type.MouseButtonPress:
            FocusRing._by_keyboard = False
            self.hide()
        elif (watched is self._target and kind in _MOVES) or (kind == QEvent.Type.Move and self._target is not None and _holds(watched, self._target)):
            QTimer.singleShot(0, self, self.place)
        return False

    def _moved(self, old: QWidget | None, new: QWidget | None) -> None:
        self._target = new
        self.place()

    def place(self) -> None:
        target, window = self._target, self.parentWidget()
        try:
            usable = target is not None and self._by_keyboard and not target.visibleRegion().isEmpty() and window.isAncestorOf(target)
        except RuntimeError:  # the widget has been deleted
            self._target, usable = None, False
        if not usable:
            self.hide()
            return
        self.setGeometry(target.rect().translated(target.mapTo(window, target.rect().topLeft())).adjusted(-5, -5, 5, 5))
        self.raise_()
        self.show()
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(HINT)
        painter.setPen(QPen(QColor(theme.now().ink), 3))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5), 12, 12)


class Note(QWidget):
    """A message on a screen: what happened, and what to do next."""

    def __init__(self):
        super().__init__()
        self._text = text("", wrap=True)
        row = QHBoxLayout(self)
        row.setContentsMargins(40, 10, 12, 10)
        row.addWidget(self._text)
        self.hide()

    @property
    def message(self) -> str:
        return self._text.text() if not self.isHidden() else ""

    def say(self, message: str) -> None:
        self._text.setText(message)
        self.setAccessibleName(message)
        self.setVisible(bool(message))

    def paintEvent(self, event) -> None:
        t = theme.now()
        painter = QPainter(self)
        painter.setRenderHint(HINT)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(t.field))
        painter.drawRoundedRect(QRectF(self.rect()), 10, 10)
        draw_icon(painter, "warning", QRectF(12, 11, 18, 18), t.ink)


class Picker(QComboBox):
    """A drop-down list."""

    def __init__(self, name: str, options: dict[str, str], strong: bool = False):
        super().__init__()
        self.setAccessibleName(name)
        self.setProperty("strong", strong)
        self.show_options(options)

    def show_options(self, options: dict[str, str]) -> None:
        if options != {self.itemData(i): self.itemText(i) for i in range(self.count())}:
            self.clear()
            for key, label in options.items():
                self.addItem(label, key)

    def pick(self, key: str) -> None:
        self.setCurrentIndex(max(0, self.findData(key)))

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(HINT)
        draw_icon(painter, "down", QRectF(self.width() - 28, self.height() / 2 - 8, 16, 16), theme.now().ink)

    def wheelEvent(self, event) -> None:
        event.ignore()


class Amount(QDoubleSpinBox):
    """A number to type, or to change with the arrow keys."""

    settled = Signal(float)

    def __init__(self, name: str, lowest: float, highest: float, unit: str):
        super().__init__()
        self.setAccessibleName(name)
        self.setRange(lowest, highest)
        self.setDecimals(2)
        self.setSuffix(f" {unit}")
        self.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        self.setKeyboardTracking(False)
        self.lineEdit().setAccessibleName(name)
        self.lineEdit().setFocusPolicy(Qt.FocusPolicy.ClickFocus)  # the tab key stops at the box itself
        self.valueChanged.connect(self.settled)

    def textFromValue(self, value: float) -> str:
        return f"{value:.2f}".rstrip("0").rstrip(".")

    def valueFromText(self, text: str) -> float:
        return float(text.removesuffix(self.suffix()).strip().replace(",", ".") or self.minimum())

    def validate(self, text: str, at: int):
        words = text.removesuffix(self.suffix()).strip()
        if words in {"", ".", ","}:
            return QValidator.State.Intermediate, text, at
        try:
            value = float(words.replace(",", "."))
        except ValueError:
            return QValidator.State.Invalid, text, at
        if not self.minimum() <= value <= self.maximum():
            return (QValidator.State.Intermediate if value < self.minimum() else QValidator.State.Invalid), text, at
        return QValidator.State.Acceptable, text, at

    def show_value(self, value: float) -> None:
        """Without telling anyone."""
        if abs(value - self.value()) > 1e-6:
            self.blockSignals(True)
            self.setValue(value)
            self.blockSignals(False)

    def wheelEvent(self, event) -> None:
        event.ignore()


class Question(QDialog):
    """A short question in the design's style. ask() returns the key of the button pressed, or None."""

    def __init__(self, parent: QWidget, title: str, message: str, answers: dict[str, str]):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.answer: str | None = None
        column = QVBoxLayout(self)
        column.setContentsMargins(24, 22, 24, 20)
        column.setSpacing(8)
        heading = text(title, 18, 700, wrap=True)
        column.addWidget(heading)
        column.addWidget(text(message, mute=True, wrap=True))
        column.addSpacing(12)
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addStretch()
        self.buttons = {}
        for index, (key, label) in enumerate(answers.items()):  # the main answer comes first, and is shown last
            button = Button(label, kind="outline" if index else "primary", on_click=lambda key=key: self._choose(key))
            self.buttons[key] = button
            row.insertWidget(1, button)
        column.addLayout(row)
        self.setMinimumWidth(420)
        self.setMaximumWidth(520)
        next(iter(self.buttons.values())).setFocus()
        self.ring = FocusRing(self)

    def _choose(self, key: str) -> None:
        self.answer = key
        self.accept()

    def keyPressEvent(self, event) -> None:
        if event.key() in {Qt.Key.Key_Return, Qt.Key.Key_Enter}:
            focused = self.focusWidget()
            (focused if isinstance(focused, Button) else next(iter(self.buttons.values()))).click()
        else:
            super().keyPressEvent(event)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        QTimer.singleShot(0, self.ring, self.ring.place)

    def ask(self) -> str | None:
        self.exec()
        self.deleteLater()
        return self.answer


def text(words: str, size: int = 14, weight: int = 400, mute: bool = False, wrap: bool = False) -> QLabel:
    label = QLabel(words)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setFont(font(size, weight))
    label.setProperty("mute", mute)
    label.setWordWrap(wrap)
    return label


class Bar(QFrame):
    """A strip or column in the panel colour, with a line on one side."""

    def __init__(self, line: str):
        super().__init__()
        self._line = line

    def paintEvent(self, event) -> None:
        t = theme.now()
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(t.panel))
        w, h = self.width(), self.height()
        box = {"top": (0, 0, w, 1), "bottom": (0, h - 1, w, 1), "left": (0, 0, 1, h), "right": (w - 1, 0, 1, h), "": (0, 0, 0, 0)}
        painter.fillRect(*box[self._line], QColor(t.line))


class Toolbar(Bar):
    """The design's 56 px row under the title."""

    def __init__(self, *items: QWidget | str | int):
        super().__init__("bottom")
        self.setFixedHeight(56)
        row = QHBoxLayout(self)
        row.setContentsMargins(16, 0, 16, 1)
        row.setSpacing(6)
        for item in items:
            if item == "line":
                divider = QFrame()
                divider.setFixedSize(13, 24)
                divider.paintEvent = lambda event, d=divider: QPainter(d).fillRect(6, 0, 1, 24, QColor(theme.now().line))
                row.addWidget(divider)
            elif item == "space":
                row.addStretch(1)
            elif isinstance(item, int):
                row.addSpacing(item)
            else:
                row.addWidget(item)


class ZoomButtons(QWidget):
    """Out, fit and in, on the design's one rounded field."""

    def __init__(self, canvas):
        super().__init__()
        self.smaller = Button(icon="minus", name="Zoom out", on_click=lambda: canvas.zoom_by(1 / 1.25))
        self.fit = Button("100%", name="Fit photo to window", on_click=lambda: canvas.fit())
        self.fit.setMinimumWidth(52)
        self.bigger = Button(icon="plus", name="Zoom in", on_click=lambda: canvas.zoom_by(1.25))
        canvas.zoomed.connect(lambda percent: self.fit.setText(f"{percent}%"))
        self.setFixedHeight(36)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        for button in (self.smaller, self.fit, self.bigger):
            button.on_field = True
            row.addWidget(button)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(HINT)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(theme.now().field))
        painter.drawRoundedRect(QRectF(self.rect()), 9, 9)


class SidePanel(Bar):
    """A column beside the stage: the design's 288 px one on the right, or another. It scrolls when the window is small."""

    def __init__(self, width: int = 288, line: str = "left", margins: tuple[int, int, int, int] = (16, 16, 16, 16), spacing: int = 16):
        super().__init__(line)
        self.setFixedWidth(width)
        inside = QWidget()
        self.column = QVBoxLayout(inside)
        self.column.setContentsMargins(*margins)
        self.column.setSpacing(spacing)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        area.setWidget(inside)
        self._outer = QVBoxLayout(self)
        self._outer.setContentsMargins(*((1, 0, 0, 0) if line == "left" else (0, 0, 1, 0)))
        self._outer.setSpacing(0)
        self._outer.addWidget(area)

    def pin(self, *widgets: QWidget, spacing: int = 6) -> None:
        """Keep these below the rest, where they don't scroll away."""
        foot = Bar("top")
        column = QVBoxLayout(foot)
        column.setContentsMargins(16, 13, 16, 14)
        column.setSpacing(spacing)
        for widget in widgets:
            column.addWidget(widget)
        self._outer.addWidget(foot)

    def add(self, *widgets: QWidget, spacing: int | None = None) -> None:
        """Add widgets; with `spacing`, as one tighter group."""
        if spacing is None:
            for widget in widgets:
                self.column.addWidget(widget)
            return
        group = QVBoxLayout()
        group.setSpacing(spacing)
        for widget in widgets:
            group.addWidget(widget)
        self.column.addLayout(group)


def draw_valance(painter: QPainter, width: float) -> None:
    """The scalloped edge along the top of the design's stage."""
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(theme.now().valance))
    path = QPainterPath()
    for x in range(0, int(width) + 40, 40):
        path.moveTo(x, 0)
        path.lineTo(x + 40, 0)
        path.lineTo(x + 40, 4)
        path.arcTo(QRectF(x, -9, 40, 26), 0, -180)
        path.closeSubpath()
    painter.drawPath(path)


def draw_mat(painter: QPainter, photo: QRectF, scale: float = 1) -> None:
    """The cream frame and soft edge around the design's photo."""
    s = scale
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(colour(INK, 0.16))
    painter.drawRoundedRect(photo.adjusted(-6 * s, -1 * s, 6 * s, 11 * s), 6 * s, 6 * s)
    painter.setBrush(QColor(theme.now().mat))
    painter.drawRoundedRect(photo.adjusted(-8 * s, -8 * s, 8 * s, 8 * s), 6 * s, 6 * s)


def checkerboard(first: str = "#FFFFFF", second: str = "#D9D9D9", size: int = 10) -> QBrush:
    tile = QPixmap(size * 2, size * 2)
    tile.fill(QColor(first))
    painter = QPainter(tile)
    painter.fillRect(0, 0, size, size, QColor(second))
    painter.fillRect(size, size, size, size, QColor(second))
    painter.end()
    return QBrush(tile)
