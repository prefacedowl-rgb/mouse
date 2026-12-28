"""The timeline: the sound, the mouth shapes and the moods, from a few seconds to over an hour."""

import math
from bisect import bisect_left, bisect_right

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QSizePolicy, QWidget

from mouse.audio.overview import Overview
from mouse.core.timeline_editor import TimelineEditor
from mouse.lipsync.timeline import MouthTimeline
from mouse.ui import theme
from mouse.ui.face_art import draw_lips
from mouse.ui.player import clock
from mouse.ui.theme import CREAM, INK, MUSTARD, font

LABELS = 84  # the column with the names of the tracks
RULER, SOUND, MOUTH, MOOD, GAP, STRIP = 24, 48, 40, 40, 5, 20
CLOSEST = 400.0  # points for one second
SNAP, EDGE = 7, 8  # points
MOUTH_FITS = 34  # points a mouth needs for its picture
STEPS = (0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1200)
MOOD_TYPE = "application/x-mouse-mood"
MOOD_COLOURS = {"neutral": "#CBBFAB", "happy": MUSTARD, "sad": "#2F6468", "angry": "#C8402F", "surprised": "#F2A59C", "calm": "#2E7D5B",
                "excited": "#E98A3A"}  # fmt: skip
_LIGHT_WORDS = {"sad", "angry", "calm"}
_OPEN = {"X": 0.06, "A": 0.12, "B": 0.35, "G": 0.35, "F": 0.45, "H": 0.6, "C": 0.6, "E": 0.7, "D": 1.0}


class Timeline(QWidget):
    scrubbed = Signal(float)  # the playhead is being dragged
    scrub_ended = Signal()
    selection_changed = Signal()
    moving = Signal()  # a mood is changing under the mouse
    settled = Signal()  # a change is finished
    dropped = Signal(str, float)  # a mood, and where

    def __init__(self):
        super().__init__()
        self.setAccessibleName("Timeline")
        self.setAccessibleDescription("Left and Right move the playhead or the chosen mood. Page Up and Page Down choose a mood. Enter chooses the mouth.")
        self.setFixedHeight(RULER + SOUND + MOUTH + MOOD + 3 * GAP + STRIP)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.editor: TimelineEditor | None = None
        self.style_name = "paper"
        self.seconds = 1.0
        self.playhead = 0.0
        self.mouth: MouthTimeline | None = None
        self.mouth_message = ""
        self.block: tuple[int, int] | None = None  # the chosen mouth, in samples
        self._sound: Overview | None = None
        self._open: Overview | None = None
        self._start, self._scale = 0.0, 1.0  # the first second shown, and points for one second
        self._fits = True
        self._tool: str | None = None
        self._press = self._press_strip = 0.0
        self._moved = False
        self._ghost: tuple[str, float] | None = None
        self._layer: QPixmap | None = None
        self._layer_of: tuple | None = None
        self._nudged: float | None = None
        self._nudges = QTimer(self)  # a run of arrow keys is one change
        self._nudges.setSingleShot(True)
        self._nudges.setInterval(500)
        self._nudges.timeout.connect(self.finish)

    # What it shows

    def show_editor(self, editor: TimelineEditor | None) -> None:
        self.finish()
        self.editor, self.seconds = editor, max(0.01, editor.seconds if editor else 1.0)
        self.mouth = self._sound = self._open = self.block = self._tool = self._ghost = None
        self.playhead = 0.0
        self.fit()

    def show_sound(self, overview: Overview) -> None:
        self._sound = overview
        self.refresh()

    def show_mouth(self, mouth: MouthTimeline | None, message: str = "") -> None:
        if mouth is not None and mouth != self.mouth:
            moments = (np.arange(math.ceil(mouth.length / mouth.rate * 50)) * mouth.rate / 50).astype(int)
            levels = np.array([_OPEN[shape] for shape in mouth.shapes], np.float32)
            self._open = Overview(levels[np.searchsorted(mouth.starts, moments, "right") - 1], 50)
        self.mouth, self.mouth_message = mouth, message
        self.refresh()

    def refresh(self) -> None:
        self._layer = None
        self.update()

    def show_playhead(self, seconds: float, follow: bool = False) -> None:
        self.playhead = seconds
        if follow and not self._start <= seconds < self._start + self._shown:
            self._scroll_to(seconds - self._shown * 0.08)
        self.update()

    def choose(self, mood: int | None = None, block: tuple[int, int] | None = None) -> None:
        """Select a mood, or a mouth, or nothing."""
        self.editor.select(mood)
        self.block = block
        self.refresh()
        self.selection_changed.emit()

    def choose_mouth(self, seconds: float) -> None:
        """Select the mouth at a moment, and zoom in if it is too small to see."""
        if self.mouth is None:
            return
        rate = self.mouth.rate
        start, end, _ = self.mouth.block_at(int(seconds * rate + 1e-6))
        if (end - start) / rate * self._scale < MOUTH_FITS * 0.6:
            self._zoom_to(min(CLOSEST, max(self._scale, 1.2 * MOUTH_FITS * rate / (end - start), 60)), seconds, self._x(seconds))
        if not self._start <= seconds <= self._start + self._shown:
            self._scroll_to(seconds - self._shown / 2)
        self.choose(None, (start, end))

    # Moving around

    @property
    def _width(self) -> float:
        return max(1.0, self.width() - LABELS - 16)

    @property
    def _shown(self) -> float:
        """Seconds that fit."""
        return self._width / self._scale

    def _x(self, seconds: float) -> float:
        return LABELS + (seconds - self._start) * self._scale

    def _time(self, x: float) -> float:
        return min(self.seconds, max(0.0, self._start + (x - LABELS) / self._scale))

    def fit(self) -> None:
        self._start, self._scale, self._fits = 0.0, self._width / self.seconds, True
        self.refresh()

    def zoom_by(self, factor: float | None, x: float | None = None) -> None:
        """Around the mouse, or else the playhead. None shows everything."""
        if factor is None:
            self.fit()
            return
        if x is None:
            x = self._x(self.playhead) if self._start <= self.playhead <= self._start + self._shown else LABELS + self._width / 2
        self._zoom_to(self._scale * factor, self._time(x), x)

    def _zoom_to(self, scale: float, seconds: float, x: float) -> None:
        least = self._width / self.seconds
        self._scale = min(max(scale, least), max(CLOSEST, least * 8))
        self._fits = self._scale <= least * 1.0001
        self._scroll_to(seconds - (x - LABELS) / self._scale)

    def _scroll_to(self, start: float) -> None:
        self._start = min(max(0.0, start), max(0.0, self.seconds - self._shown))
        self.refresh()

    def resizeEvent(self, event) -> None:
        if self._fits:
            self.fit()
        else:
            self._zoom_to(self._scale, self._start, LABELS)

    # Where things are

    def _track(self, name: str) -> QRectF:
        tops = {"ruler": (0, RULER), "sound": (RULER, SOUND), "mouth": (RULER + SOUND + GAP, MOUTH), "mood": (RULER + SOUND + MOUTH + 2 * GAP, MOOD),
                "strip": (RULER + SOUND + MOUTH + MOOD + 3 * GAP, STRIP)}  # fmt: skip
        return QRectF(LABELS, tops[name][0], self._width, tops[name][1])

    def _track_at(self, y: float) -> str:
        return next((name for name in ("ruler", "sound", "mouth", "mood") if y < self._track(name).bottom() + GAP / 2), "strip")

    def mood_box(self, index: int) -> QRectF:
        span, track = self.editor.moods[index], self._track("mood")
        left = self._x(span.start)
        return QRectF(left, track.top(), max(3.0, self._x(span.end) - left), track.height())

    def _mood_tool(self, x: float) -> tuple[int, str] | None:
        """The mood under the mouse, and whether that is its start, its end or its middle."""
        moods = self.editor.moods
        near = bisect_right([m.start for m in moods], self._start + (x - LABELS + EDGE) / self._scale) - 1
        for index in (self.editor.selected, near, near - 1):  # the chosen one first, where two touch
            if index is None or not 0 <= index < len(moods):
                continue
            box = self.mood_box(index)
            reach = min(EDGE, box.width() / 4)
            outside = EDGE / 2
            if box.left() - outside <= x <= box.right() + outside:
                return index, "start" if x < box.left() + reach else "end" if x > box.right() - reach else "move"
        return None

    # The mouse

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self.editor is None or event.position().x() < LABELS - EDGE:
            return
        self.finish()
        x, track = event.position().x(), self._track_at(event.position().y())
        self._press, self._moved = x, False
        if track == "strip":
            left, right = self._handle()
            if not left <= x <= right:
                self._scroll_to((x - LABELS) / self._width * self.seconds - self._shown / 2)
            self._tool, self._press_strip = "strip", self._start
            return
        found = self._mood_tool(x) if track == "mood" else None
        if found:
            self.choose(found[0])
            self._tool = found[1]
            self.editor.begin()
        elif track == "mouth" and self.mouth is not None:
            self.choose_mouth(self._time(x))
        else:
            if track in {"mood", "mouth"}:
                self.choose()
            self._tool = "scrub"
            self._scrub(x)
        self._show_cursor(event.position())

    def mouseMoveEvent(self, event) -> None:
        x = event.position().x()
        if self._tool == "strip":
            self._scroll_to(self._press_strip + (x - self._press) / self._width * self.seconds)
        elif self._tool == "scrub":
            self._scrub(x)
        elif self._tool is not None:
            self._moved = self._moved or abs(x - self._press) > 3
            if self._moved:
                by = (x - self._press) / self._scale
                free = event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier)
                snap = 0 if free else SNAP / self._scale
                if self._tool == "move":
                    self.editor.move(by, snap, (self.playhead,))
                else:
                    self.editor.resize(self._tool == "end", by, snap, (self.playhead,))
                self.refresh()
                self.moving.emit()
        self._show_cursor(event.position())

    def mouseReleaseEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self._tool is None:
            return
        tool, self._tool = self._tool, None
        if tool == "scrub":
            self.scrub_ended.emit()
        elif tool != "strip" and self.editor.end():
            self.settled.emit()
        self._show_cursor(event.position())

    def _scrub(self, x: float) -> None:
        self.show_playhead(self._time(x))
        self.scrubbed.emit(self.playhead)

    def _show_cursor(self, position: QPointF) -> None:
        shape = Qt.CursorShape.ArrowCursor
        if self.editor is not None and position.x() >= LABELS - EDGE:
            track = self._track_at(position.y())
            tool = self._tool or (track == "mood" and (self._mood_tool(position.x()) or (0, ""))[1])
            if tool in {"start", "end"}:
                shape = Qt.CursorShape.SizeHorCursor
            elif tool == "move":
                shape = Qt.CursorShape.ClosedHandCursor if self._tool else Qt.CursorShape.OpenHandCursor
            elif track == "mouth" and self.mouth is not None and not self._tool:
                shape = Qt.CursorShape.PointingHandCursor
        self.setCursor(shape)

    def wheelEvent(self, event) -> None:
        turned, x = event.angleDelta(), event.position().x()
        if event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier):
            self.zoom_by(1.0015 ** turned.y(), max(LABELS, x))
        else:
            pixels = event.pixelDelta()
            by = (pixels.x() or pixels.y()) if not pixels.isNull() else (turned.x() or turned.y()) / 2
            self._scroll_to(self._start - by / self._scale)

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.NativeGesture and event.gestureType() == Qt.NativeGestureType.ZoomNativeGesture:
            self.zoom_by(1 + event.value(), max(LABELS, event.position().x()))
            return True
        return super().event(event)

    # Dropping a mood

    def dragEnterEvent(self, event) -> None:
        if self.editor is not None and event.mimeData().hasFormat(MOOD_TYPE):
            event.acceptProposedAction()

    def dragMoveEvent(self, event) -> None:
        self._ghost = _mood_in(event), self._time(event.position().x())
        event.acceptProposedAction()
        self.update()

    def dragLeaveEvent(self, event) -> None:
        self._ghost = None
        self.update()

    def dropEvent(self, event) -> None:
        self._ghost = None
        event.acceptProposedAction()
        self.dropped.emit(_mood_in(event), self._time(event.position().x()))
        self.setFocus()

    # The keyboard

    def keyPressEvent(self, event) -> None:
        key, keys = event.key(), Qt.Key
        if self.editor is None or self._tool is not None:
            super().keyPressEvent(event)
            return
        ways = {keys.Key_Left: -1, keys.Key_Right: 1}
        if key in ways:
            by = ways[key] * (1.0 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else 0.1)
            if self.editor.selected is None:
                self._go(self.playhead + by)
                return
            if self._nudged is None:
                self.editor.begin()
                self._nudged, self._nudges_end = 0.0, bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
            self._nudged += by
            if self._nudges_end:
                self.editor.resize(True, self._nudged)
            else:
                self.editor.move(self._nudged)
            self._nudges.start()
            self.refresh()
            self.moving.emit()
        elif key in {keys.Key_Home, keys.Key_End}:
            self._go(0.0 if key == keys.Key_Home else self.seconds)
        elif key in {keys.Key_PageUp, keys.Key_PageDown} and self.editor.moods:
            self.finish()
            now, last = self.editor.selected, len(self.editor.moods) - 1
            if now is None:
                now = bisect_left([m.start for m in self.editor.moods], self.playhead) - (key == keys.Key_PageDown)
            chosen = min(last, max(0, now + (1 if key == keys.Key_PageDown else -1)))
            self.choose(chosen)
            span = self.editor.mood
            if not self._start <= span.start <= self._start + self._shown:
                self._scroll_to(span.start - self._shown / 4)
        elif key in {keys.Key_Return, keys.Key_Enter} and self.mouth is not None:
            self.finish()
            self.choose_mouth(self.playhead)
        elif key in {keys.Key_Delete, keys.Key_Backspace} and self.editor.selected is not None:
            self.finish()
            self.editor.delete()
            self.refresh()
            self.settled.emit()
        elif key == keys.Key_Escape and (self.editor.selected is not None or self.block):
            self.finish()
            self.choose()
        else:
            super().keyPressEvent(event)

    def _go(self, seconds: float) -> None:
        self.show_playhead(min(self.seconds, max(0.0, seconds)), follow=True)
        self.scrubbed.emit(self.playhead)
        self.scrub_ended.emit()

    def finish(self) -> None:
        """Settle an open run of arrow keys."""
        if self._nudged is not None:
            self._nudged = None
            self._nudges.stop()
            if self.editor.end():
                self.settled.emit()

    # Drawing

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        ratio, t = self.devicePixelRatioF(), theme.now()
        if self._layer is None or self._layer_of != (self.size(), ratio, t):
            self._layer, self._layer_of = QPixmap(self.size() * ratio), (self.size(), ratio, t)
            self._layer.setDevicePixelRatio(ratio)
            self._layer.fill(QColor(t.panel))
            inside = QPainter(self._layer)
            inside.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
            self._draw_tracks(inside)
            inside.end()
        painter.drawPixmap(0, 0, self._layer)
        if self.editor is None:
            return
        if self._ghost:
            self._draw_ghost(painter)
        x = self._x(self.playhead)
        if LABELS - 1 <= x <= LABELS + self._width + 1:
            painter.setPen(QPen(QColor(t.ink), 2))
            painter.drawLine(QPointF(x, 14), QPointF(x, self._track("mood").bottom()))
            painter.setBrush(QColor(MUSTARD))
            painter.drawEllipse(QPointF(x, 10), 6, 6)

    def _draw_tracks(self, painter: QPainter) -> None:
        t = theme.now()
        painter.setFont(font(13, 600))
        painter.setPen(QColor(t.ink))
        for name, label in (("sound", "Sound"), ("mouth", "Mouth"), ("mood", "Moods")):
            painter.drawText(QRectF(16, self._track(name).top(), LABELS - 16, self._track(name).height()), Qt.AlignmentFlag.AlignVCenter, label)
        if self.editor is None:
            return
        self._draw_ruler(painter)
        painter.save()
        painter.setClipRect(QRectF(LABELS - 2, RULER, self._width + 4, self.height() - RULER))
        self._draw_sound(painter)
        self._draw_mouths(painter)
        self._draw_moods(painter)
        painter.restore()
        left, right = self._handle()
        strip = self._track("strip")
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(t.field))
        painter.drawRoundedRect(QRectF(strip.left(), strip.top() + 5, strip.width(), 8), 4, 4)
        painter.setBrush(QColor(t.track))
        painter.drawRoundedRect(QRectF(left, strip.top() + 5, right - left, 8), 4, 4)

    def _handle(self) -> tuple[float, float]:
        """Left and right of the part of the strip that says what is shown."""
        width = max(24.0, self._width * min(1.0, self._shown / self.seconds))
        spare = self.seconds - self._shown
        left = LABELS + (self._width - width) * (self._start / spare if spare > 1e-9 else 0)
        return left, left + width

    def _draw_ruler(self, painter: QPainter) -> None:
        t = theme.now()
        step = next((s for s in STEPS if s * self._scale >= 74), STEPS[-1])
        painter.setFont(theme.numbers(12))
        for i in range(math.floor(self._start / step), math.ceil((self._start + self._shown) / step) + 1):
            x = self._x(i * step)
            if LABELS - 1 <= x <= LABELS + self._width:
                painter.setPen(QPen(QColor(t.track), 1))
                painter.drawLine(QPointF(x, RULER - 6), QPointF(x, RULER - 1))
                if x + 40 <= LABELS + self._width + 16:
                    painter.setPen(QColor(t.mute))
                    painter.drawText(QPointF(x + 4, RULER - 7), clock(i * step + 1e-6, step < 1))

    def _draw_sound(self, painter: QPainter) -> None:
        track = self._track("sound")
        if self._sound is None:
            self._say(painter, track, "Listening to the recording…")
            return
        step = 8 / self._scale  # bars belong to moments, so they stay still while scrolling
        first = math.floor(self._start / step)
        count = math.ceil(self._width / 8) + 2
        painter.setPen(QPen(QColor(theme.now().track), 4.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        middle, tall = track.center().y(), track.height() - 10
        for i, level in enumerate(self._sound.bars(first * step, step, count)):
            x = self._x((first + i) * step) + 4
            if (first + i) * step < self.seconds:
                half = max(0.1, float(level) * tall / 2)
                painter.drawLine(QPointF(x, middle - half), QPointF(x, middle + half))

    def _draw_mouths(self, painter: QPainter) -> None:
        track, t = self._track("mouth"), theme.now()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(t.field))
        painter.drawRoundedRect(track, 8, 8)
        if self.mouth is None:
            self._say(painter, track, self.mouth_message)
            return
        rate, starts = self.mouth.rate, self.mouth.starts
        first = max(0, bisect_right(starts, int(self._start * rate)) - 1)
        last = bisect_left(starts, int((self._start + self._shown) * rate) + 1)
        if (last - first) * 10 > self._width:
            step = 4 / self._scale
            begin = math.floor(self._start / step)
            painter.setBrush(QColor(t.mute))
            for i, level in enumerate(self._open.bars(begin * step, step, math.ceil(self._width / 4) + 2)):
                tall = float(level) * (track.height() - 10)
                painter.drawRoundedRect(QRectF(self._x((begin + i) * step), track.center().y() - tall / 2, 3, tall), 1.5, 1.5)
        else:
            for i in range(first, last):
                end = starts[i + 1] if i + 1 < len(starts) else self.mouth.length
                self._draw_mouth(painter, starts[i], end, self.mouth.shapes[i])
        if self.block:
            box = self._mouth_box(*self.block)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(MUSTARD if t.is_dark else INK), 2))
            painter.drawRoundedRect(box.adjusted(0, 1, 0, -1), 7, 7)

    def _mouth_box(self, start: int, end: int) -> QRectF:
        track, rate = self._track("mouth"), self.mouth.rate
        left = self._x(start / rate)
        return QRectF(left, track.top(), max(2.0, self._x(end / rate) - left), track.height())

    def _draw_mouth(self, painter: QPainter, start: int, end: int, shape: str) -> None:
        t, box = theme.now(), self._mouth_box(start, end)
        fixed = self.editor.is_fixed(start, end)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(MUSTARD if fixed else t.tile if t.is_dark else t.line))
        painter.drawRoundedRect(box.adjusted(1, 3, -1, -3), 6, 6)
        seen = box.intersected(self._track("mouth"))
        if box.width() >= MOUTH_FITS:
            side = min(46.0, box.width() - 4)
            place = QRectF(0, box.top() + 4, side, box.height() - 8)
            place.moveCenter(QPointF(min(max(seen.center().x(), box.left() + side / 2 + 2), box.right() - side / 2 - 2), box.center().y()))
            draw_lips(painter, place, self.style_name, shape)
        else:
            tall = _OPEN[shape] * (box.height() - 14)
            painter.setBrush(QColor(INK if fixed or t.is_dark else t.mute))
            painter.drawRoundedRect(QRectF(box.center().x() - 1.5, box.center().y() - tall / 2, 3, tall), 1.5, 1.5)

    def _draw_moods(self, painter: QPainter) -> None:
        track, t = self._track("mood"), theme.now()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(t.field))
        painter.drawRoundedRect(track, 8, 8)
        moods = self.editor.moods
        if not moods:
            self._say(painter, track, "Drag a mood here. Without one, the face is neutral.")
        first = max(0, bisect_right([m.start for m in moods], self._start) - 1)
        for index in range(first, len(moods)):
            if moods[index].start > self._start + self._shown:
                break
            self._draw_mood(painter, self.mood_box(index), moods[index].mood, index == self.editor.selected)

    def _draw_mood(self, painter: QPainter, box: QRectF, mood: str, chosen: bool) -> None:
        t = theme.now()
        inner = box.adjusted(1, 3, -1, -3) if box.width() > 6 else box.adjusted(0, 3, 0, -3)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(MOOD_COLOURS[mood]))
        painter.drawRoundedRect(inner, 7, 7)
        words = CREAM if mood in _LIGHT_WORDS else INK
        if chosen:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(t.ink), 2))
            painter.drawRoundedRect(inner.adjusted(-1, -2, 1, 2), 8, 8)
            if inner.width() > 24:
                painter.setPen(QPen(QColor(words), 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                for x in (inner.left() + 5, inner.right() - 5):
                    painter.drawLine(QPointF(x, inner.center().y() - 6), QPointF(x, inner.center().y() + 6))
        seen = inner.intersected(self._track("mood")).adjusted(11, 0, -9, 0)
        if seen.width() > 16:
            painter.setFont(font(13, 600))
            painter.setPen(QColor(words))
            name = painter.fontMetrics().elidedText(mood.capitalize(), Qt.TextElideMode.ElideRight, int(seen.width()))
            painter.drawText(seen, Qt.AlignmentFlag.AlignVCenter, name)

    def _draw_ghost(self, painter: QPainter) -> None:
        """Where a dragged mood would land."""
        trial = TimelineEditor(self.seconds, self.editor.now)
        trial.add(*self._ghost)
        if trial.mood is not None:
            track, span = self._track("mood"), trial.mood
            painter.save()
            painter.setClipRect(track)
            painter.setOpacity(0.7)
            self._draw_mood(painter, QRectF(self._x(span.start), track.top(), max(3.0, (span.end - span.start) * self._scale), track.height()), span.mood, True)
            painter.restore()

    def _say(self, painter: QPainter, track: QRectF, words: str) -> None:
        painter.setPen(QColor(theme.now().mute))
        painter.setFont(font(13))
        painter.drawText(track.adjusted(12, 0, -12, 0), Qt.AlignmentFlag.AlignVCenter, words)


def _mood_in(event) -> str:
    return bytes(event.mimeData().data(MOOD_TYPE).data()).decode()
