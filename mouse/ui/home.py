"""Home: start a new talking object, or go on with an earlier one."""

import time
from pathlib import Path

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPixmap
from PySide6.QtWidgets import QAbstractButton, QFrame, QGridLayout, QHBoxLayout, QMenu, QScrollArea, QVBoxLayout, QWidget

from mouse.ui import theme
from mouse.ui.icons import draw_icon, draw_logo
from mouse.ui.stage import Card, Stage
from mouse.ui.theme import INK, MUSTARD, font
from mouse.ui.widgets import HINT, Button, Note, text


class Logo(QWidget):
    def __init__(self, size: int):
        super().__init__()
        self.setFixedSize(size, size)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(HINT)
        dark = theme.now().is_dark
        draw_logo(painter, QRectF(self.rect()), MUSTARD if dark else INK, INK if dark else MUSTARD)


class ProjectCard(QAbstractButton):
    removed = Signal(Path)
    WIDTH, PICTURE, HEIGHT = 224, 152, 206

    def __init__(self, path: Path, thumbnail: Path):
        super().__init__()
        self.path = path
        try:
            self.missing, changed = False, path.stat().st_mtime
        except OSError:
            self.missing, changed = True, 0
        self._line = "Moved or deleted" if self.missing else _when(changed)
        self._picture = QPixmap(str(thumbnail))
        self.setText(path.stem)
        self.setAccessibleName(f"{path.stem}, {self._line}")
        self.setToolTip(str(path))
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(self.WIDTH, self.HEIGHT)

    def contextMenuEvent(self, event) -> None:
        menu = QMenu(self)
        menu.addAction("Find it…" if self.missing else "Open", self.click)
        menu.addAction("Remove from this list", lambda: self.removed.emit(self.path))
        menu.exec(event.globalPos())

    def paintEvent(self, event) -> None:
        t = theme.now()
        painter = QPainter(self)
        painter.setRenderHints(HINT | QPainter.RenderHint.SmoothPixmapTransform)
        frame = QRectF(2, 2, self.width() - 4, self.PICTURE)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(theme.colour(INK, 0.24 if self.underMouse() else 0.14))
        painter.drawRoundedRect(frame.translated(0, 3), 8, 8)
        painter.setBrush(QColor(t.mat))
        painter.drawRoundedRect(frame, 8, 8)
        inside = frame.adjusted(7, 7, -7, -7)
        painter.setBrush(QColor(t.valance if not t.is_dark else "#C7B99F"))
        painter.drawRoundedRect(inside, 3, 3)
        painter.setOpacity(0.4 if self.missing else 1)
        if self._picture.isNull():
            draw_icon(painter, "photo", QRectF(inside.center().x() - 16, inside.center().y() - 16, 32, 32), "#675E53")
        else:
            room = inside.adjusted(10, 8, -10, -8)
            scale = min(room.width() / self._picture.width(), room.height() / self._picture.height())
            box = QRectF(0, 0, self._picture.width() * scale, self._picture.height() * scale)
            box.moveCenter(room.center())
            painter.drawPixmap(box, self._picture, QRectF(self._picture.rect()))
        painter.setOpacity(1)
        painter.setFont(font(14, 600))
        name = painter.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, self.width() - 12)
        painter.setPen(QColor(t.mute if self.missing else t.ink))
        painter.drawText(QRectF(6, self.PICTURE + 12, self.width() - 12, 20), Qt.AlignmentFlag.AlignVCenter, name)
        painter.setFont(font(13))
        painter.setPen(QColor(t.mute))
        painter.drawText(QRectF(6, self.PICTURE + 31, self.width() - 12, 18), Qt.AlignmentFlag.AlignVCenter, self._line)


def _when(moment: float) -> str:
    then, today = time.localtime(moment), time.localtime()
    if then[:3] == today[:3]:
        return time.strftime("Today, %H:%M", then)
    return f"{then.tm_mday} {time.strftime('%B %Y', then)}"


class Recovery(QWidget):
    """Offers work that was not saved before Mouse stopped."""

    recover = Signal(Path)
    drop = Signal(Path)

    def __init__(self):
        super().__init__()
        self._folder = Path()
        self._text = text("", wrap=True)
        self.keep = Button("Recover it", kind="primary", on_click=lambda: self.recover.emit(self._folder))
        self.throw = Button("Delete it", kind="outline", on_click=lambda: self.drop.emit(self._folder))
        row = QHBoxLayout(self)
        row.setContentsMargins(18, 12, 14, 12)
        row.setSpacing(8)
        row.addWidget(self._text, 1)
        row.addWidget(self.throw)
        row.addWidget(self.keep)
        self.hide()

    def offer(self, folder: Path, name: str) -> None:
        self._folder = folder
        self._text.setText(f"Mouse closed before “{name}” was saved. Your work is still here.")
        self.show()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(HINT)
        path = QPainterPath()
        path.addRoundedRect(QRectF(self.rect()), 12, 12)
        painter.fillPath(path, QColor(theme.now().panel))


class Home(Stage):
    new = Signal()
    smaller = Signal()
    live = Signal()
    open_file = Signal()
    open_recent = Signal(Path)
    find_missing = Signal(Path)
    remove_recent = Signal(Path)
    settings = Signal()
    help = Signal()

    def __init__(self):
        super().__init__("Home")
        inside = QWidget()
        self._column = QVBoxLayout(inside)
        self._column.setContentsMargins(48, 58, 48, 40)
        self._column.setSpacing(0)
        head = QHBoxLayout()
        head.setSpacing(18)
        name = text("Mouse", 52)
        name.setFont(font(52, 700, theme.NAME_FONT))
        words = QVBoxLayout()
        words.setSpacing(2)
        words.addWidget(name)
        words.addWidget(text("Make any object talk.", 16, mute=True))
        head.addWidget(Logo(96))
        head.addLayout(words)
        head.addStretch()
        self.settings_button = Button("Settings", kind="quiet", on_click=self.settings.emit)
        head.addWidget(self.settings_button, 0, Qt.AlignmentFlag.AlignTop)
        self.help_button = Button("Help", kind="quiet", on_click=self.help.emit)
        head.addWidget(self.help_button, 0, Qt.AlignmentFlag.AlignTop)
        self._column.addLayout(head)
        self._column.addSpacing(28)
        start = QHBoxLayout()
        start.setSpacing(14)
        self.new_button = Button("New talking object", "plus", "hero", on_click=self.new.emit)
        self.open_button = Button("Open a project…", "folder", "outline", on_click=self.open_file.emit)
        self.live_button = Button("Go Live", "camera", "outline", on_click=self.live.emit)
        start.addWidget(self.new_button)
        start.addWidget(self.live_button)
        start.addWidget(self.open_button)
        self.smaller_button = Button("Make a video smaller…", kind="outline", on_click=self.smaller.emit)
        start.addWidget(self.smaller_button)
        start.addStretch()
        self._column.addLayout(start)
        self.recovery, self.note = Recovery(), Note()
        for widget in (self.recovery, self.note):
            self._column.addSpacing(20)
            self._column.addWidget(widget)
        self._column.addSpacing(20)
        self._column.addWidget(text("Projects", 18, 700))
        self._column.addSpacing(12)
        self._empty = text("Projects you save appear here.", mute=True)
        self._column.addWidget(self._empty)
        self._grid = QGridLayout()
        self._grid.setHorizontalSpacing(20)
        self._grid.setVerticalSpacing(18)
        self._column.addLayout(self._grid)
        self._column.addStretch()
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        area.setWidget(inside)
        area.viewport().setAutoFillBackground(False)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 18, 0, 0)  # projects scroll away under the scalloped edge
        outer.addWidget(area)
        self._column.setContentsMargins(48, 40, 48, 40)
        self.cards: list[ProjectCard] = []
        self._columns = 0

    def show_projects(self, projects: list[tuple[Path, Path]]) -> None:
        for card in self.cards:
            card.hide()
            card.deleteLater()
        self.cards = []
        for path, thumbnail in projects:
            card = ProjectCard(path, thumbnail)
            card.clicked.connect(lambda _=False, c=card: (self.find_missing if c.missing else self.open_recent).emit(c.path))
            card.removed.connect(self.remove_recent)
            self.cards.append(card)
        self._empty.setVisible(not self.cards)
        self._columns = 0
        self._arrange()

    def _arrange(self) -> None:
        columns = max(1, (self.width() - 96 + 20) // (ProjectCard.WIDTH + 20))
        if columns == self._columns:
            return
        self._columns = columns
        for index, card in enumerate(self.cards):
            self._grid.addWidget(card, index // columns, index % columns, Qt.AlignmentFlag.AlignLeft)
        for column in range(20):
            self._grid.setColumnStretch(column, 1 if column == columns else 0)

    def show_busy(self, title: str | None) -> None:
        self.show_card(Card(title, "Large recordings can take a moment.", busy=True) if title else None)
        self.new_button.setEnabled(not title)
        self.open_button.setEnabled(not title)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._arrange()

    def sizeHint(self) -> QSize:
        return QSize(1100, 660)
