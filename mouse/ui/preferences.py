"""Settings: what Mouse does the same way every time. Everything here is kept at once; there is nothing to confirm."""

from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QDialog, QFileDialog, QHBoxLayout, QVBoxLayout, QWidget

from mouse.app.settings import Settings
from mouse.core.project import QUALITIES
from mouse.ui import theme
from mouse.ui.widgets import Button, Choice, Choices, FocusRing, Tick, text

THEMES = {"auto": "Same as computer", "light": "Light", "dark": "Dark"}
QUALITY_NAMES = {"720p": "720p", "1080p": "1080p", "4k": "4K"}


class Preferences(QDialog):
    open_logs = Signal()

    def __init__(self, parent: QWidget, settings: Settings, has_graphics_card: bool):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self._settings = settings
        column = QVBoxLayout(self)
        column.setContentsMargins(24, 22, 24, 20)
        column.setSpacing(22)
        column.addWidget(text("Settings", 18, 700))

        self.themes = Choices({key: Choice(name) for key, name in THEMES.items()}, "Theme")
        self.themes.pick(settings.theme)
        self.themes.picked.connect(self._use_theme)
        column.addLayout(_group("Theme", self.themes))

        self._folder = text("", 13, mute=True, wrap=True)
        self.folder_button = Button("Choose a folder…", "folder", "outline", on_click=self._choose_folder)
        self.last_button = Button("Use the last folder", kind="outline", on_click=lambda: self._use_folder(None))
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(self.folder_button)
        row.addWidget(self.last_button)
        row.addStretch()
        folder = _group("Save folder", self._folder)
        folder.addLayout(row)
        column.addLayout(folder)

        self.qualities = Choices({key: Choice(QUALITY_NAMES[key]) for key in QUALITIES}, "Resolution for new projects")
        self.qualities.pick(settings.quality)
        self.qualities.picked.connect(lambda quality: settings.set("quality", quality))
        column.addLayout(_group("Resolution for new projects", self.qualities))

        self.graphics = Tick("Use the graphics card for green screen videos (faster)")
        self.graphics.setChecked(settings.graphics_card)
        self.graphics.setVisible(has_graphics_card)
        self.graphics.clicked.connect(lambda on: settings.set("graphics card", on))
        self.opening = Tick("Play the opening animation")
        self.opening.setChecked(settings.plays_opening)
        self.opening.clicked.connect(lambda on: settings.set("opening", on))
        ticks = QVBoxLayout()
        ticks.setSpacing(8)
        ticks.addWidget(self.graphics)
        ticks.addWidget(self.opening)
        if theme.reduced_motion():
            ticks.addWidget(text("Your computer is set to show less movement, so the opening is left out.", 13, mute=True, wrap=True))
        column.addLayout(ticks)

        foot = QHBoxLayout()
        self.logs_button = Button("Open log folder", "folder", on_click=self.open_logs.emit)
        self.done_button = Button("Done", kind="primary", on_click=self.accept)
        foot.addWidget(self.logs_button)
        foot.addStretch()
        foot.addWidget(self.done_button)
        column.addLayout(foot)
        self.setFixedWidth(480)
        self._show_folder()
        self.done_button.setFocus()
        self.ring = FocusRing(self)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        QTimer.singleShot(0, self.ring, self.ring.place)

    def paintEvent(self, event) -> None:
        QPainter(self).fillRect(self.rect(), QColor(theme.now().panel))

    def keyPressEvent(self, event) -> None:
        if event.key() in {Qt.Key.Key_Return, Qt.Key.Key_Enter}:
            focused = self.focusWidget()
            (focused if isinstance(focused, Button) else self.done_button).click()
        else:
            super().keyPressEvent(event)

    def _use_theme(self, name: str) -> None:
        self._settings.set("theme", name)
        theme.choose(name)

    def _choose_folder(self) -> None:
        start = self._settings.save_folder("projects", Path.home() / "Documents")
        chosen = QFileDialog.getExistingDirectory(self, "Save folder", str(start))
        if chosen:
            self._use_folder(Path(chosen))

    def _use_folder(self, folder: Path | None) -> None:
        self._settings.set("save folder", str(folder) if folder else "")
        self._show_folder()

    def _show_folder(self) -> None:
        chosen = self._settings.chosen_folder
        if chosen is None:
            words = "Projects and videos start in the folder you used last."
        elif chosen.is_dir():
            words = f"Projects and videos start in {chosen}."
        else:
            words = f"{chosen} isn’t there now, so the folder you used last is used. Choose another one, or connect its disk."
        self._folder.setText(words)
        self.last_button.setVisible(chosen is not None)
        self.adjustSize()


def _group(title: str, *widgets: QWidget) -> QVBoxLayout:
    group = QVBoxLayout()
    group.setSpacing(8)
    for widget in (text(title, weight=600), *widgets):
        group.addWidget(widget)
    return group
