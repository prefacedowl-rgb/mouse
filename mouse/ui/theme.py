"""The design's colours and fonts, straight from design/Main.dc.html."""

import sys
from dataclasses import dataclass
from functools import lru_cache

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication

from mouse.core.paths import FONTS

TEXT_FONT, NAME_FONT = "Atkinson Hyperlegible Next", "DynaPuff"
MUSTARD, INK, CREAM = "#FFC93C", "#211D19", "#FFFDF8"
WARNING = "#C8402F"


@dataclass(frozen=True)
class Theme:
    bg: str
    panel: str
    ink: str
    mute: str
    line: str
    field: str
    track: str
    valance: str
    tile: str
    mat: str
    is_dark: bool


LIGHT = Theme("#F1EADB", "#FDFAF3", "#211D19", "#675E53", "#DFD6C5", "#F3ECDF", "#CBBFAB", "#E2D8C4", "#F3ECDF", "#FFFDF8", False)
DARK = Theme("#1B1815", "#272320", "#F7F0E1", "#B9AE9E", "#3E3832", "#342F2A", "#665C51", "#3A332C", "#DCCFB8", "#DCCFB8", True)
_now = LIGHT
_follows: bool | None = None  # whether the computer decides; None until something is chosen


def now() -> Theme:
    return _now


def colour(value: str, opacity: float = 1) -> QColor:
    result = QColor(value)
    result.setAlphaF(opacity)
    return result


def font(size: int = 14, weight: int = 400, family: str = TEXT_FONT) -> QFont:
    result = QFont([family, "Segoe UI"] if sys.platform == "win32" else [family])
    result.setPixelSize(size)
    result.setWeight(QFont.Weight(weight))
    return result


def numbers(size: int = 14, weight: int = 400) -> QFont:
    """Digits that are all the same width, so counting text doesn't wobble."""
    result = font(size, weight)
    result.setFeature(QFont.Tag("tnum"), 1)
    return result


def load_fonts() -> None:
    for name in ("AtkinsonHyperlegibleNext", "DynaPuff"):
        if QFontDatabase.addApplicationFont(str((FONTS / f"{name}.ttf").resolve())) < 0:
            raise RuntimeError(f"font {name} could not be loaded")


@lru_cache(maxsize=1)
def _accessibility() -> tuple:
    hints = QApplication.styleHints()
    return hints, hints.accessibility()  # keep both: the second breaks, and can crash the app, once the first is gone


def reduced_motion() -> bool:
    """Whether the computer is set to show less movement."""
    return _accessibility()[1].motionPreference() == Qt.MotionPreference.ReducedMotion


def choose(name: str) -> None:
    """light, dark, or auto: the computer's own setting, changing along with it."""
    global _follows
    application, hints = QApplication.instance(), _accessibility()[0]
    schemes = Qt.ColorScheme
    if _follows is None:
        hints.colorSchemeChanged.connect(lambda scheme: _follows and use(application, scheme == schemes.Dark))
    _follows = name == "auto"
    # This also changes the computer's own parts: file windows and the menu.
    hints.setColorScheme({"light": schemes.Light, "dark": schemes.Dark}.get(name, schemes.Unknown))
    use(application, hints.colorScheme() == schemes.Dark if _follows else name == "dark")


def use(application: QApplication, dark: bool) -> None:
    global _now
    _now = t = DARK if dark else LIGHT
    palette = QPalette()
    roles = QPalette.ColorRole
    for role, value in ((roles.Window, t.bg), (roles.Base, t.panel), (roles.Button, t.panel), (roles.WindowText, t.ink),
                        (roles.Text, t.ink), (roles.ButtonText, t.ink), (roles.Highlight, MUSTARD), (roles.HighlightedText, INK),
                        (roles.ToolTipBase, t.ink), (roles.ToolTipText, t.panel), (roles.PlaceholderText, t.mute)):  # fmt: skip
        palette.setColor(role, QColor(value))
    application.setPalette(palette)
    application.setFont(font())
    application.setStyleSheet(_style(t))
    for widget in application.allWidgets():
        widget.update()


def _style(t: Theme) -> str:
    return f"""
    QLabel[mute="true"] {{ color: {t.mute}; }}
    QToolTip {{ background: {t.ink}; color: {t.panel}; border: 0; padding: 5px 8px; }}
    QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; border: 0; }}
    QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
    QScrollBar::handle:vertical {{ background: {t.track}; border-radius: 3px; min-height: 30px; margin: 2px; }}
    QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; height: 0; }}
    QKeySequenceEdit QLineEdit {{ height: 34px; padding: 0 8px; border: 1px solid {t.track}; border-radius: 9px; background: {t.panel}; }}
    QPlainTextEdit {{ padding: 6px 8px; border: 1px solid {t.track}; border-radius: 10px; background: {t.panel}; }}
    QComboBox {{ height: 40px; padding: 0 10px; border: 1px solid {t.track}; border-radius: 10px; background: {t.panel}; }}
    QComboBox[strong="true"] {{ height: 41px; border: 1.5px solid {t.ink}; font-size: 16px; font-weight: 700; }}
    QComboBox::drop-down {{ border: 0; width: 28px; }}
    QComboBox::down-arrow {{ image: none; }}
    QComboBox QAbstractItemView {{ background: {t.panel}; border: 1px solid {t.line}; padding: 4px; outline: 0; }}
    QComboBox QAbstractItemView::item {{ min-height: 32px; padding: 0 6px; }}
    QDoubleSpinBox {{ height: 40px; padding: 0 10px; border: 1px solid {t.track}; border-radius: 10px; background: {t.panel}; }}
    QMenu {{ background: {t.panel}; border: 1px solid {t.line}; padding: 5px; }}
    QMenu::item {{ padding: 7px 18px; border-radius: 6px; }}
    QMenu::item:selected {{ background: {t.field}; }}
    """
