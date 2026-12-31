"""The design's logo and icons, plus a few new ones drawn with the same line style."""

import sys
from functools import lru_cache

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

from mouse.ui.theme import INK, MUSTARD

_LINE = 'fill="none" stroke="INK" stroke-width="{0}" stroke-linecap="round" stroke-linejoin="round"'
_ICONS = {  # name: (view box size, drawing)
    "back": (18, f'<path {_LINE.format(2)} d="M11 4L6 9L11 14"/>'),
    "next": (18, f'<path {_LINE.format(2)} d="M7 4L12 9L7 14"/>'),
    "undo": (18, f'<path {_LINE.format(1.8)} d="M6.5 3L3 6.5L6.5 10M3.5 6.5H11A4 4 0 0 1 11 14.5H7"/>'),
    "redo": (18, f'<path {_LINE.format(1.8)} d="M11.5 3L15 6.5L11.5 10M14.5 6.5H7A4 4 0 0 0 7 14.5H11"/>'),
    "reset": (18, f'<path {_LINE.format(1.8)} d="M4 3V7H8M4.3 7A5.8 5.8 0 1 1 3.5 11"/>'),
    "minus": (14, f'<path {_LINE.format(2)} d="M2 7H12"/>'),
    "plus": (14, f'<path {_LINE.format(2)} d="M2 7H12M7 2V12"/>'),
    "tick": (16, f'<path {_LINE.format(2.5)} d="M3 8.5L6.5 12L13 4.5"/>'),
    "play": (20, '<path fill="INK" stroke="INK" stroke-width="2" stroke-linejoin="round" d="M5.5 3.5L16 10L5.5 16.5Z"/>'),
    "stop": (20, '<rect fill="INK" x="4" y="4" width="12" height="12" rx="2"/>'),
    "mirror": (18, f'<path {_LINE.format(1.8)} stroke-dasharray="2 2.500" d="M9 2V16"/><path fill="INK" stroke="INK" stroke-width="1.8" stroke-linejoin="round" d="M6 5L2 13H6Z"/><path {_LINE.format(1.8)} d="M12 5L16 13H12Z"/>'),
    "dropper": (16, f'<path {_LINE.format(1.7)} d="M9 4L12 7M8 5L2.500 10.500V13.500H5.500L11 8M10 3.500L11.500 2A1.700 1.700 0 0 1 14 4.500L12.500 6Z"/>'),
    # New, for the screens the design doesn't show
    "again": (18, f'<path {_LINE.format(1.8)} d="M14.8 7.5A6 6 0 0 0 4 6M3.2 10.5A6 6 0 0 0 14 12M4 2.8V6H7.2M14 15.2V12H10.8"/>'),
    "save": (18, f'<path {_LINE.format(1.8)} d="M9 2.5V11M5.5 7.8L9 11.2L12.5 7.8M3 12.5V15.5H15V12.5"/>'),
    "photo": (20, f'<path {_LINE.format(1.8)} d="M3 4.5H17V15.5H3ZM3.5 14L7.5 9.5L10.5 12.7L12.5 10.8L16.5 14.6"/><circle fill="INK" cx="13" cy="7.6" r="1.2"/>'),
    "folder": (18, f'<path {_LINE.format(1.8)} d="M2.5 14.5V4H7L8.8 6H15.5V14.5Z"/>'),
    "sound": (20, f'<path {_LINE.format(2.2)} d="M3.5 8.5V11.5M7.8 5.5V14.5M12.2 3.5V16.5M16.5 7.5V12.5"/>'),
    "camera": (18, f'<path {_LINE.format(1.8)} d="M2.500 5H11.500V13H2.500ZM11.500 8L15.500 5.800V12.200L11.500 10"/>'),
    "microphone": (20, f'<path {_LINE.format(1.8)} d="M10 2.5A2.5 2.5 0 0 1 12.5 5V9A2.500 2.500 0 0 1 7.5 9V5A2.5 2.5 0 0 1 10 2.5ZM4.500 9A5.500 5.500 0 0 0 15.500 9M10 14.5V17.500"/>'),
    "brush": (18, f'<path {_LINE.format(1.8)} d="M15.5 2.500L8 10M8 10A2.600 2.600 0 0 0 4.500 11.500C4 13.500 3.500 14.500 2.500 15.500C5 15.800 8.500 15.500 9 12.500A2.600 2.600 0 0 0 8 10Z"/>'),
    "eraser": (18, f'<path {_LINE.format(1.8)} d="M6 15L2.500 11.500L10.500 3.500L15 8L8 15ZM6.500 7.500L11 12M6 15H15.500"/>'),
    "pause": (18, '<path fill="INK" d="M4 3H7.500V15H4ZM10.500 3H14V15H10.500Z"/>'),
    "box": (18, f'<path {_LINE.format(1.8)} d="M2.500 6V2.500H6M12 2.500H15.500V6M15.500 12V15.500H12M6 15.500H2.500V12"/><circle fill="INK" cx="9" cy="9" r="2.4"/>'),
    "tilt": (18, f'<path {_LINE.format(1.8)} d="M3 2.500L15 5.500V12.500L3 15.500Z"/>'),
    "straight": (18, f'<path {_LINE.format(1.8)} d="M3 4H15V14H3Z"/>'),
    "copy": (18, f'<path {_LINE.format(1.8)} d="M6.500 6.500H15V15H6.500ZM11.500 6V3H3V11.500H6"/>'),
    "bin": (18, f'<path {_LINE.format(1.8)} d="M3 5H15M7 5V3H11V5M4.500 5L5.300 15.500H12.700L13.500 5"/>'),
    "forward": (18, f'<path fill="INK" stroke="INK" stroke-width="1.800" stroke-linejoin="round" d="M3 3H11V11H3Z"/><path {_LINE.format(1.8)} d="M14 7V15H7"/>'),
    "backward": (18, f'<path {_LINE.format(1.8)} d="M3 3H11V11H3Z"/><path {_LINE.format(1.8)} d="M14.500 7V15H7"/>'),
    "warning": (18, f'<path {_LINE.format(1.8)} d="M9 2.500L16 15H2ZM9 7V10.500M9 12.800V12.900"/>'),
    "close": (12, f'<path {_LINE.format(1.8)} d="M1.500 1.500L10.500 10.500M10.500 1.500L1.500 10.500"/>'),
    "down": (18, f'<path {_LINE.format(2)} d="M4.500 7L9 11.500L13.500 7"/>'),
}  # fmt: skip
_LOGO = (
    '<path fill="BODY" d="M17 46C5 30 12 9 30 8C48 7 57 25 50 43Z M7 66C7 45 25 32 47 33C67 34 83 42 94 53C98 57 97 63 92 64.5C91 83 70 95 44 95C20 95 7 83 7 66Z"/>'
    '<path fill="#F2A59C" d="M25 38C18 28 21 17 31 17C41 17 46 27 42 36Z"/>'
)
_LOGO_WAVE = (
    '<g fill="WAVE"><circle cx="58" cy="47" r="4.8"/><rect x="37" y="66.5" width="7.5" height="9" rx="3.75"/>'
    '<rect x="48.5" y="60.5" width="7.5" height="21" rx="3.75"/><rect x="60" y="56" width="7.5" height="30" rx="3.75"/>'
    '<rect x="71.5" y="62.5" width="7.5" height="17" rx="3.75"/></g>'
)
# The design's title bar uses this simpler wave, which stays clear when tiny.
_SMALL_WAVE = (
    '<g fill="WAVE"><circle cx="56" cy="47" r="5"/><rect x="40" y="62" width="9" height="18" rx="4.5"/>'
    '<rect x="54" y="56" width="9" height="30" rx="4.5"/><rect x="68" y="62" width="9" height="18" rx="4.5"/></g>'
)


@lru_cache(maxsize=256)
def _renderer(size: float, drawing: str) -> QSvgRenderer:
    text = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}">{drawing}</svg>'
    return QSvgRenderer(QByteArray(text.encode()))


def draw_icon(painter: QPainter, name: str, box: QRectF, colour: str) -> None:
    size, drawing = _ICONS[name]
    _renderer(size, drawing.replace("INK", colour)).render(painter, box)


def icon_size(name: str) -> int:
    return _ICONS[name][0]


def draw_logo(painter: QPainter, box: QRectF, body: str, wave: str) -> None:
    small = box.width() < 30
    drawing = _LOGO + (_SMALL_WAVE if small else _LOGO_WAVE)
    _renderer(100 if small else 104, drawing.replace("BODY", body).replace("WAVE", wave)).render(painter, box)


def draw_logo_body(painter: QPainter, box: QRectF, body: str) -> None:
    """The logo without its eye and sound wave, for when they move."""
    _renderer(104, _LOGO.replace("BODY", body)).render(painter, box)


def app_icon() -> QIcon:
    """The design's icon: the ink mouse on a mustard square."""
    icon = QIcon()
    for size in (16, 32, 48, 64, 128, 256, 512):
        picture = QPixmap(size, size)
        picture.fill(Qt.GlobalColor.transparent)
        painter = QPainter(picture)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        edge = size * 0.08
        box = QRectF(edge, edge, size - 2 * edge, size - 2 * edge)
        corner = box.width() * (0.12 if sys.platform == "win32" else 0.228)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(MUSTARD))
        painter.drawRoundedRect(box, corner, corner)
        inner = box.width() * 0.13
        draw_logo(painter, box.adjusted(inner, inner, -inner, -inner), INK, "#FDFAF3")
        painter.end()
        icon.addPixmap(picture)
    return icon
