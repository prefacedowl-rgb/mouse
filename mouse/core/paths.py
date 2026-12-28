"""Where Mouse keeps things. Works from source and inside a packaged app."""

import os
import shutil
import sys
from pathlib import Path

from mouse.core.errors import MouseError

ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2]))
FACE_SETS = ROOT / "assets" / "face_sets"
MODELS = ROOT / "assets" / "models"
FONTS = ROOT / "assets" / "fonts"


def program(name: str) -> Path:
    """Find a bundled program. FFmpeg may also come from the computer during development."""
    windows = sys.platform == "win32"
    bundled = ROOT / "bin" / ("windows" if windows else "macos") / (name + (".exe" if windows else ""))
    if bundled.is_file():
        return _plain(bundled) if windows and name == "rhubarb" else bundled
    found = shutil.which(name) if name in {"ffmpeg", "ffprobe"} else None
    if found:
        return Path(found)
    raise MouseError(f"A part of Mouse is missing ({bundled.name}). Install Mouse again.")


def _plain(path: Path) -> Path:
    """The same file by its short Windows name, if needed: Rhubarb can't find its own files under, say, Hindi folder names."""
    if str(path).isascii():
        return path
    import ctypes

    short = ctypes.create_unicode_buffer(1024)
    length = ctypes.windll.kernel32.GetShortPathNameW(str(path), short, len(short))
    return Path(short.value) if 0 < length < len(short) else path


def data_folder(kind: str = "") -> Path:
    """For things that must be kept: settings, logs and unsaved work."""
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / "Mouse"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / "Mouse"
    else:
        base = Path.home() / ".local" / "share" / "mouse"
    folder = Path(os.environ.get("MOUSE_DATA", base)) / kind
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def cache_folder(kind: str) -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "Mouse" / "Cache"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches" / "Mouse"
    else:
        base = Path.home() / ".cache" / "mouse"
    folder = Path(os.environ.get("MOUSE_CACHE", base)) / kind
    folder.mkdir(parents=True, exist_ok=True)
    return folder
