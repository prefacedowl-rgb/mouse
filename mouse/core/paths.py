"""Where Mouse keeps things. Works from source and inside a packaged app."""

import filecmp
import os
import shutil
import sys
from functools import lru_cache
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


@lru_cache(maxsize=1)
def _plain(path: Path) -> Path:
    """Rhubarb can't open its own files under, say, a Hindi folder name. Then use a copy in a folder with a plain name."""
    if str(path).isascii():
        return path
    copy = Path(os.environ.get("PROGRAMDATA", r"C:\ProgramData")) / "Mouse" / "rhubarb"
    for file in (path, *(item for item in (path.parent / "res").rglob("*") if item.is_file())):
        target = copy / file.relative_to(path.parent)
        if not target.is_file() or not filecmp.cmp(file, target, shallow=False):  # another user could have changed it
            target.parent.mkdir(parents=True, exist_ok=True)
            unfinished = target.with_name(f"{target.name}.{os.getpid()}.part")
            shutil.copyfile(file, unfinished)
            os.replace(unfinished, target)
    return copy / path.name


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
