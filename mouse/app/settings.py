"""Small things Mouse remembers between runs: recent projects, window size, last folder."""

import hashlib
import json
import logging
from pathlib import Path

from mouse.core.paths import data_folder

log = logging.getLogger(__name__)
MOST_RECENT = 24


class Settings:
    def __init__(self):
        self._file = data_folder() / "settings.json"
        try:
            data = json.loads(self._file.read_bytes())
            self._data = data if isinstance(data, dict) else {}
        except FileNotFoundError:
            self._data = {}
        except (OSError, ValueError):
            log.warning("settings could not be read, starting fresh")
            self._data = {}

    def get(self, name: str, kind: type, default):
        value = self._data.get(name, default)
        return value if isinstance(value, kind) else default

    def set(self, name: str, value) -> None:
        self._data[name] = value
        try:
            unfinished = self._file.with_suffix(".tmp")
            unfinished.write_text(json.dumps(self._data, ensure_ascii=False, indent=1), encoding="utf-8")
            unfinished.replace(self._file)
        except OSError:
            log.exception("settings could not be saved")

    # Recent projects, newest first

    @property
    def recent(self) -> list[Path]:
        return [Path(item) for item in self.get("recent", list, []) if isinstance(item, str)]

    def add_recent(self, path: Path, thumbnail: bytes | None = None) -> None:
        path = path.absolute()
        others = [p for p in self.recent if p != path]
        for old in others[MOST_RECENT - 1 :]:
            self.thumbnail(old).unlink(missing_ok=True)
        if thumbnail:
            try:
                self.thumbnail(path).write_bytes(thumbnail)
            except OSError:
                log.exception("thumbnail could not be saved")
        self.set("recent", [str(p) for p in [path, *others][:MOST_RECENT]])

    def remove_recent(self, path: Path) -> None:
        self.thumbnail(path).unlink(missing_ok=True)
        self.set("recent", [str(p) for p in self.recent if p != path])

    def thumbnail(self, path: Path) -> Path:
        return data_folder("thumbnails") / f"{hashlib.sha256(str(path).encode()).hexdigest()[:32]}.png"
