"""Starting other programs safely: no shell, and no console window on Windows."""

import subprocess
import sys
import threading
from collections import deque
from collections.abc import Sequence
from pathlib import Path


def start(command: Sequence[str | Path], **options) -> subprocess.Popen:
    if sys.platform == "win32":
        options.setdefault("creationflags", subprocess.CREATE_NO_WINDOW)
    options.setdefault("stdin", subprocess.DEVNULL)
    return subprocess.Popen([str(part) for part in command], **options)


def stop(process: subprocess.Popen) -> None:
    """End a program and wait until it is really gone."""
    if process.poll() is None:
        process.kill()
    process.wait()


class ErrorReader:
    """Reads a program's error output all the time, so it can never block. Keeps the last lines."""

    def __init__(self, process: subprocess.Popen):
        self._lines: deque[str] = deque(maxlen=30)
        self._thread = threading.Thread(target=self._read, args=(process.stderr,), daemon=True)
        self._thread.start()

    def _read(self, stream) -> None:
        for raw in stream:
            self._lines.append(raw.decode("utf-8", "replace").rstrip())

    def text(self) -> str:
        self._thread.join(timeout=5)
        return "\n".join(self._lines)


def show_in_folder(path: Path) -> None:
    """Open the computer's own file window with this file chosen."""
    if sys.platform == "win32":
        start(["explorer", "/select,", path])
    elif sys.platform == "darwin":
        start(["/usr/bin/open", "-R", path])
    else:
        start(["xdg-open", path.parent])
