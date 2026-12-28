"""Keeps the computer from falling asleep during a long export."""

import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager

from mouse.core.process import start, stop

_KEEP, _NEED_SYSTEM = 0x80000000, 0x00000001  # Windows' ES_CONTINUOUS and ES_SYSTEM_REQUIRED


@contextmanager
def stay_awake() -> Iterator[None]:
    """The screen may still switch off. On Windows this belongs to the thread that calls it."""
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(_KEEP | _NEED_SYSTEM)
        try:
            yield
        finally:
            ctypes.windll.kernel32.SetThreadExecutionState(_KEEP)
        return
    helper = None
    if sys.platform == "darwin":
        try:
            helper = start(["/usr/bin/caffeinate", "-i", "-w", os.getpid()])  # -w: it ends with Mouse, whatever happens
        except OSError:
            pass  # the video can still be made
    try:
        yield
    finally:
        if helper is not None:
            stop(helper)
