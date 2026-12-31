"""Asks the system not to slow Mouse down while it is minimised, covered or behind a game."""

import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager

log = logging.getLogger(__name__)


@contextmanager
def full_speed() -> Iterator[None]:
    token = None
    try:
        if sys.platform == "darwin":
            from Foundation import NSProcessInfo

            info = NSProcessInfo.processInfo()
            token = info.beginActivityWithOptions_reason_(0x00FFFFFF & ~(1 << 20) | 0xFF00000000, "Mouse is live")  # no App Nap, exact timers
        elif sys.platform == "win32":
            _windows()
    except Exception:  # Mouse still works, perhaps a little slower in the background
        log.exception("could not ask for full speed")
    try:
        yield
    finally:
        if token is not None:
            info.endActivity_(token)


def _windows() -> None:
    """Turns off Windows 11's saving of power for hidden windows, for this program."""
    import ctypes
    from ctypes import wintypes

    class Throttling(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    state = Throttling(1, 0x1 | 0x4, 0)  # neither slower running nor coarser timers
    kernel.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.SetProcessInformation(kernel.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state))
