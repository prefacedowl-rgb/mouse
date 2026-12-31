"""Keys that work while another program, such as a game, is in front. Off until the user turns them on.

The system itself reports only these keys. Mouse never sees any other typing, and never touches the game.
"""

import ctypes
import logging
import sys
import threading
from collections.abc import Callable

log = logging.getLogger(__name__)
ACTIONS = {"hide": "Hide or show the object", "freeze": "Freeze", "recentre": "Set my neutral position", "switch": "Next object"}
USUAL = {"hide": "Ctrl+Alt+H", "freeze": "Ctrl+Alt+F", "recentre": "Ctrl+Alt+R", "switch": "Ctrl+Alt+N"}

_MAC_KEYS = dict(zip("ASDFHGZXCV", range(10))) | {"B": 11, "Q": 12, "W": 13, "E": 14, "R": 15, "Y": 16, "T": 17, "1": 18, "2": 19, "3": 20,
    "4": 21, "6": 22, "5": 23, "9": 25, "7": 26, "8": 28, "0": 29, "O": 31, "U": 32, "I": 34, "P": 35, "L": 37, "J": 38, "K": 40, "N": 45,
    "M": 46, "F1": 122, "F2": 120, "F3": 99, "F4": 118, "F5": 96, "F6": 97, "F7": 98, "F8": 100, "F9": 101, "F10": 109, "F11": 103, "F12": 111}  # fmt: skip


def parse(keys: str) -> tuple[frozenset[str], str] | None:
    """Qt's own way of writing keys, such as "Ctrl+Alt+H". None if they can't be used everywhere."""
    *held, key = keys.split("+")
    held = frozenset(held)
    if key not in _MAC_KEYS or not held <= {"Ctrl", "Alt", "Shift", "Meta"}:
        return None
    if not held & {"Ctrl", "Alt", "Meta"} and not (key[0] == "F" and len(key) > 1):
        return None  # a single letter would be lost for typing
    return held, key


class Hotkeys:
    """`pressed` is called with the action, possibly on another thread."""

    def __init__(self, pressed: Callable[[str], None]):
        self._system = (_Mac if sys.platform == "darwin" else _Windows if sys.platform == "win32" else _None)(pressed)

    def use(self, keys: dict[str, str]) -> list[str]:
        """Replace all keys. Gives the actions whose keys another program already has, or that can't be used."""
        self._system.clear()
        wanted = {action: parse(k) for action, k in keys.items() if k}
        refused = [action for action, k in wanted.items() if k is None]
        return refused + self._system.register({a: k for a, k in wanted.items() if k is not None})

    def off(self) -> None:
        self._system.clear()


class _None:
    def __init__(self, pressed):
        pass

    def register(self, keys):
        return list(keys)

    def clear(self) -> None:
        pass


class _Mac:
    """Carbon's hot keys: they need no special permission."""

    _HELD = {"Ctrl": 0x100, "Shift": 0x200, "Alt": 0x800, "Meta": 0x1000}  # Qt's Ctrl is the Mac's command key

    class _Kind(ctypes.Structure):
        _fields_ = [("group", ctypes.c_uint32), ("kind", ctypes.c_uint32)]

    class _Id(ctypes.Structure):
        _fields_ = [("signature", ctypes.c_uint32), ("id", ctypes.c_uint32)]

    def __init__(self, pressed):
        self._pressed, self._actions, self._keys = pressed, [], []
        c = self._carbon = ctypes.CDLL("/System/Library/Frameworks/Carbon.framework/Carbon")
        c.GetApplicationEventTarget.restype = ctypes.c_void_p
        c.RegisterEventHotKey.argtypes = [ctypes.c_uint32, ctypes.c_uint32, self._Id, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
        c.UnregisterEventHotKey.argtypes = [ctypes.c_void_p]
        c.GetEventParameter.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_void_p]
        handler = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
        self._handler = handler(self._came)  # must live as long as the app
        c.InstallEventHandler.argtypes = [ctypes.c_void_p, handler, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        kind = self._Kind(_code("keyb"), 5)
        c.InstallEventHandler(c.GetApplicationEventTarget(), self._handler, 1, ctypes.byref(kind), None, None)

    def _came(self, _next, event, _data) -> int:
        which = self._Id()
        self._carbon.GetEventParameter(event, _code("----"), _code("hkid"), None, ctypes.sizeof(which), None, ctypes.byref(which))
        if which.signature != _code("Mous") or which.id >= len(self._actions):
            return -9874  # not ours
        self._pressed(self._actions[which.id])
        return 0

    def register(self, keys):
        refused = []
        for action, (held, key) in keys.items():
            made = ctypes.c_void_p()
            number = self._Id(_code("Mous"), len(self._actions))
            self._actions.append(action)
            if self._carbon.RegisterEventHotKey(_MAC_KEYS[key], sum(self._HELD[h] for h in held), number, self._carbon.GetApplicationEventTarget(), 0,
                                                ctypes.byref(made)):  # fmt: skip
                refused.append(action)
            else:
                self._keys.append(made)
        return refused

    def clear(self) -> None:
        for key in self._keys:
            self._carbon.UnregisterEventHotKey(key)
        self._keys, self._actions = [], []


def _code(four: str) -> int:
    return int.from_bytes(four.encode(), "big")


class _Windows:
    """RegisterHotKey, on a small thread of its own."""

    _HELD = {"Alt": 1, "Ctrl": 2, "Shift": 4, "Meta": 8}

    def __init__(self, pressed):
        self._pressed, self._thread, self._number = pressed, None, 0

    def register(self, keys):
        if not keys:
            return []
        refused, ready = [], threading.Event()

        def work():
            from ctypes import wintypes

            user = ctypes.WinDLL("user32", use_last_error=True)
            self._number = ctypes.WinDLL("kernel32").GetCurrentThreadId()
            message = wintypes.MSG()
            user.PeekMessageW(ctypes.byref(message), None, 0, 0, 0)  # makes the queue that `clear` writes to
            actions = list(keys)
            for i, (held, key) in enumerate(keys.values()):
                code = ord(key) if len(key) == 1 else 0x6F + int(key[1:])
                if not user.RegisterHotKey(None, i, sum(self._HELD[h] for h in held) | 0x4000, code):
                    refused.append(actions[i])
            ready.set()
            while user.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
                if message.message == 0x0312:
                    self._pressed(actions[message.wParam])
            for i in range(len(actions)):
                user.UnregisterHotKey(None, i)

        self._thread = threading.Thread(target=work, name="hotkeys", daemon=True)
        self._thread.start()
        ready.wait(5)
        return refused

    def clear(self) -> None:
        if self._thread is not None:
            ctypes.WinDLL("user32").PostThreadMessageW(self._number, 0x0012, 0, 0)
            self._thread.join(5)
            self._thread = None
