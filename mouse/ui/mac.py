"""The one thing Qt can't do on a Mac: hide the system's own window title, as the design draws its own."""

import ctypes
import ctypes.util
import logging

HIDDEN = 1  # NSWindowTitleHidden


def hide_system_title(view: int) -> None:
    """`view` is QWidget.winId(). The name still shows in Mission Control and the Window menu."""
    try:
        objc = ctypes.CDLL(ctypes.util.find_library("objc"))
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        address = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value
        get = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(address)
        put = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long)(address)
        window = get(view, objc.sel_registerName(b"window"))
        if window:
            put(window, objc.sel_registerName(b"setTitleVisibility:"), HIDDEN)
    except (OSError, AttributeError):
        logging.getLogger(__name__).exception("the system title could not be hidden")
