"""The webcam. It is only opened when the user starts it."""

import logging
import os
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from mouse.core.errors import MouseError
from mouse.live.slot import Slot

if sys.platform == "darwin":
    os.environ["OPENCV_AVFOUNDATION_SKIP_AUTH"] = "1"  # `ask_permission` does this, without blocking the window
else:
    os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")  # otherwise starting can take half a minute

import cv2  # noqa: E402

log = logging.getLogger(__name__)
REFUSED = (
    "Mouse isn’t allowed to use the camera. Open System Settings › Privacy & Security › Camera, switch Mouse on, then try again."
    if sys.platform == "darwin"
    else "Mouse isn’t allowed to use the camera. Open Settings › Privacy & security › Camera, let desktop apps use it, then try again."
)
NO_CAMERA = "The camera could not be started. Check that it is plugged in and that no other app is using it, then try again."


@dataclass(frozen=True)
class CameraWish:
    number: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30


def _mac_camera():
    import objc

    objc.loadBundle("AVFoundation", {}, bundle_path="/System/Library/Frameworks/AVFoundation.framework")
    objc.registerMetaDataForSelector(
        b"AVCaptureDevice", b"requestAccessForMediaType:completionHandler:",
        {"arguments": {3: {"callable": {"retval": {"type": b"v"}, "arguments": {0: {"type": b"^v"}, 1: {"type": b"Z"}}}}}},
    )  # fmt: skip
    return objc.lookUpClass("AVCaptureDevice")


def permission() -> bool | None:
    """True, False, or None when the user has not been asked yet."""
    if sys.platform != "darwin":
        return True
    return {0: None, 3: True}.get(int(_mac_camera().authorizationStatusForMediaType_("vide")), False)


def ask_permission(answer: Callable[[bool], None]) -> None:
    """macOS shows its question. `answer` is called on another thread."""
    known = permission()
    if known is not None:
        answer(known)
    else:
        _mac_camera().requestAccessForMediaType_completionHandler_("vide", lambda granted: answer(bool(granted)))


def camera_order(ids: list[bytes]) -> list[int]:
    """Which number OpenCV gives each camera. On the Mac it sorts them by their id; Windows lists them in the same order as Qt."""
    if sys.platform != "darwin":
        return list(range(len(ids)))
    ranks = sorted(range(len(ids)), key=lambda i: ids[i])
    return [ranks.index(i) for i in range(len(ids))]


def _open(wish: CameraWish):
    kind = {"darwin": cv2.CAP_AVFOUNDATION, "win32": cv2.CAP_MSMF}.get(sys.platform, cv2.CAP_ANY)
    source = cv2.VideoCapture(wish.number, kind)
    if source.isOpened():
        for setting, value in ((cv2.CAP_PROP_FRAME_WIDTH, wish.width), (cv2.CAP_PROP_FRAME_HEIGHT, wish.height), (cv2.CAP_PROP_FPS, wish.fps)):
            source.set(setting, value)
    return source


class CameraReader:
    """Reads pictures into `slot` as (picture in RGB, seconds). If the camera goes away, it keeps trying to get it back."""

    def __init__(self, wish: CameraWish, slot: Slot, open_camera: Callable = _open):
        self._wish, self._slot, self._open = wish, slot, open_camera
        self.mirror = True
        self.problem: str | None = None
        self.size: tuple[int, int] | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._work, name="camera", daemon=True)

    def start(self) -> "CameraReader":
        self._thread.start()
        return self

    def _work(self) -> None:
        source = None
        while not self._stop.is_set():
            try:
                source = self._open(self._wish)
                if source.isOpened():
                    self._read(source)
                else:
                    self.problem = NO_CAMERA
            except Exception:  # a driver can fail in many ways, and none may stop a stream
                log.exception("camera problem")
                self.problem = NO_CAMERA
            finally:
                if source is not None:
                    source.release()
                source = None
            self._stop.wait(1.0)

    def _read(self, source) -> None:
        last = time.monotonic()
        while not self._stop.is_set():
            good, picture = source.read()
            now = time.monotonic()
            if not good or picture is None:
                if now - last > 1.5:
                    self.problem = "The camera stopped sending pictures. Mouse is trying to start it again."
                    log.warning("camera lost")
                    return
                self._stop.wait(0.01)
                continue
            last, self.problem = now, None
            picture = cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)
            if self.mirror:
                picture = cv2.flip(picture, 1)
            self.size = picture.shape[1], picture.shape[0]
            self._slot.put((picture, now))

    def leave(self) -> None:
        """Stop without waiting for the driver."""
        self._stop.set()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.ident is not None:
            self._thread.join(4)


def check_permission() -> None:
    if permission() is False:
        raise MouseError(REFUSED)
