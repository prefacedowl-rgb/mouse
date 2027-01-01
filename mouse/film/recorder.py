"""Records the user talking, with the camera and the microphone, into one video on this computer.

Pictures and sound are both timed with the computer's own clock when they arrive, so they fit together from
the first moment. (Qt's own recorder was tried: it put the sound 0.13 seconds before the picture.)
"""

import logging
import queue
import subprocess
import threading
import time
import wave
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, Signal

from mouse.app.tasks import Task
from mouse.audio.convert import STEADY_CLOCK
from mouse.audio.recorder import Listener
from mouse.core.errors import MouseError
from mouse.core.paths import program
from mouse.core.process import ErrorReader, start, stop
from mouse.export.formats import FORMATS, video_options, working_encoders
from mouse.live import camera as cameras
from mouse.live.camera import CameraReader, CameraWish

log = logging.getLogger(__name__)
GRID = 60  # times a second a picture can be placed at, so none is more than 1/120 s from its real time
SUFFIX = ".mp4"
_FULL = "The recording could not be saved. Free some disk space, then try again."


class _Writer:
    """Puts pictures into a video file, each at its real time."""

    def __init__(self, target: Path, begin: float):
        self._target, self._begin = target, begin
        self._waiting: queue.Queue = queue.Queue(60)
        self._process: subprocess.Popen | None = None
        self.problem: str | None = None
        self.pictures = self._written = 0
        self._thread = threading.Thread(target=self._work, name="recording", daemon=True)
        self._thread.start()

    def put(self, picture: np.ndarray, when: float) -> None:
        if when >= self._begin:
            try:
                self._waiting.put_nowait((picture, when - self._begin))
            except queue.Full:  # a slow disk: the picture before this one stays longer
                log.warning("a picture was left out of the recording")

    def _work(self) -> None:
        last = None
        while (item := self._waiting.get()) is not None:
            if self.problem:
                continue
            picture, when = item
            try:
                if self._process is None:
                    self._open(picture.shape[1] // 2 * 2, picture.shape[0] // 2 * 2)
                data = cv2.cvtColor(picture[: self._size[1], : self._size[0]], cv2.COLOR_RGB2YUV_I420).tobytes()
                spot = round(when * GRID)
                while self._written < spot:  # until now, the picture before this one was seen
                    self._process.stdin.write(last or data)
                    self._written += 1
                last = data
                self.pictures += 1
            except (OSError, ValueError, MouseError):
                log.exception("recording")
                self.problem = _FULL
        if last and not self.problem:
            try:
                self._process.stdin.write(last)
            except (OSError, ValueError):
                self.problem = _FULL

    def _open(self, width: int, height: int) -> None:
        kind = FORMATS["mp4"]
        self._size = width, height
        self._process = start([program("ffmpeg"), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{width}x{height}", "-r", GRID, "-i", "pipe:0",
                               "-vf", "setparams=colorspace=smpte170m:range=tv", *video_options(working_encoders(kind, True)[0], width, height, GRID, step=0),
                               self._target.absolute()], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)  # fmt: skip
        self._errors = ErrorReader(self._process)

    def finish(self) -> None:
        self._waiting.put(None)
        self._thread.join()
        if self._process is not None:
            try:
                self._process.stdin.close()
            except OSError:
                pass
            if self._process.wait() != 0:
                log.warning("recording: %s", self._errors.text())
                self.problem = _FULL

    def drop(self) -> None:
        self.problem = "dropped"
        self._waiting.put(None)
        self._thread.join()
        if self._process is not None:
            stop(self._process)


class _Sound:
    """The microphone's samples in a file, and when the first of them was spoken."""

    def __init__(self, path: Path):
        self._path, self._file, self.rate, self.samples = path, None, 0, 0
        self.begin = float("inf")
        self.loudest = 0.0

    def add(self, mono: np.ndarray, rate: int, now: float) -> None:
        if self._file is None:
            self.rate = rate
            self._file = wave.open(str(self._path), "wb")
            self._file.setparams((1, 2, rate, 0, "NONE", ""))
        self._file.writeframes((mono * 32767).astype("<i2").tobytes())
        self.samples += len(mono)
        self.loudest = max(self.loudest, float(np.abs(mono).max()))
        # Sound never comes too early, only too late. The piece that came quickest tells the real beginning.
        self.begin = min(self.begin, now - self.samples / rate)

    def close(self) -> None:
        if self._file is not None:
            self._file.close()


class VideoRecorder(QObject):
    """`open` turns the camera and microphone on, `record` starts the file, `finish` ends it, `close` turns everything off."""

    opened = Signal()
    level = Signal(float)
    finished = Signal(object)  # the Path
    failed = Signal(str)
    _camera_answer = Signal(bool)

    def __init__(self, parent: QObject | None = None, open_camera=None):
        super().__init__(parent)
        self._extra = {"open_camera": open_camera} if open_camera else {}
        self._camera: CameraReader | None = None
        self._writer: _Writer | None = None
        self._sound: _Sound | None = None
        self._wanted = False
        self._ending: Task | None = None
        self.newest: np.ndarray | None = None  # what the camera sees, like a mirror
        self.on_picture = None  # called on the camera's thread with (picture, when); for the guide of the Mouth Set
        self.listener = Listener(self)
        self.listener.heard.connect(self._heard)
        self.listener.failed.connect(self._give_up)
        self.listener.level.connect(self.level)
        self._camera_answer.connect(self._camera_answered)

    @property
    def is_open(self) -> bool:
        return self._wanted

    @property
    def is_recording(self) -> bool:
        return self._writer is not None

    @property
    def seconds(self) -> float:
        return time.monotonic() - self._began if self.is_recording else 0.0

    @property
    def problem(self) -> str | None:
        return self._camera.problem if self._camera else None

    def open(self, camera: int = 0, microphone: bytes = b"") -> None:
        if self._wanted:
            return
        self._wanted, self._number, self.listener.device_id = True, camera, microphone
        cameras.ask_permission(self._camera_answer.emit)  # macOS answers on another thread

    def _camera_answered(self, granted: bool) -> None:
        if not self._wanted:
            return
        if not granted:
            self._give_up(cameras.REFUSED)
            return
        self._camera = CameraReader(CameraWish(self._number, 1920, 1080, 30), self, **self._extra)
        self._camera.mirror = False
        self._camera.start()
        self.listener.listen()
        if self._wanted:
            self.opened.emit()

    def put(self, item: tuple[np.ndarray, float]) -> None:
        """From the camera's thread."""
        picture, when = item
        self.newest = picture[:, ::-1]
        writer = self._writer
        if writer is not None:
            writer.put(picture, when)
        if self.on_picture is not None:
            self.on_picture(picture, when)

    def _heard(self, mono: np.ndarray, rate: int, now: float) -> None:
        if self._sound is not None and self.is_recording:
            try:
                self._sound.add(mono, rate, now)
            except OSError:
                self._give_up(_FULL)

    def record(self, target: Path) -> None:
        if self._camera is None or self.is_recording:
            return
        self._target, self._began = target, time.monotonic()
        self._pieces = target.with_name(f"{target.stem}.picture{SUFFIX}"), target.with_name(f"{target.stem}.sound.wav")
        self._sound = _Sound(self._pieces[1])
        self._writer = _Writer(self._pieces[0], self._began)

    def finish(self) -> None:
        """`finished` comes once the file is complete. Camera and microphone go off at once."""
        if not self.is_recording:
            return
        writer, sound, target, pieces, began = self._writer, self._sound, self._target, self._pieces, self._began
        self._writer = self._sound = None
        self.close()

        def work(task: Task) -> Path:
            try:
                writer.finish()
                sound.close()
                if writer.problem:
                    raise MouseError(writer.problem)
                if not writer.pictures or not sound.samples:
                    missing = "camera" if not writer.pictures else "microphone"
                    raise MouseError(f"Nothing came from the {missing}. Check that it works, then try again.")
                _join(*pieces, target, sound.begin - began)
                return target
            finally:
                for piece in pieces:
                    piece.unlink(missing_ok=True)

        self._ending = Task(work)
        self._ending.done.connect(self.finished)
        self._ending.failed.connect(self.failed)
        self._ending.start()

    def _give_up(self, message: str) -> None:
        self.close()
        self.failed.emit(message)

    def close(self) -> None:
        """Camera and microphone off. A recording that isn't finished is deleted."""
        self._wanted = False
        self.listener.stop()
        camera, self._camera, self.newest = self._camera, None, None
        writer, sound, self._writer, self._sound = self._writer, self._sound, None, None
        pieces = self._pieces if writer else ()
        if camera is not None:
            camera.leave()

        def tidy(task: Task) -> None:
            if camera is not None:
                camera.stop()
            if writer is not None:
                writer.drop()
                sound.close()
            for piece in pieces:
                piece.unlink(missing_ok=True)

        if camera is not None or writer is not None:
            self._tidying = Task(tidy)
            self._tidying.start()


def _join(video: Path, sound: Path, target: Path, late: float) -> None:
    """`late` is how many seconds after the first picture the first sound was made."""
    process = start([program("ffmpeg"), "-nostdin", "-v", "error", "-y", "-i", video.absolute(),
                     "-itsoffset", f"{late:.5f}", "-i", sound.absolute(), "-map", "0:v", "-map", "1:a",
                     "-c:v", "copy", "-af", STEADY_CLOCK, "-c:a", "alac", "-movflags", "+faststart", target.absolute()],
                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)  # fmt: skip
    errors = ErrorReader(process)
    if process.wait() != 0:
        log.warning("joining the recording: %s", errors.text())
        target.unlink(missing_ok=True)
        raise MouseError(_FULL)
