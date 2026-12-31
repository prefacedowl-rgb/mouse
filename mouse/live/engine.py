"""Camera to OBS. Three threads: camera, tracking, drawing. Each always takes the newest picture and drops older ones.

The window only looks at the result, so Mouse goes on at full speed when it is minimised or behind a game.
"""

import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from mouse.core.awake import stay_awake
from mouse.core.errors import MouseError
from mouse.live.camera import CameraReader, CameraWish
from mouse.live.outputs import obs_output
from mouse.live.priority import full_speed
from mouse.live.slot import Slot
from mouse.live.voice import LiveVoice
from mouse.render.live import LookSettings
from mouse.render.solid import Solid, make_renderer
from mouse.tracking.face import FaceTracker
from mouse.tracking.steady import HOLD, LIMIT, SOLID_LIMIT, HeadMovement, Hold

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Quality:
    label: str
    camera: tuple[int, int]
    picture: tuple[int, int]
    calm: float  # how much noise reduction


QUALITIES = {
    "light": Quality("Light", (640, 480), (960, 540), 0.0),
    "balanced": Quality("Balanced", (1280, 720), (1280, 720), 1.0),
    "high": Quality("High", (1920, 1080), (1920, 1080), 1.0),
}


@dataclass(frozen=True)
class LiveSettings:
    camera: int = 0
    quality: str = "balanced"
    fps: int = 30
    mirror: bool = True
    look: LookSettings = field(default_factory=LookSettings)
    to_obs: bool = True


@dataclass(frozen=True)
class Readings:
    fps: float = 0.0
    delay: float = 0.0  # seconds from receiving a camera picture to handing over the finished one; the usual (median) value
    slowest: float = 0.0  # 19 of 20 are faster
    dropped: int = 0  # since the start
    share_dropped: float = 0.0  # in the last few seconds
    has_face: bool = False
    face_size: float = 0.0  # in camera pixels
    light: float = 128.0  # brightness of the camera picture, 0 to 255
    problem: str | None = None


class Engine:
    """Start it, change `settings` whenever you like, and look at `newest`, `camera_picture` and `readings`."""

    def __init__(self, settings: LiveSettings, rgb: np.ndarray, mask: np.ndarray, solid: Solid | None = None, open_camera: Callable | None = None, make_output=obs_output,
                 voice: LiveVoice | None = None):  # fmt: skip
        self.settings = settings
        self._open_camera, self._make_output, self._voice = open_camera, make_output, voice
        self._pictures, self._faces = Slot(), Slot()
        self._object, self._object_changed = (rgb, mask, solid), True
        self._head = HeadMovement()
        self._stop = threading.Event()
        self.hidden = self.frozen = False
        self.held = Hold()  # how the object is held now
        self.newest: tuple[np.ndarray, float] | None = None  # RGBA with ordinary transparency, and when it was finished
        self.camera_picture: np.ndarray | None = None
        self.problem: str | None = None
        self.on_mouth: Callable[[float, float], None] | None = None  # (when it was shown, how far the lips are apart in cm)
        self._times: deque[float] = deque(maxlen=90)
        self._delays: deque[float] = deque(maxlen=90)
        self._drops: deque[tuple[float, int]] = deque(maxlen=90)
        self._before = 0
        self._last_seen: tuple = (False, 0.0, 128.0)
        self._threads: list[threading.Thread] = []
        self._camera: CameraReader | None = None

    # For the window

    def start(self) -> "Engine":
        if self._voice is not None:
            self._run((self._speak, "speaking"), (self._draw, "drawing"))
            return self
        quality = QUALITIES[self.settings.quality]
        wish = CameraWish(self.settings.camera, *quality.camera, self.settings.fps)
        extra = {"open_camera": self._open_camera} if self._open_camera else {}
        self._camera = CameraReader(wish, self._pictures, **extra)
        self._camera.mirror = self.settings.mirror
        self._run((self._track, "tracking"), (self._draw, "drawing"))
        self._camera.start()
        return self

    def _run(self, *jobs: tuple[Callable[[], None], str]) -> None:
        self._threads = [threading.Thread(target=self._guard, args=(work,), name=name, daemon=True) for work, name in jobs]
        for thread in self._threads:
            thread.start()

    def hear(self, mono: np.ndarray, rate: int, now: float) -> None:
        """Sound from the microphone, when there is no camera."""
        if self._voice is not None:
            self._voice.hear(mono, rate, now)

    def stop(self) -> None:
        self._stop.set()
        if self._camera:
            self._camera.stop()
        for thread in self._threads:
            thread.join(5)
        self.newest = self.camera_picture = None

    def use_object(self, rgb: np.ndarray, mask: np.ndarray, solid: Solid | None = None) -> None:
        self._object, self._object_changed = (rgb, mask, solid), True

    def recentre(self) -> None:
        self._head.set_neutral()

    @property
    def dropped(self) -> int:
        """Since the first finished picture. Those that came while everything was still starting don't count."""
        return self._pictures.dropped + self._faces.dropped - self._before

    @property
    def readings(self) -> Readings:
        times, delays, drops = list(self._times), sorted(self._delays), list(self._drops)
        if len(times) < 3 or time.monotonic() - times[-1] > 1.5:
            fps = delay = slowest = share = 0.0
        else:
            fps = (len(times) - 1) / (times[-1] - times[0])
            delay, slowest = delays[len(delays) // 2], delays[int(len(delays) * 0.95)]
            lost = drops[-1][1] - drops[0][1]
            share = lost / (lost + len(drops))
        has_face, size, light = self._last_seen
        return Readings(fps, delay, slowest, self.dropped, share, has_face, size, light, self.problem or (self._camera.problem if self._camera else None))

    # The threads

    def _guard(self, work: Callable[[], None]) -> None:
        try:
            with full_speed():
                work()
        except MouseError as error:
            self.problem = str(error)
        except Exception:
            log.exception("live %s", threading.current_thread().name)
            self.problem = "The live picture stopped because of an unexpected problem. Press Stop, then Start again."

    def _track(self) -> None:
        tracker = FaceTracker()
        while not self._stop.is_set():
            item = self._pictures.take(0.1)
            if item is not None:
                self._camera.mirror = self.settings.mirror
                picture, seconds = item
                self._faces.put((picture, tracker.track(picture, seconds), seconds))

    def _speak(self) -> None:
        """Instead of the camera and tracking: a face for every picture, from the newest sound."""
        begin, count, heard = time.monotonic(), 0, -np.inf
        while not self._stop.wait(max(0.0, begin + count / self.settings.fps - time.monotonic())):
            now = time.monotonic()
            count = max(count + 1, int((now - begin) * self.settings.fps))
            # The delay is counted from when the sound came, if there was any new sound.
            newest = self._voice.heard_at
            since, heard = (newest if newest > heard else now), max(heard, newest)
            self._faces.put((*self._voice.at(now), since))

    def _draw(self) -> None:
        output, renderer, seen = None, None, -np.inf
        hold = Hold()
        try:
            with stay_awake():
                while not self._stop.is_set():
                    if self._object_changed:
                        self._object_changed = False
                        if output is not None:  # it belongs to the old drawing context
                            output.close()
                            output = None
                        if renderer is not None:
                            renderer.release()
                        thing = self._object
                        limit = LIMIT if thing[2] is None else SOLID_LIMIT
                        renderer = make_renderer(*thing, *QUALITIES[self.settings.quality].picture)
                    if self.settings.to_obs and output is None:
                        output = self._make_output()
                    elif not self.settings.to_obs and output is not None:
                        output.close()
                        output = None
                    item = self._faces.take(1 / 30)
                    now = time.monotonic()
                    look = replace(self.settings.look, calm=self.settings.look.calm * QUALITIES[self.settings.quality].calm)
                    opening = None
                    if item is not None and not self.frozen:
                        picture, face, seconds = item
                        if self._voice is None:
                            self.camera_picture = picture
                            self._last_seen = face is not None, face.scale * 14 if face else 0.0, float(picture[::16, ::16].mean())
                            self._head.update(face, picture.shape[0], seconds)
                        else:
                            self._last_seen = True, 1000.0, 128.0
                        if face is not None:
                            seen = now
                            renderer.show_face(picture, face, look)
                            opening = float(np.linalg.norm(face.straight[13] - face.straight[14]))
                    if not self.frozen:
                        renderer.fade_face(1 - (now - seen - HOLD) / 0.5)
                        hold = self._head.at(now, look.strength, limit) if self._voice is None else self._voice.hold(now, look)
                    self.held = hold
                    if self.hidden:
                        renderer.clear()
                    else:
                        renderer.render(hold, look)
                    pixels = renderer.read_straight()
                    if output is not None:
                        output.send(renderer, pixels)
                    done = time.monotonic()
                    self.newest = pixels, done
                    if item is not None:
                        if not self._times:
                            self._before = self._pictures.dropped + self._faces.dropped
                        self._times.append(done)
                        self._delays.append(done - item[2])
                        self._drops.append((done, self.dropped))
                    if opening is not None and self.on_mouth is not None:
                        self.on_mouth(done, opening)
        finally:
            if output is not None:
                output.close()
            if renderer is not None:
                renderer.release()
