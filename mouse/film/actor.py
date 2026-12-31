"""Who plays the face: gives the picture and the face for any moment. A video of the user is one; a Mouth Set is another."""

from pathlib import Path
from typing import Protocol

import numpy as np

from mouse.film.video import VideoFrames, look_at
from mouse.tracking.face import Face, FaceTracker

EARLY = 1 / 120  # a picture that comes this much too late still belongs to a moment
SEEK_AFTER = 1.5  # seconds; reading on is faster than starting again for less


class Actor(Protocol):
    def at(self, seconds: float) -> tuple[np.ndarray, Face | None] | None:
        """The picture for this moment, or None if it is still the same one as last time."""

    def close(self) -> None: ...


class VideoActor:
    """Use it from one thread. Going forward is fast; going back starts reading again just before that moment."""

    def __init__(self, path: Path, mirror: bool = False):
        self._path, self._mirror, self._facts = path, mirror, look_at(path)
        self._tracker = FaceTracker()
        self._frames: VideoFrames | None = None
        self._now: tuple[np.ndarray, float] | None = None  # shown at the moment asked for last
        self._next: tuple[np.ndarray, float] | None = None
        self._given: float | None = None  # the time of the picture handed over last
        self._first = 0.0  # when the video's own first picture comes; before that, it already shows

    def at(self, seconds: float) -> tuple[np.ndarray, Face | None] | None:
        seconds = max(0.0, seconds) + EARLY
        behind = self._now is not None and seconds < self._now[1] and self._now[1] > self._first
        if self._frames is None or behind or (self._next is not None and seconds - self._next[1] > SEEK_AFTER):
            self._open(seconds)
        while self._next is not None and (self._next[1] <= seconds or self._now is None):
            self._now, self._next = self._next, self._frames.read()
        if self._now is None or self._now[1] == self._given:
            return None
        self._given = self._now[1]
        return self._now[0], self._tracker.track(*self._now)

    def _open(self, seconds: float) -> None:
        """Start reading a little before this moment, or further back if pictures are far apart there."""
        last = min(seconds, self._facts.seconds or seconds)
        for back in (0.5, 5.0, float("inf")):
            self.close()
            begin = max(0.0, last - back)
            self._frames = VideoFrames(self._path, begin, mirror=self._mirror, hdr=self._facts.hdr)
            self._now, self._next = None, self._frames.read()
            if begin == 0:
                self._first = self._next[1] if self._next else 0.0
            if begin == 0 or (self._next is not None and self._next[1] <= seconds):
                return

    def close(self) -> None:
        if self._frames is not None:
            self._frames.close()
            self._frames = None
