"""How the head moves through a whole recording. All of it is known beforehand, so it is smoothed without any delay."""

import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from mouse.core.errors import Cancelled, MouseError
from mouse.film.video import VideoFrames, look_at
from mouse.tracking.face import FaceTracker
from mouse.tracking.steady import HOLD, LIMIT, RETURN, Hold, hold_of, placing

STEPS = 60  # a second
LOOKS = 15  # pictures a second that are looked at: a head doesn't move faster
SMOOTH = 0.07  # seconds
FADE = 0.4
_SMALL = 540
_LEAST = 0.05  # the share of the video that must show a face


@dataclass(frozen=True, eq=False)
class HeadTrack:
    moved: np.ndarray  # (steps, 6): how far the head is from its usual place
    shown: np.ndarray  # (steps,): 1 while the face can be seen, 0 while it can't
    gaps: tuple[tuple[float, float], ...] = ()  # seconds without a face, longer than a moment

    def _read(self, values: np.ndarray, seconds: float):
        spot = min(max(seconds * STEPS, 0.0), len(values) - 1.0)
        low = min(int(spot), len(values) - 2)
        return values[low] + (values[low + 1] - values[low]) * (spot - low)

    def hold(self, seconds: float, strength: float = 1.0, limit: float = LIMIT) -> Hold:
        return hold_of(self._read(self.moved, seconds) * strength, limit)

    def presence(self, seconds: float) -> float:
        return float(self._read(self.shown, seconds))

    def holds(self, strength: float, limit: float = LIMIT) -> np.ndarray:
        """Ten a second, for finding out how much room the object needs."""
        some = self.moved[:: STEPS // 10] * strength
        some = np.vstack([some, self.moved.min(axis=0) * strength, self.moved.max(axis=0) * strength, np.zeros(6)])
        return np.array([[h.side, h.nod, h.lean, h.right, h.up, h.nearer] for h in (hold_of(row, limit) for row in some)])


def make_track(times: np.ndarray, places: np.ndarray, seconds: float) -> HeadTrack:
    """`places` has six numbers for each time, or nan where no face was found."""
    count = max(2, int(np.ceil(seconds * STEPS)) + 1)
    steps = np.arange(count) / STEPS
    good = np.isfinite(places[:, 0])
    if not good.any():
        return HeadTrack(np.zeros((count, 6)), np.zeros(count))
    seen, places = times[good], places[good] - np.median(places[good], axis=0)
    moved = np.column_stack([np.interp(steps, seen, places[:, i]) for i in range(6)])
    before = seen[np.maximum(np.searchsorted(seen, steps, side="right") - 1, 0)]
    after = seen[np.minimum(np.searchsorted(seen, steps), len(seen) - 1)]
    lost = np.where(steps < seen[0], np.inf, steps - before)  # how long ago the face was seen
    until = np.where(steps > seen[-1], np.inf, after - steps)
    pause = np.where(np.isinf(lost) | np.isinf(until), np.inf, after - before)
    long_pause = (pause > HOLD + 0.15) & (np.minimum(lost, until) > 1e-9)
    away = np.clip(np.minimum(lost - HOLD, until) / RETURN, 0, 1) * long_pause
    moved *= (1 - away * away * (3 - 2 * away))[:, None]
    shown = np.where(long_pause, np.clip(np.maximum(1 - (lost - HOLD) / FADE, 1 - until / 0.15), 0, 1), 1.0)
    moved = gaussian_filter1d(moved, SMOOTH * STEPS, axis=0, mode="nearest")
    edges = np.flatnonzero(np.diff(np.concatenate([[0], (shown < 0.5).astype(int), [0]])))
    gaps = tuple((float(a / STEPS), float(b / STEPS)) for a, b in edges.reshape(-1, 2) if b - a > 0.3 * STEPS)
    return HeadTrack(moved.astype(np.float32), shown.astype(np.float32), gaps)


def follow_head(path: Path, seconds: float, progress: Callable[[float], None] = lambda part: None,
                cancel: threading.Event | None = None) -> HeadTrack:  # fmt: skip
    """Look through the whole video once."""
    tracker, times, places = FaceTracker(), [], []
    with VideoFrames(path, short_side=_SMALL, most_a_second=LOOKS, hdr=look_at(path).hdr) as frames:
        while (item := frames.read()) is not None:
            if cancel is not None and cancel.is_set():
                raise Cancelled
            picture, when = item
            face = tracker.track(picture, when)
            times.append(when)
            places.append(np.full(6, np.nan) if face is None else placing(face))
            if len(times) % 8 == 0:
                progress(min(1.0, when / max(seconds, 0.01)))
    if not times:
        raise MouseError(f"“{path.name}” could not be read. It may be damaged. Try another video.")
    places = np.array(places)
    if np.isfinite(places[:, 0]).mean() < _LEAST:
        raise MouseError("No face was found in this video. Use one where your face is well lit and looks at the camera.")
    return make_track(np.array(times), places, max(seconds, times[-1]))
