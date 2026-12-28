"""Works out every movement of the face for a whole recording, then answers
"how does it look at this moment?".

Everything comes from the voice, the moods, the sliders and the saved seed, so
the same project always moves in the same way. Nothing is added up frame by
frame, so any moment can be drawn without drawing the ones before it.
"""

import math
from bisect import bisect_right
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import bilinear, lfilter

from mouse.animation.moods import mood_range, mood_values
from mouse.core.project import Project

STEPS = 100  # a second

# Head bounce. LIFT is a fraction of the object's height.
LIFT, SWAY = 0.045, 1.6  # at full slider, before the mood's own bounce
SWAY_SECONDS = 1.7
IDLE_LIFT, IDLE_SWAY, BREATH_SECONDS = 0.004, 0.3, 4.3

# Blinks, in seconds.
CLOSING, SHUT, OPENING = 0.045, 0.04, 0.065
BLINK = CLOSING + SHUT + OPENING
BLINK_GAP = (2.0, 6.0)
DOUBLE_BLINK_CHANCE = 0.15

# Glances, in the eye art's units.
GLANCE_X, GLANCE_Y, GLANCE_MOVE = 8.0, 4.5, 0.05

BROW_LIFT = 13.0  # at full slider
EAR_TURN = 13.0  # degrees, at full slider
SQUASH, SQUASH_SECONDS = 0.10, 0.10
_OPENNESS = {"X": 0, "A": 0, "B": 1, "G": 1, "F": 1, "H": 2, "C": 2, "E": 2, "D": 3}


@dataclass(frozen=True)
class Pose:
    lift: float = 0  # fraction of the object's height
    turn: float = 0  # degrees, around the middle of the object's base


@dataclass(frozen=True)
class Look:
    """The face at one moment."""

    pose: Pose
    shape: str
    squash: float  # above 0 is taller and narrower
    corner: float
    lid: float  # mood's change to the eyelid
    blink: float  # 0 open, 1 shut
    lid_slant: float
    gaze: tuple[float, float]
    brow_lift: float
    brow_angle: float
    ear_turn: float


STILL = Look(Pose(), "X", 0, 0, 0, 0, 0, (0, 0), 0, 0, 0)  # a calm face, not moving


class Motion:
    def __init__(self, project: Project):
        self._project = project
        count = max(2, math.ceil(project.seconds * STEPS) + 1)
        times = np.arange(count) / STEPS
        self._mood = mood_values(project.moods, times)
        loud = _fit(project.loudness.levels, count)
        emphasis = _emphasis(loud)
        clock = np.cumsum(self._mood["speed"]) / STEPS  # runs faster in lively moods
        self._last = count - 1
        self._lift, self._turn = self._bounce(loud, clock)
        self._brow = self._brows(emphasis, project.pitch.semitones, count)
        self._ear = self._ears(emphasis, count)
        self._blinks = self._plan_blinks()
        self._glances = self._plan_glances()

    def at(self, seconds: float) -> Look:
        mood = {name: self._read(values, seconds) for name, values in self._mood.items()}
        shape = self._project.mouth.shape_at(seconds)
        return Look(
            pose=Pose(self._read(self._lift, seconds), self._read(self._turn, seconds)),
            shape=shape,
            squash=self._squash(seconds),
            corner=mood["corner"],
            lid=mood["lid"],
            blink=self._blink(seconds),
            lid_slant=mood["lid_slant"],
            gaze=self._gaze(seconds),
            brow_lift=mood["brow_lift"] + self._read(self._brow, seconds),
            brow_angle=mood["brow_angle"],
            ear_turn=self._read(self._ear, seconds),
        )

    def _read(self, values: np.ndarray, seconds: float) -> float:
        position = min(max(seconds * STEPS, 0.0), float(self._last))
        low = min(int(position), self._last - 1)
        part = position - low
        return float(values[low] * (1 - part) + values[low + 1] * part)

    def _bounce(self, loud: np.ndarray, clock: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        slider = self._project.bounce
        level = np.minimum(loud * self._mood["bounce"], mood_range("bounce")[1]) * slider
        breath = np.sin(2 * np.pi * clock / BREATH_SECONDS)
        lift = LIFT * level + IDLE_LIFT * slider * (1 + breath)
        turn = SWAY * level * np.sin(2 * np.pi * clock / SWAY_SECONDS)
        turn += IDLE_SWAY * slider * np.sin(2 * np.pi * clock / (BREATH_SECONDS * 1.6))
        return lift, turn

    def _brows(self, emphasis: np.ndarray, semitones: np.ndarray, count: int) -> np.ndarray:
        high = np.clip(_fit(semitones, count) / 5, -0.35, 1)
        raised = np.clip(0.75 * high + 0.6 * emphasis, -0.35, 1)
        return BROW_LIFT * self._project.brow_movement * gaussian_filter1d(raised, 0.05 * STEPS, mode="nearest")

    def _ears(self, emphasis: np.ndarray, count: int) -> np.ndarray:
        """A weight on a spring, pushed by loud syllables. It overshoots, then settles."""
        swings, damping = 2 * np.pi * 3.2, 0.22
        top, bottom = bilinear([swings**2], [1, 2 * damping * swings, swings**2], fs=STEPS)
        moved = lfilter(top, bottom, emphasis)
        return EAR_TURN * self._project.ear_wiggle * np.tanh(1.3 * moved)

    def _plan_blinks(self) -> list[float]:
        slider = self._project.blinking
        if slider <= 0:
            return []
        random = np.random.default_rng((self._project.seed, 1))
        starts, now = [], float(random.uniform(0.8, 2.5))
        while now < self._project.seconds:
            starts.append(now)
            if random.random() < DOUBLE_BLINK_CHANCE:
                starts.append(now + BLINK + 0.09)
            # The middle of the slider keeps to 2 to 6 seconds.
            gap = random.triangular(BLINK_GAP[0], 3.3, BLINK_GAP[1]) * 0.5 / slider
            now = starts[-1] + BLINK + float(np.clip(gap / self._read(self._mood["speed"], now), 1.0, 30.0))
            if slider == 0.5:
                now = min(max(now, starts[-1] + BLINK_GAP[0]), starts[-1] + BLINK_GAP[1])
        return starts

    def _blink(self, seconds: float) -> float:
        i = bisect_right(self._blinks, seconds) - 1
        if i < 0:
            return 0.0
        since = seconds - self._blinks[i]
        if since < CLOSING:
            return since / CLOSING
        if since < CLOSING + SHUT:
            return 1.0
        return max(0.0, 1 - (since - CLOSING - SHUT) / OPENING)

    def _plan_glances(self) -> tuple[list[float], list[tuple[float, float]]]:
        """Mostly looking at the viewer, with a short look away now and then."""
        random = np.random.default_rng((self._project.seed, 2))
        starts, targets, now, away = [0.0], [(0.0, 0.0)], 0.0, False
        while now < self._project.seconds:
            speed = self._read(self._mood["speed"], now)
            now += float(random.uniform(0.35, 0.9) if away else random.uniform(1.4, 4.0)) / speed
            away = not away
            side = random.choice((-1, 1)) * random.uniform(0.5, 1) * GLANCE_X
            starts.append(now)
            targets.append((float(side), float(random.uniform(-1, 1) * GLANCE_Y)) if away else (0.0, 0.0))
        return starts, targets

    def _gaze(self, seconds: float) -> tuple[float, float]:
        starts, targets = self._glances
        i = max(0, bisect_right(starts, seconds) - 1)
        if i == 0:
            return targets[0]
        part = min(1.0, (seconds - starts[i]) / GLANCE_MOVE)
        (x0, y0), (x1, y1) = targets[i - 1], targets[i]
        return x0 + (x1 - x0) * part, y0 + (y1 - y0) * part

    def _squash(self, seconds: float) -> float:
        """A quick stretch when the mouth opens, a quick squash when it closes."""
        mouth = self._project.mouth
        i = bisect_right(mouth.starts, int(seconds * mouth.rate + 1e-6)) - 1
        since = seconds - mouth.starts[max(i, 0)] / mouth.rate
        if i <= 0 or since >= SQUASH_SECONDS or seconds >= self._project.seconds:
            return 0.0
        change = _OPENNESS[mouth.shapes[i]] - _OPENNESS[mouth.shapes[i - 1]]
        return SQUASH * max(-1.0, min(1.0, change / 2)) * (1 - max(0.0, since) / SQUASH_SECONDS) ** 2


def _fit(values: np.ndarray, count: int) -> np.ndarray:
    return np.pad(values[:count].astype(float), (0, max(0, count - len(values))))


def _emphasis(loud: np.ndarray) -> np.ndarray:
    """0 to 1: how much louder this moment is than the speech around it."""
    around = gaussian_filter1d(loud, 0.6 * STEPS, mode="nearest")
    return np.clip((loud - around) * 3, 0, 1)


def extreme_poses(slider: float) -> list[Pose]:
    """Every pose lies between these."""
    most = mood_range("bounce")[1]
    lift = (LIFT * most + 2 * IDLE_LIFT) * slider
    turn = (SWAY * most + IDLE_SWAY) * slider
    return [Pose(up, side) for up in (0, lift) for side in (-turn, 0, turn)]


def extreme_brows(slider: float) -> list[tuple[float, float]]:
    """Largest (lift, angle) pairs, over every mood."""
    low, high = mood_range("brow_lift")
    lifts = (low - 0.35 * BROW_LIFT * slider, high + BROW_LIFT * slider)
    return [(lift, angle) for lift in lifts for angle in mood_range("brow_angle")]
