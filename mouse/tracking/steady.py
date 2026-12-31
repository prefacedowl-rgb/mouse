"""Turns tracked faces into calm movement. The picture inside the eyes and mouth is never delayed."""

import math
from dataclasses import dataclass

import cv2
import numpy as np

from mouse.tracking.face import Face

LIMIT = 23.0  # degrees: one photo has no sides, so it can't turn further and still look right
HOLD, RETURN = 0.35, 0.8  # seconds to wait after losing the face, then to ease back to the centre
LEAN_LIMIT = 28.0
SOLID_LIMIT = 90.0  # a 3D object has sides, so it can follow the head all the way


class OneEuro:
    """Smooths slow shaking strongly and quick movement hardly at all."""

    def __init__(self, slowest: float, quickness: float):
        self._slowest, self._quickness = slowest, quickness
        self._value = self._speed = None
        self._then = 0.0

    def __call__(self, value: np.ndarray, seconds: float) -> np.ndarray:
        value = np.asarray(value, float)
        step = seconds - self._then
        if self._value is None or step <= 0 or step > 0.5:
            self._value, self._speed, self._then = value, np.zeros_like(value), seconds
            return value
        self._speed = self._speed + _share(1.0, step) * ((value - self._value) / step - self._speed)
        share = _share(self._slowest + self._quickness * float(np.abs(self._speed).max()), step)
        self._value, self._then = self._value + share * (value - self._value), seconds
        return self._value


def _share(cutoff: float, step: float) -> float:
    return 1 / (1 + 1 / (2 * math.pi * cutoff * step))


def soft_limit(value: float, limit: float) -> float:
    """Nearly unchanged when small; eases into the limit and never passes it."""
    return limit * math.tanh(value / limit)


@dataclass(frozen=True)
class Hold:
    """How the object is held. Degrees, and fractions of the object's size."""

    side: float = 0  # looking left or right
    nod: float = 0
    lean: float = 0
    right: float = 0
    up: float = 0
    nearer: float = 1


def angles(turn: np.ndarray) -> tuple[float, float, float]:
    side = math.degrees(math.atan2(turn[0, 2], turn[2, 2]))
    nod = math.degrees(math.asin(max(-1.0, min(1.0, -turn[1, 2]))))
    lean = math.degrees(math.atan2(turn[1, 0], turn[1, 1]))
    return side, nod, lean


def placing(face: Face) -> np.ndarray:
    """How the head is held, as six numbers. It turns around the neck; the middle of the face says where it is."""
    middle = face.to_picture(np.array([0.0, 0.0, 0.0]))
    return np.array([*angles(face.turn), middle[0] / face.scale, -middle[1] / face.scale, math.log(face.scale)])


def hold_of(moved: np.ndarray, limit: float = LIMIT) -> Hold:
    """From how far the head is from its neutral place to how the object is held, turning no further than `limit`."""
    side, nod, lean, right, up, nearer = moved
    return Hold(soft_limit(side, limit), soft_limit(nod, limit * 0.8), soft_limit(lean, LEAN_LIMIT),
                soft_limit(right / 22, 0.22), soft_limit(up / 22, 0.16), math.exp(soft_limit(nearer, 0.18)))  # fmt: skip


class HeadMovement:
    """Follows the head. After the face is lost it waits, eases back, and later carries on without a jump."""

    def __init__(self):
        self._smooth = OneEuro(1.2, 0.05)
        self._neutral: np.ndarray | None = None
        self._last = np.zeros(6)
        self._shown = np.zeros(6)
        self._seen = -math.inf
        self._found = -math.inf  # when it came back
        self._from = np.zeros(6)

    def set_neutral(self) -> None:
        """From now on, the way the head is held at this moment is straight ahead."""
        self._neutral = None

    def update(self, face: Face | None, height: int, seconds: float) -> None:
        if face is None:
            return
        now = placing(face)
        if self._neutral is None:
            self._neutral = now
        if seconds - self._seen > HOLD:
            self._found, self._from = seconds, self._shown.copy()
            self._smooth = OneEuro(1.2, 0.05)
        self._last, self._seen = self._smooth(now - self._neutral, seconds), seconds

    def at(self, seconds: float, strength: float = 1.0, limit: float = LIMIT) -> Hold:
        lost = seconds - self._seen - HOLD
        if lost > 0:
            share = min(1.0, lost / RETURN)
            self._shown = self._last * (1 - share * share * (3 - 2 * share)) if math.isfinite(lost) else np.zeros(6)
        else:
            share = min(1.0, (seconds - self._found) / 0.4)
            self._shown = self._from + (self._last - self._from) * share * share * (3 - 2 * share)
        return hold_of(self._shown * strength, limit)


def rotation(hold: Hold) -> np.ndarray:
    side, nod, lean = (math.radians(v) for v in (hold.side, hold.nod, hold.lean))
    return cv2.Rodrigues(np.array([0, 0, lean]))[0] @ cv2.Rodrigues(np.array([0, side, 0]))[0] @ cv2.Rodrigues(np.array([nod, 0, 0]))[0]
