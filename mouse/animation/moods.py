"""The seven moods, and smooth changes between them.

Moods are chosen by the user. Nothing here guesses how the speaker feels.
"""

from collections.abc import Sequence
from dataclasses import astuple, dataclass, fields

import numpy as np

from mouse.core.errors import MouseError

BLEND_SECONDS = 0.3


@dataclass(frozen=True)
class Mood:
    """Changes to the resting face. Lengths are in the face art's own units."""

    brow_lift: float = 0
    brow_angle: float = 0  # degrees; more than 0 lowers the inner ends (a frown)
    lid: float = 0  # added to how far the eyelid is closed
    lid_slant: float = 0  # degrees; more than 0 lowers the inner side
    corner: float = 0  # mouth corners up (+) or down (-)
    speed: float = 1
    bounce: float = 1


MOODS = {
    "neutral": Mood(),
    "happy": Mood(brow_lift=7, brow_angle=-4, lid=0.05, corner=9, speed=1.1, bounce=1.2),
    "sad": Mood(brow_lift=3, brow_angle=-17, lid=0.17, lid_slant=-13, corner=-25, speed=0.7, bounce=0.5),
    "angry": Mood(brow_lift=-14, brow_angle=26, lid=0.13, lid_slant=16, corner=-20, speed=1.2, bounce=1.1),
    "surprised": Mood(brow_lift=20, brow_angle=-5, lid=-0.15, corner=-5, speed=1.1),
    "calm": Mood(brow_lift=-1, lid=0.2, corner=2, speed=0.75, bounce=0.6),
    "excited": Mood(brow_lift=12, brow_angle=-3, lid=-0.1, corner=12, speed=1.35, bounce=1.5),
}
_NAMES = [field.name for field in fields(Mood)]


@dataclass(frozen=True)
class MoodSpan:
    start: float  # seconds
    end: float
    mood: str

    def __post_init__(self):
        if self.mood not in MOODS:
            raise MouseError(f"There is no mood called “{self.mood}”. Use one of: {', '.join(MOODS)}.")
        if not 0 <= self.start < self.end:
            raise MouseError("A mood must end after it starts.")


def mood_range(name: str) -> tuple[float, float]:
    """The smallest and largest value any mood gives to one setting."""
    values = [getattr(mood, name) for mood in MOODS.values()]
    return min(values), max(values)


def mood_values(spans: Sequence[MoodSpan], times: np.ndarray) -> dict[str, np.ndarray]:
    """Each mood setting at each moment. Time without a mood is neutral. `times` must go up."""
    changes = [(0.0, "neutral")]
    previous_end = 0.0
    for span in sorted(spans, key=lambda s: s.start):
        if span.start < previous_end:
            raise MouseError("Two moods overlap. Move one of them.")
        if span.start == changes[-1][0]:
            changes.pop()
        changes += [(span.start, span.mood), (span.end, "neutral")]
        previous_end = span.end
    values = np.empty((len(times), len(_NAMES)))
    current = np.array(astuple(MOODS[changes[0][1]]), float)  # no blend at the very start
    for i, (start, name) in enumerate(changes):
        end = changes[i + 1][0] if i + 1 < len(changes) else np.inf
        goal = np.array(astuple(MOODS[name]), float)
        here = slice(*np.searchsorted(times, (start, end)))
        part = _ease((times[here] - start) / BLEND_SECONDS)[:, None]
        values[here] = current + (goal - current) * part
        current = current + (goal - current) * float(_ease(np.array((end - start) / BLEND_SECONDS)))
    return dict(zip(_NAMES, values.T))


def _ease(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)
