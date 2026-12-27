"""Head bounce: the object and its face move together, driven by the voice."""

import math
from dataclasses import dataclass

from mouse.audio.loudness import Loudness

LIFT = 0.07  # highest rise at full slider, as a fraction of the object's height
SWAY = 2.5  # largest turn at full slider, in degrees
SWAY_SECONDS = 1.7


@dataclass(frozen=True)
class Pose:
    lift: float = 0  # fraction of the object's height
    turn: float = 0  # degrees, around the middle of the object's base


def pose_at(loudness: Loudness, slider: float, seconds: float) -> Pose:
    level = loudness.at(seconds) * slider
    return Pose(LIFT * level, SWAY * level * math.sin(2 * math.pi * seconds / SWAY_SECONDS))


def extreme_poses(slider: float) -> list[Pose]:
    """Every pose lies between these."""
    return [Pose(LIFT * slider * up, SWAY * slider * side) for up in (0, 1) for side in (-1, 0, 1)]
