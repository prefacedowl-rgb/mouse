"""Everything needed to draw one talking object."""

from dataclasses import dataclass

import numpy as np

from mouse.animation.moods import MoodSpan
from mouse.audio.loudness import Loudness
from mouse.audio.pitch import Pitch
from mouse.lipsync.timeline import MouthTimeline


@dataclass(frozen=True)
class Part:
    kind: str  # eye, brow or lips
    side: str  # L, R, or empty
    x: float  # centre, as a fraction of the photo's width
    y: float  # centre, as a fraction of the photo's height
    size: float  # 1.0 is the design's 100% on a photo whose shorter side is 600
    turn: float = 0  # degrees
    tilt: float = 0
    lean: float = 0
    flip: bool = False
    colour: str | None = None  # None uses the face set's own colour
    shadow: float = 0.45
    blend: float = 0.08
    opacity: float = 1.0
    style: str | None = None  # the face set it comes from; None uses the project's
    # Four-corner tilt: how far each corner (top left, top right, bottom right, bottom
    # left) is moved, in halves of the part's own box. Empty means not tilted.
    corners: tuple[tuple[float, float], ...] = ()


SHAPE_RATIOS = {"fit": None, "9:16": (9, 16), "1:1": (1, 1), "16:9": (16, 9)}
QUALITIES = {"720p": 720, "1080p": 1080, "4k": 2160}  # pixels on the frame's shorter side


@dataclass(frozen=True)
class Framing:
    """Where the object sits in the video frame."""

    shape: str = "fit"
    zoom: float = 1.0  # 1 fills the frame as far as nothing is cut off
    shift_x: float = 0.0  # fractions of the frame
    shift_y: float = 0.0


@dataclass(frozen=True, eq=False)
class Project:
    rgb: np.ndarray  # the photo, with edge colours cleaned
    mask: np.ndarray  # 255 where the object is solid
    parts: tuple[Part, ...]
    mouth: MouthTimeline
    loudness: Loudness
    pitch: Pitch
    moods: tuple[MoodSpan, ...] = ()
    face_set: str = "paper"
    # Sliders, 0 (none) to 1
    blinking: float = 0.5
    brow_movement: float = 0.5
    bounce: float = 0.5
    seed: int = 1  # decides the random blinks and glances

    @property
    def seconds(self) -> float:
        return self.mouth.length / self.mouth.rate


@dataclass(frozen=True)
class RealFace:
    """How the user's own eyes, nose and mouth sit on the object. Fractions, unless it says otherwise."""

    size: float = 1.0
    eyes: float = 1.0
    mouth: float = 1.0
    nose: float = 0.8  # strength
    has_nose: bool = True
    match: float = 0.9
    softness: float = 0.5
    brightness: float = 1.0
    strength: float = 1.0  # of the movement
    middle: tuple[float, float] | None = None  # of the face, on the object; None is where there is most room
    mirror: bool = False
    later: int = 0  # milliseconds the face comes after the sound; for fine-tuning only


# The design's face, straightened to look at the viewer:
# kind, side, x, y, size, turn, flip. Distances are in design units from the centre.
_FACE = (
    ("brow", "L", -89, -55, 0.88, -6, False), ("brow", "R", 89, -55, 0.88, 6, True),
    ("eye", "L", -79, 26, 1.06, 0, False), ("eye", "R", 79, 26, 1.06, 0, False),
    ("lips", "", 0, 140, 1.12, 0, False),
)  # fmt: skip
_FACE_WIDTH, _FACE_HEIGHT = 392, 420


def default_face(mask: np.ndarray, centre: tuple[float, float] | None = None, size: float = 1.0) -> tuple[Part, ...]:
    """A face in the middle of the object, or at `centre` (fractions of the photo)."""
    height, width = mask.shape
    left, top, right, bottom = object_box(mask)
    cx, cy = centre or ((left + right) / 2 / width, (top + bottom) / 2 / height)
    scale = face_scale(mask) * size
    unit = scale * min(width, height) / 600
    return tuple(
        Part(kind, side, cx + x * unit / width, cy + y * unit / height, part_size * scale, turn, flip=flip)
        for kind, side, x, y, part_size, turn, flip in _FACE
    )


def face_scale(mask: np.ndarray) -> float:
    """The part size that counts as 100% on this object."""
    left, top, right, bottom = object_box(mask)
    unit = min((right - left) / _FACE_WIDTH, (bottom - top) / _FACE_HEIGHT) * 0.75
    return unit * 600 / min(mask.shape)


def object_box(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Left, top, right, bottom of everything that is not fully see-through."""
    rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if len(rows) == 0:
        raise ValueError("the mask is empty")
    return int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1

