"""The whole talking object with a real face: everything needed to draw any moment of it, for the preview and for a video."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cached_property

import cv2
import numpy as np
import skia

from mouse.core.project import Framing, RealFace
from mouse.film.actor import Actor
from mouse.film.head import STEPS, HeadTrack
from mouse.render.live import LookSettings, onto, reach, with_room
from mouse.render.renderer import MARGIN, frame_matrix, frame_size
from mouse.render.solid import Solid, make_renderer
from mouse.tracking.steady import LIMIT, SOLID_LIMIT

UNITS = 1000  # sizes are whole-ish numbers: this many for half the object's longer side


def look_of(face: RealFace) -> LookSettings:
    return LookSettings(face.size, face.softness, face.match, face.eyes, face.mouth, face.nose if face.has_nose else 0.0,
                        brightness=face.brightness, strength=face.strength, middle=face.middle)  # fmt: skip


@dataclass(frozen=True, eq=False)
class Film:
    rgb: np.ndarray
    mask: np.ndarray
    face: RealFace
    head: HeadTrack
    make_actor: Callable[[], Actor]
    length: tuple[int, int]  # samples, and samples a second
    solid: Solid | None = None  # a 3D object instead of a photo

    @property
    def limit(self) -> float:
        return LIMIT if self.solid is None else SOLID_LIMIT

    @cached_property
    def area(self) -> skia.Rect:
        """Everything the object touches while it moves, with a little clear space around it."""
        holds = self.head.holds(self.face.strength, self.limit)
        left, top, right, bottom = (side * UNITS for side in (reach(self.mask, holds) if self.solid is None else self.solid.reach(holds)))
        edge = MARGIN * max(right - left, bottom - top)
        return skia.Rect.MakeLTRB(left - edge, top - edge, right + edge, bottom + edge)

    def spot(self, x: float, y: float, seconds: float = 0.0) -> tuple[float, float]:
        """The place on the object, in fractions, that is at (x, y) in the "fit" picture. Places beside the object move onto it."""
        if self.solid is not None:
            area = self.area
            hold = self.head.hold(seconds - self.face.later / 1000, self.face.strength, self.limit)
            return self.solid.spot(hold, (area.left() + x * area.width()) / UNITS, -(area.top() + y * area.height()) / UNITS)
        mask = with_room(self.mask, cv2.BORDER_CONSTANT, self.mask)
        half = np.array(mask.shape[::-1]) / max(mask.shape)
        area = self.area
        units = np.array([area.left() + x * area.width(), area.top() + y * area.height()]) / UNITS
        return onto(mask, units / half / 2 + 0.5)

    def with_face(self, face: RealFace) -> "Film":
        """The same film with another look. Not for another strength or mirroring, which need another amount of room."""
        made = replace(self, face=face)
        made.__dict__["area"] = self.area
        return made

    def renderer(self, quality: int = 1080, framing: Framing = Framing()) -> "FilmRenderer":
        return FilmRenderer(self, quality, framing)


class FilmRenderer:
    """Use it from one thread, and `close` it there."""

    def __init__(self, film: Film, quality: int, framing: Framing = Framing()):
        self.film, self.length, self._shape = film, film.length, framing.shape
        self.width, self.height = frame_size(film.area, framing.shape, quality)
        self._actor = film.make_actor()
        self._live = make_renderer(film.rgb, film.mask, film.solid, self.width, self.height, max(2048, min(4096, max(self.width, self.height))))
        self._moment: tuple | None = None
        self._shown_with: LookSettings | None = None
        self.last: np.ndarray | None = None  # the picture made last
        self.use(film.face, framing)

    def use(self, face: RealFace, framing: Framing | None = None) -> None:
        """Change the look without starting again. The size of the picture stays."""
        self.face, self.look = face, look_of(face)
        if framing is not None:
            matrix, scale = frame_matrix(self.film.area, self.width, self.height, framing)
            middle = matrix.mapXY(0, 0)
            self._view = scale * UNITS, middle.x(), middle.y()

    def fits(self, film: Film, framing: Framing) -> bool:
        """Whether this film can be drawn with `use`, without starting again."""
        mine = self.film
        return mine.mask is film.mask and mine.head is film.head and mine.make_actor is film.make_actor and framing.shape == self._shape

    def busiest_moment(self) -> float:
        """Where the head moves most, in seconds: the hardest part for a video encoder."""
        moved, window = np.abs(np.diff(self.film.head.moved, axis=0)).sum(axis=1), 2 * STEPS
        if len(moved) <= window:
            return 0.0
        sums = np.cumsum(np.insert(moved, 0, 0.0))
        return float((sums[window:] - sums[:-window]).argmax() / STEPS)

    def draw(self, seconds: float) -> None:
        when = seconds - self.face.later / 1000
        new = self._actor.at(when)
        if new is not None and new[1] is not None:
            self._moment = new
        if self._moment is not None and (new is not None and new[1] is not None or self._shown_with != self.look):
            self._live.show_face(*self._moment, self.look)
            self._shown_with = self.look
        self._live.fade_face(self.film.head.presence(when) if self._moment is not None else 0.0)
        self._live.render(self.film.head.hold(when, self.look.strength, self.film.limit), self.look, view=self._view)

    def premultiplied(self, seconds: float) -> np.ndarray:
        self.draw(seconds)
        return self._live.read()

    def read_straight(self) -> np.ndarray:
        """The picture drawn last, with ordinary transparency."""
        self.last = self._live.read_straight()
        return self.last

    def straight(self, seconds: float) -> np.ndarray:
        self.draw(seconds)
        return self.read_straight()

    def on_colour(self, seconds: float, rgb: tuple[int, int, int]) -> np.ndarray:
        self.draw(seconds)
        self.last = self._live.read_on(rgb)
        return self.last

    def close(self) -> None:
        self._actor.close()
        self._live.release()
