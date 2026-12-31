"""Draws the moments a screen asks for, away from the window's own thread. Only the newest wish counts."""

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from mouse.core.errors import MouseError
from mouse.core.project import Framing, RealFace
from mouse.film.film import Film, FilmRenderer
from mouse.live.slot import Slot

log = logging.getLogger(__name__)
QUALITY = 720
PROBLEM = "The picture could not be drawn. Close Mouse and open it again. If that doesn’t help, update your computer’s graphics driver."


@dataclass(frozen=True)
class _Wish:
    film: Film
    seconds: float
    face: RealFace
    framing: Framing


class Preview:
    """`pixels` is the newest picture. `shown` is called on another thread each time there is a new one."""

    def __init__(self, shown: Callable[[], None]):
        self._shown = shown
        self._slot: Slot | None = None  # of the thread that is drawing now
        self._stop: threading.Event | None = None
        self.pixels: np.ndarray | None = None
        self.seconds, self.face = 0.0, RealFace()  # what it shows
        self.problem = ""

    def ask(self, film: Film, seconds: float, face: RealFace, framing: Framing = Framing()) -> None:
        if self._stop is None:
            self._stop, self._slot = threading.Event(), Slot()
            threading.Thread(target=self._work, args=(self._stop, self._slot), name="preview", daemon=True).start()
        self._slot.put(_Wish(film, seconds, face, framing))

    def close(self) -> None:
        """Let go of the video and the graphics card. Asking again starts afresh; the last picture stays."""
        if self._stop is not None:
            self._stop.set()
            self._stop = None

    def _work(self, stop: threading.Event, slot: Slot) -> None:
        renderer: FilmRenderer | None = None
        try:
            while not stop.is_set():
                wish = slot.take(0.25)
                if wish is None:
                    continue
                if renderer is None or not renderer.fits(wish.film, wish.framing):
                    if renderer is not None:
                        renderer.close()
                    renderer = wish.film.renderer(QUALITY, wish.framing)
                renderer.use(wish.face, wish.framing)
                pixels = renderer.straight(wish.seconds)
                if stop.is_set():
                    break
                self.pixels, self.seconds, self.face, self.problem = pixels, wish.seconds, wish.face, ""
                self._shown()
        except MouseError as error:
            self.problem = str(error)
            self._shown()
        except Exception:
            log.exception("preview")
            self.problem = PROBLEM
            self._shown()
        finally:
            if renderer is not None:
                renderer.close()
