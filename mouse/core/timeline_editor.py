"""Changing the moods, the corrected mouths and the movement sliders, with undo."""

from bisect import bisect_right
from dataclasses import dataclass, replace

from mouse.animation.moods import MoodSpan
from mouse.core.history import History
from mouse.lipsync.timeline import MouthFix, MouthTimeline

NEW_MOOD = 4.0  # seconds
SHORTEST = 0.3  # as long as the change from one mood to the next
SLIDERS = ("blinking", "brow_movement", "ear_wiggle", "bounce")


@dataclass(frozen=True)
class Expressions:
    moods: tuple[MoodSpan, ...] = ()  # in order, and never overlapping
    fixes: tuple[MouthFix, ...] = ()
    blinking: float = 0.5
    brow_movement: float = 0.5
    ear_wiggle: float = 0.5
    bounce: float = 0.5


class TimelineEditor:
    """begin(), any number of changes, then end() is one step to undo. The other methods are one step each."""

    def __init__(self, seconds: float, now: Expressions = Expressions()):
        self.seconds = seconds
        inside = tuple(replace(m, end=min(m.end, seconds)) for m in now.moods if m.start < seconds)
        self.now = replace(now, moods=inside)
        self.selected: int | None = None  # a mood
        self.history = History()
        self._start: tuple[Expressions, int | None] | None = None

    @property
    def moods(self) -> tuple[MoodSpan, ...]:
        return self.now.moods

    @property
    def mood(self) -> MoodSpan | None:
        return None if self.selected is None else self.now.moods[self.selected]

    def select(self, index: int | None) -> None:
        self.selected = index

    def mood_at(self, seconds: float) -> int | None:
        index = bisect_right([m.start for m in self.moods], seconds) - 1
        return index if index >= 0 and seconds < self.moods[index].end else None

    # Undo

    @property
    def is_busy(self) -> bool:
        return self._start is not None

    def begin(self) -> None:
        self.end()
        self._start = self.now, self.selected

    def end(self) -> bool:
        """Returns whether anything changed."""
        if self._start is None:
            return False
        before, self._start = self._start, None
        after = self.now, self.selected
        if before[0] == after[0]:
            return False
        self.history.add(lambda: self._go_to(before), lambda: self._go_to(after))
        return True

    def _go_to(self, state: tuple[Expressions, int | None]) -> None:
        self.now, self.selected = state

    def undo(self) -> None:
        self.end()
        self.history.undo()

    def redo(self) -> None:
        self.end()
        self.history.redo()

    def _step(self, now: Expressions, selected: int | None) -> None:
        self.begin()
        self.now, self.selected = now, selected
        self.end()

    # Moods

    def add(self, mood: str, at: float) -> None:
        """Put a mood at a moment. On top of another mood, it takes its place."""
        moods = list(self.moods)
        index = self.mood_at(at)
        if index is not None:
            moods[index] = replace(moods[index], mood=mood)
        else:
            index = bisect_right([m.start for m in moods], at)
            low = moods[index - 1].end if index else 0.0
            high = moods[index].start if index < len(moods) else self.seconds
            length = min(NEW_MOOD, high - low)
            start = min(max(at, low), high - length)
            if start < low or length <= 0:
                return
            moods.insert(index, MoodSpan(start, min(start + length, high), mood))
        self._step(replace(self.now, moods=tuple(moods)), index)

    def add_all(self, spans: tuple[MoodSpan, ...]) -> None:
        self._step(replace(self.now, moods=tuple(sorted(self.moods + spans, key=lambda m: m.start))), None)

    def change_mood(self, mood: str) -> None:
        self._replace(replace(self.mood, mood=mood))

    def delete(self) -> None:
        if self.selected is not None:
            moods = self.moods[: self.selected] + self.moods[self.selected + 1 :]
            self._step(replace(self.now, moods=moods), None)

    def clear_moods(self) -> None:
        self._step(replace(self.now, moods=()), None)

    def _replace(self, span: MoodSpan) -> None:
        moods = list(self.moods)
        moods[self.selected] = span
        self._step(replace(self.now, moods=tuple(moods)), self.selected)

    def move(self, by: float, snap: float = 0, to: tuple[float, ...] = ()) -> None:
        """During a gesture: move the selected mood. It jumps over others into any gap where it fits."""
        moods, index = self._others()
        span = self._start[0].moods[index]
        length = span.end - span.start
        start = span.start + by
        if snap:
            pulls = [t - e for e in (start, start + length) for t in (*to, *self._edges(moods)) if abs(t - e) <= snap]
            start += min(pulls, key=abs, default=0.0)
        best, end = None, 0.0
        for low, high in self._gaps(moods):
            if high - low >= length - 1e-9:
                place = max(low, min(start, high - length))
                if best is None or abs(place - start) < abs(best - start):
                    best, end = place, min(place + length, high)
        self._put(moods, MoodSpan(best, end, span.mood))

    def resize(self, end: bool, by: float, snap: float = 0, to: tuple[float, ...] = ()) -> None:
        """During a gesture: drag one end of the selected mood, as far as the next mood."""
        moods, index = self._others()
        span = self._start[0].moods[index]
        low = moods[index - 1].end if index else 0.0
        high = moods[index].start if index < len(moods) else self.seconds
        place = (span.end if end else span.start) + by
        near = min((t for t in (*to, low, high) if abs(t - place) <= snap), key=lambda t: abs(t - place), default=None)
        place = place if near is None else near
        shortest = min(SHORTEST, span.end - span.start)
        if end:
            span = replace(span, end=min(high, max(place, span.start + shortest)))
        else:
            span = replace(span, start=max(low, min(place, span.end - shortest)))
        self._put(moods, span)

    def _others(self) -> tuple[list[MoodSpan], int]:
        """The moods from before the gesture without the selected one, and where that was."""
        start, index = self._start
        return [m for i, m in enumerate(start.moods) if i != index], index

    def _put(self, moods: list[MoodSpan], span: MoodSpan) -> None:
        index = bisect_right([m.start for m in moods], span.start)
        self.now = replace(self.now, moods=(*moods[:index], span, *moods[index:]))
        self.selected = index

    def _gaps(self, moods: list[MoodSpan]) -> list[tuple[float, float]]:
        return list(zip([0.0, *(m.end for m in moods)], [*(m.start for m in moods), self.seconds]))

    def _edges(self, moods: list[MoodSpan]) -> list[float]:
        return [0.0, self.seconds, *(t for m in moods for t in (m.start, m.end))]

    # Mouths

    def fix_mouth(self, start: int, end: int, shape: str | None, automatic: MouthTimeline) -> None:
        """Show `shape` between two samples. None goes back to what was found automatically."""
        kept = []
        for fix in self.now.fixes:
            if fix.end <= start or fix.start >= end:
                kept.append(fix)
                continue
            if fix.start < start:
                kept.append(replace(fix, end=start))
            if fix.end > end:
                kept.append(replace(fix, start=end))
        if shape is not None and automatic.block_at(start)[1:] != (end, shape):
            kept.append(MouthFix(start, end, shape))
        self._step(replace(self.now, fixes=tuple(sorted(kept, key=lambda f: f.start))), self.selected)

    def is_fixed(self, start: int, end: int) -> bool:
        index = bisect_right([f.start for f in self.now.fixes], end - 1) - 1
        return index >= 0 and self.now.fixes[index].end > start

    # Sliders

    def set_slider(self, name: str, value: float) -> None:
        """During a gesture."""
        self.now = replace(self.now, **{name: value})
