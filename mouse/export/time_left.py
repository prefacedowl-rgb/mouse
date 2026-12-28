"""Works out how long an export still needs, from how fast it is going now."""

from collections import deque

WINDOW, SOONEST = 20.0, 2.0  # seconds of work that are looked at, and that are needed before guessing


class TimeLeft:
    """Paused time doesn't count. All times are from the same clock, in seconds."""

    def __init__(self):
        self._notes: deque[tuple[float, int]] = deque()  # working time, and frames done by then
        self._worked, self._last, self._total = 0.0, None, 0

    def skip(self) -> None:
        """The time since the last note was a pause."""
        self._last = None

    def note(self, now: float, done: int, total: int) -> None:
        self._total = total
        if self._last is not None:
            self._worked += now - self._last
        self._last = now
        if self._notes and done < self._notes[-1][1]:
            self._notes.clear()  # another encoder started from the beginning
        self._notes.append((self._worked, done))
        while self._worked - self._notes[0][0] > WINDOW:
            self._notes.popleft()

    def seconds(self) -> float | None:
        """None until there is enough to go on."""
        if not self._notes:
            return None
        (first, before), (last, done) = self._notes[0], self._notes[-1]
        if last - first < SOONEST or done <= before:
            return None
        return (self._total - done) * (last - first) / (done - before)


def in_words(seconds: float) -> str:
    if seconds < 10:
        return "a few seconds"
    if seconds < 55:
        return f"about {5 * round(seconds / 5)} seconds"
    minutes = max(1, round(seconds / 60))
    if minutes < 60:
        return f"about {minutes} minute{'s' if minutes > 1 else ''}"
    hours, rest = divmod(5 * round(minutes / 5), 60)
    return f"about {hours} h {rest} min" if rest else f"about {hours} hour{'s' if hours > 1 else ''}"
