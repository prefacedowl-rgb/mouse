"""Which mouth shape shows when. Uses whole audio samples, so timing cannot drift."""

from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass

SHAPES = "ABCDEFGHX"
REST = "X"


@dataclass(frozen=True)
class MouthTimeline:
    """Each shape lasts until the next one starts, so gaps and overlaps are impossible."""

    starts: tuple[int, ...]
    shapes: str
    length: int  # in samples
    rate: int

    def __post_init__(self):
        rising = all(a < b for a, b in zip(self.starts, self.starts[1:]))
        if not self.starts or self.starts[0] != 0 or not rising or len(self.starts) != len(self.shapes):
            raise ValueError("mouth timeline must start at 0 and move forward")
        if self.starts[-1] >= self.length or set(self.shapes) - set(SHAPES):
            raise ValueError("mouth timeline has a bad shape or runs past the end")

    @classmethod
    def from_cues(cls, cues: Iterable[tuple[float, str]], length: int, rate: int) -> "MouthTimeline":
        """From (seconds, shape) pairs."""
        return cls.from_samples(((round(seconds * rate), shape) for seconds, shape in cues), length, rate)

    @classmethod
    def from_samples(cls, cues: Iterable[tuple[int, str]], length: int, rate: int) -> "MouthTimeline":
        """From (sample number, shape) pairs, in order."""
        starts, shapes = [0], [REST]
        for sample, shape in cues:
            start = max(0, sample)
            if start >= length:
                break
            if start <= starts[-1]:
                shapes[-1] = shape
            elif shape != shapes[-1]:
                starts.append(start)
                shapes.append(shape)
        return cls(tuple(starts), "".join(shapes), length, rate)

    def shape_at(self, seconds: float) -> str:
        sample = int(seconds * self.rate + 1e-6)
        if sample >= self.length or sample < 0:
            return REST
        return self.shapes[bisect_right(self.starts, sample) - 1]
