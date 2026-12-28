"""Which mouth shape shows when. Uses whole audio samples, so timing cannot drift."""

from bisect import bisect_right
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

SHAPES = "ABCDEFGHX"
REST = "X"


@dataclass(frozen=True)
class MouthFix:
    """A mouth shape chosen by the user. In whole samples, from `start` up to `end`."""

    start: int
    end: int
    shape: str

    def __post_init__(self):
        if not 0 <= self.start < self.end or self.shape not in SHAPES or len(self.shape) != 1:
            raise ValueError("bad mouth correction")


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

    def block_at(self, sample: int) -> tuple[int, int, str]:
        """The shape showing at a sample, with where it starts and ends."""
        index = max(0, bisect_right(self.starts, min(max(sample, 0), self.length - 1)) - 1)
        return self.starts[index], self.starts[index + 1] if index + 1 < len(self.starts) else self.length, self.shapes[index]

    def corrected(self, fixes: Sequence[MouthFix], offset: int = 0) -> "MouthTimeline":
        """With the user's corrections, which must be in order and not overlap. This timeline begins `offset` samples into them."""
        fixes = [(max(0, f.start - offset), min(self.length, f.end - offset), f.shape) for f in fixes]
        fixes = [f for f in fixes if f[0] < f[1]]
        if not fixes:
            return self
        cues = {start: shape for start, shape in zip(self.starts, self.shapes)}
        for start, end, shape in fixes:
            if end < self.length:
                cues[end] = self.block_at(end)[2]
        for start, end, shape in fixes:  # after the ends, because one may begin where another stops
            cues[start] = shape
        begins = [f[0] for f in fixes]

        def is_covered(sample: int) -> bool:
            index = bisect_right(begins, sample) - 1
            return index >= 0 and begins[index] < sample < fixes[index][1]

        ordered = [(sample, cues[sample]) for sample in sorted(cues) if not is_covered(sample)]
        return MouthTimeline.from_samples(ordered, self.length, self.rate)

    def shape_at(self, seconds: float) -> str:
        sample = int(seconds * self.rate + 1e-6)
        if sample >= self.length or sample < 0:
            return REST
        return self.shapes[bisect_right(self.starts, sample) - 1]
