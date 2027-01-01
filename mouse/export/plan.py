"""Decides how a video is encoded so that it looks good and still fits in the largest size allowed.

It encodes short sections from all over the project, and the busiest one. From them it knows how big the whole video
will be and how long it will take. If it would be too big, it tries the next smaller step of quality.
"""

import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from mouse.core.errors import MouseError
from mouse.export.formats import FORMATS, LEVELS, LOWEST_GOOD, STEPS, VideoFormat, aims_for_rate, rate_of, working_encoders

GB = 1_000_000_000
HOUR = 3600
USUAL_LIMIT = 10 * GB  # for each hour
MARGIN = 0.90  # the part of the limit that is used on purpose
CEILING = 20_000_000  # bits a second for everything in the file, unless the user allows a bigger file
SECTIONS = 7
GROUP = 60  # pictures in a section: exactly from one whole picture to the next


def usual_limit(seconds: float) -> int:
    """10 GB, or for videos longer than an hour 10 GB for each hour."""
    return int(USUAL_LIMIT * max(1.0, seconds / HOUR))


class CannotMeasure(MouseError):
    """This encoder couldn't make the short sections."""


@dataclass(frozen=True)
class Plan:
    kind: str
    encoder: str
    step: int  # of the encoder's ladder
    wanted: int  # the step of the level that was chosen
    caps: tuple[int | None, ...]  # most bits a second: of the colours, and of the transparency or the mask
    size: int  # expected, in bytes, for all files together
    seconds: float  # how long making it will take
    limit: int | None
    sensible: int | None = None  # the smallest limit that still looks good, if that is known

    @property
    def is_lower(self) -> bool:
        return self.step > self.wanted

    @property
    def is_poor(self) -> bool:
        return self.step > LOWEST_GOOD


@dataclass(frozen=True)
class Measured:
    rate: float  # bits a second of picture, on average
    busy: float  # in the busiest section
    share: float  # how much of it is transparency or mask
    speed: float  # pictures a second

    @property
    def need(self) -> float:
        """A careful guess of what the whole video takes."""
        return max(1.1 * self.rate, (self.rate + self.busy) / 2)


def picture_budget(limit: int, seconds: float, sound: int) -> float:
    """Bits a second that are left for all pictures together."""
    budget = limit * 8 * MARGIN / seconds
    if limit <= usual_limit(seconds):
        budget = min(budget, CEILING)
    return max(budget - sound, 50_000)


def split(budget: float, share: float, kind: VideoFormat) -> tuple[int | None, ...]:
    """Most bits a second for each stream. What transparency needed in the tests, and a third more, is kept for it."""
    if not kind.transparent or kind.key == "hevc":
        return (int(budget),)
    other = budget * min(0.5, max(0.1, share * 1.33))
    return int(budget - other), int(other)


def plan_export(renderer, kind_key: str, level: str = "balanced", limit: int | None = None, key_colour: str = "green", graphics_card: bool = True,
                cancel: threading.Event | None = None, encoder: str | None = None, lowest: int = 0,
                progress: Callable[[float], None] = lambda part: None) -> Plan:  # fmt: skip
    """`limit` is in bytes, and the usual one if left out. `lowest` starts further down the ladder, after an export became too big."""
    from mouse.export.exporter import FPS, frame_count

    kind = FORMATS[kind_key]
    if encoder is None:
        encoders = working_encoders(kind, graphics_card)
        for encoder in encoders:
            try:
                return plan_export(renderer, kind_key, level, limit, key_colour, graphics_card, cancel, encoder, lowest, progress)
            except CannotMeasure:
                if encoder == encoders[-1]:
                    raise
    total = frame_count(renderer)
    seconds = total / FPS

    def whole_time(measured: Measured, size: float) -> float:
        return total / measured.speed + (size / 400e6 if kind.finish else 0) + 1

    if kind.is_huge:
        found = _measure(renderer, kind, encoder, 0, key_colour, total, cancel, progress)
        size = int((found.rate + kind.sound_rate) * seconds / 8)
        return Plan(kind_key, encoder, 0, 0, (None,), size, whole_time(found, size), None)
    limit = limit or usual_limit(seconds)
    budget = picture_budget(limit, seconds, kind.sound_rate)
    wanted = step = min(STEPS - 1, max(LEVELS[level], lowest))
    sensible = None
    while True:
        if aims_for_rate(encoder):
            while step < STEPS - 1 and rate_of(encoder, step, renderer.width, renderer.height, FPS) * len(kind.parts) > budget:
                step += 1
        found = _measure(renderer, kind, encoder, step, key_colour, total, cancel, progress)
        if step == LOWEST_GOOD:
            sensible = int((found.need + kind.sound_rate) * seconds / 8 / MARGIN)
        if found.need <= budget or step == STEPS - 1:
            break
        step += 1
    if step > LOWEST_GOOD and sensible is None:
        rate = rate_of(encoder, LOWEST_GOOD, renderer.width, renderer.height, FPS) * len(kind.parts) if aims_for_rate(encoder) else found.need
        sensible = int((rate + kind.sound_rate) * seconds / 8 / MARGIN)
    # Encoders that obey a cap can't go over the budget, whatever comes.
    size = int((min(found.rate, budget) + kind.sound_rate) * seconds / 8)
    return Plan(kind_key, encoder, step, LEVELS[level], split(budget, found.share, kind), size, whole_time(found, size), limit, sensible)


def _sections(renderer, total: int, group: int) -> tuple[list[int], int]:
    """Which pictures to encode, and how many groups of them are there for the average. The busiest comes after those."""
    if total <= (SECTIONS + 1) * group:
        return list(range(total)), 0
    spread = [int((i + 0.5) * total / SECTIONS - group / 2) for i in range(SECTIONS)]
    busiest = getattr(renderer, "busiest_moment", lambda: None)()
    if busiest is not None:
        spread.append(max(0, min(total - group, int(busiest * 30))))
    return [n for begin in spread for n in range(begin, begin + group)], SECTIONS


def _measure(renderer, kind: VideoFormat, encoder: str, step: int, key_colour: str, total: int, cancel, progress) -> Measured:
    from mouse.export import exporter

    group = 4 if kind.is_huge else GROUP
    frames, spread = _sections(renderer, total, group)
    times = [time.perf_counter()]

    def note(done: int, count: int) -> None:
        times.append(time.perf_counter())
        progress(done / count)

    with tempfile.TemporaryDirectory(prefix="mouse-") as folder:
        samples = [Path(folder) / f"sample{part}{kind.suffix}" for part in kind.parts]
        try:
            exporter.encode(renderer, None, samples, kind, encoder, key_colour, frames, note, cancel or threading.Event(), threading.Event(), step)
        except exporter.EncoderFailed as error:
            if exporter._is_full(Path(folder)):
                raise exporter.DiskFull("The disk is full. Free some space, then try again.") from error
            raise CannotMeasure("The size could not be worked out.") from error
        ended = time.perf_counter()
        packets = [exporter.packet_sizes(sample) for sample in samples]
        if kind.key == "webm":  # transparency is in the file, but not counted in the packets
            beside = max(0, samples[0].stat().st_size - sum(packets[0]))
        else:
            beside = sum(sum(sizes) for sizes in packets[1:])
    colours, whole = packets[0], sum(packets[0]) + beside
    if not whole or not colours:
        raise CannotMeasure("The size could not be worked out.")
    both = whole / sum(colours)  # everything, for each byte of colour
    groups = [sum(colours[i : i + group]) * both * 8 * exporter.FPS / group for i in range(0, len(colours) - group + 1, group)]
    if spread:
        rate, busy = sum(groups[:spread]) / spread, max(groups)
    else:
        rate = whole * 8 * exporter.FPS / len(frames)
        busy = max(groups, default=rate)
    # The first pictures of a section can need a jump in the user's video, and the encoder swallows some at the start.
    if spread:
        parts = [times[begin + group] - times[begin + group // 4] for begin in range(group, len(frames) - group + 1, group)]
        pace = sum(parts) / (len(parts) * (group - group // 4))
    else:
        pace = (ended - times[0]) / len(frames)
    return Measured(rate, busy, beside / whole, 1 / max(pace, 1e-4))
