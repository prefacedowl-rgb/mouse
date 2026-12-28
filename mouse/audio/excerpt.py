"""A short piece of the recording that has speech in it, for “Test the voice”."""

import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile

from mouse.audio.convert import RATE, STEADY_CLOCK
from mouse.audio.loudness import STEPS_PER_SECOND, Loudness, measure_loudness
from mouse.core.errors import Cancelled, MouseError
from mouse.core.paths import program
from mouse.core.process import ErrorReader, start, stop

SECONDS = 3.0
_LOUD, _HOLD, _LEAD = 0.3, 0.12, 0.15  # speech is this loud, for this long; begin a little before it


@dataclass(frozen=True, eq=False)
class Excerpt:
    start: float  # seconds into the recording
    seconds: float
    loudness: Loudness  # measured against the whole recording, as in the finished video
    samples: np.ndarray  # the original sound, 16-bit, one column for each channel
    rate: int


def find_speech(loudness: Loudness, seconds: float = SECONDS) -> float:
    """Where the first piece with speech begins, in whole hundredths of a second."""
    levels = loudness.levels
    hold = round(_HOLD * STEPS_PER_SECOND)
    if len(levels) <= hold:
        return 0.0
    sums = np.cumsum(np.concatenate([[0.0], levels]))
    loud = np.flatnonzero((sums[hold:] - sums[:-hold]) / hold > _LOUD)
    first = int(loud[0]) if len(loud) else 0
    if first < (seconds - 1) * STEPS_PER_SECOND:
        return 0.0  # the very beginning already has at least a second of it
    latest = max(0, len(levels) - round(seconds * STEPS_PER_SECOND))
    return min(max(0, first - round(_LEAD * STEPS_PER_SECOND)), latest) / STEPS_PER_SECOND


def cut_excerpt(source: Path, wav: Path, piece: Path, rate: int = 48000, channels: int = 2, cancel: threading.Event | None = None) -> Excerpt:
    """`wav` is the 16 kHz version of `source`. The same moment of it is written to `piece`."""
    loudness = measure_loudness(wav)
    begin = find_speech(loudness)
    with soundfile.SoundFile(wav) as sound:
        sound.seek(round(begin * RATE))
        analysis = sound.read(round(SECONDS * RATE), dtype="int16")
    soundfile.write(piece, analysis, RATE, subtype="PCM_16")
    seconds = len(analysis) / RATE
    first = round(begin * STEPS_PER_SECOND)
    levels = loudness.levels[first : first + int(np.ceil(seconds * STEPS_PER_SECOND))]
    return Excerpt(begin, seconds, Loudness(levels), _decode(source, begin, seconds, rate, channels, cancel), rate)


def _decode(source: Path, begin: float, seconds: float, rate: int, channels: int, cancel: threading.Event | None) -> np.ndarray:
    process = start(
        [program("ffmpeg"), "-nostdin", "-v", "error", "-i", source.absolute(), "-map", "0:a:0",
         "-af", f"{STEADY_CLOCK},atrim=start={begin}:duration={seconds},asetpts=PTS-STARTPTS", "-t", seconds,
         "-ar", rate, "-ac", channels, "-f", "s16le", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )  # fmt: skip
    errors, pieces = ErrorReader(process), []
    try:
        while data := process.stdout.read(1 << 16):
            if cancel is not None and cancel.is_set():
                raise Cancelled
            pieces.append(data)
        process.wait()
    finally:
        stop(process)
    if process.returncode != 0:
        raise MouseError("This recording could not be played. Choose it again, or try another one.") from RuntimeError(errors.text())
    samples = np.frombuffer(b"".join(pieces), "<i2")
    samples = samples[: len(samples) // channels * channels].reshape(-1, channels)
    wanted = round(seconds * rate)
    return np.pad(samples[:wanted], ((0, max(0, wanted - len(samples))), (0, 0)))
