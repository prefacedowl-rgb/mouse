"""Splits long recordings at quiet moments. Everything is in exact samples."""

from pathlib import Path

import numpy as np
import soundfile
from scipy.ndimage import uniform_filter1d

TARGET, SEARCH = 60.0, 10.0  # seconds: aim for this length, look this far either side
LONGEST_LAST = 75.0  # a recording this short is not worth splitting
STEPS_PER_SECOND = 100
QUIET_SECONDS = 0.2


def split_points(wav: Path) -> list[int]:
    """Where each chunk starts, plus the end of the recording."""
    with soundfile.SoundFile(wav) as sound:
        rate, total = sound.samplerate, sound.frames
        if total <= LONGEST_LAST * rate:
            return [0, total]
        step = rate // STEPS_PER_SECOND
        power = [
            (np.pad(block[:, 0], (0, -len(block) % step)).reshape(-1, step) ** 2).mean(axis=1)
            for block in sound.blocks(blocksize=step * 6000, dtype="float32", always_2d=True)
        ]
    quiet = uniform_filter1d(np.concatenate(power).astype(float), int(QUIET_SECONDS * STEPS_PER_SECOND), mode="nearest")
    points = [0]
    while total - points[-1] > LONGEST_LAST * rate:
        middle = points[-1] / step + TARGET * STEPS_PER_SECOND
        first = int(middle - SEARCH * STEPS_PER_SECOND)
        nearby = quiet[first : int(middle + SEARCH * STEPS_PER_SECOND)]
        # Of equally quiet moments, take the one closest to the target length.
        level = nearby.min() * 1.05 + 1e-10
        choices = first + np.flatnonzero(nearby <= level)
        points.append(int(choices[np.abs(choices - middle).argmin()]) * step)
    return [*points, total]


def write_chunk(wav: Path, start: int, end: int, target: Path) -> None:
    samples, rate = soundfile.read(wav, start=start, stop=end, dtype="int16")
    soundfile.write(target, samples, rate, subtype="PCM_16")
