"""How loud the voice is over time, smoothed so that movement never jitters."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile
from scipy.ndimage import gaussian_filter1d

STEPS_PER_SECOND = 100
SILENCE_DB = -55.0
RANGE_DB = 30.0


@dataclass(frozen=True, eq=False)
class Loudness:
    levels: np.ndarray  # 0 (quiet) to 1 (loud), STEPS_PER_SECOND values a second

    @property
    def is_silent(self) -> bool:
        return not self.levels.any()

    def at(self, seconds: float) -> float:
        if len(self.levels) < 2:
            return float(self.levels.sum())
        position = min(max(seconds * STEPS_PER_SECOND - 0.5, 0.0), len(self.levels) - 1.0)
        low = min(int(position), len(self.levels) - 2)
        part = position - low
        return float(self.levels[low] * (1 - part) + self.levels[low + 1] * part)


def measure_loudness(wav: Path, smooth_seconds: float = 0.12) -> Loudness:
    with soundfile.SoundFile(wav) as sound:
        step = sound.samplerate // STEPS_PER_SECOND
        power = []
        for block in sound.blocks(blocksize=step * 6000, dtype="float32", always_2d=True):
            mono = block[:, 0]
            mono = np.pad(mono, (0, -len(mono) % step))
            power.append((mono.reshape(-1, step) ** 2).mean(axis=1))
    decibels = 10 * np.log10(np.concatenate(power) + 1e-10)
    loud = np.percentile(decibels, 95)
    if loud < SILENCE_DB:
        return Loudness(np.zeros(len(decibels), np.float32))
    levels = np.clip((decibels - loud + RANGE_DB) / RANGE_DB, 0, 1)
    return Loudness(gaussian_filter1d(levels, smooth_seconds * STEPS_PER_SECOND, mode="nearest").astype(np.float32))
