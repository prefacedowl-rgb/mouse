"""Everything the app needs to know about a recording, found in the background."""

import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mouse.audio.convert import RATE, convert_for_analysis
from mouse.audio.loudness import STEPS_PER_SECOND, measure_loudness


@dataclass(frozen=True, eq=False)
class Voice:
    wav: Path  # 16 kHz mono, for analysis
    seconds: float
    is_silent: bool
    bars: np.ndarray  # heights for drawing the sound, 0 to 1


def read_voice(source: Path, wav: Path, cancel: threading.Event | None = None, bars: int = 600) -> Voice:
    length = convert_for_analysis(source, wav, cancel)
    loudness = measure_loudness(wav, smooth_seconds=0.01)
    return Voice(wav, length / RATE, loudness.is_silent, _bars(loudness.levels, min(bars, max(1, length * STEPS_PER_SECOND // RATE))))


def _bars(levels: np.ndarray, count: int) -> np.ndarray:
    edges = np.linspace(0, len(levels), count + 1).astype(int)
    return np.maximum.reduceat(levels, edges[:-1])
