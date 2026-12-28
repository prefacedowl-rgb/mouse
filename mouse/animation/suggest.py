"""Suggests where Calm or Excited could fit.

This only compares how loud and how high the voice is with the rest of the same
recording. It does not know what is said or how the speaker feels.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from mouse.animation.moods import MoodSpan
from mouse.audio.loudness import STEPS_PER_SECOND, Loudness
from mouse.audio.pitch import Pitch

AROUND = 1.5  # seconds that count together
SHORTEST = 2.0
JOIN = 1.0  # two of the same mood this close become one
EDGE = 0.8  # how far from the usual level, in standard deviations
LEAST_SPREAD = 0.045  # a voice that varies less than this gets no suggestions
_SPEECH = 0.12


def suggest_moods(loudness: Loudness, pitch: Pitch, taken: tuple[MoodSpan, ...] = ()) -> tuple[MoodSpan, ...]:
    """New Calm and Excited moods, only in places that have none in `taken`."""
    loud = np.asarray(loudness.levels, float)
    if len(loud) < SHORTEST * STEPS_PER_SECOND or loudness.is_silent:
        return ()
    high = np.pad(pitch.semitones[: len(loud)].astype(float), (0, max(0, len(loud) - len(pitch.semitones))))
    speaking = (loud > _SPEECH).astype(float)
    width = AROUND * STEPS_PER_SECOND / 2
    amount = gaussian_filter1d(speaking, width, mode="nearest")
    energy = gaussian_filter1d((loud + np.clip(high / 12, -0.5, 1) * 0.5) * speaking, width, mode="nearest") / np.maximum(amount, 1e-3)
    heard = amount > 0.35  # pauses say nothing about the mood
    if not heard.any():
        return ()
    middle, spread = float(np.median(energy[heard])), float(energy[heard].std())
    if spread < LEAST_SPREAD:
        return ()
    level = np.where(heard & (energy > middle + EDGE * spread), 1, np.where(heard & (energy < middle - EDGE * spread), -1, 0))
    for span in taken:
        level[int(span.start * STEPS_PER_SECOND) : int(np.ceil(span.end * STEPS_PER_SECOND))] = 2
    return tuple(MoodSpan(a / STEPS_PER_SECOND, b / STEPS_PER_SECOND, "excited" if kind > 0 else "calm") for a, b, kind in _runs(level))


def _runs(level: np.ndarray) -> list[tuple[int, int, int]]:
    edges = np.concatenate([[0], np.flatnonzero(np.diff(level)) + 1, [len(level)]])
    runs: list[list[int]] = []
    for a, b in zip(edges[:-1].tolist(), edges[1:].tolist()):
        kind = int(level[a])
        if kind == 0:
            continue
        if runs and runs[-1][2] == kind and a - runs[-1][1] <= JOIN * STEPS_PER_SECOND:
            runs[-1][1] = b
        else:
            runs.append([a, b, kind])
    return [(a, b, kind) for a, b, kind in runs if kind in {1, -1} and b - a >= SHORTEST * STEPS_PER_SECOND]
