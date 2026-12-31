"""Hears where the lips close: M, B and P.

Between two vowels the voice dips for a moment, and that is easy to hear. Whether the lips or the tongue made
the dip is harder: it only shows in how the sound changes right beside it, and differently in every voice.
So this learns from the user's own voice, from the "pa, ba, ma" and "ta, ka, na" of the Mouth Set.
"""

from dataclasses import dataclass

import numpy as np
from scipy.fft import dct
from scipy.ndimage import maximum_filter1d

from mouse.lipsync.timeline import MouthFix, MouthTimeline

RATE = 16000
_STEP = 80  # samples: 5 ms
_WINDOW = 200
_DEPTH = 7.0  # dB that the middle of the voice must fall
_SHORT, _LONG = 3, 45  # steps
_NEAR = 30  # steps in which the voice must be loud on both sides
_PIECE = 30 * RATE
_PITCHES = np.fft.rfftfreq(512, 1 / RATE)
Spans = list[tuple[float, float]]


def _bands(count: int = 17) -> np.ndarray:
    """Overlapping bands, narrow for low sounds and wide for high ones, as ears have them."""
    mel = np.linspace(2595 * np.log10(1 + 200 / 700), 2595 * np.log10(1 + 7000 / 700), count + 2)
    edges = 700 * (10 ** (mel / 2595) - 1)
    return np.array([np.clip(np.minimum((_PITCHES - a) / (b - a), (c - _PITCHES) / (c - b)), 0, None) for a, b, c in zip(edges, edges[1:], edges[2:])])


_BANDS = _bands()


def _listen(sound: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each step: how loud each band is, and how loud the middle of the voice is in dB."""
    count = len(sound) // _STEP + 1
    padded = np.pad(sound, (_WINDOW // 2, _WINDOW + _STEP))
    bands, middle, hann = [], [], np.hanning(_WINDOW)
    voice = (_PITCHES >= 350) & (_PITCHES < 3200)
    for begin in range(0, count, 4000):
        windows = np.lib.stride_tricks.sliding_window_view(padded, _WINDOW)[begin * _STEP :: _STEP][: min(4000, count - begin)]
        power = np.abs(np.fft.rfft(windows * hann, 512)) ** 2
        bands.append(np.log(power @ _BANDS.T + 1e-6))
        middle.append(10 * np.log10(power[:, voice].sum(axis=1) + 1e-7))
    return np.concatenate(bands), np.concatenate(middle)


def dips(sound: np.ndarray) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Where the voice dips between two louder moments, in steps, and what each dip sounds like."""
    if len(sound) < _WINDOW * 4:
        return [], np.zeros((0, 42))
    bands, middle = _listen(sound)
    before = maximum_filter1d(middle, _NEAR + 1, origin=_NEAR // 2, mode="nearest")
    after = maximum_filter1d(middle, _NEAR + 1, origin=-(_NEAR // 2), mode="nearest")
    loud = np.percentile(middle, 95) - 28
    low = (middle < np.minimum(before, after) - _DEPTH) & (np.minimum(before, after) > max(loud, -40))
    edges = np.flatnonzero(np.diff(np.concatenate([[0], low.astype(int), [0]]))).reshape(-1, 2)
    found = [(int(i), int(j)) for i, j in edges if _SHORT <= j - i <= _LONG]
    return found, np.array([_describe(bands, i, j) for i, j in found]) if found else np.zeros((0, 42))


def _describe(bands: np.ndarray, i: int, j: int) -> np.ndarray:
    last = len(bands) - 1

    def usual(a: int, b: int) -> np.ndarray:
        a = min(max(a, 0), last)
        return bands[a : max(a + 1, b)].mean(axis=0)

    vowel = usual(j + 8, j + 14)
    beside = ((usual(j - 2, j + 1), 1.0), (usual(j + 1, j + 4), 1.0), (usual(i - 3, i), 0.7), (usual(i + 2, max(i + 3, j - 3)), 0.5))
    return np.concatenate([*(dct(part - vowel, norm="ortho")[:9] * share for part, share in beside), dct(vowel, norm="ortho")[1:7] * 0.4])


@dataclass(frozen=True, eq=False)
class LipEar:
    middle: np.ndarray
    spread: np.ndarray
    weights: np.ndarray

    @classmethod
    def learn(cls, lips: np.ndarray, tongue: np.ndarray) -> "LipEar | None":
        """From somebody saying "pa, ba, ma" and "ta, ka, na". None if too little can be heard."""
        ours, others = dips(lips)[1], dips(tongue)[1]
        if min(len(ours), len(others)) < 4:
            return None
        data = np.vstack([ours, others])
        middle, spread = data.mean(axis=0), data.std(axis=0) + 0.3
        data = (data - middle) / spread
        share = np.concatenate([np.full(len(ours), 0.5 / len(ours)), np.full(len(others), 0.5 / len(others))])
        side = np.concatenate([np.ones(len(ours)), -np.ones(len(others))])
        weights = np.linalg.solve(data.T @ (data * share[:, None]) + 0.1 * np.eye(data.shape[1]), data.T @ (share * side))
        return cls(middle, spread, weights)

    def closures(self, sound: np.ndarray) -> Spans:
        """Where the lips are together, in seconds. `sound` has 16000 samples a second."""
        spans: Spans = []
        for begin in range(0, len(sound), _PIECE):
            start = max(0, begin - RATE)
            found, data = dips(sound[start : begin + _PIECE + RATE])
            if not found:
                continue
            data = (data - self.middle) / self.spread
            score = _together(data @ self.weights, data, np.array([j for _, j in found]))
            for (i, j), sure in zip(found, score):
                first, last = start + i * _STEP, start + j * _STEP
                if sure > 0 and begin <= last < begin + _PIECE:
                    spans.append((first / RATE, last / RATE))
        return spans


def _together(score: np.ndarray, data: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """In "pa pa pa" the same sound comes again and again. Dips that sound alike and are close together decide together."""
    apart = ((data[:, None] - data[None]) ** 2).mean(axis=2)
    weight = np.exp(-apart / 0.6) * (np.abs(ends[:, None] - ends[None]) < 0.9 * RATE / _STEP)
    return (weight @ score) / weight.sum(axis=1)


def with_closures(timeline: MouthTimeline, spans: Spans) -> MouthTimeline:
    """The same shapes, with the lips together where that was heard."""
    fixes, last = [], 0
    for begin, end in spans:
        first, stop = max(last, round(begin * timeline.rate)), min(timeline.length, round(end * timeline.rate))
        if first < stop:
            fixes.append(MouthFix(first, stop, "A"))
            last = stop
    return timeline.corrected(fixes)
