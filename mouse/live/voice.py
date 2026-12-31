"""The face from the microphone alone, while the user speaks. Nothing is saved.

Every few hundredths of a second, the newest bit of sound is compared with the sounds the user made for the
Mouth Set. It can only follow what has already been heard, so a camera, which sees the lips move before the
sound comes, always looks better.
"""

import math
import threading
from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.fft import dct

from mouse.film.mouth import Speaker
from mouse.film.mouth_set import MouthSet
from mouse.render.live import LookSettings
from mouse.tracking.face import Face
from mouse.tracking.steady import Hold

WINDOW = 0.025  # seconds of sound looked at together
_LETTERS = "ABCDEFGH"
_LEAST = {"A": 1.0, "G": 1.0, "B": 0.7, "F": 0.75, "E": 0.6}
_QUIET = -65.0  # dB: never taken for speech
_OPEN, _SHUT = 0.025, 0.035  # seconds the mouth takes to follow
_HOURS = 14 * 3600.0


def _bands(rate: int, size: int, count: int = 20) -> np.ndarray:
    """Overlapping bands, narrow for low sounds and wide for high ones, as ears have them."""
    pitches = np.fft.rfftfreq(size, 1 / rate)
    mel = np.linspace(2595 * np.log10(1 + 120 / 700), 2595 * np.log10(1 + min(7000, rate * 0.45) / 700), count + 2)
    edges = 700 * (10 ** (mel / 2595) - 1)
    bands = np.array([np.clip(np.minimum((pitches - a) / (b - a), (c - pitches) / (c - b)), 0, None) for a, b, c in zip(edges, edges[1:], edges[2:])])
    return bands / np.maximum(bands.sum(axis=1, keepdims=True), 1e-9)


class _Listening:
    """Loudness in dB, and the colour of the sound (MFCC), for windows of one sample rate."""

    def __init__(self, rate: int):
        self.count = int(WINDOW * rate)
        self._size = 2 ** math.ceil(math.log2(self.count * 1.5))
        self._shape = np.hanning(self.count)
        self._shape /= self._shape.sum()
        self._bands = _bands(rate, self._size)

    def __call__(self, windows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        windows = windows - windows.mean(axis=-1, keepdims=True)
        power = np.abs(np.fft.rfft(windows * self._shape, self._size)) ** 2 @ self._bands.T
        loud = 10 * np.log10((windows**2).mean(axis=-1) + 1e-9)
        # A floor just below the sound itself, so that a faint hiss in the room doesn't colour it.
        floor = power.max(axis=-1, keepdims=True) * 1e-5 + 1e-12
        return loud, dct(np.log(power + floor), norm="ortho", axis=-1)[..., 1:14]


@dataclass(frozen=True, eq=False)
class SoundEar:
    """Tells the user's own sounds apart: which letter a window sounds like."""

    middles: np.ndarray  # one row for each letter
    weigh: np.ndarray
    letters: str
    loud: float  # dB of the user's ordinary voice

    @classmethod
    def learn(cls, sounds: dict[str, np.ndarray], rate: int = 16000) -> "SoundEar | None":
        listening, rows, letters, louds = _Listening(rate), [], "", []
        for letter in _LETTERS:
            sound = np.asarray(sounds.get(letter, ()), float)
            if len(sound) < rate // 2:
                continue
            windows = np.lib.stride_tricks.sliding_window_view(sound, listening.count)[:: rate // 100]
            loud, colour = listening(windows)
            heard = loud > max(_QUIET, np.percentile(loud, 90) - 12)
            if heard.sum() >= 15:
                for part in _kinds(colour[heard]) if letter == "B" else (colour[heard],):
                    rows.append(part)
                    letters += letter
                louds.append(float(np.median(loud[heard])))
        if len(set(letters)) < 5:
            return None
        middles = np.array([row.mean(axis=0) for row in rows])
        inside = sum(np.cov(row.T, bias=True) for row in rows) / len(rows)
        # Running speech varies more than one long sound does.
        inside = inside + np.diag(0.15 * middles.var(axis=0) + 0.05)
        return cls(middles, np.linalg.inv(inside), letters, float(np.median(louds)))

    def shares(self, colour: np.ndarray) -> np.ndarray:
        """How well each letter fits, together 1."""
        away = colour - self.middles
        score = -0.5 * np.einsum("ij,jk,ik->i", away, self.weigh, away)
        score = np.exp((score - score.max()) / 3)
        return score / score.sum()


def _kinds(rows: np.ndarray) -> tuple[np.ndarray, ...]:
    """The hiss and the vowel of "see", which look the same and sound nothing alike."""
    first = rows[:, np.argmax(rows.std(axis=0))]
    side = first > np.median(first)
    for _ in range(20):
        if not 8 <= side.sum() <= len(rows) - 8:
            return (rows,)
        a, b = rows[side].mean(axis=0), rows[~side].mean(axis=0)
        side = ((rows - a) ** 2).sum(axis=1) < ((rows - b) ** 2).sum(axis=1)
    if not 8 <= side.sum() <= len(rows) - 8:
        return (rows,)
    return rows[side], rows[~side]


class LiveVoice(Speaker):
    """`hear` takes sound from any thread; `at` gives the picture for this moment."""

    def __init__(self, mouths: MouthSet, ear: SoundEar, mirror: bool = False):
        super().__init__(mouths, _HOURS, mirror)
        self._ear, self._lock = ear, threading.Lock()
        self._left = np.zeros(0, np.float32)
        self._listening: _Listening | None = None
        self._rate = 0
        self._shares = np.zeros(len(ear.letters))
        self._level = 0.0  # 0 to 1: how wide the voice opens the mouth
        self._floor, self._top = _QUIET, ear.loud
        self._levels: deque[float] = deque(maxlen=300)
        self._speech = self._usual = 0.0
        self._then: float | None = None
        self.heard_at = -math.inf

    def hear(self, mono: np.ndarray, rate: int, now: float) -> None:
        with self._lock:
            if rate != self._rate:
                self._rate, self._listening, self._left = rate, _Listening(rate), np.zeros(0, np.float32)
            sound, step, count = np.concatenate([self._left, mono]), rate // 100, self._listening.count
            sound = sound[-(count + rate // 5) :]  # after a hiccup, only the newest matters
            steps = (len(sound) - count) // step + 1 if len(sound) >= count else 0
            if steps > 0:
                louds, colours = self._listening(np.lib.stride_tricks.sliding_window_view(sound, count)[::step][:steps])
                for loud, colour in zip(louds, colours):
                    self._step(float(loud), colour)
            self._left = sound[steps * step :]
            self.heard_at = now

    def _step(self, loud: float, colour: np.ndarray) -> None:
        """One hundredth of a second."""
        self._levels.append(loud)
        if len(self._levels) % 10 == 0 or len(self._levels) < 10:
            self._floor = max(_QUIET, float(np.percentile(self._levels, 10)))
        # The usual loudness of this voice: up quickly, down slowly, and never close to the noise of the room.
        self._top += (loud - self._top) * (0.1 if loud > self._top else 0.0005)
        self._top = max(self._top, _QUIET + 25)
        low = max(self._top - 30, min(self._floor + 6, self._top - 12))
        wanted = min(1.0, max(0.0, (loud - low) / max(6.0, self._top - low)))
        self._level += (wanted - self._level) * (1 - math.exp(-0.01 / (_OPEN if wanted > self._level else _SHUT)))
        if wanted > 0.05:
            share = 0.35 if self._level > 0.1 else 1.0  # the first sound after silence counts at once
            self._shares = self._shares + share * (self._ear.shares(colour) - self._shares)
        self._speech += (self._level - self._speech) * 0.08
        self._usual += (self._level - self._usual) * 0.01

    def at(self, seconds: float) -> tuple[np.ndarray, Face]:
        with self._lock:
            shares, level = self._shares.copy(), self._level
            if seconds - self.heard_at > 0.3:  # the microphone went silent
                self._level = level = level * 0.7
        rest, closed = self._set.shapes["X"], self._set.shapes["A"]
        speaking = min(1.0, level * 5)
        total = shares.sum()
        shares = shares / total if total > 0 else shares
        mouth, kinds = rest * (1 - speaking * total), {"X": 1 - speaking * total}
        for letter, share in zip(self._ear.letters, shares * speaking * total):
            least = _LEAST.get(letter, 0.4)
            full = least + (1 - least) * level
            mouth = mouth + share * (closed * (1 - full) + self._set.shapes[letter] * full)
            kinds[letter] = kinds.get(letter, 0.0) + float(share)
        if self._then is None:
            self._then = seconds
        return self.face(mouth, kinds, seconds - self._then)

    def hold(self, seconds: float, look: LookSettings) -> Hold:
        """Small head movements: a nod on loud words, and never quite still."""
        with self._lock:
            speech, usual = self._speech, self._usual
        t, alive = seconds - (seconds if self._then is None else self._then), (0.35 + 0.65 * min(1.0, usual * 2)) * look.strength
        side = 2.6 * math.sin(t * 0.83) + 2.1 * math.sin(t * 1.37 + 1) + 1.1 * math.sin(t * 2.29 + 4)
        nod = 1.2 * math.sin(t * 1.13 + 2) + 0.8 * math.sin(t * 1.91)
        lean = 1.6 * math.sin(t * 0.71 + 3) + 0.9 * math.sin(t * 1.57 + 5)
        return Hold(side * alive, nod * alive + 7 * (speech - usual) * look.strength, lean * alive, 0.012 * math.sin(t * 0.59) * alive,
                    0.02 * (usual - speech) * look.strength, 1.0)  # fmt: skip

