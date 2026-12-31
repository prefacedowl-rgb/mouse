"""The sync test: how much later the lips are seen than the voice is heard.

The user says "pa pa pa". Each "pa" begins with closed lips that open at the moment the sound bursts out,
so the opening in the picture and the burst in the sound belong together.
"""

import numpy as np

_STEP = 0.005
LEAST = 4  # pairs needed for an answer


class SyncTest:
    def __init__(self):
        self._sound: list[tuple[float, np.ndarray]] = []  # when it ended, samples
        self._rate = 48000
        self._mouth: list[tuple[float, float]] = []

    def hear(self, samples: np.ndarray, rate: int, now: float) -> None:
        self._sound.append((now, samples))
        self._rate = rate

    def see(self, shown: float, opening: float) -> None:
        self._mouth.append((shown, opening))

    def bursts(self) -> np.ndarray:
        if not self._sound:
            return np.empty(0)
        samples = np.concatenate([s for _, s in self._sound])
        ends = np.cumsum([len(s) for _, s in self._sound]) / self._rate
        # Pieces can be handed over late but never early, so the earliest one says when the recording began.
        begin = min(now - end for (now, _), end in zip(self._sound, ends))
        size = int(self._rate * _STEP)
        level = np.sqrt((samples[: len(samples) // size * size].reshape(-1, size) ** 2).mean(axis=1))
        if len(level) < 20:
            return np.empty(0)
        quiet, loud = np.percentile(level, 15), np.percentile(level, 97)
        if loud < 0.004 or loud < quiet * 4:
            return np.empty(0)
        limit = quiet + 0.15 * (loud - quiet)
        found = []
        for i in np.flatnonzero((level[1:] >= limit) & (level[:-1] < limit)) + 1:
            before, after = level[max(0, i - 12) : i], level[i : i + 12]
            if len(before) and np.median(before) < limit * 0.7 and after.max() > limit * 2 and (not found or i - found[-1] > 25):
                found.append(i)
        return begin + np.array(found, float) * _STEP

    def openings(self) -> np.ndarray:
        if len(self._mouth) < 10:
            return np.empty(0)
        times, gap = np.array(self._mouth).T
        low, high = np.percentile(gap, 10), np.percentile(gap, 95)
        if high - low < 0.25:  # centimetres
            return np.empty(0)
        limit = low + 0.2 * (high - low)
        found = []
        for i in np.flatnonzero((gap[1:] > limit) & (gap[:-1] <= limit)):
            share = (limit - gap[i]) / (gap[i + 1] - gap[i])
            found.append(times[i] + share * (times[i + 1] - times[i]))
        return np.array(found)

    def result(self) -> int | None:
        """Milliseconds to put in OBS, or None when there is no clear answer yet."""
        bursts, openings = self.bursts(), self.openings()
        if len(bursts) < LEAST or len(openings) < LEAST:
            return None
        gaps = openings[:, None] - bursts[None, :]
        near = gaps[(gaps > -0.2) & (gaps < 0.6)]
        # "Pa" comes again and again, so take the delay on which most pairs agree.
        votes = [(np.abs(near - g) < 0.04).sum() for g in near]
        if not votes or max(votes) < LEAST or max(votes) < 0.6 * min(len(bursts), len(openings)):
            return None
        best = np.flatnonzero(np.array(votes) == max(votes))
        smallest = min(near[best], key=abs)
        return round(float(np.median(near[np.abs(near - smallest) < 0.045])) * 1000)

    def advice(self) -> str:
        if len(self.bursts()) < LEAST:
            return "I couldn’t hear enough. Say “pa pa pa” louder, or choose another microphone, then try again."
        if len(self.openings()) < LEAST:
            return "I couldn’t see your lips close and open often enough. Look at the camera, say “pa pa pa” clearly, then try again."
        return "Sound and lips didn’t fit together clearly. Leave a short pause between each “pa”, then try again."
