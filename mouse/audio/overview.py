"""A whole recording in several sizes, so that any part of it can be drawn at once."""

import numpy as np


class Overview:
    """Keeps the highest value of every 2, 4, 8… steps."""

    def __init__(self, values: np.ndarray, steps_per_second: float):
        self._rate = steps_per_second
        self._levels = [np.asarray(values, np.float32)]
        while len(self._levels[-1]) > 64:
            last = self._levels[-1]
            last = np.append(last, last[-1]) if len(last) % 2 else last
            self._levels.append(np.maximum(last[::2], last[1::2]))

    def bars(self, start: float, step: float, count: int) -> np.ndarray:
        """The highest value in each of `count` pieces of `step` seconds, from `start` seconds. Outside the recording it is 0."""
        level = max(0, min(len(self._levels) - 1, int(np.log2(max(1.0, step * self._rate / 4)))))
        values, rate = self._levels[level], self._rate / 2**level
        edges = (start + step * np.arange(count + 1)) * rate
        first = np.floor(edges[:-1] + 1e-6).astype(int)
        last = np.maximum(np.ceil(edges[1:] - 1e-6).astype(int), first + 1)
        result = np.zeros(count, np.float32)
        good = np.flatnonzero((last > 0) & (first < len(values)))
        first, last = np.maximum(first[good], 0), np.minimum(last[good], len(values))
        for offset in range(int((last - first).max(initial=0))):  # never more than about ten
            inside = first + offset < last
            result[good[inside]] = np.maximum(result[good[inside]], values[first[inside] + offset])
        return result
