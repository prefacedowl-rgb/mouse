"""Checks Rhubarb's vowels against the sound itself.

Rhubarb guesses words or sounds, and a wrong guess shows a wrong mouth: teeth together during
"hot", for example. How far a mouth is open can be heard, though. The first resonance of the
voice (F1) rises as the jaw drops, and the second (F2) falls as the lips push forward.
Only clear, steady vowels that contradict Rhubarb are changed. Its timing and closed lips stay.
"""

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import resample_poly

HOP = 0.01  # seconds between measurements
_RATE, _WINDOW, _ORDER = 11000, 0.03, 12
_SHORTEST = 0.05  # a vowel must be steady for this long
_FRAGMENT = 0.045  # what is left of a shape after a correction must last this long, or it flickers
_LEAD = 0.05  # lips close this much before or after the sound shows it
_USUAL_F3 = 2500.0  # an average voice. Small speakers have higher resonances, all in proportion
# Which of Rhubarb's shapes can be right for each kind of vowel.
_FITS = {"D": "CDEH", "C": "CDEH", "E": "CDEF", "F": "EF", "B": "BCGH"}

Cues = list[tuple[float, str]]


def resonances(sound: np.ndarray, rate: int) -> tuple[np.ndarray, np.ndarray]:
    """The first three resonances in Hz (nan where unclear), and the power, every HOP seconds."""
    sound = resample_poly(sound, _RATE, rate)
    sharp = np.append(sound[:1], sound[1:] - 0.97 * sound[:-1])
    length, step = int(_WINDOW * _RATE), int(HOP * _RATE)
    count = -(-len(sound) // step)
    sharp = np.pad(sharp, (length // 2, length + step))
    windows = np.lib.stride_tricks.sliding_window_view(sharp, length)[::step][:count] * np.hamming(length)
    spectrum = np.abs(np.fft.rfft(windows, 1024)) ** 2
    likeness = np.fft.irfft(spectrum)[:, : _ORDER + 1]
    power = likeness[:, 0].copy()
    likeness[:, 0] = power * 1.0001 + 1e-9
    # Linear prediction (Levinson-Durbin), for all windows at once.
    fit, left = np.zeros((count, _ORDER + 1)), likeness[:, 0].copy()
    fit[:, 0] = 1
    for i in range(1, _ORDER + 1):
        turn = -(fit[:, :i] * likeness[:, i:0:-1]).sum(axis=1) / left
        fit[:, 1 : i + 1] += turn[:, None] * fit[:, i - 1 :: -1] if i > 1 else turn[:, None]
        left *= 1 - turn**2
    companion = np.zeros((count, _ORDER, _ORDER))
    companion[:, 0] = -fit[:, 1:]
    companion[:, range(1, _ORDER), range(_ORDER - 1)] = 1
    roots = np.linalg.eigvals(companion)
    pitch, width = np.angle(roots) * _RATE / (2 * np.pi), -np.log(np.abs(roots) + 1e-9) * _RATE / np.pi
    found = np.where((pitch > 180) & (pitch < 5000) & (width < 500), pitch, np.nan)
    return np.sort(found, axis=1)[:, :3], power


def vowel_shapes(sound: np.ndarray, rate: int) -> str:
    """The mouth that fits the vowel heard at each step, or a space if there is no clear one."""
    if len(sound) < rate * _WINDOW:
        return ""
    found, power = resonances(sound, rate)
    loud = power > np.percentile(power, 95) * 0.06
    loud &= power > 1e-3  # near silence
    clear = loud & ~np.isnan(found).any(axis=1)
    if clear.sum() < 5:
        return " " * len(power)
    size = np.clip(np.median(found[clear, 2]) / _USUAL_F3, 0.9, 1.4)
    f1, f2 = (median_filter(np.nan_to_num(found[:, i]) / size, 5, mode="nearest") for i in (0, 1))
    shape = np.full(len(power), " ")
    middle, high = (f1 >= 440) & (f1 < 560), (f1 > 200) & (f1 < 440)
    shape[high & (f2 > 1750) & (f2 < 2900)] = "B"  # see
    shape[high & (f2 > 600) & (f2 < 1300)] = "F"  # too
    shape[middle & (f2 < 1300)] = "E"  # go
    shape[middle & (f2 >= 1450)] = "C"  # bed
    shape[(f1 >= 560) & (f1 < 1100)] = "C"  # hut
    shape[(f1 >= 640) & (f1 < 1100)] = "D"  # hot
    shape[~loud] = " "
    return "".join(shape)


def check_vowels(cues: Cues, sound: np.ndarray, rate: int) -> Cues:
    """The same cues, with clearly wrong vowels replaced. `cues` start at 0 and are in order."""
    heard, seconds = vowel_shapes(sound, rate), len(sound) / rate
    if not heard or not cues:
        return cues
    ends = [start for start, _ in cues[1:]] + [seconds]
    result: Cues = []
    for (start, shape), end in zip(cues, ends):
        pieces = [] if shape == "A" and _dips(heard, start, end) else _wrong(shape, heard, start, end)
        now = start
        for first, last, better in pieces:
            first = first if first - now >= _FRAGMENT else now
            last = last if end - last >= _FRAGMENT else end
            if first > now:
                result.append((now, shape))
            result.append((first, better))
            now = last
        if now < end:
            result.append((now, shape))
    return [cue for i, cue in enumerate(result) if i == 0 or cue[1] != result[i - 1][1]]


def _dips(heard: str, start: float, end: float) -> bool:
    """Whether the open vowel really stops here, as it must for M, B and P."""
    nearby = heard[max(0, round((start - _LEAD) / HOP)) : round((end + _LEAD) / HOP)]
    return any(sound not in "CDE" for sound in nearby)


def _wrong(shape: str, heard: str, start: float, end: float) -> list[tuple[float, float, str]]:
    """Where inside this cue another mouth is clearly heard."""
    begin, stop = round(start / HOP), min(len(heard), round(end / HOP))
    found, i = [], begin
    while i < stop:
        j = i
        while j < stop and heard[j] != " " and shape not in _FITS[heard[j]]:
            j += 1
        if (j - i) * HOP >= _SHORTEST:
            run = heard[i:j]
            found.append((max(start, i * HOP), min(end, j * HOP), max(sorted(set(run)), key=run.count)))
        i = max(j, i + 1)
    return found
