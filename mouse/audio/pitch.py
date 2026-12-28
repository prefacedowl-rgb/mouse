"""How high the voice is over time, compared with the speaker's usual pitch."""

import os
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile
from scipy.ndimage import gaussian_filter1d

from mouse.core.errors import Cancelled

STEPS_PER_SECOND = 100
LOWEST, HIGHEST = 70, 600  # Hz: deep men's voices to excited children's
WINDOW_SECONDS = 0.04
CLEAR = 0.55  # how regular the sound must be to count as a sung or spoken tone
QUIETEST = 0.003
BLOCK, WORKERS = 400, max(1, min(4, (os.cpu_count() or 2) - 1))  # small blocks fit in the processor's own memory
WIDEST = 12.0  # semitones; bigger jumps are nearly always mistakes


@dataclass(frozen=True, eq=False)
class Pitch:
    semitones: np.ndarray  # above (+) or below (-) the usual pitch; 0 where there is no tone


def measure_pitch(wav: Path, smooth_seconds: float = 0.08, cancel: threading.Event | None = None) -> Pitch:
    with soundfile.SoundFile(wav) as sound, ThreadPoolExecutor(WORKERS) as pool:
        rate = sound.samplerate
        step, window = rate // STEPS_PER_SECOND, int(rate * WINDOW_SECONDS)
        found, working = [], deque()
        carried = np.zeros(window // 2, np.float32)  # centres each window on its moment
        for block in sound.blocks(blocksize=step * BLOCK, dtype="float32", always_2d=True):
            samples = np.concatenate([carried, block[:, 0]])
            count = max(0, (len(samples) - window) // step + 1)
            if count:
                views = np.lib.stride_tricks.sliding_window_view(samples, window)[::step][:count]
                working.append(pool.submit(_tones, views, rate))
            if len(working) > 2 * WORKERS:  # so that memory stays the same however long the recording is
                found.append(working.popleft().result())
            if cancel is not None and cancel.is_set():
                raise Cancelled
            carried = samples[count * step :]
        found += [task.result() for task in working]
        total = -(-sound.frames // step)
    hertz = np.concatenate(found) if found else np.zeros(0)
    hertz = np.pad(hertz, (0, max(0, total - len(hertz))))[:total]
    voiced = hertz > 0
    if voiced.sum() < 5:
        return Pitch(np.zeros(total, np.float32))
    semitones = np.zeros(total)
    semitones[voiced] = 12 * np.log2(hertz[voiced] / np.median(hertz[voiced]))
    voiced &= np.abs(semitones) < WIDEST
    semitones[~voiced] = 0
    # Average only over moments that have a tone, then fade out where there is none.
    sigma = smooth_seconds * STEPS_PER_SECOND
    weight = gaussian_filter1d(voiced.astype(float), sigma, mode="constant")
    smooth = gaussian_filter1d(semitones, sigma, mode="constant") / np.maximum(weight, 0.15)
    return Pitch(smooth.astype(np.float32))


def _tones(windows: np.ndarray, rate: int) -> np.ndarray:
    """The repeat rate of each window in Hz, or 0 if it does not clearly repeat."""
    size = windows.shape[1]
    centred = windows - windows.mean(axis=1, keepdims=True)
    length = 2 ** int(np.ceil(np.log2(2 * size)))
    spectrum = np.fft.rfft(centred, length, axis=1)
    match = np.fft.irfft(np.abs(spectrum) ** 2, length, axis=1)[:, :size]
    energy = match[:, :1] + 1e-9
    match = match / energy / (1 - np.arange(size) / size)[None]  # later delays overlap less
    first, last = rate // HIGHEST, min(rate // LOWEST, int(size * 0.8))
    search = match[:, first:last]
    best = search.max(axis=1, keepdims=True)
    # The shortest delay that matches nearly as well avoids answers an octave too low.
    peak = (search >= 0.92 * best) & (search >= np.roll(search, 1, 1)) & (search >= np.roll(search, -1, 1))
    delay = first + np.where(peak.any(axis=1), peak.argmax(axis=1), search.argmax(axis=1))
    clear = (best[:, 0] > CLEAR) & (energy[:, 0] / size > QUIETEST**2)
    return np.where(clear, rate / delay, 0)
