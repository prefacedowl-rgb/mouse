"""Developer tool: make long test audio by repeating a recording.

    python tools/make_long_audio.py samples/voice.wav 60 out/hour.wav

The number is minutes. Each repeat gets a trace of noise, far too quiet to
hear, so that no two minutes are identical and saved lip sync can't be reused.
"""

import sys
from pathlib import Path

import numpy as np
import soundfile


def make(source: Path, minutes: float, target: Path) -> None:
    sound, rate = soundfile.read(source, dtype="float32")
    random = np.random.default_rng(1)
    left = round(minutes * 60 * rate)
    with soundfile.SoundFile(target, "w", rate, 1 if sound.ndim == 1 else sound.shape[1], subtype="PCM_16") as out:
        while left > 0:
            piece = sound[:left] + random.normal(0, 0.0002, sound[:left].shape).astype(np.float32)
            out.write(piece)
            left -= len(piece)


if __name__ == "__main__":
    make(Path(sys.argv[1]), float(sys.argv[2]), Path(sys.argv[3]))
