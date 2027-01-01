"""The hardest video for an export: a drawn person who never stops talking, moves fast, and is filmed with a grainy camera.

    .venv/bin/python tests/busy_person.py SECONDS person.mp4 [calm]

Every moment is different, so an hour of it is a real hour and not a short piece again and again. "calm" is an ordinary
recording: pauses, small movements and little grain.
"""

import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from drawn_face import draw_face  # noqa: E402

from mouse.audio.convert import AAC  # noqa: E402
from mouse.core.paths import program  # noqa: E402

FPS, RATE, SIZE = 30, 48000, (1280, 720)


def wander(seconds: np.ndarray, speed: float, seed: int) -> np.ndarray:
    """A smooth movement between about -1 and 1 that does not repeat within an hour."""
    dice = np.random.default_rng(seed)
    waves = zip(dice.uniform(0.4, 1.0, 5) * speed * 2 * np.pi, dice.uniform(0, 7, 5))
    return sum(np.sin(seconds * rate + start) for rate, start in waves) / 3


def openness(seconds: np.ndarray, calm: bool) -> np.ndarray:
    """How far the mouth is open: about five syllables a second."""
    shape = np.clip(0.5 + 0.9 * wander(seconds, 5.2, 1), 0, 1)
    return shape * (wander(seconds, 0.35, 2) > -0.25) if calm else shape


def picture(number: int, calm: bool) -> bytes:
    at = np.array([number / FPS])
    move, grain = (0.25, 2.0) if calm else (1.0, 6.0)
    x, y, turn, size = (float(wander(at, s * (0.5 if calm else 1), seed)[0]) * move for s, seed in ((0.9, 3), (1.1, 4), (0.8, 5), (0.5, 6)))
    blink = float(wander(at, 1.3, 7)[0] > 0.95)
    face = draw_face(*SIZE, (640 + 130 * x, 350 + 45 * y), 1.15 + 0.12 * size, 14 * turn, float(openness(at, calm)[0]), blink, teeth=True)
    noise = np.random.default_rng(number).normal(0, grain, (SIZE[1], SIZE[0], 1)).astype(np.float32)
    return np.clip(face + noise, 0, 255).astype(np.uint8).tobytes()


def voice(seconds: float, calm: bool) -> np.ndarray:
    at = np.arange(int(seconds * RATE)) / RATE
    loud = np.interp(at, np.arange(0, seconds + 1, 0.01), openness(np.arange(0, seconds + 1, 0.01), calm))
    hum = sum(np.sin(2 * np.pi * 130 * n * at + 2 * np.sin(at * 1.7)) / n for n in (1, 2, 3, 5, 8))
    hiss = np.random.default_rng(9).normal(0, 0.03, len(at))
    return (0.16 * loud * (hum + hiss)).astype(np.float32)


def make_person(path: Path, seconds: float, calm: bool = False) -> Path:
    import soundfile

    sound = path.with_suffix(".person.wav")
    soundfile.write(sound, voice(seconds, calm), RATE)
    codec = ["h264_videotoolbox", "-b:v", "12M"] if sys.platform == "darwin" else ["libvpx-vp9", "-deadline", "realtime", "-cpu-used", "8", "-b:v", "8M"]
    command = [program("ffmpeg"), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720", "-r", str(FPS), "-i", "-", "-i", sound,
               "-vf", "scale=out_range=tv,format=yuv420p", "-c:v", *codec, *AAC, "-shortest", path]  # fmt: skip
    process = subprocess.Popen([str(part) for part in command], stdin=subprocess.PIPE)
    with ProcessPoolExecutor(8) as people:
        count = int(seconds * FPS)
        for begin in range(0, count, 480):  # a little at a time, so that memory stays small
            for frame in people.map(partial(picture, calm=calm), range(begin, min(count, begin + 480)), chunksize=20):
                process.stdin.write(frame)
    process.stdin.close()
    assert process.wait() == 0
    sound.unlink()
    return path


if __name__ == "__main__":
    make_person(Path(sys.argv[2]), float(sys.argv[1]), "calm" in sys.argv)
