"""A drawn person who makes a Mouth Set, so that nobody's camera is needed."""

import subprocess
from pathlib import Path

import numpy as np
import soundfile
from drawn_face import draw_face
from talking_video import ENCODER

from mouse.audio.convert import AAC
from mouse.core.paths import program
from mouse.film.mouth_set import BLINK, PROMPTS, TALKING, TONGUE_SAYS, Take, keep, new_take

RATE = 48000
LOOKS = {  # opening, width, all teeth; and the resonances of the sound
    "X": (0.0, 1.0, False, None), "A": (0.0, 0.94, False, (250, 1000)), "B": (0.18, 1.12, True, (300, 2300)), "C": (0.45, 1.05, False, (550, 1800)),
    "D": (1.0, 1.0, False, (750, 1150)), "E": (0.6, 0.72, False, (480, 850)), "F": (0.25, 0.5, False, (310, 750)), "G": (0.1, 0.96, True, None),
    "H": (0.35, 0.95, False, (380, 1300)),
}  # fmt: skip


def voice(resonances, seconds: float, pitch: float = 120.0) -> np.ndarray:
    """A buzzing sound with the resonances of a vowel, or a hiss."""
    clock = np.arange(int(seconds * RATE)) / RATE
    if resonances is None:
        return np.random.default_rng(0).normal(0, 0.05, len(clock))
    tones = pitch * np.arange(1, 32)
    loud = sum(1 / (1 + ((tones - peak) / 90) ** 2) for peak in (*resonances, 2600)) / np.sqrt(tones)
    sound = (loud[:, None] * np.sin(2 * np.pi * tones[:, None] * clock)).sum(axis=0)
    return 0.4 * sound / np.abs(sound).max()


def syllables(lips: bool, seconds: float, step: float = 0.4) -> np.ndarray:
    """Vowels with short stops between them. After closed lips the sound starts low, after the tongue high."""
    parts = []
    while sum(map(len, parts)) < seconds * RATE:
        peaks = ((750, 1150), (300, 2300), (480, 900))[len(parts) // 3 % 3]
        begin = (peaks[0] * 0.6, max(500, peaks[1] * 0.7)) if lips else (peaks[0] * 0.7, 1900)
        parts += [voice(begin, 0.03), voice(peaks, step - 0.13), np.zeros(int(0.1 * RATE))]
    return np.concatenate(parts)[: int(seconds * RATE)]


def record_set(where: Path, prompts=PROMPTS, light: float = 1.0, fps: int = 15) -> dict[str, Take]:
    """Do what every prompt says, in one recording, starting 0.4 seconds late like a real person."""
    size = 640, 480
    path, begin, takes, sound = new_take(where), 0.0, {}, []
    command = [program("ffmpeg"), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "640x480", "-r", str(fps), "-i", "-", "-i", where / "sound.wav",
               *ENCODER, "-pix_fmt", "yuv420p", *AAC, "-shortest", path]  # fmt: skip
    pictures, drawn = [], {}

    def draw(opening, wide, teeth, blink=0.0):
        key = round(opening, 2), round(wide, 2), teeth, round(blink, 2)
        if key not in drawn:
            face = draw_face(*size, (320, 235), 0.95, mouth=key[0], blink=key[3], wide=key[1], teeth=teeth)
            drawn[key] = np.clip(face * light, 0, 255).astype(np.uint8)
        pictures.append(drawn[key])

    for prompt in prompts:
        count = round(prompt.seconds * fps)
        quiet, loud = np.zeros(int(0.4 * RATE)), int((count / fps - 0.8) * RATE)
        if prompt.shape == BLINK:
            for i in range(count):
                draw(0, 1, False, float(np.clip(min(i / fps - 0.8, 2.4 - i / fps) / 0.15, 0, 1)))
            sound.append(np.zeros(count * RATE // fps))
        elif prompt.shape in TALKING:
            order = "ADADADABCGHEFCBDHA"
            for i in range(count):
                spot = i / count * (len(order) - 1)
                a, b, part = LOOKS[order[int(spot)]], LOOKS[order[int(spot) + 1]], spot % 1
                draw(a[0] + (b[0] - a[0]) * part, a[1] + (b[1] - a[1]) * part, a[2])
            sound.append(syllables(prompt.shape != TONGUE_SAYS, count / fps))
        else:
            opening, wide, teeth, peaks = LOOKS[prompt.shape]
            for i in range(count):
                part = float(np.clip(min(i / fps - 0.4, count / fps - 0.4 - i / fps) / 0.2, 0, 1))
                draw(opening * part, 1 + (wide - 1) * part, teeth and part > 0.5)
            said = np.zeros(loud) if prompt.shape == "X" else voice(peaks, loud / RATE)
            sound.append(np.concatenate([quiet, said, np.zeros(count * RATE // fps - len(quiet) - len(said))]))
        takes[prompt.shape] = Take(path.name, begin, begin + count / fps)
        begin += count / fps
    soundfile.write(where / "sound.wav", np.concatenate(sound), RATE)
    subprocess.run([str(part) for part in command], input=b"".join(p.tobytes() for p in pictures), check=True)
    (where / "sound.wav").unlink()
    keep(takes, where)
    return takes
