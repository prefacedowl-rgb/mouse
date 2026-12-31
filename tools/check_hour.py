"""Does an hour-long video of a person stay in step? Everything is real except the person, who is drawn.

    .venv/bin/python tools/check_hour.py 60 out/hour-check

It makes a video with uneven picture times, like a phone's, and with the mouth open exactly while a tone sounds. That goes
through the whole of Mouse, and then the finished file is measured: when does the mouth open, and when does the tone begin?
"""

import argparse
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from talking_video import make_talking_video  # noqa: E402

from mouse.audio.voice import read_voice  # noqa: E402
from mouse.core.paths import program  # noqa: E402
from mouse.core.photo import load_photo  # noqa: E402
from mouse.core.project import RealFace  # noqa: E402
from mouse.cutout.service import cut_out  # noqa: E402
from mouse.export.exporter import export_video  # noqa: E402
from mouse.film.film import Film  # noqa: E402
from mouse.film.played import play_video  # noqa: E402


def memory() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def onsets(film: Path, begin: float, seconds: float) -> tuple[np.ndarray, np.ndarray]:
    """When the mouth opens and when the tone begins, both seen in the finished file."""
    cut = ["-ss", str(begin), "-t", str(seconds), "-i", str(film)]
    raw = subprocess.run([program("ffmpeg"), "-v", "error", *cut, "-vf", "scale=160:90", "-pix_fmt", "gray", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, 90, 160).astype(float)
    sound = np.frombuffer(subprocess.run([program("ffmpeg"), "-v", "error", *cut, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32)
    change = np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2))
    loud = np.convolve(np.abs(sound), np.ones(80) / 80, "same") > 0.05
    tones = np.flatnonzero(np.diff(loud.astype(int)) == 1) / 16000
    tones = tones[np.insert(np.diff(tones) > 0.3, 0, True)]
    opens = []
    for tone in tones:
        near = np.arange(max(0, round(tone * 30) - 8), min(len(change), round(tone * 30) + 8))
        if len(near) > 10:
            best = near[change[near].argmax()]
            opens.append((best + 1) / 30)  # the first picture with the open mouth
        else:
            opens.append(np.nan)
    return np.array(opens), tones


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("minutes", type=float)
    parser.add_argument("folder", type=Path)
    options = parser.parse_args()
    options.folder.mkdir(parents=True, exist_ok=True)
    seconds, person, film_file = options.minutes * 60, options.folder / "person.mp4", options.folder / "talk.mp4"
    dice = np.random.default_rng(1)
    begin = time.monotonic()
    if not person.is_file():
        times = np.cumsum(dice.choice([1 / 30, 1 / 30, 1 / 30, 1 / 24, 1 / 60], int(seconds * 32)))
        times = np.insert(times, 0, 0.0)
        starts = np.arange(1.0, seconds - 1, 2.0) + dice.uniform(0, 0.4, len(np.arange(1.0, seconds - 1, 2.0)))
        # Each tone begins with a picture, so that the person itself is right.
        starts = times[np.searchsorted(times, starts).clip(0, len(times) - 1)]
        make_talking_video(person, seconds, times[times < seconds], [(s, s + 0.5) for s in starts])
    print(f"The video of a person is ready ({person.stat().st_size / 1e6:.0f} MB, {time.monotonic() - begin:.0f} s)", flush=True)
    rgb, mask = cut_out(load_photo(ROOT / "samples" / "box.jpg"))
    before = memory()
    begin = time.monotonic()
    voice = read_voice(person, options.folder / "voice.wav")
    played = play_video(person, voice.seconds)
    print(f"Followed the face through {voice.seconds / 60:.1f} minutes in {time.monotonic() - begin:.0f} s", flush=True)
    film = Film(rgb, mask, RealFace(), played.head, lambda: played.make_actor(False), (round(voice.seconds * 16000), 16000))
    renderer = film.renderer(720)
    begin = time.monotonic()
    made = export_video(renderer, person, film_file, "mp4", "green", lambda done, total: None)
    renderer.close()
    print(f"Made {made.path.stat().st_size / 1e6:.0f} MB in {time.monotonic() - begin:.0f} s. Memory of Mouse: {before:.0f} MB before, {memory():.0f} MB at most", flush=True)
    worst = 0.0
    for name, at in (("start", 0), ("middle", seconds / 2 - 15), ("end", seconds - 30)):
        opens, tones = onsets(film_file, max(0, at), 30)
        off = (opens - tones)[np.isfinite(opens)] * 1000
        worst = max(worst, np.abs(off).max())
        print(f"{name}: {len(off)} openings, lips after sound: usually {np.median(off):+.0f} ms, from {off.min():+.0f} to {off.max():+.0f} ms", flush=True)
    good = worst < 1000 / 30 + 6  # one picture, and what the measuring itself can be wrong
    print("ok: never more than one picture (33 ms) apart" if good else "FAILED: more than one picture apart")
    sys.exit(not good)


if __name__ == "__main__":
    main()
