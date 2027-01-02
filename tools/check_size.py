"""How big and how good is a long export really? Everything is real except the person, who is drawn.

    .venv/bin/python tools/check_size.py 60 out/hour mp4 webm mask            the hardest case: never quiet, moving fast
    .venv/bin/python tools/check_size.py 60 out/hour mp4 webm mask --calm     an ordinary recording
    .venv/bin/python tools/check_size.py 10 out/hour mp4 webm --quality 2160  4K

It exports a detailed object with a face, one kind after the other, with the settings the app starts with. Then it measures
the finished files: their size, their length, and at the start, in the middle and at the end whether the lips and the sound
are in step and how close the picture is to a perfect one. The files are deleted afterwards, unless --keep is given.
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "tools")]
from compare_formats import on, ssim  # noqa: E402

from mouse.audio.voice import read_voice  # noqa: E402
from mouse.core.paths import program  # noqa: E402
from mouse.core.photo import load_photo  # noqa: E402
from mouse.core.project import Framing, RealFace  # noqa: E402
from mouse.cutout.service import cut_out  # noqa: E402
from mouse.export.exporter import FPS, export_video, frame_count, packet_sizes  # noqa: E402
from mouse.export.formats import FORMATS  # noqa: E402
from mouse.export.key_colour import KEY_COLOURS, suggest_key_colour  # noqa: E402
from mouse.export.plan import plan_export  # noqa: E402
from mouse.film.film import Film  # noqa: E402
from mouse.film.played import play_video  # noqa: E402


def pictures(video: Path, first: int, count: int, width: int, height: int) -> np.ndarray:
    decoder = ["-c:v", "libvpx-vp9"] if video.suffix == ".webm" else []
    command = [program("ffmpeg"), "-v", "error", "-ss", f"{max(0.0, (first - 0.5) / FPS):.6f}", *decoder, "-i", video, "-frames:v", count,
               "-vf", "scale=flags=accurate_rnd+full_chroma_int+full_chroma_inp,format=rgba", "-fps_mode", "passthrough", "-f", "rawvideo", "-"]  # fmt: skip
    data = subprocess.run([str(part) for part in command], capture_output=True, check=True).stdout
    return np.frombuffer(data, np.uint8).reshape(-1, height, width, 4)


def sound(path: Path, begin: float, seconds: float) -> np.ndarray:
    """Cut out by the times in the file, without jumping: after a jump into a WebM, FFmpeg leaves out the first block."""
    on_time = f"aresample=48000:async=1:min_hard_comp=0.001:first_pts=0,atrim=start={begin}:end={begin + seconds}"
    command = [program("ffmpeg"), "-v", "error", "-i", path, "-vn", "-af", on_time, "-ac", "1", "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run([str(part) for part in command], capture_output=True, check=True).stdout, np.float32)


def sound_shift(video: Path, voice: Path, begin: float) -> float:
    """Milliseconds by which the sound in the video is late."""
    a, b = sound(video, begin, 10), sound(voice, begin, 10)
    size = min(len(a), len(b))
    match = np.fft.irfft(np.fft.rfft(a[:size], 2 * size) * np.conj(np.fft.rfft(b[:size], 2 * size)))
    best = int(match.argmax())
    return (best - 2 * size if best > size else best) / 48


class Memory:
    """The most memory that this program and the FFmpeg it started use, looked at every two seconds."""

    def __init__(self):
        self.seen: list[tuple[float, float]] = []
        self._over = threading.Event()
        self._thread = threading.Thread(target=self._look, daemon=True)

    def _look(self) -> None:
        while not self._over.wait(2):
            lines = subprocess.run(["ps", "-axo", "pid=,ppid=,rss=,comm="], capture_output=True, text=True).stdout.splitlines()
            rows = [line.split(None, 3) for line in lines]
            own = sum(int(rss) for pid, _, rss, _ in rows if int(pid) == os.getpid())
            helper = sum(int(rss) for _, parent, rss, name in rows if int(parent) == os.getpid() and "ffmpeg" in name)
            self.seen.append((own * 1024 / 1e9, helper * 1024 / 1e9))

    def __enter__(self) -> "Memory":
        self._thread.start()
        return self

    def __exit__(self, *_) -> None:
        self._over.set()
        self._thread.join()

    def __str__(self) -> str:
        if len(self.seen) < 10:
            return "memory not seen"
        part = len(self.seen) // 10
        early, late = (max(own + helper for own, helper in piece) for piece in (self.seen[part : 3 * part], self.seen[-2 * part :]))
        own, helper = (max(values) for values in zip(*self.seen))
        return f"most memory: Mouse {own:.2f} GB, FFmpeg {helper:.2f} GB; together {early:.2f} GB near the start and {late:.2f} GB near the end"


def check(video: Path, mask: Path | None, renderer, kind: str, key: str, first: int) -> tuple[int, float, float, float]:
    """Ten pictures: how many of them belong to another moment, their likeness, the worst, and how far the transparency is off."""
    width, height = renderer.width, renderer.height
    numbers = range(first, first + 50, 5)
    seen = pictures(video, first, 50, width, height)[::5]
    masks = pictures(mask, first, 50, width, height)[::5] if mask else None
    wrong, likeness, off = 0, [], []
    grey = (128, 128, 128)
    for index, number in enumerate(numbers):
        scores = {}
        for shift in (-1, 0, 1):
            if number + shift < 0:
                continue
            exact = renderer.straight((number + shift) / FPS).copy()
            if kind == "mp4":
                a, b = on(exact, KEY_COLOURS[key]), seen[index][..., :3]
            else:
                little = np.dstack([seen[index][..., :3], masks[index][..., 0]]) if mask else seen[index]
                a, b = on(exact, grey), on(little, grey)
                if shift == 0:
                    solid = cv2.erode(exact[..., 3], np.ones((25, 25))) == 255
                    off.append(np.abs(exact[..., 3].astype(int) - little[..., 3])[exact[..., 3] > 0].mean())
                    assert little[:8, :8, 3].max() == 0 or mask and little[:8, :8, 3].max() <= 2, "a corner is not transparent"
                    assert np.percentile(little[..., 3][solid], 1) >= 250, "the object is not solid"
            near = cv2.dilate(exact[..., 3], np.ones((9, 9))) > 0
            scores[shift] = ssim(a, b)[near].mean()
        wrong += max(scores, key=scores.get) != 0
        likeness.append(scores[0])
    return wrong, float(np.mean(likeness)), float(np.min(likeness)), float(np.mean(off)) if off else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("minutes", type=float)
    parser.add_argument("folder", type=Path)
    parser.add_argument("kinds", nargs="+", choices=[*FORMATS])
    parser.add_argument("--calm", action="store_true")
    parser.add_argument("--quality", type=int, default=1080)
    parser.add_argument("--level", default="balanced")
    parser.add_argument("--keep", action="store_true")
    options = parser.parse_args()
    options.folder.mkdir(parents=True, exist_ok=True)
    name = f"{'calm' if options.calm else 'busy'}-{options.minutes:g}"
    person = options.folder / f"{name}.mp4"
    say = lambda words: print(f"{time.strftime('%H:%M:%S')} {words}", flush=True)  # noqa: E731
    if not person.is_file():
        begin = time.monotonic()
        making = person.with_suffix(".making.mp4")
        # In a program of its own: an hour of drawn voice needs gigabytes, which are not the export's.
        subprocess.run([sys.executable, str(ROOT / "tests" / "busy_person.py"), str(options.minutes * 60), str(making), *(["calm"] if options.calm else [])], check=True)
        making.rename(person)
        say(f"The person is filmed: {person.stat().st_size / 1e9:.2f} GB in {time.monotonic() - begin:.0f} s")
    rgb, mask = cut_out(load_photo(ROOT / "samples" / "cactus.jpg"))
    begin = time.monotonic()
    voice = read_voice(person, options.folder / f"{name}.wav")
    played = play_video(person, voice.seconds)
    say(f"Followed the face through {voice.seconds / 60:.1f} minutes in {time.monotonic() - begin:.0f} s")
    film = Film(rgb, mask, RealFace(), played.head, lambda: played.make_actor(False), (round(voice.seconds * 16000), 16000))
    good = True
    for kind in options.kinds:
        renderer = film.renderer(options.quality, Framing("16:9"))
        total, key = frame_count(renderer), suggest_key_colour(renderer.straight(0))
        begin = time.monotonic()
        plan = plan_export(renderer, kind, options.level, key_colour=key)
        planning, begin = time.monotonic() - begin, time.monotonic()
        with Memory() as memory:
            made = export_video(renderer, person, options.folder / f"{name}-{kind}{FORMATS[kind].suffix}", kind, key, plan=plan, may_restart=True)
        took = time.monotonic() - begin
        seconds, files = total / FPS, [made.path, *made.others]
        counts = [len(packet_sizes(path)) for path in files]
        lengths = json.loads(subprocess.run([program("ffprobe"), "-v", "error", "-show_entries", "format=duration", "-of", "json", files[0]], capture_output=True, text=True).stdout)
        longer = float(lengths["format"]["duration"]) - seconds
        say(f"{kind} {renderer.width}x{renderer.height}: {made.size} bytes ({made.size / 1e9:.3f} GB{'' if len(files) == 1 else ', ' + ' + '.join(f'{p.stat().st_size / 1e9:.3f}' for p in files)}), "
            f"{made.size * 8 / seconds / 1e6:.2f} Mbit/s, {made.size / seconds * 3600 / 1e9:.2f} GB for an hour; {made.encoder}, step {plan.step}")  # fmt: skip
        say(f"   size guessed {plan.size / 1e9:.3f} GB ({plan.size / made.size - 1:+.1%}) in {planning:.0f} s; time guessed {plan.seconds:.0f} s, took {took:.0f} s ({plan.seconds / took - 1:+.0%}), {total / took:.0f} pictures/s")
        say(f"   {counts} of {total} pictures, file {longer * 1000:+.0f} ms longer; {memory}")
        good &= all(count == total for count in counts) and abs(longer) <= 1.01 / FPS and made.size / seconds * 3600 <= 10e9 and abs(plan.size / made.size - 1) <= 0.15
        for place, first in (("start", 30), ("middle", total // 2), ("end", total - 60)):
            wrong, usual, worst, off = check(files[0], files[1] if len(files) > 1 else None, renderer, kind, key, first)
            shift = sound_shift(files[0], person, min(first / FPS, seconds - 11))
            say(f"   {place}: {wrong} of 10 pictures at another moment, sound {shift:+.2f} ms, likeness {usual:.4f} (worst {worst:.4f}), transparency off by {off:.2f} of 255")
            good &= wrong == 0 and abs(shift) < 5
        renderer.close()
        if not options.keep:
            for path in files:
                path.unlink()
    say("ok" if good else "FAILED")
    sys.exit(not good)


if __name__ == "__main__":
    main()
