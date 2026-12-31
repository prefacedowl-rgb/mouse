"""Videos of a drawn face that talks, so that nobody's video is needed. The mouth is open exactly while the tone sounds."""

import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import soundfile
from drawn_face import draw_face

from mouse.core.paths import program

RATE = 48000
SPEAKING = ((1.0, 1.4), (3.0, 3.4), (5.0, 5.4))


def make_talking_video(path: Path, seconds: float = 6.2, times=None, speaking=SPEAKING, size=(640, 360), gone=(0, 0), extra=()) -> Path:
    """`times` are the moments of the pictures; they can be as uneven as a phone's."""
    times = np.arange(int(seconds * 30)) / 30 if times is None else np.asarray(times)
    width, height = size
    scale = min(width, height) / 720
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        clock = np.arange(int(seconds * RATE)) / RATE
        on = sum((clock >= a) & (clock < b) for a, b in speaking)
        soundfile.write(folder / "tone.wav", 0.5 * np.sin(2 * np.pi * 440 * clock) * on, RATE)
        for name, mouth in (("open", 1.0), ("shut", 0.0)):
            face = draw_face(width, height, (width / 2, height / 2 + 10 * scale), 1.1 * scale, mouth=mouth)
            cv2.imwrite(str(folder / f"{name}.png"), face[..., ::-1])
        cv2.imwrite(str(folder / "gone.png"), np.full((height, width, 3), 90, np.uint8))
        lines = ["ffconcat version 1.0"]
        for when, after in zip(times, [*times[1:], times[-1] + 1 / 30]):
            spoken = any(a <= when + 1e-6 < b for a, b in speaking)
            name = "gone" if gone[0] <= when < gone[1] else "open" if spoken else "shut"
            lines += [f"file {name}.png", "option framerate 1000", f"duration {after - when:.6f}"]
        (folder / "list.txt").write_text("\n".join(lines))
        command = [program("ffmpeg"), "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", folder / "list.txt", "-i", folder / "tone.wav", "-map", "0:v", "-map", "1:a",
                   "-vf", "scale=out_range=tv,format=yuv420p", "-fps_mode", "passthrough", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20",
                   "-video_track_timescale", "90000", "-c:a", "aac", *extra, path]  # fmt: skip
        subprocess.run([str(part) for part in command], check=True)
    return path
