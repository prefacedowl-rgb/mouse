"""Videos of a drawn face that talks, so that nobody's video is needed. The mouth is open exactly while the tone sounds."""

import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import soundfile
from drawn_face import draw_face

from mouse.audio.convert import AAC
from mouse.core.paths import program

RATE = 48000
# What the FFmpeg that comes with Mouse can make: H.264 as phones do, or VP9 where there is no H.264.
ENCODER = ["-c:v", "h264_videotoolbox", "-b:v", "8M", "-allow_sw", "1"] if sys.platform == "darwin" else ["-c:v", "libvpx-vp9", "-deadline", "realtime", "-cpu-used", "8", "-b:v", "4M"]
SPEAKING = ((1.0, 1.4), (3.0, 3.4), (5.0, 5.4))


def make_talking_video(path: Path, seconds: float = 6.2, times=None, speaking=SPEAKING, size=(640, 360), gone=(0, 0), extra=()) -> Path:
    """`times` are the moments of the pictures; they can be as uneven as a phone's."""
    times = np.arange(int(seconds * 30)) / 30 if times is None else np.asarray(times)
    width, height = size
    scale = min(width, height) / 720
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        tone = np.zeros(int(seconds * RATE), np.float32)
        for a, b in speaking:
            place = np.arange(int(np.ceil(a * RATE)), min(len(tone), int(np.ceil(b * RATE))))
            tone[place] = 0.5 * np.sin(2 * np.pi * 440 * place / RATE)
        soundfile.write(folder / "tone.wav", tone, RATE)
        for name, mouth in (("open", 1.0), ("shut", 0.0)):
            face = draw_face(width, height, (width / 2, height / 2 + 10 * scale), 1.1 * scale, mouth=mouth)
            cv2.imwrite(str(folder / f"{name}.png"), face[..., ::-1])
        cv2.imwrite(str(folder / "gone.png"), np.full((height, width, 3), 90, np.uint8))
        lines = ["ffconcat version 1.0"]
        begins, ends = np.array(speaking).T
        last = np.searchsorted(begins, times + 1e-6, side="right") - 1
        for when, after, i in zip(times, [*times[1:], times[-1] + 1 / 30], last):
            spoken = i >= 0 and when + 1e-6 < ends[i]
            name = "gone" if gone[0] <= when < gone[1] else "open" if spoken else "shut"
            lines += [f"file {name}.png", "option framerate 1000", f"duration {after - when:.6f}"]
        (folder / "list.txt").write_text("\n".join(lines))
        command = [program("ffmpeg"), "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", folder / "list.txt", "-i", folder / "tone.wav", "-map", "0:v", "-map", "1:a",
                   "-vf", "scale=out_range=tv,format=yuv420p", "-fps_mode", "passthrough", *ENCODER,
                   "-video_track_timescale", "90000", *AAC, *extra, path]  # fmt: skip
        subprocess.run([str(part) for part in command], check=True)
    return path
