"""Reads a video picture by picture, each with its real time, also when the time between pictures changes."""

import json
import math
import os
import queue
import re
import subprocess
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mouse.core.errors import MouseError
from mouse.core.paths import cache_folder, program
from mouse.core.process import start, stop

_TIME = re.compile(rb"\bn: *\d+ pts: *\S+ pts_time:(\S+)")
_HDR = {"arib-std-b67": "hlg", "smpte2084": "pq"}
SHORT_SIDE = 1080  # larger videos are made smaller: the face on the object never shows more


@dataclass(frozen=True)
class VideoFacts:
    has_picture: bool
    has_sound: bool
    seconds: float
    hdr: str | None  # hlg, pq or None


def look_at(path: Path) -> VideoFacts:
    process = start([program("ffprobe"), "-v", "error", "-show_entries",
                     "format=duration:stream=codec_type,color_transfer:stream_disposition=attached_pic", "-of", "json", path.absolute()],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)  # fmt: skip
    try:
        found = json.loads(process.communicate()[0] or b"{}")
    except ValueError:
        found = {}
    streams = found.get("streams", [])
    pictures = [s for s in streams if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")]
    try:
        seconds = float(found.get("format", {}).get("duration", 0))
    except ValueError:
        seconds = 0.0
    hdr = _HDR.get(pictures[0].get("color_transfer", "")) if pictures else None
    return VideoFacts(bool(pictures), any(s.get("codec_type") == "audio" for s in streams), seconds, hdr)


def _to_ordinary(kind: str, size: int = 33) -> np.ndarray:
    """What HDR colours look like on an ordinary screen, for every mix of red, green and blue."""
    steps = np.linspace(0, 1, size)
    blue, green, red = np.meshgrid(steps, steps, steps, indexing="ij")  # red changes fastest, as .cube files want
    signal = np.stack([red, green, blue], axis=-1).reshape(-1, 3)
    if kind == "hlg":
        a, b, c = 0.17883277, 0.28466892, 0.55991073
        scene = np.where(signal <= 0.5, signal**2 / 3, (np.exp((signal - c) / a) + b) / 12)
        bright = scene @ (0.2627, 0.6780, 0.0593)
        light = scene * np.maximum(bright, 1e-6)[:, None] ** 0.2 * 1000  # nits on a 1000 nit screen
    else:
        m1, m2, c1, c2, c3 = 0.1593017578125, 78.84375, 0.8359375, 18.8515625, 18.6875
        root = signal ** (1 / m2)
        light = (np.maximum(root - c1, 0) / (c2 - c3 * root)) ** (1 / m1) * 10000
    light = light / 203  # the white of paper
    narrower = np.array([[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083], [-0.0182, -0.1006, 1.1187]])
    light = np.maximum(light @ narrower.T, 0)
    # Up to 0.6 nothing changes; the highlights above that are pressed together instead of being cut off.
    most = np.maximum(light.max(axis=1, keepdims=True), 1e-6)
    knee = 0.6
    pressed = np.where(most > knee, knee + (1 - knee) * (1 - np.exp(-(most - knee) / (1 - knee))), most)
    light = light * pressed / most
    return np.where(light <= 0.0031308, 12.92 * light, 1.055 * np.maximum(light, 1e-9) ** (1 / 2.4) - 0.055).clip(0, 1)


def _colour_table(kind: str) -> str:
    """The name of the table's file, inside the cache folder."""
    name = f"{kind}-to-ordinary.cube"
    path = cache_folder("colours") / name
    if not path.is_file():
        rows = "\n".join(f"{r:.6f} {g:.6f} {b:.6f}" for r, g, b in _to_ordinary(kind))
        unfinished = path.with_name(f"{name}.{os.getpid()}")
        unfinished.write_text(f"LUT_3D_SIZE 33\n{rows}\n")
        os.replace(unfinished, path)
    return name


class VideoFrames:
    """`read` gives (RGB picture, seconds) one after another, then None. Memory use stays flat for any length."""

    def __init__(self, path: Path, begin: float = 0.0, short_side: int = SHORT_SIDE, mirror: bool = False, most_a_second: int | None = None,
                 hdr: str | None = None):  # fmt: skip
        self._begin = max(0.0, begin)
        steps = []
        if most_a_second:
            steps.append(f"select='isnan(prev_selected_t)+gte(t-prev_selected_t,{0.9 / most_a_second:.4f})'")
        steps.append(f"scale='if(gt(iw,ih),-2,min(iw,{short_side}))':'if(gt(iw,ih),min(ih,{short_side}),-2)':flags=area")
        folder = None
        if hdr:
            steps += ["format=gbrp10le", f"lut3d=file={_colour_table(hdr)}"]
            folder = cache_folder("colours")
        if mirror:
            steps.append("hflip")
        steps += ["format=rgb24", "showinfo=checksum=0"]
        seek = ["-ss", f"{self._begin:.6f}"] if self._begin else []
        self._process = start([program("ffmpeg"), "-nostdin", "-hide_banner", "-nostats", "-v", "info", *seek, "-i", path.absolute(), "-map", "0:V:0",
                               "-vf", ",".join(steps), "-fps_mode", "passthrough", "-c:v", "ppm", "-f", "image2pipe", "pipe:1"],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=1 << 20, cwd=folder)  # fmt: skip
        self._times: queue.Queue[float | None] = queue.Queue()
        self._words: deque[bytes] = deque(maxlen=20)
        threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self) -> None:
        """FFmpeg says the time of each picture just before it sends it."""
        try:
            for line in self._process.stderr:
                found = _TIME.search(line)
                if found:
                    self._times.put(float(found[1]))
                else:
                    self._words.append(line)
        except (OSError, ValueError):
            pass
        self._times.put(None)

    def read(self) -> tuple[np.ndarray, float] | None:
        try:
            kind, size, _ = (self._process.stdout.readline() for _ in range(3))
            if kind != b"P6\n":
                return None
            width, height = map(int, size.split())
            data = self._process.stdout.read(width * height * 3)
        except (OSError, ValueError):
            return None
        if len(data) < width * height * 3:
            return None
        seconds = self._times.get()
        if seconds is None or not math.isfinite(seconds):
            return None
        return np.frombuffer(data, np.uint8).reshape(height, width, 3), self._begin + seconds

    def close(self) -> None:
        stop(self._process)
        for pipe in (self._process.stdout, self._process.stderr):
            try:
                pipe.close()
            except (OSError, ValueError):
                pass

    def __enter__(self) -> "VideoFrames":
        return self

    def __exit__(self, *_) -> None:
        self.close()


def check_video(path: Path) -> VideoFacts:
    facts = look_at(path)
    if not facts.has_picture:
        raise MouseError(f"“{path.name}” has no picture Mouse can read. Choose a video that shows your face while you talk.")
    if not facts.has_sound:
        raise MouseError(f"“{path.name}” has no sound in it. Choose a video with your voice.")
    return facts
