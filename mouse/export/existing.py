"""A video that Mouse exported earlier, drawn again picture by picture, so that it can be saved as a smaller kind.

It behaves like the renderers of projects: the rest of the export can't tell the difference. The original is only read.
"""

import json
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from mouse.core.errors import MouseError
from mouse.core.paths import program
from mouse.core.process import start, stop
from mouse.export.exporter import FPS, Made, packet_sizes
from mouse.export.formats import FORMATS

NEAR = 90  # pictures that are read on to rather than jumped to


@dataclass(frozen=True)
class Facts:
    width: int
    height: int
    count: int  # pictures
    sound: float  # seconds of it; 0 if there is none
    transparent: bool
    size: int
    codec: str

    @property
    def seconds(self) -> float:
        return self.count / FPS


def look_at(video: Path) -> Facts:
    """Also checks that this is a video Mouse can have made."""
    process = start([program("ffprobe"), "-v", "error", "-show_entries", "stream=codec_type,codec_name,width,height,r_frame_rate,nb_frames,duration,pix_fmt:stream_tags=alpha_mode:format=duration",
                     "-of", "json", video.absolute()], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)  # fmt: skip
    try:
        said = json.loads(process.communicate()[0] or b"{}")
        picture = next(s for s in said.get("streams", []) if s.get("codec_type") == "video")
        sound = next((s for s in said["streams"] if s.get("codec_type") == "audio"), None)
        above, below = (int(n) for n in picture["r_frame_rate"].split("/"))
        length = float(picture.get("duration") or said["format"]["duration"])
        count = int(picture.get("nb_frames") or round(length * FPS))
        width, height = int(picture["width"]), int(picture["height"])
    except (ValueError, StopIteration, KeyError, ZeroDivisionError):
        raise MouseError(f"Mouse can’t read “{video.name}”. Choose a video that Mouse exported.") from None
    if abs(above / below - FPS) > 0.01 or width % 2 or height % 2:
        raise MouseError(f"“{video.name}” was not made by Mouse: its pictures have another size or speed. Choose a video that Mouse exported.")
    layout = _first_layout(video) if picture["codec_name"] == "hevc" else picture.get("pix_fmt", "")  # for HEVC only a picture tells
    transparent = layout.startswith(("yuva", "rgba", "bgra")) or picture.get("tags", {}).get("alpha_mode") == "1"
    heard = float(sound.get("duration") or said["format"]["duration"]) if sound else 0.0
    return Facts(width, height, count, heard, transparent, video.stat().st_size, picture["codec_name"])


def _sizes_in_index(video: Path) -> list[int]:
    """How big each picture of a MOV is, from the list in the file. Reading all of a 100 GB file for that would take minutes."""

    def boxes(file, end: int):
        while file.tell() + 8 <= end:
            begin = file.tell()
            size, name = struct.unpack(">I4s", file.read(8))
            if size == 1:
                size = struct.unpack(">Q", file.read(8))[0]
            stop_at = end if size == 0 else min(end, begin + size)
            if stop_at <= begin:
                return
            yield name, stop_at
            file.seek(stop_at)

    def look(file, end: int) -> list[int]:
        for name, stop_at in boxes(file, end):
            if name == b"hdlr":
                file.seek(8, 1)
                if file.read(4) == b"soun":
                    return []
            elif name in {b"moov", b"trak", b"mdia", b"minf", b"stbl"}:
                if found := look(file, stop_at):
                    return found
            elif name == b"stsz":
                _, same, count = struct.unpack(">III", file.read(12))
                return [] if same else list(struct.unpack(f">{count}I", file.read(4 * count)))
        return []

    try:
        with video.open("rb") as file:
            return look(file, video.stat().st_size)
    except (OSError, struct.error):
        return []


def _first_layout(video: Path) -> str:
    process = start([program("ffprobe"), "-v", "error", "-select_streams", "v:0", "-read_intervals", "%+1", "-show_entries", "frame=pix_fmt", "-of", "csv=p=0", video.absolute()],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)  # fmt: skip
    return process.communicate()[0].decode().strip().split("\n")[0].strip(",\r")


class ExistingVideo:
    last: np.ndarray | None = None

    def __init__(self, path: Path):
        self.path, self.facts = path, look_at(path)
        if not self.facts.transparent:
            raise MouseError(f"“{path.name}” has no transparent background. Choose the transparent MOV that Mouse exported.")
        self.width, self.height = self.facts.width, self.facts.height
        self.length = self.facts.count, FPS
        self._process: subprocess.Popen | None = None
        self._next = 0
        self._straight: np.ndarray | None = None

    def close(self) -> None:
        if self._process is not None:
            stop(self._process)
            self._process.stdout.close()
            self._process = None

    def busiest_moment(self) -> float:
        """Where the pictures take most room."""
        sizes, window = np.array(_sizes_in_index(self.path) or packet_sizes(self.path), float), 2 * FPS
        if len(sizes) <= window:
            return 0.0
        sums = np.cumsum(np.insert(sizes, 0, 0.0))
        return float((sums[window:] - sums[:-window]).argmax() / FPS)

    def _open(self, number: int) -> None:
        self.close()
        decoder = ["-c:v", "libvpx-vp9"] if self.facts.codec == "vp9" else []  # FFmpeg's own reader leaves the transparency out
        jump = ["-ss", f"{max(0.0, (number - 0.5) / FPS):.6f}"] if number else []
        self._process = start([program("ffmpeg"), "-nostdin", "-v", "error", *jump, *decoder, "-i", self.path.absolute(), "-map", "0:v:0",
                               "-vf", "scale=flags=accurate_rnd+full_chroma_int+full_chroma_inp,format=rgba", "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"],
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=1 << 20)  # fmt: skip
        self._next = number

    def _read(self, number: int) -> np.ndarray:
        if self._straight is not None and number == self._next - 1:
            return self._straight
        if self._process is None or not self._next <= number < self._next + NEAR:
            self._open(number)
        while self._next <= number:
            data = self._process.stdout.read(self.width * self.height * 4)
            if len(data) < self.width * self.height * 4:
                raise MouseError(f"“{self.path.name}” could not be read to its end. It may be damaged.")
            self._next += 1
        self._straight = np.frombuffer(data, np.uint8).reshape(self.height, self.width, 4)
        self.last = self._straight
        return self._straight

    def straight(self, seconds: float) -> np.ndarray:
        return self._read(round(seconds * FPS)).copy()

    def read_straight(self) -> np.ndarray:
        """A copy, because the export changes the picture it gets."""
        return self._straight.copy()

    def premultiplied(self, seconds: float) -> np.ndarray:
        straight = self._read(round(seconds * FPS))
        cover = cv2.merge([cv2.extractChannel(straight, 3)] * 3 + [np.full(straight.shape[:2], 255, np.uint8)])
        return cv2.multiply(straight, cover, scale=1 / 255)

    def on_colour(self, seconds: float, rgb: tuple[int, int, int]) -> np.ndarray:
        straight = self._read(round(seconds * FPS))
        alpha = cv2.extractChannel(straight, 3)
        under = np.full_like(straight, (*rgb, 255))
        cover = cv2.merge([alpha] * 4)
        made = cv2.add(cv2.multiply(straight, cover, scale=1 / 255), cv2.multiply(under, cv2.bitwise_not(cover), scale=1 / 255))
        made[..., 3] = 255
        return made


def check_copy(original: Facts, made: Made, kind_key: str) -> None:
    """The smaller video must have everything the big one has."""
    kind, files = FORMATS[kind_key], (made.path, *made.others)
    wrong = MouseError("The smaller video is not complete, so it can’t be trusted. Your original is unchanged. Try again.")
    for index, path in enumerate(files):
        found = look_at(path)
        count = found.count if kind_key != "webm" else len(packet_sizes(path))
        if count != original.count or (found.width, found.height) != (original.width, original.height):
            raise wrong
        if index == 0 and original.sound and abs(found.sound - original.seconds) > 1.5 / FPS:
            raise wrong
        if kind_key in {"webm", "hevc"} and not found.transparent:
            raise wrong
