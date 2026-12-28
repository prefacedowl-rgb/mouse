"""Streams drawn frames to FFmpeg one at a time, so memory use never grows."""

import math
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import uuid
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from mouse.audio.convert import STEADY_CLOCK
from mouse.core.errors import Cancelled, MouseError
from mouse.core.paths import program
from mouse.core.process import ErrorReader, start, stop
from mouse.export.formats import FORMATS, TO_YUV, VideoFormat, video_options, working_encoders
from mouse.export.key_colour import KEY_COLOURS
from mouse.render.renderer import Renderer

FPS = 30
SPARE_BYTES = 200_000_000


class _EncoderFailed(Exception):
    pass


def frame_count(renderer: Renderer, fps: int = FPS) -> int:
    mouth = renderer.project.mouth
    return max(1, -(-mouth.length * fps // mouth.rate))  # rounded up, in whole numbers


def spread_edge_colours(premultiplied: np.ndarray, straight: np.ndarray) -> np.ndarray:
    """Give empty pixels next to the object its colour instead of black.

    They stay fully see-through. Without this, video compression mixes black
    into the object's edge and leaves a dark line.
    """
    height, width = straight.shape[:2]
    # A quarter-size sample is exact enough for pixels nobody sees, and much faster.
    small = cv2.resize(premultiplied, (max(1, width // 4), max(1, height // 4)), interpolation=cv2.INTER_NEAREST)
    small = cv2.blur(small, (5, 5)).astype(np.float32)
    colours = np.minimum(small * (255 / np.maximum(small[..., 3:], 1)), 255).astype(np.uint8)
    colours[..., 3] = 0
    nearby = cv2.resize(colours, (width, height), interpolation=cv2.INTER_NEAREST)
    empty = cv2.compare(cv2.extractChannel(straight, 3), 0, cv2.CMP_EQ)
    return cv2.copyTo(nearby, empty, straight)


def video_frame(renderer: Renderer, seconds: float, kind: VideoFormat, key: str) -> np.ndarray:
    if kind.transparent:
        premultiplied = renderer.premultiplied(seconds)
        return spread_edge_colours(premultiplied, renderer.read_straight())
    return renderer.on_colour(seconds, KEY_COLOURS[key])


def export_video(
    renderer: Renderer,
    audio: Path,
    target: Path,
    format_key: str = "mov",
    key_colour: str = "green",
    progress: Callable[[int, int], None] = lambda done, total: None,
    cancel: threading.Event | None = None,
) -> str:
    """Save the video and return the encoder used. The file only appears once it is complete."""
    kind = FORMATS[format_key]
    cancel = cancel or threading.Event()
    if not target.parent.is_dir():
        raise MouseError(f"The folder “{target.parent}” does not exist. Choose another folder.")
    frames = frame_count(renderer)
    problem: Exception | None = None
    for encoder in working_encoders(kind):
        unfinished = target.with_name(f".{target.stem}-{uuid.uuid4().hex[:8]}.part")
        try:
            _encode(renderer, audio, unfinished, kind, encoder, key_colour, range(frames), progress, cancel)
            os.replace(unfinished, target)
            return encoder
        except _EncoderFailed as error:
            problem = error  # try the next encoder
        except OSError as error:
            raise MouseError(f"“{target.name}” could not be saved. Close it in other apps, or choose another folder.") from error
        finally:
            unfinished.unlink(missing_ok=True)
    if shutil.disk_usage(target.parent).free < SPARE_BYTES:
        raise MouseError("The disk is full. Free some space, or choose WebM, which makes smaller files.") from problem
    raise MouseError("The video could not be made. Try again, or choose another format.") from problem


class _Sender:
    """Hands frames to FFmpeg on another thread, so the next one can be drawn meanwhile.

    At most QUEUE frames wait, which keeps memory flat for any video length.
    """

    QUEUE = 3

    def __init__(self, pipe):
        self._pipe = pipe
        self._frames: queue.Queue[np.ndarray | None] = queue.Queue(self.QUEUE)
        self._problem: OSError | None = None
        self._thread = threading.Thread(target=self._work, daemon=True)

    def _work(self) -> None:
        # Keeps emptying the queue after a problem, so send() can never get stuck.
        while (frame := self._frames.get()) is not None:
            if self._problem is None:
                try:
                    self._pipe.write(frame.data)
                except (OSError, ValueError) as error:
                    self._problem = error if isinstance(error, OSError) else BrokenPipeError()

    def send(self, frame: np.ndarray) -> None:
        if self._problem is not None:
            raise self._problem
        self._frames.put(frame)

    def __enter__(self) -> "_Sender":
        self._thread.start()
        return self

    def __exit__(self, kind, error, trace) -> None:
        self._frames.put(None)
        self._thread.join()
        if kind is None and self._problem is not None:
            raise self._problem


def _encode(renderer, audio, target, kind, encoder, key, frames, progress, cancel) -> None:
    """Without `audio`, only the picture is encoded (used for size estimates)."""
    size = f"{renderer.width}x{renderer.height}"
    command = [program("ffmpeg"), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", size, "-r", FPS, "-i", "pipe:0"]
    if audio is not None:
        command += ["-i", audio.absolute(), "-map", "0:v:0", "-map", "1:a:0"]
        # The sound gets exactly the video's length: silence fills the last part-frame.
        command += ["-af", f"{STEADY_CLOCK},apad,atrim=end={len(frames) / FPS:.6f}", *kind.audio]
    command += ["-vf", TO_YUV.format(kind.pixels), *video_options(kind, encoder, renderer.width, renderer.height, FPS)]
    command += [*kind.container, target.absolute()]
    process = start(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    errors = ErrorReader(process)
    try:
        with _Sender(process.stdin) as sender:
            for done, number in enumerate(frames):
                if cancel.is_set():
                    raise Cancelled
                sender.send(video_frame(renderer, number / FPS, kind, key))
                progress(done + 1, len(frames))
        process.stdin.close()
        while True:
            try:
                process.wait(timeout=0.1)
                break
            except subprocess.TimeoutExpired:
                if cancel.is_set():
                    raise Cancelled from None
        if process.returncode != 0:
            raise _EncoderFailed(errors.text())
    except (BrokenPipeError, ConnectionResetError, OSError) as error:
        stop(process)
        raise _EncoderFailed(errors.text()) from error
    finally:
        stop(process)
        try:
            process.stdin.close()
        except OSError:
            pass


SETTLING = 20 * FPS  # H.264 encoders start low and need up to 15 seconds to reach their normal rate


def estimate_size(renderer: Renderer, format_key: str, key_colour: str = "green") -> int:
    """Expected file size in bytes, from encoding short sections of this project."""
    kind = FORMATS[format_key]
    encoder = working_encoders(kind)[0]
    total = frame_count(renderer)

    def sizes(begin: int, count: int) -> list[int]:
        with tempfile.TemporaryDirectory(prefix="mouse-") as folder:
            sample = Path(folder) / f"sample{kind.suffix}"
            _encode(renderer, None, sample, kind, encoder, key_colour, range(begin, min(total, begin + count)),
                    lambda done, count: None, threading.Event())  # fmt: skip
            return _packet_sizes(sample)

    if format_key == "mp4":
        found = sizes(0, SETTLING)
        settled = found[-4 * FPS :]  # two whole groups of pictures
        video = sum(found) + (total - len(found)) * sum(settled) / len(settled)
    else:
        first, rest = [], []
        for part in (0.15, 0.5, 0.85):
            found = sizes(max(0, min(total - 20, int(total * part))), 20)
            first.append(found[0])
            rest += found[1:] or found
        whole_pictures = total if format_key == "mov" else math.ceil(total / (FPS * 5))
        video = whole_pictures * sum(first) / len(first) + (total - whole_pictures) * sum(rest) / len(rest)
    sound_per_second = {"mov": 192_000, "webm": 20_000, "mp4": 24_000}[format_key]
    return int(video + sound_per_second * total / FPS)


def _packet_sizes(video: Path) -> list[int]:
    process = start([program("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=size",
                     "-of", "csv=p=0", video], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)  # fmt: skip
    text = process.communicate()[0].decode()
    return [int(line.strip(",")) for line in text.split() if line.strip(",").isdigit()]


def free_space(folder: Path) -> int:
    return shutil.disk_usage(folder).free
