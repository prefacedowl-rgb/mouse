"""Streams drawn frames to FFmpeg one at a time, so memory use never grows."""

import logging
import math
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from mouse.audio.convert import STEADY_CLOCK
from mouse.core.awake import stay_awake
from mouse.core.errors import Cancelled, MouseError
from mouse.core.paths import program
from mouse.core.process import ErrorReader, start, stop
from mouse.export.formats import FORMATS, TO_YUV, VideoFormat, video_options, working_encoders
from mouse.export.key_colour import KEY_COLOURS
from mouse.render.renderer import Renderer

log = logging.getLogger(__name__)
FPS = 30
SPARE_BYTES = 200_000_000  # wanted on top of the expected size
LAST_BYTES = 100_000_000  # an export stops here, so that it never fills the disk completely
UNFINISHED = re.compile(r"\..+-[0-9a-f]{8}\.part")


class _EncoderFailed(Exception):
    pass


class DiskFull(MouseError):
    """There isn't enough space for this video."""


@dataclass(frozen=True)
class Made:
    path: Path
    encoder: str


def show_size(size: float) -> str:
    return f"{size / 1e9:.1f} GB" if size >= 1e9 else f"{max(1, size / 1e6):.0f} MB"


def check_space(expected: int, folder: Path) -> None:
    free = free_space(folder)
    if expected + SPARE_BYTES > free:
        raise DiskFull(f"This video needs about {show_size(expected)}, and this disk has {show_size(free)} free.")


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
    pause: threading.Event | None = None,
    graphics_card: bool = True,
    note: Path | None = None,
) -> Made:
    """Save the video. The file only appears once it is complete.

    `note` is a small file that remembers where the unfinished video is, so that
    clear_unfinished() can remove it if the computer is switched off meanwhile.
    """
    kind = FORMATS[format_key]
    cancel, pause = cancel or threading.Event(), pause or threading.Event()
    encoders = working_encoders(kind, graphics_card)
    unfinished = _claim(target)
    problem: Exception | None = None
    try:
        if note:
            note.write_text(str(unfinished), encoding="utf-8")
        with stay_awake():
            for encoder in encoders:
                try:
                    _encode(renderer, audio, unfinished, kind, encoder, key_colour, range(frame_count(renderer)), progress, cancel, pause)
                    return Made(_finish(unfinished, target), encoder)
                except _EncoderFailed as error:
                    _check_folder(target.parent)
                    log.warning("%s failed: %s", encoder, error)
                    problem = error  # try the next encoder
        raise MouseError("The video could not be made. Try again, or choose another format.") from problem
    finally:
        _remove(unfinished)
        if note:
            _remove(note)


def _claim(target: Path) -> Path:
    """Make the empty file that the video is written to, which shows at once whether this folder can be used."""
    if not target.parent.is_dir():
        raise MouseError(f"The folder “{target.parent}” does not exist. Choose another folder.")
    unfinished = target.with_name(f".{target.stem[:60]}-{uuid.uuid4().hex[:8]}.part")
    try:
        unfinished.touch()
    except OSError as error:
        if _is_full(target.parent):
            raise DiskFull("The disk is full. Free some space, or choose another disk.") from error
        raise MouseError(f"Mouse can’t save in “{target.parent.name}”. Choose another folder.") from error
    return unfinished


def _is_full(folder: Path) -> bool:
    return free_space(folder) < LAST_BYTES


def _check_folder(folder: Path) -> None:
    """Say so if the folder is why the video failed."""
    if not folder.is_dir():
        raise MouseError(f"The folder “{folder.name}” disappeared. If it is on another disk, connect it again, or choose another folder.")
    if _is_full(folder):
        raise DiskFull("The disk became full, so the video was stopped. Free some space, or choose a smaller kind of file.")


def _finish(unfinished: Path, target: Path) -> Path:
    """Give the video its name. If an older one can't be replaced, because it is open somewhere, use a new name instead."""
    names = [target, *(target.with_name(f"{target.stem} ({i}){target.suffix}") for i in range(2, 100))]
    for name in names:
        if name != target and name.exists():
            continue
        try:
            os.replace(unfinished, name)
            return name
        except OSError as error:
            _check_folder(target.parent)
            problem = error
    raise MouseError(f"“{target.name}” could not be saved. Choose another folder.") from problem


def _remove(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        log.warning("could not remove %s", path)


def clear_unfinished(note: Path) -> None:
    """Remove the unfinished video of an export that was cut off, for example by a power cut."""
    try:
        unfinished = Path(note.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if UNFINISHED.fullmatch(unfinished.name):
        _remove(unfinished)
    _remove(note)


def save_picture(renderer: Renderer, seconds: float, target: Path) -> None:
    """Save one frame as a transparent PNG."""
    picture = cv2.imencode(".png", cv2.cvtColor(renderer.straight(seconds), cv2.COLOR_RGBA2BGRA))[1].tobytes()
    unfinished = _claim(target)
    try:
        if free_space(target.parent) < len(picture):
            raise DiskFull("The disk is full. Free some space, or choose another disk.")
        unfinished.write_bytes(picture)
        os.replace(unfinished, target)
    except OSError as error:
        raise MouseError(f"“{target.name}” could not be saved. Close it in other apps, or choose another name.") from error
    finally:
        _remove(unfinished)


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


def _wait(pause: threading.Event, cancel: threading.Event) -> None:
    """While paused, FFmpeg simply waits for the next frame."""
    while pause.is_set() and not cancel.is_set():
        cancel.wait(0.1)
    if cancel.is_set():
        raise Cancelled


def _encode(renderer, audio, target, kind, encoder, key, frames, progress, cancel, pause) -> None:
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
                _wait(pause, cancel)
                if done % FPS == 0 and _is_full(target.parent):
                    raise _EncoderFailed("the disk is nearly full")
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


def estimate_size(renderer: Renderer, format_key: str, key_colour: str = "green", graphics_card: bool = True,
                  cancel: threading.Event | None = None) -> int:  # fmt: skip
    """Expected file size in bytes, from encoding short sections of this project."""
    kind = FORMATS[format_key]
    encoder = working_encoders(kind, graphics_card)[0]
    total = frame_count(renderer)

    def sizes(begin: int, count: int) -> list[int]:
        with tempfile.TemporaryDirectory(prefix="mouse-") as folder:
            sample = Path(folder) / f"sample{kind.suffix}"
            try:
                _encode(renderer, None, sample, kind, encoder, key_colour, range(begin, min(total, begin + count)),
                        lambda done, count: None, cancel or threading.Event(), threading.Event())  # fmt: skip
            except _EncoderFailed as error:
                if _is_full(sample.parent):
                    raise DiskFull("The disk is full. Free some space, then try again.") from error
                raise MouseError("The size could not be worked out.") from error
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
