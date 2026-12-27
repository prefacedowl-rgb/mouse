"""Streams drawn frames to FFmpeg one at a time, so memory use never grows."""

import math
import os
import shutil
import subprocess
import tempfile
import threading
import uuid
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import skia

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
    near = cv2.blur(premultiplied, (17, 17))
    ring = (straight[..., 3] == 0) & (near[..., 3] > 0)
    values = near[ring].astype(np.uint16)
    strength = values[:, 3:]
    straight[ring, :3] = np.minimum(255, (values[:, :3] * 255 + strength // 2) // strength).astype(np.uint8)
    return straight


def video_frame(renderer: Renderer, seconds: float, kind: VideoFormat, key: str) -> np.ndarray:
    if kind.transparent:
        surface_pixels = renderer.premultiplied(seconds)
        return spread_edge_colours(surface_pixels, renderer.read_straight())
    surface = renderer.draw(seconds)
    flat = np.empty((renderer.height, renderer.width, 4), np.uint8)
    flat[:] = (*KEY_COLOURS[key], 255)
    canvas = skia.Surface(flat, skia.ColorType.kRGBA_8888_ColorType, skia.AlphaType.kPremul_AlphaType).getCanvas()
    canvas.drawImage(surface.makeImageSnapshot(), 0, 0)
    return flat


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
        for done, number in enumerate(frames):
            if cancel.is_set():
                raise Cancelled
            process.stdin.write(video_frame(renderer, number / FPS, kind, key).data)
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


def estimate_size(renderer: Renderer, format_key: str, key_colour: str = "green") -> int:
    """Expected file size in bytes, from encoding three short sections of this project."""
    kind = FORMATS[format_key]
    encoder = working_encoders(kind)[0]
    total = frame_count(renderer)
    # H.264 needs about two seconds to settle at its normal rate.
    section = FPS * 2 if format_key == "mp4" else 20
    first, rest = [], []
    with tempfile.TemporaryDirectory(prefix="mouse-") as folder:
        for part in (0.15, 0.5, 0.85):
            begin = max(0, min(total - section, int(total * part)))
            sample = Path(folder) / f"sample{kind.suffix}"
            _encode(renderer, None, sample, kind, encoder, key_colour, range(begin, min(total, begin + section)),
                    lambda done, count: None, threading.Event())  # fmt: skip
            sizes = _packet_sizes(sample)
            first.append(sizes[0])
            rest += sizes[1:] or sizes
    whole_pictures = {"mov": total, "webm": math.ceil(total / (FPS * 5)), "mp4": math.ceil(total / (FPS * 2))}[format_key]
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
