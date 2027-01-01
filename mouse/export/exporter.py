"""Streams drawn frames to FFmpeg one at a time, so memory use never grows."""

import json
import logging
import os
import queue
import re
import shutil
import subprocess
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from mouse.audio.convert import STEADY_CLOCK
from mouse.core.awake import stay_awake
from mouse.core.errors import Cancelled, MouseError
from mouse.core.paths import program
from mouse.core.process import ErrorReader, start, stop
from mouse.export.formats import FORMATS, STEPS, TO_YUV, VideoFormat, video_options, working_encoders
from mouse.export.key_colour import KEY_COLOURS
from mouse.export.plan import CannotMeasure, Plan, plan_export

log = logging.getLogger(__name__)
FPS = 30
SPARE_BYTES = 200_000_000  # wanted on top of the expected size
LAST_BYTES = 100_000_000  # an export stops here, so that it never fills the disk completely
UNFINISHED = re.compile(r"\..+-[0-9a-f]{8}\.part")


class EncoderFailed(Exception):
    pass


class TooBig(Exception):
    """The video is on its way to become bigger than allowed. It has to start again with a lower quality."""


class DiskFull(MouseError):
    """There isn't enough space for this video."""


@dataclass(frozen=True)
class Made:
    path: Path  # of the only file, or of the one with the colours
    encoder: str
    size: int = 0  # of all files
    others: tuple[Path, ...] = ()  # the mask


def show_size(size: float) -> str:
    return f"{size / 1e9:.1f} GB" if size >= 1e9 else f"{max(1, size / 1e6):.0f} MB"


def space_needed(size: int, kind_key: str) -> int:
    """While it is finished, an MP4 is there twice for a moment; of two files, only one at a time."""
    kind = FORMATS.get(kind_key)
    if kind is None or not kind.finish:
        return size
    return int(size * (2 if len(kind.parts) == 1 else 1.8))


def check_space(expected: int, folder: Path, kind_key: str = "") -> None:
    free, expected = free_space(folder), space_needed(expected, kind_key)
    if expected + SPARE_BYTES > free:
        also = " while it is being made" if expected and FORMATS.get(kind_key) and FORMATS[kind_key].finish else ""
        raise DiskFull(f"This video needs about {show_size(expected)}{also}, and this disk has {show_size(free)} free.")


def frame_count(renderer, fps: int = FPS) -> int:
    length, rate = renderer.length
    return max(1, -(-length * fps // rate))  # rounded up, in whole numbers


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


def video_frame(renderer, seconds: float, kind: VideoFormat, key: str) -> np.ndarray:
    if kind.transparent:
        premultiplied = renderer.premultiplied(seconds)
        return spread_edge_colours(premultiplied, renderer.read_straight())
    return renderer.on_colour(seconds, KEY_COLOURS[key])


def export_video(
    renderer,
    audio: Path,
    target: Path,
    format_key: str = "mp4",
    key_colour: str = "green",
    progress: Callable[[int, int], None] = lambda done, total: None,
    cancel: threading.Event | None = None,
    pause: threading.Event | None = None,
    graphics_card: bool = True,
    note: Path | None = None,
    plan: Plan | None = None,
    watch: Callable[[int, int, bool], None] = lambda size, expected, is_over: None,
    may_restart: bool = False,
) -> Made:
    """Save the video. The file only appears once it is complete.

    `plan` says how to encode it; without one, it is made here with the usual limit. `watch` is told the size so far, the
    size expected at the end, and whether that is over the limit. With `may_restart`, a video that would become too big starts again with a lower quality.
    `note` is a small file that remembers where the unfinished video is, for `rescue`, if the computer stops meanwhile.
    """
    kind = FORMATS[format_key]
    cancel, pause = cancel or threading.Event(), pause or threading.Event()
    encoders = working_encoders(kind, graphics_card)
    if plan and plan.encoder in encoders:
        encoders = encoders[encoders.index(plan.encoder) :]
    unfinished = [_claim(name) for name in names_of(target, kind)]
    problem: Exception | None = None
    try:
        if note:
            note.write_text(json.dumps({"files": [str(path) for path in unfinished], "target": str(target), "kind": format_key}), encoding="utf-8")
        with stay_awake():
            for encoder in encoders:
                try:
                    now = plan if plan and plan.encoder == encoder else plan_export(renderer, format_key, key_colour=key_colour, cancel=cancel, encoder=encoder,
                                                                                    limit=plan and plan.limit, lowest=plan.step if plan else 1)  # fmt: skip
                    while True:
                        try:
                            watcher = _Watcher(unfinished, now, watch, may_restart)
                            frames = range(frame_count(renderer))
                            encode(renderer, audio, unfinished, kind, encoder, key_colour, frames, progress, cancel, pause, now.step, now.caps, watcher.look)
                            break
                        except TooBig:
                            now = replace(now, step=now.step + 1)
                            log.warning("too big, starting again with step %d", now.step)
                    unfinished = [_wrap_up(path, kind, cancel, frame_count(renderer) / FPS) for path in unfinished]
                    made = _finish(unfinished, target, kind)
                    return Made(made[0], encoder, sum(path.stat().st_size for path in made), tuple(made[1:]))
                except (EncoderFailed, CannotMeasure) as error:
                    _check_folder(target.parent)
                    log.warning("%s failed: %s", encoder, error)
                    problem = error  # try the next encoder
        raise MouseError("The video could not be made. Try again, or choose another format.") from problem
    finally:
        for path in unfinished:
            _remove(path)
        if note:
            _remove(note)


def names_of(target: Path, kind: VideoFormat) -> list[Path]:
    """The files a video becomes: one, or one with the colours and one with the mask."""
    stem = target.stem
    for part in kind.parts:
        if part and stem.endswith(part):
            stem = stem[: -len(part)]
    return [target.with_name(f"{stem}{part}{target.suffix}") for part in kind.parts]


class _Watcher:
    """Looks at the growing files, once for every second of video."""

    LATE = 75  # pictures that the encoder can still be holding back
    SURE = 20 * FPS  # before that, the first seconds say too little

    def __init__(self, files: list[Path], plan: Plan, tell: Callable[[int, int, bool], None], may_restart: bool):
        self._files, self._plan, self._tell, self._may_restart = files, plan, tell, may_restart

    def look(self, done: int, total: int) -> None:
        size = sum(path.stat().st_size for path in self._files if path.exists())
        expected = self._plan.size
        if done >= self.SURE:
            expected = int(size * total / (done - self.LATE)) if done < total else size
        is_over = bool(self._plan.limit) and done >= self.SURE and done >= total * 0.1 and size * total / done > self._plan.limit
        self._tell(size, expected, is_over)
        if self._may_restart and is_over and self._plan.step < STEPS - 1:
            raise TooBig


def _wrap_up(path: Path, kind: VideoFormat, cancel: threading.Event | None = None, seconds: float | None = None) -> Path:
    """Put the pieces together to an ordinary file, without encoding again. If that fails, the pieces play as well."""
    if not kind.finish:
        return path
    whole = _second(path)
    length = ["-t", f"{seconds:.3f}"] if seconds else []
    process = start([program("ffmpeg"), "-nostdin", "-v", "error", "-y", "-i", path.absolute(), *length, "-map", "0", "-c", "copy", *kind.finish, whole.absolute()],
                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)  # fmt: skip
    errors = ErrorReader(process)
    try:
        while True:
            try:
                process.wait(timeout=0.1)
                break
            except subprocess.TimeoutExpired:
                if cancel is not None and cancel.is_set():
                    raise Cancelled from None
        if process.returncode == 0 and whole.stat().st_size > 0:
            _remove(path)
            return whole
        log.warning("putting the pieces together failed: %s", errors.text())
    except OSError:
        log.exception("putting the pieces together")
    except BaseException:
        stop(process)
        _remove(whole)
        raise
    _remove(whole)
    return path


def _second(path: Path) -> Path:
    """The name of the file the pieces are put together in, which `rescue` can find again."""
    begin, number = path.stem[:-8], int(path.stem[-8:], 16)
    return path.with_name(f"{begin}{number ^ 1:08x}.part")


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


def _finish(unfinished: list[Path], target: Path, kind: VideoFormat) -> list[Path]:
    """Give the video its name. If an older one can't be replaced, because it is open somewhere, use a new name instead."""
    usual = names_of(target, kind)
    for number in range(1, 100):
        names = usual if number == 1 else names_of(target.with_name(f"{target.stem} ({number}){target.suffix}"), kind)
        if number > 1 and any(name.exists() for name in names):
            continue
        moved: list[tuple[Path, Path]] = []
        try:
            for source, name in zip(unfinished, names):
                os.replace(source, name)
                moved.append((source, name))
            return names
        except OSError as error:
            for source, name in moved:  # both files of a pair get the same name
                os.replace(name, source)
            _check_folder(target.parent)
            problem = error
    raise MouseError(f"“{target.name}” could not be saved. Choose another folder.") from problem


def _remove(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        log.warning("could not remove %s", path)


def rescue(note: Path) -> list[Path]:
    """After an export that was cut off, for example by a power cut: keep what was finished of the video, if it can be played.

    Gives the saved files. ProRes can't be read until it is complete, so that is only removed.
    """
    try:
        text = note.read_text(encoding="utf-8")
    except (OSError, ValueError):
        return []
    _remove(note)
    try:
        said = json.loads(text)
        files, target, kind = [Path(name) for name in said["files"]], Path(said["target"]), FORMATS[said["kind"]]
    except (ValueError, TypeError, KeyError):
        files, target, kind = [Path(text)], Path(text), FORMATS["mov"]  # as it was written before there were pairs
    files = [path for path in files if UNFINISHED.fullmatch(path.name) and path.is_file()]
    saved: list[Path] = []
    try:
        if not kind.is_huge and len(files) == len(kind.parts):
            lengths = [_length(path) for path in files]
            if min(lengths) >= 5:
                shortest = min(lengths) if len(files) > 1 else None
                files = [_wrap_up(path, kind, seconds=shortest) for path in files]
                saved = _finish(files, target.with_name(f"{target.stem} (unfinished){target.suffix}"), kind)
    except MouseError:
        log.exception("rescue")
    finally:
        for path in files:
            _remove(path)
            if UNFINISHED.fullmatch(path.name):
                _remove(_second(path))
    return saved


def _length(video: Path) -> float:
    process = start([program("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time", "-of", "csv=p=0", video],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)  # fmt: skip
    last = 0.0
    for line in process.stdout:
        try:
            last = max(last, float(line.decode().strip().strip(",")))
        except ValueError:
            pass
    process.wait()
    return last


def save_picture(renderer, seconds: float, target: Path) -> None:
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


def encode(renderer, audio, targets: list[Path], kind: VideoFormat, encoder: str, key: str, frames, progress, cancel, pause,
           step: int = 1, caps: tuple[int | None, ...] = (None,), look: Callable[[int, int], None] = lambda done, total: None) -> None:  # fmt: skip
    """Without `audio`, only the picture is encoded (used for planning)."""
    width, height = renderer.width, renderer.height
    command = [program("ffmpeg"), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{width}x{height}", "-r", FPS, "-i", "pipe:0"]
    sound = []
    if audio is not None:
        command += ["-i", audio.absolute()]
        # The sound gets exactly the video's length: silence fills the last part-frame.
        sound = ["-map", "1:a:0", "-af", f"{STEADY_CLOCK},apad,atrim=end={len(frames) / FPS:.6f}", *kind.audio]
    yuv = TO_YUV.format(kind.pixels)
    if len(targets) == 1:
        command += ["-map", "0:v:0", *sound, "-vf", yuv, *video_options(encoder, width, height, FPS, step, caps[0]), *kind.container, targets[0].absolute()]
    else:
        mask = "alphaextract,scale=in_range=full:out_range=limited,format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=limited"
        command += ["-filter_complex", f"[0:v]split[a][b];[a]{yuv}[colour];[b]{mask}[mask]"]
        command += ["-map", "[colour]", *sound, *video_options(encoder, width, height, FPS, step, caps[0]), *kind.container, targets[0].absolute()]
        command += ["-map", "[mask]", "-an", *video_options(encoder, width, height, FPS, step, caps[-1]), *kind.container, targets[1].absolute()]
    process = start(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    errors = ErrorReader(process)
    try:
        with _Sender(process.stdin) as sender:
            for done, number in enumerate(frames):
                _wait(pause, cancel)
                if done % FPS == 0:
                    if _is_full(targets[0].parent):
                        raise EncoderFailed("the disk is nearly full")
                    look(done, len(frames))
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
            raise EncoderFailed(errors.text())
        look(len(frames), len(frames))
    except (BrokenPipeError, ConnectionResetError, OSError) as error:
        stop(process)
        raise EncoderFailed(errors.text()) from error
    finally:
        stop(process)
        try:
            process.stdin.close()
        except OSError:
            pass


def packet_sizes(video: Path) -> list[int]:
    process = start([program("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=size",
                     "-of", "csv=p=0", video], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)  # fmt: skip
    text = process.communicate()[0].decode()
    return [int(line.strip(",")) for line in text.split() if line.strip(",").isdigit()]


def free_space(folder: Path) -> int:
    return shutil.disk_usage(folder).free
