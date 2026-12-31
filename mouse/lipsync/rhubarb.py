"""Runs Rhubarb Lip Sync and turns its answer into a mouth timeline."""

import errno
import hashlib
import json
import logging
import os
import subprocess
import tempfile
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile

from mouse.audio.loudness import measure_loudness
from mouse.core.errors import Cancelled, MouseError
from mouse.core.paths import cache_folder, program
from mouse.core.process import start, stop
from mouse.lipsync.chunks import split_points, write_chunk
from mouse.lipsync.timeline import MouthTimeline
from mouse.lipsync.vowels import check_vowels

log = logging.getLogger(__name__)

SETTINGS = "rhubarb-1.14.0 GHX v2"  # change this when results would differ
Cues = list[tuple[float, str]]


class _ChunkFailed(Exception):
    pass


@dataclass(frozen=True)
class LipSync:
    mouth: MouthTimeline
    guessed: tuple[tuple[float, float], ...] = ()  # seconds where only loudness was used


def find_mouth_shapes(
    wav: Path,
    language: str = "en",
    progress: Callable[[float], None] = lambda part: None,
    cancel: threading.Event | None = None,
    script: str = "",
) -> LipSync:
    """`wav` is the 16 kHz mono file. Long files are split and worked on side by side. `script` is what is said, for English only.

    Finished chunks are saved, so unchanged audio is never processed twice and a
    cancelled run carries on where it stopped.
    """
    recognizer = "pocketSphinx" if language.lower().split("-")[0] == "en" else "phonetic"
    script = " ".join(script.split()) if recognizer == "pocketSphinx" else ""
    # Our own flag stops the other chunks after an error, without touching the caller's.
    stop_all = threading.Event()
    points = split_points(wav)
    rate = soundfile.info(wav).samplerate
    chunks = list(zip(points, points[1:]))
    done = [0.0] * len(chunks)
    program("rhubarb")  # a missing program should be reported once, at the start

    def work(index: int) -> tuple[Cues, bool]:
        def report(part: float) -> None:
            done[index] = part

        start, end = chunks[index]
        with tempfile.TemporaryDirectory(prefix="mouse-") as folder:
            piece = Path(folder) / "piece.wav"
            write_chunk(wav, start, end, piece)
            cues, guessed = _chunk_cues(piece, recognizer, 1 if len(chunks) > 1 else _workers(), report, stop_all, script)
            return cues if guessed else check_vowels(cues, *soundfile.read(piece)), guessed

    with ThreadPoolExecutor(max_workers=min(len(chunks), _workers())) as pool:
        tasks = [pool.submit(work, index) for index in range(len(chunks))]
        try:
            waiting = set(tasks)
            while waiting:
                finished, waiting = wait(waiting, timeout=0.1, return_when=FIRST_EXCEPTION)
                if cancel is not None and cancel.is_set():
                    raise Cancelled
                for task in finished:
                    task.result()
                progress(min(0.99, sum(p * (b - a) for p, (a, b) in zip(done, chunks)) / max(1, points[-1])))
        except BaseException:
            stop_all.set()
            pool.shutdown(cancel_futures=True)
            raise
    results = [task.result() for task in tasks]
    progress(1.0)
    cues = [(start + round(s * rate), shape) for (start, _), (found, _) in zip(chunks, results) for s, shape in found]
    guessed = tuple((a / rate, b / rate) for (a, b), (_, guess) in zip(chunks, results) if guess)
    return LipSync(MouthTimeline.from_samples(cues, points[-1], rate), guessed)


def _workers() -> int:
    """Leave one processor core free, so the computer stays usable."""
    return max(1, (os.cpu_count() or 2) - 1)


def _chunk_cues(piece: Path, recognizer: str, threads: int, progress, cancel: threading.Event, script: str = "") -> tuple[Cues, bool]:
    """Return the shapes, and whether they were only guessed from loudness."""
    digest = hashlib.sha256(piece.read_bytes())
    digest.update(f"{SETTINGS} {recognizer}".encode())
    if script:
        digest.update(script.encode())
    saved = cache_folder("lipsync") / f"{digest.hexdigest()}.json"
    cues = _read_cues(saved)
    if cues is not None:
        progress(1.0)
        return cues, False
    for _ in range(2):
        try:
            result = piece.with_name("mouth.json")
            result.unlink(missing_ok=True)
            _run(piece, result, recognizer, threads, progress, cancel, script)
            cues = _read_cues(result)
            if cues is None:
                raise _ChunkFailed("no result")
            unfinished = saved.with_suffix(f".{uuid.uuid4().hex[:8]}.tmp")
            unfinished.write_bytes(result.read_bytes())
            unfinished.replace(saved)
            return cues, False
        except _ChunkFailed as error:
            log.warning("lip sync chunk failed: %s", error)
    progress(1.0)
    return _guess_from_loudness(piece), True


def _guess_from_loudness(piece: Path) -> Cues:
    """Open and close the mouth with the sound. Not saved, so the next run tries properly again."""
    loud = measure_loudness(piece, smooth_seconds=0.03)
    moments = np.arange(0, soundfile.info(piece).duration, 0.08)
    return [(float(t), "XBCD"[int(np.digitize(loud.at(t + 0.04), (0.2, 0.5, 0.8)))]) for t in moments]


def _read_cues(path: Path) -> list[tuple[float, str]] | None:
    try:
        cues = json.loads(path.read_text(encoding="utf-8"))["mouthCues"]
        return [(float(cue["start"]), str(cue["value"])) for cue in cues]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _run(wav: Path, result: Path, recognizer: str, threads: int, progress, cancel: threading.Event, script: str = "") -> None:
    command = [program("rhubarb"), "-r", recognizer, "-f", "json", "--extendedShapes", "GHX", "--machineReadable",
               "--threads", threads, "-o", result, wav.absolute()]  # fmt: skip
    if script:
        words = wav.with_name("script.txt")
        words.write_text(script, encoding="utf-8")
        command[1:1] = ["-d", words]
    try:
        process = start(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    except OSError as error:
        if error.errno == getattr(errno, "EBADARCH", 86):
            raise MouseError("Lip sync needs Apple's free Rosetta add-on. Open Terminal, run "
                             "“softwareupdate --install-rosetta”, then try again.") from None  # fmt: skip
        raise MouseError("The lip sync program could not start. Install Mouse again.") from error
    finished = threading.Event()

    def watch() -> None:
        while not finished.wait(0.05):
            if cancel.is_set():
                process.kill()
                return

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    problem = ""
    try:
        for line in process.stderr:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("type") == "progress":
                progress(min(0.99, float(event["value"])))
            elif event.get("type") == "failure":
                problem = event.get("reason", "")
        process.wait()
    finally:
        finished.set()
        stop(process)
        watcher.join()
    if cancel.is_set():
        raise Cancelled
    if process.returncode != 0:
        raise _ChunkFailed(problem or f"exit code {process.returncode}")
