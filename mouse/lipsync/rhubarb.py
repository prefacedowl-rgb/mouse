"""Runs Rhubarb Lip Sync and turns its answer into a mouth timeline."""

import errno
import hashlib
import json
import os
import subprocess
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path

import soundfile

from mouse.core.errors import Cancelled, MouseError
from mouse.core.paths import cache_folder, program
from mouse.core.process import start, stop
from mouse.lipsync.timeline import MouthTimeline

SETTINGS = "rhubarb-1.14.0 GHX v1"  # change this when results would differ


def find_mouth_shapes(
    wav: Path,
    language: str = "en",
    progress: Callable[[float], None] = lambda part: None,
    cancel: threading.Event | None = None,
) -> MouthTimeline:
    """`wav` is the 16 kHz mono file. Unchanged audio is answered from the cache."""
    recognizer = "pocketSphinx" if language.lower().split("-")[0] == "en" else "phonetic"
    info = soundfile.info(wav)
    with wav.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256")
    digest.update(f"{SETTINGS} {recognizer}".encode())
    saved = cache_folder("lipsync") / f"{digest.hexdigest()}.json"
    cues = _read_cues(saved)
    if cues is None:
        with tempfile.TemporaryDirectory(prefix="mouse-") as folder:
            result = Path(folder) / "mouth.json"
            _run(wav, result, recognizer, progress, cancel or threading.Event())
            cues = _read_cues(result)
            if cues is None:
                raise MouseError("The lip sync gave no result. Try again, or try another recording.")
            unfinished = saved.with_suffix(f".{os.getpid()}.tmp")
            unfinished.write_bytes(result.read_bytes())
            unfinished.replace(saved)
    progress(1.0)
    return MouthTimeline.from_cues(cues, info.frames, info.samplerate)


def _read_cues(path: Path) -> list[tuple[float, str]] | None:
    try:
        cues = json.loads(path.read_text(encoding="utf-8"))["mouthCues"]
        return [(float(cue["start"]), str(cue["value"])) for cue in cues]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _run(wav: Path, result: Path, recognizer: str, progress, cancel: threading.Event) -> None:
    command = [program("rhubarb"), "-r", recognizer, "-f", "json", "--extendedShapes", "GHX", "--machineReadable",
               "--threads", max(1, (os.cpu_count() or 2) - 1), "-o", result, wav.absolute()]  # fmt: skip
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
        raise MouseError("The lip sync stopped before it finished. Try again, or try another recording.") from (
            RuntimeError(problem))
