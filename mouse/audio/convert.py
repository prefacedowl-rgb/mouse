"""Turns any supported recording into the 16 kHz mono WAV used for analysis."""

import subprocess
import threading
import time
from pathlib import Path

import soundfile

from mouse.core.errors import Cancelled, MouseError
from mouse.core.paths import program
from mouse.core.process import ErrorReader, start, stop

RATE = 16000
# Start at time zero and fill gaps, so analysis and export share one clock.
STEADY_CLOCK = "aresample=async=1:first_pts=0"


def convert_for_analysis(source: Path, target: Path, cancel: threading.Event | None = None) -> int:
    """Write the WAV and return its exact length in samples."""
    if not source.is_file():
        raise MouseError(f"The recording “{source}” was not found. Check the name and folder.")
    process = start(
        [program("ffmpeg"), "-nostdin", "-v", "error", "-y", "-i", source.absolute(), "-map", "0:a:0", "-af", STEADY_CLOCK,
         "-ar", RATE, "-ac", 1, "-c:a", "pcm_s16le", target.absolute()],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )  # fmt: skip
    errors = ErrorReader(process)
    try:
        while process.poll() is None:
            if cancel is not None and cancel.is_set():
                raise Cancelled
            time.sleep(0.02)
    finally:
        stop(process)
    failed = process.returncode != 0 or not target.is_file()
    if failed and "matches no streams" in errors.text():
        raise MouseError(f"“{source.name}” has no sound in it. Choose another recording.")
    length = 0 if failed else soundfile.info(target).frames
    if length == 0:
        raise MouseError(f"“{source.name}” could not be read. It may be damaged, or not a sound file. Try another recording.")
    return length
