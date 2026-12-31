"""Turns any supported recording into the 16 kHz mono WAV used for analysis."""

import shutil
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
# FFmpeg 9.1 has three methods. "nmr", its usual one, and "twoloop" never finish with some sounds; "fast" does with all that were tried.
AAC = ("-c:a", "aac", "-aac_coder", "fast", "-b:a", "192k")


def convert_for_analysis(source: Path, target: Path, cancel: threading.Event | None = None) -> int:
    """Write the WAV and return its exact length in samples."""
    return _convert(source, target, ["-ar", RATE, "-ac", 1, "-c:a", "pcm_s16le"], cancel)


def convert_for_listening(source: Path, target: Path, rate: int, seconds: float, cancel: threading.Event | None = None) -> int:
    """Write a FLAC in the recording's own quality that can be played from any moment at once."""
    needed = seconds * rate * 4 + 50_000_000
    if shutil.disk_usage(target.parent).free < needed:
        raise MouseError(f"There isn’t enough disk space to play this recording. Free up about {needed / 1e6:.0f} MB, then try again.")
    return _convert(source, target, ["-ar", rate, "-ac", 2, "-c:a", "flac", "-sample_fmt", "s16", "-compression_level", 0], cancel)


def _convert(source: Path, target: Path, sound: list, cancel: threading.Event | None) -> int:
    if not source.is_file():
        raise MouseError(f"The recording “{source}” was not found. Check the name and folder.")
    process = start(
        [program("ffmpeg"), "-nostdin", "-v", "error", "-y", "-i", source.absolute(), "-map", "0:a:0", "-af", STEADY_CLOCK,
         *sound, target.absolute()],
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
