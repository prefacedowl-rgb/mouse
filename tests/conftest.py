import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile

from mouse.audio.loudness import Loudness
from mouse.audio.pitch import Pitch
from mouse.core.paths import program
from mouse.core.project import Project, default_face
from mouse.lipsync.timeline import MouthTimeline

RATE = 16000
SPEAKING = [(1.0, 1.4), (3.0, 3.4), (5.0, 5.4)]  # seconds; near the start, middle and end
LENGTH = 6.21  # not a whole number of frames

# GitHub's Windows computers draw without a graphics card, only a few pictures a second. There, the tests check
# what happens but not how fast. Speed on Windows has to be measured on a real PC.
NO_CARD = bool(os.environ.get("MOUSE_NO_GRAPHICS_CARD"))
needs_card = pytest.mark.skipif(NO_CARD, reason="measures speed, which needs a graphics card")


def pytest_collection_modifyitems(items):
    """tools/run_tests.sh runs the two halves of a slow file side by side."""
    half = os.environ.get("MOUSE_TEST_HALF")
    if half:
        items[:] = items[int(half) :: 2]


def peak_memory() -> int:
    """The most memory this program has used so far."""
    if sys.platform != "win32":
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    import ctypes

    counters = (ctypes.c_size_t * 9)()  # PROCESS_MEMORY_COUNTERS: two 32-bit numbers, then PeakWorkingSetSize
    current = ctypes.windll.kernel32.GetCurrentProcess
    current.restype = ctypes.c_void_p
    ctypes.windll.kernel32.K32GetProcessMemoryInfo(ctypes.c_void_p(current()), counters, ctypes.sizeof(counters))
    return counters[1]


@pytest.fixture(autouse=True)
def own_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("MOUSE_CACHE", str(tmp_path / "cache"))


@pytest.fixture
def project():
    return make_project()


def make_project() -> Project:
    """An orange square whose eyes reach past it, opening its mouth during SPEAKING."""
    mask = np.zeros((500, 600), np.uint8)
    mask[100:400, 150:450] = 255
    rgb = np.zeros((500, 600, 3), np.uint8)
    rgb[:] = (230, 140, 40)
    cues = [(0.0, "X")] + [cue for a, b in SPEAKING for cue in ((a, "D"), (b, "X"))]
    levels = np.zeros(int(LENGTH * 100), np.float32)
    for a, b in SPEAKING:
        levels[int(a * 100) : int(b * 100)] = 1
    mouth = MouthTimeline.from_cues(cues, int(LENGTH * RATE), RATE)
    return Project(rgb, mask, default_face(mask, size=2.6), mouth, Loudness(levels), Pitch(6 * levels),
                   blinking=1.0, brow_movement=1.0, bounce=1.0)  # fmt: skip


@pytest.fixture
def beeps(tmp_path) -> Path:
    """Sound that is loud exactly while the project's mouth is open."""
    time = np.arange(int(LENGTH * RATE)) / RATE
    on = sum((time >= a) & (time < b) for a, b in SPEAKING)
    path = tmp_path / "beeps.wav"
    soundfile.write(path, 0.5 * np.sin(2 * np.pi * 440 * time) * on, RATE)
    return path


def probe(path: Path) -> dict:
    out = subprocess.run([program("ffprobe"), "-v", "error", "-show_streams", "-show_format", "-of", "json", path],
                         capture_output=True, check=True).stdout  # fmt: skip
    streams = {s["codec_type"]: s for s in json.loads(out)["streams"]}
    return streams


def decode(path: Path, width: int, height: int) -> np.ndarray:
    # FFmpeg's own VP9 decoder ignores alpha, so WebM must use libvpx.
    decoder = ["-c:v", "libvpx-vp9"] if path.suffix == ".webm" else []
    out = subprocess.run([program("ffmpeg"), "-v", "error", *decoder, "-i", path, "-f", "rawvideo", "-pix_fmt", "rgba", "-"],
                         capture_output=True, check=True).stdout  # fmt: skip
    return np.frombuffer(out, np.uint8).reshape(-1, height, width, 4)


def decode_sound(path: Path) -> np.ndarray:
    out = subprocess.run([program("ffmpeg"), "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(RATE), "-"],
                         capture_output=True, check=True).stdout  # fmt: skip
    return np.frombuffer(out, np.float32)
