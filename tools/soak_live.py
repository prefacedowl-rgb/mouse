"""Runs live mode for a long time with a pretend camera and writes down speed and memory.

    .venv/bin/python tools/soak_live.py 120        minutes

A line for every minute goes to out/soak.csv. After a third of the time the "camera" is unplugged for ten seconds.
"""

import csv
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from pretend_camera import PretendCamera  # noqa: E402

from mouse.live.engine import Engine, LiveSettings  # noqa: E402
from mouse.live.outputs import Syphon, obs_output  # noqa: E402


def memory() -> float:
    """What this program uses now, in MB."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        numbers = (ctypes.c_size_t * 10)(80)
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        kernel.K32GetProcessMemoryInfo(kernel.GetCurrentProcess(), numbers, 80)
        return numbers[2] / 1e6
    import os

    return int(subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True).stdout) / 1e3


def main(minutes: float) -> None:
    y, x = np.mgrid[:900, :1200]
    mask = ((((x - 600) / 560) ** 2 + ((y - 450) / 420) ** 2 < 1) * 255).astype(np.uint8)
    rgb = np.dstack([170 + 30 * np.sin(x / 40), 130 + 20 * np.cos(y / 30), np.full(x.shape, 80.0)]).astype(np.uint8)
    camera = PretendCamera(30, unplugged=(minutes * 20, minutes * 20 + 10))
    make = (lambda: Syphon("Mouse endurance test")) if sys.platform == "darwin" else obs_output
    engine = Engine(LiveSettings(), rgb, mask, open_camera=lambda wish: camera, make_output=make).start()
    (ROOT / "out").mkdir(exist_ok=True)
    begin = time.monotonic()
    with open(ROOT / "out" / "soak.csv", "w", newline="") as file:
        lines = csv.writer(file)
        lines.writerow(["minute", "fps", "delay ms", "slowest ms", "dropped", "memory MB", "problem"])
        for minute in range(round(minutes) + 1):
            time.sleep(max(0.0, begin + 10 + minute * 60 - time.monotonic()))
            now = engine.readings
            lines.writerow([minute, f"{now.fps:.1f}", f"{now.delay * 1000:.1f}", f"{now.slowest * 1000:.1f}", now.dropped, f"{memory():.0f}", now.problem or ""])
            file.flush()
    engine.stop()


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 120)
