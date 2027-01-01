"""Runs one part of the tests, each file in a fresh Python: how GitHub's Windows computers share the work.

    python tools/run_tests_part.py 0 6        the first of six parts
"""

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LONGEST = 20 * 60  # seconds for one file
# These take longest, so each part gets one first. The live ones measure speed, so nothing runs beside them.
SLOW = ["cutout", "mouth_set_screen", "opening_and_settings", "export_screen", "app", "mouth_set", "export", "face_screen", "real_screen",
        "moods_screen", "live_voice", "lipsync"]  # fmt: skip


def main(part: int, parts: int) -> int:
    files = sorted((ROOT / "tests").glob("test_*.py"), key=lambda f: (SLOW.index(f.stem[5:]) if f.stem[5:] in SLOW else len(SLOW), f.name))
    wrong = []
    for file in files[part::parts]:
        begin = time.monotonic()
        print(f"\n=== {file.stem}", flush=True)
        try:
            code = subprocess.run([sys.executable, "-m", "pytest", "-q", "--durations=3", str(file)], cwd=ROOT, timeout=LONGEST, env=os.environ).returncode
        except subprocess.TimeoutExpired:
            code = "too slow"
        print(f"=== {file.stem}: {'ok' if code == 0 else f'FAILED ({code})'}, {time.monotonic() - begin:.0f} s", flush=True)
        if code != 0:
            wrong.append(file.stem)
    print(f"\n{'Failed: ' + ', '.join(wrong) if wrong else 'Everything passed.'}")
    return bool(wrong)


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]), int(sys.argv[2])))
