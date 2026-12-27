"""Developer tool: run each cut-out model on photos and save the results.

    python tools/compare_cutouts.py samples/*.jpg

Writes see-through PNGs to out/cutouts/. Models run one after another, each in
its own process, so the speed and memory figures are fair.
"""

import json
import resource
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from mouse.core.photo import load_photo  # noqa: E402
from mouse.cutout.edges import clean_edge_colours  # noqa: E402
from mouse.cutout.model import MODELS, CutoutModel, has_clear_object  # noqa: E402

OUT = ROOT / "out" / "cutouts"


def run_model(name: str, photos: list[Path]) -> None:
    started = time.perf_counter()
    model = CutoutModel(name, ROOT / "assets" / "models")
    print(f"{name}: loaded in {time.perf_counter() - started:.1f}s", flush=True)
    for path in photos:
        rgb = load_photo(path).rgb
        started = time.perf_counter()
        mask = model.find_object(rgb)
        seconds = time.perf_counter() - started
        clean = clean_edge_colours(rgb, mask)
        Image.fromarray(np.dstack([clean, mask])).save(OUT / f"{path.stem}-{name}.png", compress_level=1)
        print(json.dumps({"photo": path.stem, "seconds": round(seconds, 1), "clear": has_clear_object(mask),
                          "object_%": round(float((mask > 127).mean()) * 100, 1),
                          "unsure_%": round(float(((mask > 25) & (mask < 230)).mean()) * 100, 2)}), flush=True)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6)
    print(f"{name}: most memory used {peak:.1f} GB", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--one":
        run_model(sys.argv[2], [Path(p) for p in sys.argv[3:]])
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        for model_name in MODELS:
            subprocess.run([sys.executable, __file__, "--one", model_name, *sys.argv[1:]], check=True)
