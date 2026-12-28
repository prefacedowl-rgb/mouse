"""Runs the cut-out model as its own program.

The model needs several gigabytes for a few seconds. In a separate program all
of it is given back at the end, Cancel works at once, and running out of
memory can't close Mouse itself.
"""

import sys
import traceback
from pathlib import Path

import cv2
import numpy as np

from mouse.core.errors import MouseError
from mouse.core.paths import MODELS
from mouse.cutout.model import CutoutModel


def main(arguments: list[str]) -> int:
    name, photo, target = arguments
    try:
        mask = CutoutModel(name, MODELS).find_object(np.load(photo, allow_pickle=False))
    except MouseError as error:
        sys.stderr.buffer.write(str(error).encode())
        return 3
    except Exception:  # in the packaged Windows app, an error left alone opens a box, and Mouse would wait for it
        sys.stderr.write(traceback.format_exc())
        return 1
    Path(target).write_bytes(cv2.imencode(".png", mask)[1].tobytes())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
