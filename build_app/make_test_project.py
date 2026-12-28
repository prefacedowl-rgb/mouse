"""Makes a small .mouse project for trying the packaged app: make_test_project.py test.mouse"""

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import soundfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mouse.core.document import Document  # noqa: E402
from mouse.core.project import default_face  # noqa: E402
from mouse.core.project_file import save_project  # noqa: E402

target = Path(sys.argv[1])
target.parent.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory() as folder:
    document = Document.new(Path(folder) / "project")
    media, photo = document.copy_photo(ROOT / "samples" / "box.jpg")
    document.use_photo(media, photo)
    document.use_voice(document.copy_voice(ROOT / "samples" / "voice.wav"), soundfile.info(ROOT / "samples" / "voice.wav").duration)
    mask = np.zeros(photo.rgb.shape[:2], np.uint8)
    height, width = mask.shape
    cv2.ellipse(mask, (width // 2, height // 2), (width // 3, height // 3), 0, 0, 360, 255, -1, cv2.LINE_AA)
    document.set_masks(mask, mask.copy())
    document.update(parts=default_face(mask))
    save_project(document, target)
    document.close()
