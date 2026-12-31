"""The objects that can go live, kept on this computer as cut-out pictures."""

import json
import logging
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from mouse.core.errors import MouseError
from mouse.core.paths import data_folder
from mouse.core.photo import load_photo
from mouse.core.project import object_box
from mouse.render.solid import Solid

log = logging.getLogger(__name__)
MOST = 2048


@dataclass
class LiveObject:
    key: str
    name: str
    size: float = 1.0
    middle: tuple[float, float] | None = None
    front: tuple[float, float] | None = None  # of a 3D object: how far it is turned and tilted

    @property
    def picture(self) -> Path:
        return data_folder("live-objects") / f"{self.key}{'.png' if self.front is None else '.glb'}"

    def load(self) -> tuple[np.ndarray, np.ndarray, Solid | None]:
        """Colours, mask, and the 3D object if it is one."""
        if self.front is not None:
            photo = load_photo(self.picture, self.front)
            return photo.rgb, photo.alpha, photo.solid
        try:
            pixels = cv2.imdecode(np.fromfile(self.picture, np.uint8), cv2.IMREAD_UNCHANGED)
        except OSError:
            pixels = None
        if pixels is None or pixels.ndim != 3 or pixels.shape[2] != 4 or not pixels[..., 3].any():
            raise MouseError(f"“{self.name}” can’t be opened any more. Remove it, then add its photo again.")
        return cv2.cvtColor(pixels[..., :3], cv2.COLOR_BGR2RGB), pixels[..., 3].copy(), None


class Shelf:
    def __init__(self):
        self._file = data_folder("live-objects") / "objects.json"
        self.objects: list[LiveObject] = []
        try:
            for item in json.loads(self._file.read_bytes()):
                key, middle, size = str(item["key"]), item.get("middle"), float(item.get("size", 1))
                if not (key.isalnum() and 0.3 <= size <= 3):
                    continue
                middle = tuple(min(1.0, max(0.0, float(v))) for v in middle) if isinstance(middle, list) and len(middle) == 2 else None
                front = item.get("front")
                front = (min(180.0, max(-180.0, float(front[0]))), min(90.0, max(-90.0, float(front[1])))) if isinstance(front, list) and len(front) == 2 else None
                made = LiveObject(key, str(item["name"])[:200], size, middle, front)
                if made.picture.is_file():
                    self.objects.append(made)
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            log.warning("the live objects could not be read")

    def add(self, name: str, rgb: np.ndarray, mask: np.ndarray) -> LiveObject:
        if not mask.any():
            raise MouseError("No object was found in this photo. Try another one, or cut it out by hand in a project first.")
        left, top, right, bottom = object_box(mask)
        rgb, mask = rgb[top:bottom, left:right], mask[top:bottom, left:right]
        shrink = MOST / max(mask.shape)
        if shrink < 1:
            rgb, mask = (cv2.resize(x, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA) for x in (rgb, mask))
        made = LiveObject(uuid.uuid4().hex, name)
        cv2.imencode(".png", np.dstack([rgb[..., ::-1], mask]))[1].tofile(made.picture)
        self.objects.insert(0, made)
        self.save()
        return made

    def add_solid(self, name: str, model: Path, front: tuple[float, float]) -> LiveObject:
        made = LiveObject(uuid.uuid4().hex, name, front=front)
        try:
            shutil.copyfile(model, made.picture)
        except OSError:
            made.picture.unlink(missing_ok=True)
            raise MouseError(f"“{name}” could not be copied. Check that your disk isn’t full, then try again.") from None
        self.objects.insert(0, made)
        self.save()
        return made

    def remove(self, gone: LiveObject) -> None:
        self.objects.remove(gone)
        gone.picture.unlink(missing_ok=True)
        self.save()

    def save(self) -> None:
        data = [{"key": o.key, "name": o.name, "size": o.size, "middle": o.middle, "front": o.front} for o in self.objects]
        try:
            unfinished = self._file.with_suffix(".tmp")
            unfinished.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            unfinished.replace(self._file)
        except OSError:
            log.exception("the live objects could not be saved")
