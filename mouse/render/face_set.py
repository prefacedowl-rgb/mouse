"""Loads a face set folder: one face.json with the parts and nine mouth shapes."""

import json
import re
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import skia

from mouse.core.errors import MouseError
from mouse.core.paths import FACE_SETS
from mouse.lipsync.timeline import SHAPES

_TOKEN = re.compile(r"[MLHVQCZ]|-?(?:\d+\.?\d*|\.\d+)(?:e-?\d+)?")
_COUNTS = {"M": 2, "L": 2, "H": 1, "V": 1, "Q": 4, "C": 6, "Z": 0}


BEND_WIDTH = 64  # half the width of an ordinary mouth


def parse_path(text: str, bend: float = 0) -> skia.Path:
    """Read the drawing commands M L H V Q C Z (capital letters only).

    `bend` lifts the sides and leaves the middle, which turns up mouth corners.
    """
    tokens = _TOKEN.findall(text)
    if re.sub(r"[\s,]", "", text) != "".join(tokens):
        raise ValueError(f"unsupported drawing commands in {text[:40]!r}")
    path, x, y, command, i = skia.Path(), 0.0, 0.0, "", 0
    while i < len(tokens):
        if tokens[i] in _COUNTS:
            command = tokens[i]
            i += 1
        elif command in ("", "Z"):
            raise ValueError("a drawing must start with a command")
        n = [float(t) for t in tokens[i : i + _COUNTS[command]]]
        i += _COUNTS[command]
        if len(n) != _COUNTS[command]:
            raise ValueError("a drawing command is missing numbers")
        if command == "Z":
            path.close()
            continue
        if command == "H":
            x = n[0]
        elif command == "V":
            y = n[0]
        else:
            x, y = n[-2:]
        n = [v - bend * (n[k - 1] / BEND_WIDTH) ** 2 if k % 2 else v for k, v in enumerate(n)] if command in "MLQC" else n
        lifted = y - bend * (x / BEND_WIDTH) ** 2
        if command == "M":
            path.moveTo(x, lifted)
            command = "L"  # more pairs after a move are lines
        elif command in "LHV":
            path.lineTo(x, lifted)
        elif command == "Q":
            path.quadTo(*n)
        else:
            path.cubicTo(*n)
    return path


@dataclass(frozen=True)
class Layer:
    text: str
    path: skia.Path
    fill: str | None
    stroke: str | None
    width: float
    opacity: float
    move: tuple[float, float]
    gaze: tuple[float, float]
    over_lid: bool


@dataclass(frozen=True)
class Shadow:
    text: str
    path: skia.Path
    stroke_width: float  # 0 means filled


@dataclass(frozen=True)
class Drawing:
    layers: tuple[Layer, ...]
    shadow: Shadow | None

    def bent(self, bend: float) -> "Drawing":
        if not bend:
            return self
        layers = tuple(replace(layer, path=parse_path(layer.text, bend)) for layer in self.layers)
        shadow = self.shadow and replace(self.shadow, path=parse_path(self.shadow.text, bend))
        return Drawing(layers, shadow)

    def bounds(self) -> skia.Rect:
        """Everything this drawing can cover, without its shadow."""
        box = skia.Rect.MakeEmpty()
        for layer in self.layers:
            one = layer.path.computeTightBounds()
            spread = layer.width / 2 if layer.stroke else 0
            box.join(one.makeOutset(spread, spread).makeOffset(*layer.move))
        return box


@dataclass(frozen=True)
class Lid:
    outline: skia.Path
    colour: str
    top: float
    height: float
    open: float
    crease: bool
    line: float
    lash: Layer | None


@dataclass(frozen=True)
class FaceSet:
    name: str
    folder: str  # the name of its folder, which is how projects refer to it
    tints: dict[str, str]
    drawings: dict[str, Drawing]  # eye, ear, brow, and lips-A to lips-X
    lid: Lid

    def drawing(self, kind: str, shape: str) -> Drawing:
        return self.drawings[f"lips-{shape}" if kind == "lips" else kind]


def _layer(data: dict) -> Layer:
    return Layer(data["d"], parse_path(data["d"]), data["fill"], data["stroke"], data["width"], data["opacity"],
                 tuple(data.get("move", (0, 0))), tuple(data.get("gaze", (0, 0))), data.get("over_lid", False))  # fmt: skip


def _drawing(data: dict) -> Drawing:
    shadow = data["shadow"] and Shadow(data["shadow"]["d"], parse_path(data["shadow"]["d"]), data["shadow"]["stroke_width"])
    return Drawing(tuple(_layer(layer) for layer in data["layers"]), shadow)


def face_set_names() -> list[str]:
    """The design's four first, then any folders that were added."""
    first = ["paper", "clay", "ink", "toon"]
    found = sorted(folder.name for folder in FACE_SETS.iterdir() if folder.is_dir() and not folder.name.startswith("."))
    return [name for name in first if name in found] + [name for name in found if name not in first]


@lru_cache(maxsize=64)
def find_face_set(name: str) -> "FaceSet":
    if name not in face_set_names():  # the name may come from a project made by someone else
        raise MouseError(f"The face set “{name}” isn’t on this computer.")
    return load_face_set(FACE_SETS / name)


@lru_cache(maxsize=64)
def load_face_set(folder: Path) -> FaceSet:
    try:
        data = json.loads((folder / "face.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise MouseError(f"The face set “{folder.name}” could not be read.") from None
    parts = data.get("parts", {})
    missing = [kind for kind in ("eye", "ear", "brow", "lips") if kind not in parts]
    missing += [f"mouth shape {s}" for s in SHAPES if s not in parts.get("lips", {}).get("mouths", {})]
    if missing:
        raise MouseError(f"The face set “{folder.name}” is missing: {', '.join(missing)}.")
    try:
        drawings = {kind: _drawing(parts[kind]) for kind in ("eye", "ear", "brow")}
        drawings |= {f"lips-{shape}": _drawing(parts["lips"]["mouths"][shape]) for shape in SHAPES}
        lid = parts["eye"]["lid"]
        eyelid = Lid(parse_path(lid["outline"]), lid["color"], lid["top"], lid["height"], lid["open"], lid["crease"],
                     lid["line"], lid.get("lash") and _layer(lid["lash"]))  # fmt: skip
        tints = {kind: parts[kind]["tint"] for kind in ("eye", "ear", "brow", "lips")}
        return FaceSet(data["name"], folder.name, tints, drawings, eyelid)
    except (KeyError, TypeError, ValueError) as error:
        raise MouseError(f"The face set “{folder.name}” has a mistake in its face.json ({error}).") from error
