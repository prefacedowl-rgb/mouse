"""Saving and opening .mouse files.

A .mouse file is a zip holding project.json, the photo, the recording, and the
cut-out: the mask that was found, and the same mask after painting.
Version 2 added the cut-out. Files without one still open, and the cut-out
step then runs for them. Version 3 added four-corner tilt, opacity, and parts
from different face sets. Version 4 added corrected mouth shapes.
Version 5 added the choices for the video. Version 6 added real faces and
videos of the user, and took away ears: older projects open without them.
Version 7 added 3D objects. Version 8 added small kinds of video and the
largest size allowed.
"""

import json
import math
import os
import shutil
import uuid
import zipfile
import zlib
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np

from mouse.animation.moods import MOODS, MoodSpan
from mouse.core.document import FILE_NAME, OBJECT_TYPES, PHOTO_TYPES, VIDEO_TYPES, VOICE_TYPES, Content, Document, Edges, Media, decode_mask, encode_mask
from mouse.core.errors import MouseError
from mouse.core.placing import can_be_drawn
from mouse.core.project import QUALITIES, SHAPE_RATIOS, Framing, Part, RealFace, object_box
from mouse.export.formats import FORMATS, LEVELS
from mouse.export.key_colour import KEY_COLOURS
from mouse.lipsync.timeline import MouthFix

VERSION = 8
SUFFIX = ".mouse"
MASKS = {"automatic": "cutout-automatic.png", "painted": "cutout-painted.png"}
JSON_LIMIT, PICTURE_LIMIT = 50_000_000, 500_000_000
SLIDERS = ("blinking", "brow_movement", "bounce")
SPARE_BYTES = 50_000_000
MOST_PARTS = 1000
LONGEST_SCRIPT = 200_000  # letters: more than two hours of speech
ZOOMS, MOST_SHIFT = (0.1, 3.0), 0.5  # the middle of the object stays inside the frame
MOST_LATER = 500  # milliseconds
MOST_GB = (0.05, 1000.0)
REAL_NUMBERS = ("size", "eyes", "mouth", "nose", "match", "softness", "brightness", "strength")
MOST_MOODS, MOST_FIXES = 20_000, 500_000


class _Wrong(ValueError):
    """Something in the file is not as it should be."""


def content_to_json(content: Content) -> dict:
    return {
        "photo": asdict(content.photo) if content.photo else None,
        "front": list(content.front),
        "voice": asdict(content.voice) if content.voice else None,
        "style": content.style,
        "real": asdict(content.real),
        "language": content.language,
        "script": content.script,
        "edges": asdict(content.edges),
        "face": {"set": content.face_set, "parts": None if content.parts is None else [asdict(part) for part in content.parts]},
        "moods": [asdict(mood) for mood in content.moods],
        "mouth_fixes": [[fix.start, fix.end, fix.shape] for fix in content.mouth_fixes],
        "sliders": {name: getattr(content, name) for name in SLIDERS},
        "seed": content.seed,
        "video": {"kind": content.file_kind, "quality": content.quality, "level": content.level, "most_gb": content.most_gb, "key_colour": content.key_colour, **asdict(content.framing)},
    }


def content_from_json(data: dict) -> Content:
    """Check every value, because the file may be damaged or made by someone else."""
    face, sliders = _get(data, "face", dict, {}), _get(data, "sliders", dict, {})
    edges, video = _get(data, "edges", dict, {}), _get(data, "video", dict, {})
    seed = _get(data, "seed", int, 1)
    if seed < 0:
        raise _Wrong("seed")
    front = _get(data, "front", list, [0, 0])
    if len(front) != 2:
        raise _Wrong("front")
    style = _one_of(data, "style", ("real", "drawn"), "drawn")  # files from before version 6 don't say
    kind = _one_of(video, "kind", (*FORMATS, "png"), "mp4")
    return Content(
        photo=_media(data.get("photo"), "photo", OBJECT_TYPES if style == "real" else PHOTO_TYPES),
        front=tuple(_number({"front": value}, "front", -180, 180, 0) for value in front),
        voice=_media(data.get("voice"), "voice", (*VOICE_TYPES, *VIDEO_TYPES)),
        style=style,
        real=_real(_get(data, "real", dict, {})),
        language=_text(_get(data, "language", str, "en"), 20),
        script=_text(_get(data, "script", str, ""), LONGEST_SCRIPT),
        edges=Edges(_number(edges, "smooth", 0, 0.2, 0), _number(edges, "feather", 0, 0.2, 0), _number(edges, "grow", -0.2, 0.2, 0)),
        parts=_parts(face.get("parts"), data.get("version", VERSION)),
        face_set=_text(_get(face, "set", str, "paper"), 100),
        moods=_moods(_get(data, "moods", list, [])),
        mouth_fixes=_fixes(_get(data, "mouth_fixes", list, [])),
        seed=seed,
        file_kind="mp4" if kind == "mov" else kind,  # the very large kind is never chosen from the start
        quality=_one_of(video, "quality", QUALITIES, "1080p"),
        level=_one_of(video, "level", LEVELS, "balanced"),
        most_gb=_number(video, "most_gb", *MOST_GB, 10),
        key_colour=_one_of(video, "key_colour", ("auto", *KEY_COLOURS), "auto"),
        framing=Framing(_one_of(video, "shape", SHAPE_RATIOS, "fit"), _number(video, "zoom", *ZOOMS, 1),
                        _number(video, "shift_x", -MOST_SHIFT, MOST_SHIFT, 0), _number(video, "shift_y", -MOST_SHIFT, MOST_SHIFT, 0)),
        **{name: _number(sliders, name, 0, 1, 0.5) for name in SLIDERS},
    )  # fmt: skip


def _get(data: dict, key: str, kind: type, default):
    value = data.get(key, default)
    if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
        raise _Wrong(key)
    return value


def _one_of(data: dict, key: str, known, default: str) -> str:
    value = _get(data, key, str, default)
    if value not in known:
        raise _Wrong(key)
    return value


def _number(data: dict, key: str, low: float, high: float, default: float) -> float:
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or not low <= value <= high:
        raise _Wrong(key)
    return value


def _text(value: str, longest: int) -> str:
    if len(value) > longest:
        raise _Wrong("text")
    return value


def _media(data, kind: str, types: tuple[str, ...]) -> Media | None:
    if data is None:
        return None
    if not isinstance(data, dict):
        raise _Wrong(kind)
    file, name = _get(data, "file", str, ""), _text(_get(data, "name", str, ""), 1000)
    if not FILE_NAME.fullmatch(file) or not file.startswith(kind) or Path(file).suffix not in types:
        raise _Wrong("file name")
    return Media(file, name)


def _parts(data, version) -> tuple[Part, ...] | None:
    if data is None or (data == [] and version < 3):  # before version 3, an empty list meant "not placed yet"
        return None
    if not isinstance(data, list) or len(data) > MOST_PARTS:
        raise _Wrong("parts")
    return tuple(_part(item) for item in data if not (isinstance(item, dict) and item.get("kind") == "ear"))


def _part(data) -> Part:
    if not isinstance(data, dict) or data.get("kind") not in {"eye", "brow", "lips"} or data.get("side") not in {"L", "R", ""}:
        raise _Wrong("part")
    colour = data.get("colour")
    if colour is not None and not (isinstance(colour, str) and len(colour) == 7 and colour[0] == "#" and _is_hex(colour[1:])):
        raise _Wrong("colour")
    style = data.get("style")
    if style is not None and not isinstance(style, str):
        raise _Wrong("style")
    part = Part(
        data["kind"], data["side"],
        _number(data, "x", -5, 5, 0.5), _number(data, "y", -5, 5, 0.5), _number(data, "size", 0.01, 100, 1),
        _number(data, "turn", -3600, 3600, 0), _number(data, "tilt", -90, 90, 0), _number(data, "lean", -90, 90, 0),
        _get(data, "flip", bool, False), colour, _number(data, "shadow", 0, 1, 0.45), _number(data, "blend", 0, 1, 0.08),
        _number(data, "opacity", 0, 1, 1.0), style and _text(style, 100), _corners(data.get("corners", [])),
    )  # fmt: skip
    if not can_be_drawn(part):
        raise _Wrong("corners")
    return part


def _corners(data) -> tuple[tuple[float, float], ...]:
    if not isinstance(data, list) or len(data) not in {0, 4} or any(not isinstance(c, list) or len(c) != 2 for c in data):
        raise _Wrong("corners")
    return tuple(tuple(_number({"corner": value}, "corner", -10, 10, 0) for value in corner) for corner in data)


def _real(data: dict) -> RealFace:
    middle = data.get("middle")
    if middle is not None:
        if not isinstance(middle, list) or len(middle) != 2:
            raise _Wrong("middle")
        middle = tuple(_number({"middle": value}, "middle", 0, 1, 0.5) for value in middle)
    later = _get(data, "later", int, 0)
    if abs(later) > MOST_LATER:
        raise _Wrong("later")
    usual = RealFace()
    sizes = {name: _number(data, name, 0, 3, getattr(usual, name)) for name in REAL_NUMBERS}
    return RealFace(**sizes, has_nose=_get(data, "has_nose", bool, True), mirror=_get(data, "mirror", bool, False), middle=middle, later=later)


def _is_hex(text: str) -> bool:
    return all(c in "0123456789abcdefABCDEF" for c in text)


def _moods(data: list) -> tuple[MoodSpan, ...]:
    if len(data) > MOST_MOODS:
        raise _Wrong("moods")
    moods = sorted((_mood(item) for item in data), key=lambda mood: mood.start)
    if any(a.end > b.start for a, b in zip(moods, moods[1:])):
        raise _Wrong("moods overlap")
    return tuple(moods)


def _fixes(data: list) -> tuple[MouthFix, ...]:
    if len(data) > MOST_FIXES or any(not isinstance(item, list) or [type(value) for value in item] != [int, int, str] for item in data):
        raise _Wrong("mouth fixes")
    fixes = sorted((MouthFix(*item) for item in data), key=lambda fix: fix.start)
    if any(a.end > b.start for a, b in zip(fixes, fixes[1:])):
        raise _Wrong("mouth fixes overlap")
    return tuple(fixes)


def _mood(data) -> MoodSpan:
    if not isinstance(data, dict) or data.get("mood") not in MOODS:
        raise _Wrong("mood")
    start = _number(data, "start", 0, 1e7, 0)
    return MoodSpan(start, _number(data, "end", start, 1e7, start), data["mood"])


def check_masks(document: Document) -> None:
    """Both masks must match the photo, or be missing together."""
    masks = [m for m in (document.automatic, document.painted) if m is not None]
    if masks and (len(masks) != 2 or any(m.shape != document.photo().rgb.shape[:2] for m in masks)):
        raise _Wrong("cut-out size")


def save_project(document: Document, target: Path) -> int:
    """Write the .mouse file and return the revision that was saved.

    The old file is only replaced once the new one is complete. The caller must
    not change `document` meanwhile, except through its own methods.
    """
    revision, content = document.revision, document.content
    masks = {"automatic": document.automatic, "painted": document.painted}
    packed, media = content, []
    for kind in ("photo", "voice"):
        item = getattr(content, kind)
        if item:
            inside = kind + Path(item.file).suffix
            media.append((document.media_path(item), inside))
            packed = replace(packed, **{kind: Media(inside, item.name)})
    data = {"app": "Mouse", "version": VERSION, **content_to_json(packed), "cutout": masks["painted"] is not None}
    unfinished = target.with_name(f".{target.stem}-{uuid.uuid4().hex[:8]}.part")
    try:
        needed = sum(path.stat().st_size for path, _ in media) + SPARE_BYTES
        if shutil.disk_usage(target.parent).free < needed:
            raise MouseError(f"There isn’t enough disk space to save. Free up about {needed / 1e6:.0f} MB, or choose another disk.")
        with zipfile.ZipFile(unfinished, "w", zipfile.ZIP_STORED, allowZip64=True) as archive:
            archive.writestr("project.json", json.dumps(data, ensure_ascii=False, indent=1), zipfile.ZIP_DEFLATED)
            for path, inside in media:
                archive.write(path, inside)
            for kind, mask in masks.items():
                if mask is not None:
                    archive.writestr(MASKS[kind], encode_mask(mask))
        with open(unfinished, "rb+") as finished:
            os.fsync(finished.fileno())
        os.replace(unfinished, target)
    except OSError:
        raise MouseError(f"“{target.name}” could not be saved. Check the folder still exists, or choose another one.") from None
    finally:
        unfinished.unlink(missing_ok=True)
    return revision


def open_project(source: Path, folder: Path) -> Document:
    """Unpack into the new working folder `folder`. It is removed again if anything is wrong."""
    if not source.is_file():
        raise MouseError(f"“{source.name}” was not found. It may have been moved or deleted.")
    document = Document.new(folder)
    try:
        with zipfile.ZipFile(source) as archive:
            data = json.loads(_read(archive, "project.json", JSON_LIMIT))
            if not isinstance(data, dict) or data.get("app") != "Mouse":
                raise _Wrong("not a Mouse project")
            version = _get(data, "version", int, 0)
            if version > VERSION:
                raise MouseError(f"“{source.name}” was made with a newer Mouse. Update Mouse to open it.")
            if version < 1:
                raise _Wrong("version")
            document.content = content_from_json(data)
            for media in (document.content.photo, document.content.voice):
                if media:
                    _unpack(archive, media.file, folder)
            if document.content.photo and _get(data, "cutout", bool, False):
                document.automatic, document.painted = (decode_mask(_read(archive, MASKS[k], PICTURE_LIMIT)) for k in MASKS)
                check_masks(document)
        if document.content.photo:
            document.photo()  # a damaged photo should be reported now
        document.path = source
        return document
    except MouseError:
        document.close()
        raise
    except OSError:
        document.close()
        raise MouseError(f"“{source.name}” could not be opened. Check that your disk isn’t full, then try again.") from None
    except (zipfile.BadZipFile, zlib.error, ValueError, KeyError, TypeError, RuntimeError, NotImplementedError, EOFError, RecursionError, cv2.error):
        document.close()
        raise MouseError(f"“{source.name}” is damaged, or isn’t a Mouse project. Try another copy of it.") from None


def _read(archive: zipfile.ZipFile, name: str, limit: int) -> bytes:
    if archive.getinfo(name).file_size > limit:
        raise _Wrong("too big")
    with archive.open(name) as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise _Wrong("too big")
    return data


def _unpack(archive: zipfile.ZipFile, name: str, folder: Path) -> None:
    """Copy one file whose name was already checked. Paths stored in the zip are never used."""
    size = archive.getinfo(name).file_size
    if shutil.disk_usage(folder).free < size + SPARE_BYTES:
        raise MouseError(f"There isn’t enough disk space to open this. Free up about {(size + SPARE_BYTES) / 1e6:.0f} MB and try again.")
    with archive.open(name) as stream, open(folder / name, "wb") as target:
        shutil.copyfileobj(stream, target, 1 << 20)


def make_thumbnail(rgb: np.ndarray, mask: np.ndarray | None, width: int = 400, height: int = 300) -> bytes:
    """A see-through PNG of the object, or of the whole photo if it isn't cut out yet."""
    if mask is None:
        mask = np.full(rgb.shape[:2], 255, np.uint8)
    if mask.any():
        left, top, right, bottom = object_box(mask)
        rgb, mask = rgb[top:bottom, left:right], mask[top:bottom, left:right]
    scale = min(width / rgb.shape[1], height / rgb.shape[0])
    size = max(1, round(rgb.shape[1] * scale)), max(1, round(rgb.shape[0] * scale))
    picture = cv2.resize(np.dstack([rgb[..., ::-1], mask]), size, interpolation=cv2.INTER_AREA)
    return cv2.imencode(".png", picture)[1].tobytes()
