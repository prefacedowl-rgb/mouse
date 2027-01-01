"""The project being worked on.

It lives in its own working folder, so autosaving only writes the few small
things that change, never the photo or a long recording again. If Mouse stops
unexpectedly, that folder is what gets recovered.
"""

import json
import re
import shutil
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from mouse.animation.moods import MoodSpan
from mouse.core.errors import MouseError
from mouse.core.model import MODEL_TYPES
from mouse.core.photo import Photo, load_photo
from mouse.core.project import Framing, Part, RealFace
from mouse.lipsync.timeline import MouthFix

PHOTO_TYPES = (".jpg", ".jpeg", ".png", ".webp")
OBJECT_TYPES = (*PHOTO_TYPES, *MODEL_TYPES)
VOICE_TYPES = (".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac")
VIDEO_TYPES = (".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi")
FILE_NAME = re.compile(r"(photo|voice)(-[0-9a-f]{8})?\.[a-z0-9]{2,4}")


@dataclass(frozen=True)
class Media:
    file: str  # its name in the working folder
    name: str  # what the user's file was called


@dataclass(frozen=True)
class Edges:
    """Fractions of the photo's shorter side."""

    smooth: float = 0
    feather: float = 0
    grow: float = 0  # less than zero shrinks


@dataclass(frozen=True)
class Content:
    """Everything in a project except pictures and sound."""

    photo: Media | None = None  # or a 3D object
    front: tuple[float, float] = (0.0, 0.0)  # of a 3D object: how far it is turned and tilted, in degrees
    voice: Media | None = None  # a recording, or a video of the user talking
    style: str = "real"  # the user's own face; "drawn" is for projects from before that
    real: RealFace = RealFace()
    language: str = "en"
    script: str = ""  # what is said in the recording, if the user wrote it down
    edges: Edges = Edges()
    parts: tuple[Part, ...] | None = None  # None until the face has been placed
    face_set: str = "paper"
    moods: tuple[MoodSpan, ...] = ()
    mouth_fixes: tuple[MouthFix, ...] = ()  # in samples of the 16 kHz sound
    blinking: float = 0.5
    brow_movement: float = 0.5
    bounce: float = 0.5
    seed: int = 1
    # The video
    file_kind: str = "mp4"  # a key of FORMATS, or png
    quality: str = "1080p"  # how many pixels
    level: str = "balanced"  # how good they look: a key of LEVELS
    most_gb: float = 10.0  # the biggest file allowed; for videos longer than an hour, for each hour
    key_colour: str = "auto"  # auto is the one least like the object
    framing: Framing = Framing()

    @property
    def is_solid(self) -> bool:
        return self.photo is not None and Path(self.photo.file).suffix in MODEL_TYPES

    @property
    def has_video(self) -> bool:
        return self.voice is not None and Path(self.voice.file).suffix in VIDEO_TYPES


@dataclass(eq=False)
class Document:
    folder: Path
    content: Content = Content()
    automatic: np.ndarray | None = None  # the mask the model found
    painted: np.ndarray | None = None  # the same mask with the user's brush strokes
    path: Path | None = None  # the .mouse file, once saved
    revision: int = 0
    saved_revision: int = 0
    _autosaved_revision: int = 0
    _written: dict[str, int] = field(default_factory=dict)
    _photo: Photo | None = None

    @classmethod
    def new(cls, folder: Path) -> "Document":
        folder.mkdir(parents=True)
        return cls(folder)

    @property
    def name(self) -> str:
        if self.path:
            return self.path.stem
        return Path(self.content.photo.name).stem if self.content.photo else "New talking object"

    @property
    def is_changed(self) -> bool:
        return self.revision != self.saved_revision

    def update(self, **changes) -> None:
        content = replace(self.content, **changes)
        if content != self.content:
            self.content = content
            self.revision += 1

    def set_masks(self, automatic: np.ndarray | None, painted: np.ndarray | None) -> None:
        """The arrays must not be changed afterwards."""
        self.automatic, self.painted = automatic, painted
        self.revision += 1

    def media_path(self, media: Media) -> Path:
        return self.folder / media.file

    def copy_photo(self, source: Path) -> tuple[Media, Photo]:
        """Copy a photo in, exactly as it is, without using it yet. This can run in the background."""
        _check_type(source, self._object_types)
        photo = load_photo(source)
        return self._copy_in(source, "photo"), photo

    def use_photo(self, media: Media, photo: Photo) -> None:
        """Everything made from an older photo is cleared."""
        self._photo = photo
        self.update(photo=media, front=(0.0, 0.0), edges=Edges(), parts=None, real=replace(self.content.real, middle=None))
        self.set_masks(None, None)

    def use_front(self, photo: Photo) -> None:
        """Another side of the 3D object is its front now."""
        self._photo = photo
        self.update(front=(photo.solid.turn, photo.solid.tilt), real=replace(self.content.real, middle=None))

    @property
    def _object_types(self) -> tuple[str, ...]:
        return OBJECT_TYPES if self.content.style == "real" else PHOTO_TYPES

    def copy_voice(self, source: Path) -> Media:
        """Copy a recording in without using it yet, so that this can run in the background."""
        return self._copy_in(source, "voice")

    def use_voice(self, media: Media, seconds: float) -> None:
        """Corrected mouths belong to the words of an older recording, so they go. Moods stay where they still fit."""
        if media == self.content.voice:
            return
        moods = tuple(replace(m, end=min(m.end, seconds)) for m in self.content.moods if m.start < seconds)
        self.update(voice=media, mouth_fixes=(), moods=moods)

    def photo(self) -> Photo:
        if self._photo is None:
            if self.content.photo is None:
                raise MouseError("This project has no photo yet. Add one first.")
            self._photo = load_photo(self.media_path(self.content.photo), self.content.front)
        return self._photo

    def _copy_in(self, source: Path, kind: str) -> Media:
        _check_type(source, self._object_types if kind == "photo" else VOICE_TYPES if self.content.style == "drawn" else (*VOICE_TYPES, *VIDEO_TYPES))
        name = f"{kind}-{uuid.uuid4().hex[:8]}{source.suffix.lower()}"
        try:
            shutil.copyfile(source, self.folder / name)
        except FileNotFoundError:
            raise MouseError(f"“{source.name}” was not found. It may have been moved or deleted.") from None
        except OSError:
            (self.folder / name).unlink(missing_ok=True)
            raise MouseError(f"“{source.name}” could not be copied. Check that your disk isn’t full, then try again.") from None
        return Media(name, source.name)

    # Autosave and recovery

    def autosave(self) -> bool:
        """Write what changed to the working folder. Returns whether anything did."""
        if self.revision == self._autosaved_revision:
            return False
        from mouse.core.project_file import content_to_json

        revision = self.revision
        for name, mask in (("automatic.png", self.automatic), ("painted.png", self.painted)):
            if mask is None:
                (self.folder / name).unlink(missing_ok=True)
                self._written.pop(name, None)
            elif self._written.get(name) != id(mask):
                _write_whole(self.folder / name, encode_mask(mask))
                self._written[name] = id(mask)
        session = {
            "content": content_to_json(self.content),
            "path": str(self.path) if self.path else None,
            "changed": self.is_changed,
        }
        _write_whole(self.folder / "session.json", json.dumps(session).encode())
        self._autosaved_revision = revision
        return True

    @classmethod
    def recover(cls, folder: Path) -> "Document | None":
        """The unsaved work in a leftover working folder, or None if there is nothing worth keeping."""
        from mouse.core.project_file import check_masks, content_from_json

        try:
            session = json.loads((folder / "session.json").read_bytes())
            if not session["changed"]:
                return None
            document = cls(folder, content_from_json(session["content"]))
            document.path = Path(session["path"]) if session["path"] else None
            document.automatic, document.painted = (
                decode_mask((folder / name).read_bytes()) if (folder / name).is_file() else None
                for name in ("automatic.png", "painted.png")
            )
            media = [m for m in (document.content.photo, document.content.voice) if m]
            if not media or not all(document.media_path(m).is_file() for m in media):
                return None
            check_masks(document)
        except (OSError, ValueError, KeyError, TypeError, MouseError):
            return None
        document.revision = 1
        return document

    def close(self) -> None:
        """Delete the working folder. Only for work that is saved or not wanted."""
        shutil.rmtree(self.folder, ignore_errors=True)


def _check_type(source: Path, types: tuple[str, ...]) -> None:
    if source.suffix.lower() not in types:
        allowed = ", ".join(t[1:].upper() for t in types if t != ".jpeg")
        raise MouseError(f"“{source.name}” can’t be used here. Choose one of these: {allowed}.")


def encode_mask(mask: np.ndarray) -> bytes:
    return cv2.imencode(".png", mask)[1].tobytes()


def decode_mask(data: bytes) -> np.ndarray:
    mask = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError("not a picture")
    return mask


def _write_whole(path: Path, data: bytes) -> None:
    unfinished = path.with_name(path.name + ".tmp")
    unfinished.write_bytes(data)
    unfinished.replace(path)
