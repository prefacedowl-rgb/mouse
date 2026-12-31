"""The Mouth Set: real pictures of the user's own mouth and eyes, taken from a guided recording of about a minute.

It is kept in one folder on this computer: the recordings, which picture was chosen for which sound, and
nothing else. Pictures are found again from the recordings, so any sound can be recorded again on its own.
"""

import json
import logging
import tempfile
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
import soundfile

from mouse.audio.convert import RATE, convert_for_analysis
from mouse.core.errors import Cancelled, MouseError
from mouse.core.paths import data_folder
from mouse.film.video import VideoFrames, look_at
from mouse.tracking.face import Face, FaceTracker

log = logging.getLogger(__name__)
VERSION = 1
BLINK, LIPS_SAY, TONGUE_SAYS, TALK = "blink", "lips", "tongue", "talk"
TALKING = (LIPS_SAY, TONGUE_SAYS, TALK)
REACTION = 0.5  # seconds before somebody does what the screen says
_LARGEST = 640  # pixels across a kept picture


@dataclass(frozen=True)
class Prompt:
    shape: str  # one of Rhubarb's letters, or one of the names above
    name: str
    say: str
    how: str
    seconds: float


PROMPTS = (
    Prompt("X", "Resting", "Say nothing", "Relax your face and look at the camera.", 3.5),
    Prompt(BLINK, "Eyes closed", "Close your eyes, then open them", "Keep them closed for a second.", 4.0),
    Prompt("A", "Closed: M, B, P", "Mmmmm", "Lips together.", 3.5),
    Prompt("D", "Wide: AA", "Aaaaah", "Open wide, as in “father”.", 3.5),
    Prompt("C", "Open: E", "Eeeeh", "As in “bed”.", 3.5),
    Prompt("B", "Teeth: S, T, K", "Ssss-eeee", "Say “see” very slowly, with your teeth nearly together.", 3.5),
    Prompt("E", "Rounded: O", "Ohhhh", "Round lips, as in “go”.", 3.5),
    Prompt("F", "Puckered: OO, W", "Ooooo", "Lips pushed forward, as in “you”.", 3.5),
    Prompt("G", "Teeth on lip: F, V", "Fffff", "Upper teeth on your lower lip.", 3.5),
    Prompt("H", "Tongue up: L", "Lllll", "Tongue behind your upper teeth, mouth a little open.", 3.5),
    Prompt(LIPS_SAY, "Lip sounds", "Pa pee poh, ba bee boh, ma mee moh", "One after another, at your normal speed.", 6.5),
    Prompt(TONGUE_SAYS, "Tongue sounds", "Ta tee toh, da dee doh, ka kee koh, na nee noh, la lee loh", "One after another, at your normal speed.", 9.5),
    Prompt(TALK, "Talking", "The quick brown fox jumps over the lazy dog, five more times!", "Speak normally.", 6.0),
)
BY_SHAPE = {prompt.shape: prompt for prompt in PROMPTS}
SHAPES = tuple(p.shape for p in PROMPTS if len(p.shape) == 1)
SOUNDS = tuple(shape for shape in SHAPES if shape != "X")


class Unclear(MouseError):
    def __init__(self, shapes: list[str]):
        names = " and ".join(f"“{BY_SHAPE[shape].name}”" for shape in shapes[:2]) if len(shapes) < 3 else f"{len(shapes)} of the recordings"
        super().__init__(f"Your face can’t be seen well enough in {names}. Look at the camera, with a light in front of you, and record again.")
        self.shapes = shapes


@dataclass(frozen=True, eq=False)
class Shot:
    """One real picture."""

    picture: np.ndarray
    points: np.ndarray  # (468, 2)
    straight: np.ndarray  # (478, 3)
    shape: str  # which sound it belongs to, or TALK for all


@dataclass(frozen=True)
class Take:
    file: str
    begin: float
    end: float


@dataclass(frozen=True, eq=False)
class MouthSet:
    base: Face  # the resting face, which everything else is drawn over
    picture: np.ndarray
    shapes: dict[str, np.ndarray]  # letter: (478, 3), the straight face making that sound
    mouths: tuple[Shot, ...]
    eyes: tuple[Shot, ...]
    closed: np.ndarray  # (478, 3) with the eyes closed
    sounds: dict[str, np.ndarray] = field(default_factory=dict)  # letter: 16 kHz samples
    notes: dict[str, str] = field(default_factory=dict)  # what could be better


def gap(straight: np.ndarray) -> float:
    """How far the inside of the lips is apart, in centimetres."""
    return float(np.linalg.norm(straight[13] - straight[14]))


def width(straight: np.ndarray) -> float:
    return float(np.linalg.norm(straight[61] - straight[291]))


def eyes_open(straight: np.ndarray) -> float:
    return float((np.linalg.norm(straight[159] - straight[145]) + np.linalg.norm(straight[386] - straight[374])) / 2)


# The folder


def folder() -> Path:
    return data_folder("mouth set")


def takes(where: Path | None = None) -> dict[str, Take]:
    """What has been recorded so far."""
    where = where or folder()
    try:
        data = json.loads((where / "set.json").read_text(encoding="utf-8"))
        if data["version"] != VERSION:
            return {}
        found = {shape: Take(str(t["file"]), float(t["begin"]), float(t["end"])) for shape, t in data["takes"].items() if shape in BY_SHAPE}
        return {s: t for s, t in found.items() if Path(t.file).name == t.file and 0 <= t.begin < t.end < 1e5 and (where / t.file).is_file()}
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        log.warning("the Mouth Set can't be read", exc_info=True)
        return {}


def is_complete(where: Path | None = None) -> bool:
    return set(takes(where)) >= set(BY_SHAPE)


def version(where: Path | None = None) -> str:
    """Changes whenever something is recorded again."""
    return " ".join(sorted(f"{shape}:{take.file}:{take.begin}" for shape, take in takes(where).items()))


def keep(new: dict[str, Take], where: Path | None = None) -> None:
    """Use these recordings from now on, and delete the ones nothing uses any more."""
    where = where or folder()
    everything = takes(where) | new
    data = {"version": VERSION, "takes": {s: {"file": t.file, "begin": t.begin, "end": t.end} for s, t in everything.items()}}
    unfinished = where / "set.json.part"
    unfinished.write_text(json.dumps(data, indent=1), encoding="utf-8")
    unfinished.replace(where / "set.json")
    tidy(where)


def tidy(where: Path | None = None) -> None:
    """Delete recordings that nothing uses, such as cancelled ones."""
    where = where or folder()
    used = {take.file for take in takes(where).values()}
    for old in where.glob("take-*"):
        if old.name not in used:
            try:
                old.unlink(missing_ok=True)
            except OSError:  # Windows still holds it; the next time will do
                log.warning("%s could not be deleted yet", old.name)


def new_take(where: Path | None = None) -> Path:
    return (where or folder()) / f"take-{uuid.uuid4().hex[:8]}.mp4"


def delete(where: Path | None = None) -> None:
    """Everything: the recordings and what was found in them."""
    where = where or folder()
    for item in ("set.json", "set.json.part", *(p.name for p in where.glob("take-*"))):
        (where / item).unlink(missing_ok=True)
    _remembered.clear()


# Finding the best pictures

_remembered: dict[tuple, MouthSet] = {}
_lock = threading.Lock()


def load(where: Path | None = None, progress: Callable[[float], None] = lambda part: None, cancel: threading.Event | None = None) -> MouthSet:
    where = where or folder()
    found = takes(where)
    if missing := [BY_SHAPE[s].name for s in BY_SHAPE if s not in found]:
        raise MouseError(f"The Mouth Set isn’t complete. Record “{missing[0]}” first.")
    key = str(where), tuple(sorted((s, t.file, t.begin, t.end) for s, t in found.items()))
    with _lock:
        if key not in _remembered:
            made = build(where, found, progress, cancel)
            _remembered.clear()
            _remembered[key] = made
        return _remembered[key]


@dataclass(frozen=True, eq=False)
class _Look:
    when: float
    picture: np.ndarray
    face: Face
    sharp: float


def _read(path: Path, parts: list[tuple[str, Take]], step: Callable[[float], None], cancel: threading.Event | None) -> dict[str, list[_Look]]:
    """All pictures of each part of one recording, cut down to the face."""
    found: dict[str, list[_Look]] = {shape: [] for shape, _ in parts}
    tracker, last = FaceTracker(), max(take.end for _, take in parts)
    with VideoFrames(path, hdr=look_at(path).hdr) as frames:
        while (item := frames.read()) is not None and item[1] <= last:
            if cancel is not None and cancel.is_set():
                raise Cancelled
            picture, when = item
            step(when / last)
            shapes = [shape for shape, take in parts if take.begin <= when < take.end]
            if not shapes:
                continue
            face = tracker.track(picture, when)
            if face is not None:
                look = _cut(picture, face, when)
                for shape in shapes:
                    found[shape].append(look)
    return found


def _cut(picture: np.ndarray, face: Face, when: float) -> _Look:
    low, high = face.points.min(axis=0), face.points.max(axis=0)
    room = (high - low).max() * 0.08
    left, top = np.maximum(np.floor(low - room), 0).astype(int)
    right, bottom = np.minimum(np.ceil(high + room), picture.shape[1::-1]).astype(int)
    piece, corner = picture[top:bottom, left:right], np.array([left, top])
    shrink = min(1.0, _LARGEST / max(1, *piece.shape[:2]))
    piece = cv2.resize(piece, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA) if shrink < 1 else piece.copy()
    points = (face.points - corner + 0.5) * shrink - 0.5
    face = replace(face, points=points, middle=(face.middle - corner + 0.5) * shrink - 0.5, scale=face.scale * shrink)
    sharp = float(cv2.Laplacian(cv2.cvtColor(piece, cv2.COLOR_RGB2GRAY), cv2.CV_32F).std())
    return _Look(when, piece, face, sharp)


_LIP = np.array([61, 291, 0, 17, 13, 14, 37, 267, 84, 314, 78, 308, 82, 312, 87, 317])


def _typical(looks: list[_Look]) -> _Look:
    """The one most like the others, sharp, and looking straight ahead."""
    lips = np.array([look.face.straight[_LIP] for look in looks])
    apart = np.sqrt(((lips - np.median(lips, axis=0)) ** 2).sum(axis=2).mean(axis=1))
    blur = 1 - np.array([look.sharp for look in looks]) / max(look.sharp for look in looks)
    turned = np.array([np.linalg.norm(look.face.turn - np.eye(3)) for look in looks])
    shut = np.array([eyes_open(look.face.straight) for look in looks])
    return looks[int(np.argmin(apart + 0.5 * blur + 0.4 * turned + 0.3 * (shut < np.median(shut) * 0.7)))]


def _part(looks: list[_Look], measure: Callable[[np.ndarray], float], lowest: bool, share: float = 0.3) -> list[_Look]:
    values = np.array([measure(look.face.straight) for look in looks]) * (1 if lowest else -1)
    return [looks[i] for i in np.argsort(values)[: max(3, int(len(looks) * share))]]


def _loud(looks: list[_Look], sound: np.ndarray, begin: float) -> list[_Look]:
    """The pictures taken while something was said."""
    level = np.array([np.sqrt(np.mean(sound[max(0, int((k.when - begin - 0.03) * RATE)) : int((k.when - begin + 0.03) * RATE) + 1] ** 2) + 1e-12) for k in looks])
    some = [look for look, loud in zip(looks, level) if loud > np.percentile(level, 90) * 0.25]
    return some if len(some) >= 5 else looks


def _different(looks: list[_Look], start: list[np.ndarray], count: int, least: float = 0.12) -> list[_Look]:
    """Pictures as unlike each other as possible, for the moments between two sounds."""
    lips, chosen = np.array([look.face.straight[_LIP] for look in looks]), []
    nearest = np.min([np.sqrt(((lips - s[_LIP]) ** 2).sum(axis=2).mean(axis=1)) for s in start], axis=0)
    clear = np.array([look.sharp for look in looks]) > np.median([look.sharp for look in looks]) * 0.6
    while len(chosen) < count and (nearest * clear).max() > least:
        best = int(np.argmax(nearest * clear))
        chosen.append(looks[best])
        nearest = np.minimum(nearest, np.sqrt(((lips - lips[best]) ** 2).sum(axis=2).mean(axis=1)))
    return chosen


def build(where: Path, found: dict[str, Take], progress: Callable[[float], None] = lambda part: None,
          cancel: threading.Event | None = None) -> MouthSet:  # fmt: skip
    looks, sounds = {}, {}
    files = sorted({take.file for take in found.values()})
    for i, file in enumerate(files):
        parts = [(shape, take) for shape, take in found.items() if take.file == file]
        looks |= _read(where / file, parts, lambda part, i=i: progress((i + part) / len(files)), cancel)
        for (shape, _), sound in zip(parts, _sounds(where / file, [take for _, take in parts], cancel)):
            sounds[shape] = sound
    if unclear := [shape for shape in BY_SHAPE if len(looks[shape]) < 8]:
        raise Unclear(unclear)
    late = {s: [k for k in looks[s] if k.when > found[s].begin + REACTION] or looks[s] for s in looks}
    rest = _typical(_part(late["X"], eyes_open, lowest=False, share=0.6))
    best = {"X": rest}
    for shape in SOUNDS:
        some = _loud(late[shape], sounds[shape], found[shape].begin)
        if shape == "A":
            some = _part(some, gap, lowest=True)
        elif shape == "D":
            some = _part(some, gap, lowest=False)
        elif shape == "F":
            some = _part(some, width, lowest=True)
        best[shape] = _typical(some)
    shut = _typical(_part(late[BLINK], eyes_open, lowest=True, share=0.12))
    tone = _Tone(rest)
    base = rest.face.straight
    chosen = [(shape, look) for shape, look in best.items()]
    known = [look.face.straight for look in best.values()]
    for shape in SOUNDS:
        if shape != "A":
            chosen += [(shape, look) for look in _different(looks[shape], known[:1] + [best[shape].face.straight], 3)]
    talking = [look for shape in TALKING for look in looks[shape]]
    chosen += [(TALK, look) for look in _different(talking, [look.face.straight for _, look in chosen], 14)]
    open_enough = eyes_open(base)
    blinks = [look for look in looks[BLINK] if eyes_open(look.face.straight) < open_enough * 1.1]
    half = sorted(blinks, key=lambda look: abs(eyes_open(look.face.straight) - (open_enough + eyes_open(shut.face.straight)) / 2))[:1]
    return MouthSet(
        replace(rest.face, seconds=0.0), rest.picture, {shape: look.face.straight for shape, look in best.items()},
        tuple(tone.shot(look, shape) for shape, look in chosen), tuple(tone.shot(look, BLINK) for look in (rest, *half, shut)),
        shut.face.straight, {shape: sounds[shape] for shape in (*SHAPES, *TALKING)}, _notes(best, shut),
    )  # fmt: skip


def _sounds(path: Path, parts: list[Take], cancel: threading.Event | None) -> list[np.ndarray]:
    with tempfile.TemporaryDirectory(prefix="mouse-") as place:
        wav = Path(place) / "sound.wav"
        convert_for_analysis(path, wav, cancel)
        sound = soundfile.read(wav, dtype="float32")[0]
    return [sound[int(take.begin * RATE) : int(take.end * RATE)] for take in parts]


class _Tone:
    """Cameras change their brightness by themselves. This brings all pictures to the look of the resting one."""

    _CHEEKS = np.array([50, 280, 101, 330, 117, 346, 205, 425])

    def __init__(self, rest: _Look):
        self._wanted = self._skin(rest)

    def _skin(self, look: _Look) -> np.ndarray:
        soft = cv2.blur(look.picture, (9, 9))
        x, y = np.clip(look.face.points[self._CHEEKS].round().astype(int), 0, np.array(soft.shape[1::-1]) - 1).T
        return np.median(soft[y, x].astype(float), axis=0) + 2

    def shot(self, look: _Look, shape: str) -> Shot:
        change = np.clip(self._wanted / self._skin(look), 0.75, 1.35)
        picture = look.picture if np.abs(change - 1).max() < 0.02 else np.clip(look.picture * change, 0, 255).astype(np.uint8)
        return Shot(picture, look.face.points[:468], look.face.straight, shape)


def _notes(best: dict[str, _Look], shut: _Look) -> dict[str, str]:
    """What the user could record again for a better result."""
    at = {shape: look.face.straight for shape, look in best.items()}
    notes = {}
    if gap(at["A"]) > 0.3:
        notes["A"] = "Your lips don’t touch here. Press them together."
    if gap(at["D"]) < gap(at["A"]) + 0.8:
        notes["D"] = "Your mouth hardly opens here. Open it wide."
    if gap(at["C"]) < gap(at["A"]) + 0.3:
        notes["C"] = "Your mouth hardly opens here."
    if width(at["F"]) > width(at["X"]) * 0.93:
        notes["F"] = "Push your lips further forward."
    if eyes_open(shut.face.straight) > eyes_open(at["X"]) * 0.55:
        notes[BLINK] = "Your eyes don’t close here."
    return notes
