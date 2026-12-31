"""Plays a Mouth Set to a recording: real pictures of the user's mouth, bent from one sound to the next.

Between two sounds the lips travel from their places in one picture to their places in the other. The picture
used is always one whose own lips are nearly there, so nothing is seen twice, as it would be in a cross-fade.
Everything depends only on the moment asked for: jumping about gives the same pictures as playing.
"""

from bisect import bisect_right
from dataclasses import replace

import numpy as np
from scipy.ndimage import gaussian_filter1d

from mouse.audio.loudness import STEPS_PER_SECOND, Loudness
from mouse.film.head import STEPS, HeadTrack
from mouse.film.mouth_set import TALK, MouthSet, Shot, eyes_open, gap
from mouse.lipsync.timeline import MouthTimeline
from mouse.tracking.face import INNER_LIPS, LEFT_EYE, LIPS, RIGHT_EYE, Face, Layer, head_shape

CHANGE = 0.09  # seconds from one sound to the next, or less if the sounds are short
SHUT = 0.07  # lips that must touch do so for at least two pictures
FIRM = "AG"  # shapes that are always made completely: lips together, and teeth on the lip
_LEAST = {"B": 0.75, "C": 0.45, "D": 0.4, "E": 0.7, "F": 0.8, "H": 0.6}  # how much of a shape shows in the quietest speech
_ALIKE = 0.07  # centimetres
_BLINK = (0.07, 0.04, 0.13)  # closing, closed, opening


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def firm_times(timeline: MouthTimeline) -> tuple[list[float], str]:
    """Where each shape starts, in seconds, with lips-together and teeth-on-lip long enough to be seen."""
    starts, shapes = [s / timeline.rate for s in timeline.starts], timeline.shapes
    ends = [*starts[1:], timeline.length / timeline.rate]
    for i, shape in enumerate(shapes):
        missing = SHUT - (ends[i] - starts[i])
        if shape not in FIRM or missing <= 0:
            continue
        before = ends[i - 1] - starts[i - 1] - 0.04 if i else 0.0
        after = ends[i + 1] - starts[i + 1] - 0.04 if i + 1 < len(shapes) else 0.0
        early = min(max(0.0, before), max(missing / 2, missing - max(0.0, after)))
        late = min(max(0.0, after), missing - early)
        if early > 0:
            starts[i] -= early
            ends[i - 1] = starts[i]
        if late > 0:
            ends[i] += late
            starts[i + 1] = ends[i]
    return starts, shapes


class MouthMove:
    """Which shapes the mouth is between at any moment."""

    def __init__(self, timeline: MouthTimeline):
        self.starts, self.shapes = firm_times(timeline)
        self.end = timeline.length / timeline.rate

    def at(self, seconds: float) -> tuple[str, str, float]:
        """From this shape, to that one, and how far on the way (0 to 1)."""
        i = max(0, bisect_right(self.starts, seconds) - 1)
        for k in (i, i + 1):  # the change into this shape, then the one into the next
            if 0 < k < len(self.shapes):
                begin, stop = self._change(k)
                if begin <= seconds < stop:
                    return self.shapes[k - 1], self.shapes[k], float(_smooth((seconds - begin) / (stop - begin)))
        return self.shapes[i], self.shapes[i], 1.0

    def _change(self, k: int) -> tuple[float, float]:
        at = self.starts[k]
        room_before = (at - self.starts[k - 1]) / 2
        room_after = ((self.starts[k + 1] if k + 1 < len(self.starts) else self.end) - at) / 2
        early, late = CHANGE / 2, CHANGE / 2
        if self.shapes[k] in FIRM and self.shapes[k - 1] not in FIRM:
            early, late = CHANGE * 0.8, 0.0  # closed from the first moment
        elif self.shapes[k - 1] in FIRM and self.shapes[k] not in FIRM:
            early, late = 0.0, CHANGE * 0.8
        return at - min(early, room_before), at + max(min(late, room_after), 1e-6)


def _near(points: tuple[int, ...], full: float, none: float) -> np.ndarray:
    """1 close to these points of an average head, 0 far from them."""
    head = head_shape().points
    away = np.sqrt(((head[:, None, :2] - head[None, list(points), :2]) ** 2).sum(axis=2)).min(axis=1)
    return _smooth((none - away) / (none - full))


class _Album:
    """Finds the pictures nearest to a wanted expression. Never jumps from one to another."""

    def __init__(self, shots: tuple[Shot, ...], places: np.ndarray, amount: np.ndarray, open_by):
        self.shots, self._places, self._amount, self._open_by = shots, places, amount, open_by
        self._known = np.array([shot.straight[places, :2] for shot in shots])
        self._opens = np.array([open_by(shot.straight) for shot in shots])
        self._kinds = [shot.shape for shot in shots]

    def layers(self, wanted: np.ndarray, kinds: dict[str, float]) -> list[Layer]:
        away = np.sqrt(((self._known - wanted[self._places, :2]) ** 2).sum(axis=2).mean(axis=1))
        away += 2.5 * np.maximum(0.0, self._open_by(wanted) - 1.3 * self._opens - 0.05)  # what can't be seen in a closed mouth can't be shown
        away += np.array([0.45 * (1 - kinds.get(kind, 0.45 if kind == TALK else 0.0)) for kind in self._kinds])
        # Pictures as good as the best one, or nearly, share the face. Their shares grow from nothing, so none ever jumps in.
        best = away.min()
        weight = np.clip(1 - (away - best) / (_ALIKE + 0.3 * best), 0, 1) ** 2
        order = np.argsort(-weight, kind="stable")
        order = order[weight[order] > 0.002][:6]
        layers, total = [], 0.0
        for i in order:
            total += weight[i]
            layers.append(Layer(self.shots[i].picture, self.shots[i].points, self._amount * (weight[i] / total)))
        return layers


class Speaker:
    """The user's Mouth Set with any mouth it is told to make, blinking now and then."""

    def __init__(self, mouths: MouthSet, seconds: float, mirror: bool = False):
        self._set = mirrored(mouths) if mirror else mouths
        self._blinks = plan_blinks(seconds)
        inner = np.array(sorted({*LIPS, *INNER_LIPS}))
        eyes = np.array(sorted({*LEFT_EYE, *RIGHT_EYE}))
        self._around_mouth, self._around_eyes = _near(LIPS, 1.9, 3.6), _near((*LEFT_EYE, *RIGHT_EYE), 0.7, 1.5)
        self._around_eyes = self._around_eyes * (1 - self._around_mouth)
        self._mouths = _Album(self._set.mouths, inner, self._around_mouth, gap)
        self._eyes = _Album(self._set.eyes, eyes, self._around_eyes, eyes_open)

    def face(self, mouth: np.ndarray, kinds: dict[str, float], seconds: float) -> tuple[np.ndarray, Face]:
        base = self._set.base.straight
        shut = self.blink(seconds)
        straight = base.copy()
        straight[:468] += self._around_mouth[:, None] * (mouth - base)[:468]
        straight[:468] += self._around_eyes[:, None] * shut * (self._set.closed - base)[:468]
        layers = (*self._eyes.layers(base * (1 - shut) + self._set.closed * shut, {"blink": 1.0}), *self._mouths.layers(mouth, kinds))
        return self._set.picture, replace(self._set.base, seconds=seconds, straight=straight, layers=layers)

    def blink(self, seconds: float) -> float:
        i = bisect_right(self._blinks, seconds) - 1
        since = seconds - self._blinks[i] if i >= 0 else 9.0
        closing, closed, opening = _BLINK
        return float(_smooth(since / closing if since < closing else 1 - (since - closing - closed) / opening))


class MouthActor(Speaker):
    """The user's Mouth Set, speaking a recording."""

    def __init__(self, mouths: MouthSet, timeline: MouthTimeline, loudness: Loudness, mirror: bool = False):
        super().__init__(mouths, timeline.length / timeline.rate, mirror)
        self._move, self._loud = MouthMove(timeline), loudness
        self._given: float | None = None

    def shape(self, name: str, seconds: float) -> np.ndarray:
        """The straight face making this sound, less open when it is said quietly."""
        full = self._set.shapes[name]
        if name not in _LEAST:
            return full
        least = _LEAST[name]
        share = least + (1 - least) * float(_smooth(self._loud.at(seconds) / 0.8))
        return self._set.shapes["A"] * (1 - share) + full * share

    def at(self, seconds: float) -> tuple[np.ndarray, Face] | None:
        if seconds == self._given:
            return None
        self._given = seconds
        before, after, part = self._move.at(seconds)
        wanted = self.shape(before, seconds) * (1 - part) + self.shape(after, seconds) * part
        return self.face(wanted, {before: 1 - part, after: part} if before != after else {after: 1.0}, seconds)

    def close(self) -> None:
        pass


def plan_blinks(seconds: float, seed: int = 0) -> list[float]:
    random = np.random.default_rng((seed, 5))
    starts, now = [], float(random.uniform(1.0, 2.5))
    while now < seconds - 0.3:
        starts.append(now)
        now += float(random.triangular(2.0, 3.4, 6.0))
    return starts


def head_from_voice(loudness: Loudness, seconds: float, seed: int = 0) -> HeadTrack:
    """Small movements that follow the voice: a nod on loud words, and never quite still."""
    count = max(2, int(np.ceil(seconds * STEPS)) + 1)
    clock = np.arange(count) / STEPS
    levels = np.interp(clock, (np.arange(len(loudness.levels)) + 0.5) / STEPS_PER_SECOND, loudness.levels) if len(loudness.levels) else np.zeros(count)
    speech = gaussian_filter1d(levels, 0.12 * STEPS, mode="nearest")
    usual = gaussian_filter1d(levels, 0.9 * STEPS, mode="nearest")
    random = np.random.default_rng((seed, 6))

    def drift(period: float) -> np.ndarray:
        knots = np.arange(-period, seconds + 2 * period, period)
        wave = np.interp(clock, knots, random.normal(0, 1, len(knots)))
        return gaussian_filter1d(np.clip(wave, -2, 2), period * 0.35 * STEPS, mode="nearest")

    alive = 0.35 + 0.65 * np.clip(usual * 2, 0, 1)
    moved = np.zeros((count, 6), np.float32)
    moved[:, 0] = 5.0 * drift(1.7) * alive
    moved[:, 1] = 7.0 * (speech - usual) + 2.0 * drift(1.3) * alive
    moved[:, 2] = 2.6 * drift(2.1) * alive
    moved[:, 3] = 0.35 * drift(2.3) * alive
    moved[:, 4] = 0.5 * (usual - speech)
    return HeadTrack(moved, np.ones(count, np.float32))


def mirrored(mouths: MouthSet) -> MouthSet:
    """Left and right swapped, points included, so that everything else stays the same."""
    twin = _twins()
    turned: dict[int, np.ndarray] = {}

    def flip(picture: np.ndarray) -> np.ndarray:
        return turned.setdefault(id(picture), np.ascontiguousarray(picture[:, ::-1]))

    def points(places: np.ndarray, picture: np.ndarray) -> np.ndarray:
        other = places[twin[: len(places)]]
        return np.column_stack([picture.shape[1] - 1 - other[:, 0], other[:, 1]])

    def straight(places: np.ndarray) -> np.ndarray:
        return places[twin] * (-1, 1, 1)

    def shot(one: Shot) -> Shot:
        return Shot(flip(one.picture), points(one.points, one.picture), straight(one.straight), one.shape)

    base, side = mouths.base, np.diag([-1.0, 1.0, 1.0])
    face = Face(base.seconds, points(base.points, mouths.picture), straight(base.straight), side @ base.turn @ side,
                np.array([mouths.picture.shape[1] - 1 - base.middle[0], base.middle[1]]), base.scale)  # fmt: skip
    return replace(mouths, base=face, picture=flip(mouths.picture), shapes={k: straight(v) for k, v in mouths.shapes.items()},
                   mouths=tuple(map(shot, mouths.mouths)), eyes=tuple(map(shot, mouths.eyes)), closed=straight(mouths.closed))  # fmt: skip


def _twins() -> np.ndarray:
    """For each of the 478 points, the one on the other side of the face."""
    head = head_shape().points
    away = ((head[:, None] * (-1, 1, 1) - head[None]) ** 2).sum(axis=2)
    pairs = away.argmin(axis=1)
    iris = np.array([473, 476, 475, 474, 477, 468, 471, 470, 469, 472])
    return np.concatenate([pairs, iris])
