"""Editing the face: every change the Face Editor can make, with undo.

One drag or slider move is a gesture: begin(), any number of changes, end().
Changes always start from how things were at begin(), so nothing drifts, and the
whole gesture is one step to undo. Distances are in photo pixels.
"""

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace

import numpy as np

from mouse.core.history import History
from mouse.core.placing import CORNERS, HALF_SIZE, Point, apply, can_be_drawn, part_quad, quad_to_quad, transform
from mouse.core.project import Part, default_face, face_scale, object_box

KINDS = ("eye", "ear", "lips", "brow")  # the order the design lists them in
SMALLEST, LARGEST = 30, 220  # percent, for the size slider
_NAMES = {"eye": "eye", "ear": "ear", "brow": "eyebrow", "lips": "Lips"}
_SIDES = {"L": "Left ", "R": "Right ", "": ""}
_DUPLICATE_STEP = 24  # in the design's units
_LOOK = ("shadow", "blend", "opacity")
_POSE = {"size": 100.0, "turn": 0.0, "tilt": 0.0, "lean": 0.0}


@dataclass(frozen=True)
class Guide:
    """A line something has snapped to."""

    axis: str  # x or y
    at: float


@dataclass(frozen=True)
class _State:
    parts: tuple[Part, ...]
    selected: tuple[int, ...]


class FaceEditor:
    def __init__(self, mask: np.ndarray, parts: tuple[Part, ...] | None = None):
        self.history = History()
        self.parts: tuple[Part, ...] = ()
        self.selected: tuple[int, ...] = ()
        self._start: _State | None = None
        self.use_mask(mask)
        self.parts = default_face(mask) if parts is None else parts
        self._new_frame()

    def use_mask(self, mask: np.ndarray) -> None:
        """The cut-out has changed. The face stays where it is."""
        self.height, self.width = mask.shape
        self.scale = face_scale(mask)
        left, top, right, bottom = object_box(mask)
        self.object_middle = (left + right) / 2, (top + bottom) / 2
        self._face = default_face(mask)

    # Choosing parts

    def select(self, chosen: Iterable[int]) -> None:
        self.selected = tuple(sorted(set(chosen)))
        self._new_frame()

    def select_all(self) -> None:
        self.select(range(len(self.parts)))

    def toggle(self, index: int) -> None:
        self.select(set(self.selected) ^ {index})

    @property
    def only(self) -> Part | None:
        """The selected part, if there is exactly one."""
        return self.parts[self.selected[0]] if len(self.selected) == 1 else None

    def name(self, index: int) -> str:
        part = self.parts[index]
        same = [i for i, p in enumerate(self.parts) if (p.kind, p.side) == (part.kind, part.side)]
        number = f" {same.index(index) + 1}" if len(same) > 1 else ""
        return f"{_SIDES[part.side]}{_NAMES[part.kind]}{number}"

    # The frame around the selection, with its handles

    def _new_frame(self) -> None:
        self._pose = dict(_POSE)
        if self.selected:
            points = np.vstack([part_quad(self.parts[i], self.width, self.height) for i in self.selected])
            (left, top), (right, bottom) = points.min(axis=0), points.max(axis=0)
            self._frame = np.array([(left, top), (right, top), (right, bottom), (left, bottom)])

    @property
    def frame(self) -> np.ndarray | None:
        """Four corners around the selection: top left, top right, bottom right, bottom left."""
        if not self.selected:
            return None
        if self.only:
            return part_quad(self.only, self.width, self.height)
        return self._frame

    @property
    def middle(self) -> Point:
        """What sizing and turning go around."""
        if self.only:
            return self.only.x * self.width, self.only.y * self.height
        x, y = self._frame.mean(axis=0)
        return float(x), float(y)

    # Gestures

    @property
    def is_busy(self) -> bool:
        return self._start is not None

    def begin(self) -> None:
        self.end()
        self._start = _State(self.parts, self.selected)
        if self.selected:
            self._start_frame, self._start_middle, self._start_pose = self.frame.copy(), self.middle, dict(self._pose)

    def end(self) -> bool:
        """Finish the gesture. Returns whether it changed anything."""
        before, self._start = self._start, None
        if before is None or before.parts == self.parts:
            return False
        self._remember(before)
        return True

    def cancel(self) -> None:
        """Put everything back as it was at begin()."""
        if self._start is not None:
            self.parts, self._start = self._start.parts, None
            self._new_frame()

    def _remember(self, before: _State) -> None:
        after = _State(self.parts, self.selected)
        self.history.add(lambda: self._go_to(before), lambda: self._go_to(after))

    def _go_to(self, state: _State) -> None:
        self.parts, self.selected = state.parts, state.selected
        self._new_frame()

    def undo(self) -> None:
        self.end()
        self.history.undo()

    def redo(self) -> None:
        self.end()
        self.history.redo()

    def _step(self, change: Callable[[], None]) -> None:
        self.end()
        before = _State(self.parts, self.selected)
        change()
        if self.parts != before.parts:
            self._remember(before)

    def _each(self, change: Callable[[Part], Part]) -> tuple[Part, ...]:
        """Change every selected part, starting from how it was at begin()."""
        parts = self._start.parts
        return tuple(change(part) if i in self.selected else part for i, part in enumerate(parts))

    def _change_plane(self, matrix: np.ndarray, grow: float = 1, turn: float = 0) -> bool:
        """Move the selection by a change of the photo plane, unless that would break a part."""
        if not np.isfinite(matrix).all():
            return False
        parts = self._each(lambda part: transform(part, matrix, self.width, self.height, grow, turn))
        chosen = [parts[i] for i in self.selected]
        if not all(can_be_drawn(p) and -1 <= p.x <= 2 and -1 <= p.y <= 2 for p in chosen):
            return False
        self.parts = parts
        self._frame = apply(matrix, self._start_frame)
        return True

    # Changes during a gesture

    def move(self, dx: float, dy: float, snap: float = 0) -> list[Guide]:
        """Move the selection. Within `snap` pixels it lines up with the object or another part."""
        chosen = [self._start.parts[i] for i in self.selected]
        guides = []
        if snap:
            others = [p for i, p in enumerate(self._start.parts) if i not in self.selected]
            x, y = self._start_middle[0] + dx, self._start_middle[1] + dy
            across = _nearest(x, [self.object_middle[0], *(p.x * self.width for p in others)], snap)
            down = _nearest(y, [self.object_middle[1], *(p.y * self.height for p in others)], snap)
            if across is not None:
                dx += across - x
                guides.append(Guide("x", across))
            if down is not None:
                dy += down - y
                guides.append(Guide("y", down))
        wanted = dx, dy
        dx = _keep_inside(dx / self.width, [p.x for p in chosen]) * self.width
        dy = _keep_inside(dy / self.height, [p.y for p in chosen]) * self.height
        self.parts = self._each(lambda p: replace(p, x=p.x + dx / self.width, y=p.y + dy / self.height))
        self._frame = self._start_frame + (dx, dy)
        return [g for g in guides if (abs(dx - wanted[0]) if g.axis == "x" else abs(dy - wanted[1])) < 0.5]

    def drag_corner(self, corner: int, dx: float, dy: float) -> None:
        """Four-corner tilt: pull one corner of the frame. Stops where a part would break."""

        def pull(part: float) -> bool:
            corners = self._start_frame.copy()
            corners[corner] += (dx * part, dy * part)
            return self._change_plane(quad_to_quad(self._start_frame, corners))

        if pull(1):
            return
        good, bad = 0.0, 1.0
        for _ in range(10):
            half = (good + bad) / 2
            good, bad = (half, bad) if pull(half) else (good, half)
        pull(good)

    def value(self, name: str) -> float:
        """What a slider shows. Several parts together show changes since they were selected."""
        part = self.only
        if name in _LOOK:
            return getattr(self.parts[self.selected[0]], name) * 100
        if part:
            return part.size / self.scale * 100 if name == "size" else getattr(part, name)
        return self._pose[name]

    def set_value(self, name: str, value: float) -> None:
        if name in _LOOK:
            self.parts = self._each(lambda p: replace(p, **{name: value / 100}))
        elif self.only:
            self.parts = self._each(lambda p: replace(p, **{name: value / 100 * self.scale if name == "size" else value}))
        else:
            pose = {**self._start_pose, name: value}
            change = _pose_matrix(pose) @ np.linalg.inv(_pose_matrix(self._start_pose))
            x, y = self._start_middle
            there, back = np.array([[1, 0, x], [0, 1, y], [0, 0, 1.0]]), np.array([[1, 0, -x], [0, 1, -y], [0, 0, 1.0]])
            grow, turn = pose["size"] / self._start_pose["size"], pose["turn"] - self._start_pose["turn"]
            if self._change_plane(there @ change @ back, grow, turn):
                self._pose = pose

    def size_by(self, factor: float) -> None:
        """Size the selection around its middle, from how it was at begin()."""
        start = self._start_value("size")
        self.set_value("size", min(max(LARGEST, start), max(min(SMALLEST, start), start * factor)))

    def turn_by(self, degrees: float, snap: float = 0) -> None:
        """Turn the selection. Within `snap` degrees it stops at every 15."""
        turn = self._start_value("turn") + degrees
        near = round(turn / 15) * 15
        turn = near if abs(turn - near) <= snap else turn
        self.set_value("turn", (turn + 180) % 360 - 180)

    def _start_value(self, name: str) -> float:
        if len(self.selected) != 1:
            return self._start_pose[name]
        part = self._start.parts[self.selected[0]]
        return part.size / self.scale * 100 if name == "size" else getattr(part, name)

    # Changes in one go

    def recolour(self, colour: str | None) -> None:
        self._step(lambda: self._replace_selected(lambda p: replace(p, colour=colour)))

    def _replace_selected(self, change: Callable[[Part], Part]) -> None:
        self.parts = tuple(change(p) if i in self.selected else p for i, p in enumerate(self.parts))

    @property
    def is_tilted(self) -> bool:
        return any(p.corners or p.tilt or p.lean for p in (self.parts[i] for i in self.selected))

    def straighten(self) -> None:
        def change() -> None:
            self._replace_selected(lambda p: replace(p, corners=(), tilt=0, lean=0))
            self._new_frame()

        self._step(change)

    def restyle(self, kinds: Iterable[str], style: str) -> None:
        """Take these kinds of parts from another face set, in that set's own colours."""
        kinds = set(kinds)

        def change() -> None:
            self.parts = tuple(replace(p, style=style, colour=None) if p.kind in kinds else p for p in self.parts)

        self._step(change)

    def style_of(self, kinds: Iterable[str], default: str) -> str | None:
        """The face set all parts of these kinds come from, or None if they differ or there are none."""
        styles = {p.style or default for p in self.parts if p.kind in set(kinds)}
        return styles.pop() if len(styles) == 1 else None

    def add(self, kind: str) -> None:
        """Add a part where the ordinary face has it, on the side that has fewer."""

        def change() -> None:
            sides = [p for p in self._face if p.kind == kind]
            count = {p.side: sum((q.kind, q.side) == (kind, p.side) for q in self.parts) for p in sides}
            part = min(sides, key=lambda p: count[p.side])
            style = next((p.style for p in self.parts if p.kind == kind), None) or next((p.style for p in self.parts), None)
            while any(abs(p.x - part.x) < 0.005 and abs(p.y - part.y) < 0.005 for p in self.parts):
                part = self._stepped(part)
            self.parts += (replace(part, style=style),)
            self.select([len(self.parts) - 1])

        self._step(change)

    def _stepped(self, part: Part) -> Part:
        step = _DUPLICATE_STEP * self.scale * min(self.width, self.height) / 600
        x, y = part.x + step / self.width, part.y + step / self.height
        return replace(part, x=x if x <= 1 else x - 4 * step / self.width, y=y if y <= 1 else y - 5 * step / self.height)

    def duplicate(self) -> None:
        def change() -> None:
            count = len(self.parts)
            self.parts += tuple(self._stepped(self.parts[i]) for i in self.selected)
            self.select(range(count, len(self.parts)))

        if self.selected:
            self._step(change)

    def delete(self) -> None:
        def change() -> None:
            self.parts = tuple(p for i, p in enumerate(self.parts) if i not in self.selected)
            self.select([])

        self._step(change)

    def can_restack(self, step: int) -> bool:
        """Whether the selection can go in front of (1) or behind (-1) another part."""
        count = len(self.selected)
        end = tuple(range(len(self.parts) - count, len(self.parts))) if step > 0 else tuple(range(count))
        return bool(self.selected) and self.selected != end

    def restack(self, step: int) -> None:
        def change() -> None:
            order = list(range(len(self.parts)))
            for index in sorted(self.selected, reverse=step > 0):
                at, other = order.index(index), order.index(index) + step
                if 0 <= other < len(order) and order[other] not in self.selected:
                    order[at], order[other] = order[other], order[at]
            self.parts = tuple(self.parts[i] for i in order)
            frame, pose = self._frame if len(self.selected) > 1 else None, self._pose
            self.selected = tuple(sorted(order.index(i) for i in self.selected))
            if frame is None:
                self._new_frame()
            else:
                self._frame, self._pose = frame, pose

        self._step(change)

    def _partner(self, index: int) -> int | None:
        """The matching part on the other side: first left with first right, and so on."""
        part = self.parts[index]
        if not part.side:
            return None
        mine = [i for i, p in enumerate(self.parts) if (p.kind, p.side) == (part.kind, part.side)]
        other = [i for i, p in enumerate(self.parts) if p.kind == part.kind and p.side not in {part.side, ""}]
        place = mine.index(index)
        return other[place] if place < len(other) else None

    def mirror(self) -> None:
        """One part selected: make its partner match it. Otherwise swap left and right on the whole face."""

        def change() -> None:
            old, partner = self.parts, None if self.only is None else self._partner(self.selected[0])
            if partner is not None:
                self.parts = tuple(_mirrored(self.only, p) if i == partner else p for i, p in enumerate(old))
                return
            pairs = [self._partner(i) for i in range(len(old))]
            self.parts = tuple(_mirrored(p if pair is None else old[pair], p) for p, pair in zip(old, pairs))
            self._new_frame()

        self._step(change)

    def reset(self) -> None:
        """Back to the ordinary face, as when it was first placed."""

        def change() -> None:
            self.parts = self._face
            self.select([])

        self._step(change)


def _pose_matrix(pose: dict[str, float]) -> np.ndarray:
    turn, k, l = math.radians(pose["turn"]), math.tan(math.radians(pose["tilt"])), math.tan(math.radians(pose["lean"]))
    c, s, size = math.cos(turn), math.sin(turn), pose["size"] / 100
    return np.array([[(c - s * k) * size, (c * l - s * (k * l + 1)) * size, 0], [(s + c * k) * size, (s * l + c * (k * l + 1)) * size, 0], [0, 0, 1]])


def _mirrored(look: Part, place: Part) -> Part:
    """`look` as seen in a mirror, standing where `place` is. Turning swaps sides, as in the design."""
    corners = look.corners
    if corners and look.flip == place.flip:
        (a, b), (c, d), (e, f), (g, h) = corners
        corners = ((-c, d), (-a, b), (-g, h), (-e, f))
    return replace(look, side=place.side, x=place.x, y=place.y, flip=place.flip, turn=-look.turn, lean=-look.lean, corners=corners)


def _nearest(value: float, targets: list[float], limit: float) -> float | None:
    best = min(targets, key=lambda t: abs(t - value))
    return best if abs(best - value) <= limit else None


def _keep_inside(change: float, places: list[float]) -> float:
    """Keep the middle of every part on the photo. Parts already outside may come back in."""
    return max(min(change, max(0.0, 1 - max(places))), min(0.0, -min(places)))
