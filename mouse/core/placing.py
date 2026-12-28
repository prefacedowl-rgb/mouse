"""Where each part of the face sits on the photo, including its four-corner tilt.

A part is drawn in its own space, with the middle at (0, 0). From there to photo
pixels goes in two steps: the four-corner tilt, then size, turn, tilt and place.
"""

import math
from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from mouse.core.project import Part

# Half the width and height of the box around each kind of part, from the design.
HALF_SIZE = {"eye": (50, 56), "ear": (60, 68), "lips": (76, 46), "brow": (54, 18)}
CORNERS = ((-1, -1), (1, -1), (1, 1), (-1, 1))  # top left, top right, bottom right, bottom left
_REACH = 1.25  # the art stays inside its box times this
_NEAREST, _FLATTEST, _FARTHEST = 0.2, 0.03, 3.0  # limits that keep a tilted part whole

Point = tuple[float, float]


def flat_matrix(part: Part, width: int, height: int) -> np.ndarray:
    """Size, turn, tilt, lean and place, without the four corners. Same sums as the design."""
    turn, k, l = math.radians(part.turn), math.tan(math.radians(part.tilt)), math.tan(math.radians(part.lean))
    c, s = math.cos(turn), math.sin(turn)
    unit = part.size * min(width, height) / 600
    sx, sy = unit * 0.96 * (-1 if part.flip else 1), unit
    return np.array([
        [(c - s * k) * sx, (c * l - s * (k * l + 1)) * sy, part.x * width],
        [(s + c * k) * sx, (s * l + c * (k * l + 1)) * sy, part.y * height],
        [0, 0, 1],
    ])  # fmt: skip


def corner_matrix(part: Part) -> np.ndarray:
    """The four-corner tilt, in the part's own space."""
    if not part.corners:
        return np.eye(3)
    a, b = HALF_SIZE[part.kind]
    flat = [(x * a, y * b) for x, y in CORNERS]
    moved = [((x + dx) * a, (y + dy) * b) for (x, y), (dx, dy) in zip(CORNERS, part.corners)]
    return quad_to_quad(flat, moved)


def full_matrix(part: Part, width: int, height: int) -> np.ndarray:
    return flat_matrix(part, width, height) @ corner_matrix(part)


def quad_to_quad(before: Sequence[Point], after: Sequence[Point]) -> np.ndarray:
    """The perspective change that takes four points to four others."""
    rows, values = [], []
    for (x, y), (u, v) in zip(before, after):
        rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        values += [u, v]
    try:
        return np.append(np.linalg.solve(np.array(rows, float), np.array(values, float)), 1).reshape(3, 3)
    except np.linalg.LinAlgError:
        return np.full((3, 3), np.nan)


def apply(matrix: np.ndarray, points: Sequence[Point]) -> np.ndarray:
    moved = np.column_stack([np.asarray(points, float), np.ones(len(points))]) @ matrix.T
    return moved[:, :2] / moved[:, 2:]


def part_quad(part: Part, width: int, height: int) -> np.ndarray:
    """The four corners of a part, in photo pixels."""
    a, b = HALF_SIZE[part.kind]
    return apply(full_matrix(part, width, height), [(x * a, y * b) for x, y in CORNERS])


def transform(part: Part, change: np.ndarray, width: int, height: int, grow: float = 1, turn: float = 0) -> Part:
    """Move a part by any change of the photo plane. `grow` and `turn` say how much of
    the change is plain size and turning, so that the sliders keep showing it."""
    corners = part_quad(part, width, height)
    middle = full_matrix(part, width, height)[:, 2]
    (x, y), *targets = apply(change, [tuple(middle[:2] / middle[2]), *corners])
    turned = (part.turn + turn + 180) % 360 - 180
    moved = replace(part, x=float(x / width), y=float(y / height), size=part.size * grow, turn=turned, corners=())
    a, b = HALF_SIZE[part.kind]
    own = apply(np.linalg.inv(flat_matrix(moved, width, height)), targets) / (a, b) - CORNERS
    if np.abs(own).max() < 1e-6:
        return moved
    return replace(moved, corners=tuple((float(dx), float(dy)) for dx, dy in own))


def can_be_drawn(part: Part) -> bool:
    """False if the corners cross, or tilt the part so far that it would tear."""
    if not part.corners:
        return True
    matrix = corner_matrix(part)
    if not np.isfinite(matrix).all() or max(abs(v) for corner in part.corners for v in corner) > _FARTHEST:
        return False
    a, b = HALF_SIZE[part.kind]
    depth = [matrix[2] @ (x * a * _REACH, y * b * _REACH, 1) for x, y in CORNERS]
    return bool(min(depth) > _NEAREST and np.linalg.det(matrix) > _FLATTEST)
