"""Fixing a cut-out by hand: brushes, edge controls, undo and redo. Knows nothing about screens."""

import zlib
from dataclasses import dataclass

import numpy as np

from mouse.core.document import Edges
from mouse.core.history import History
from mouse.cutout.edges import clean_edge_colours, clean_reach
from mouse.cutout.mask import adjust_edges, edge_reach


@dataclass(frozen=True)
class Area:
    """A box of pixels: x from left up to right, y from top up to bottom."""

    left: int
    top: int
    right: int
    bottom: int

    @property
    def slices(self) -> tuple[slice, slice]:
        return slice(self.top, self.bottom), slice(self.left, self.right)

    @property
    def is_empty(self) -> bool:
        return self.right <= self.left or self.bottom <= self.top

    def grown(self, by: int, shape: tuple[int, ...]) -> "Area":
        return Area(max(0, self.left - by), max(0, self.top - by), min(shape[1], self.right + by), min(shape[0], self.bottom + by))

    def joined(self, other: "Area | None") -> "Area":
        if other is None:
            return self
        return Area(min(self.left, other.left), min(self.top, other.top), max(self.right, other.right), max(self.bottom, other.bottom))


def finish(rgb: np.ndarray, painted: np.ndarray, edges: Edges) -> tuple[np.ndarray, np.ndarray]:
    """The final (colours, mask) for a painted mask."""
    mask = adjust_edges(painted, edges.smooth, edges.feather, edges.grow)
    if mask is painted:
        mask = painted.copy()  # so that painting never changes both
    return clean_edge_colours(rgb, mask), mask


class CutoutEditor:
    def __init__(self, rgb: np.ndarray, automatic: np.ndarray, painted: np.ndarray, edges: Edges = Edges()):
        self.rgb = rgb
        self.automatic = automatic
        self.painted = painted.copy()
        self.edges = edges
        self.colours, self.mask = finish(rgb, painted, edges)
        self.history = History()
        self.version = 0  # goes up with every change
        self._coverage: np.ndarray | None = None

    # Painting

    def start_stroke(self, keep: bool, radius: float, softness: float) -> None:
        self._keep, self._radius, self._softness = keep, max(0.5, radius), softness
        self._before = self.painted.copy()
        self._coverage = np.zeros_like(self.painted)
        self._last: tuple[float, float] | None = None
        self._touched: Area | None = None

    def stroke_to(self, x: float, y: float) -> Area:
        """Paint up to a point, in photo pixels. Returns the area that now looks different."""
        x0, y0 = self._last or (x, y)
        self._last = (x, y)
        reach = self._radius + 1
        area = Area(int(min(x, x0) - reach), int(min(y, y0) - reach), int(max(x, x0) + reach) + 2, int(max(y, y0) + reach) + 2)
        area = area.grown(0, self.painted.shape)
        if area.is_empty:
            return area
        rows, columns = np.ogrid[area.top : area.bottom, area.left : area.right]
        px, py = columns + 0.5 - x0, rows + 0.5 - y0
        dx, dy = x - x0, y - y0
        along = np.clip((px * dx + py * dy) / max(dx * dx + dy * dy, 1e-9), 0, 1)
        distance = np.hypot(px - along * dx, py - along * dy)
        fade = max(1.0, self._radius * self._softness)
        strength = np.clip((self._radius + 0.5 - distance) / fade, 0, 1)
        strength = strength * strength * (3 - 2 * strength)
        coverage = self._coverage[area.slices]
        np.maximum(coverage, np.rint(strength * 255).astype(np.uint8), out=coverage)
        before = self._before[area.slices].astype(np.int32)
        goal = 255 if self._keep else 0
        self.painted[area.slices] = before + (goal - before) * coverage.astype(np.int32) // 255
        self._touched = area.joined(self._touched)
        self.version += 1
        return self._refresh(area, clean=False)

    def end_stroke(self) -> Area | None:
        """Finish the stroke, and make it one undo step."""
        area, before, self._coverage = self._touched, self._before, None
        if area is None or (before[area.slices] == self.painted[area.slices]).all():
            return None
        old, new = (zlib.compress(m[area.slices].tobytes(), 1) for m in (before, self.painted))
        self.history.add(lambda: self._put(area, old), lambda: self._put(area, new))
        return self._refresh(area)

    @property
    def is_painting(self) -> bool:
        return self._coverage is not None

    # Whole-picture changes. The caller must run finish() and pass the result to use().

    def set_edges(self, edges: Edges, before: Edges | None = None) -> None:
        """`before` is where a slider drag began, and makes the whole drag one undo step."""
        old = self.edges if before is None else before
        self._set_edges(edges)
        if before is not None and old != edges:
            self.history.add(lambda: self._set_edges(old), lambda: self._set_edges(edges))

    def replace(self, automatic: np.ndarray, painted: np.ndarray, edges: Edges) -> None:
        old = self._packed()
        self._unpack(automatic, painted, edges)
        new = self._packed()
        self.history.add(lambda: self._restore(old), lambda: self._restore(new))

    def reset(self) -> None:
        """Back to the automatic cut-out."""
        self.replace(self.automatic, self.automatic, Edges())

    def use(self, colours: np.ndarray, mask: np.ndarray) -> None:
        self.colours, self.mask = colours, mask

    def _set_edges(self, edges: Edges) -> None:
        self.edges = edges
        self.version += 1

    def _unpack(self, automatic: np.ndarray, painted: np.ndarray, edges: Edges) -> None:
        self.automatic, self.painted, self.edges = automatic, painted.copy(), edges
        self.version += 1

    def _packed(self) -> tuple:
        return self.automatic, zlib.compress(self.painted.tobytes(), 1), self.edges

    def _restore(self, state: tuple) -> None:
        automatic, packed, edges = state
        self._unpack(automatic, np.frombuffer(zlib.decompress(packed), np.uint8).reshape(automatic.shape), edges)

    def _put(self, area: Area, packed: bytes) -> None:
        shape = area.bottom - area.top, area.right - area.left
        self.painted[area.slices] = np.frombuffer(zlib.decompress(packed), np.uint8).reshape(shape)
        self.version += 1

    def _refresh(self, area: Area, clean: bool = True) -> Area:
        """Bring the final mask, and then the colours, up to date around a painted area."""
        shape, side, edges = self.painted.shape, min(self.painted.shape), self.edges
        reach = edge_reach(side, edges.smooth, edges.feather, edges.grow)
        changed = area.grown(reach, shape)
        source = changed.grown(reach, shape)
        piece = adjust_edges(self.painted[source.slices], edges.smooth, edges.feather, edges.grow, side)
        self.mask[changed.slices] = piece[_inside(changed, source)]
        if clean:
            changed = changed.grown(clean_reach(side), shape)
            source = changed.grown(clean_reach(side), shape)
            colours = clean_edge_colours(self.rgb[source.slices], self.mask[source.slices], side)
            self.colours[changed.slices] = colours[_inside(changed, source)]
        return changed


def _inside(area: Area, outer: Area) -> tuple[slice, slice]:
    return (slice(area.top - outer.top, area.bottom - outer.top), slice(area.left - outer.left, area.right - outer.left))
