"""Undo and redo, without a limit."""

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Step:
    undo: Callable[[], None]
    redo: Callable[[], None]


class History:
    def __init__(self):
        self._steps: list[Step] = []
        self._position = 0

    @property
    def can_undo(self) -> bool:
        return self._position > 0

    @property
    def can_redo(self) -> bool:
        return self._position < len(self._steps)

    def add(self, undo: Callable[[], None], redo: Callable[[], None]) -> None:
        """Remember something that has just been done."""
        del self._steps[self._position :]
        self._steps.append(Step(undo, redo))
        self._position += 1

    def undo(self) -> None:
        if self.can_undo:
            self._position -= 1
            self._steps[self._position].undo()

    def redo(self) -> None:
        if self.can_redo:
            self._steps[self._position].redo()
            self._position += 1

    def clear(self) -> None:
        self._steps.clear()
        self._position = 0
