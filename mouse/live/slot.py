"""Hands things from one thread to the next. Only the newest is kept, so nothing can queue up."""

import threading


class Slot:
    def __init__(self):
        self._item = None
        self._there = threading.Condition()
        self.dropped = 0

    def put(self, item) -> None:
        with self._there:
            self.dropped += self._item is not None
            self._item = item
            self._there.notify()

    def take(self, wait: float):
        """The newest item, or None if nothing came within `wait` seconds."""
        with self._there:
            if self._item is None:
                self._there.wait(wait)
            item, self._item = self._item, None
            return item
