"""Slow work away from the window's own thread, so the window never freezes."""

import logging
import threading
from collections.abc import Callable

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, Slot

from mouse.app.logs import PROBLEM
from mouse.core.errors import Cancelled, MouseError

log = logging.getLogger(__name__)
_running: set["Task"] = set()


class Task(QObject):
    """Runs work(task) in the background. All signals arrive on the window's thread.

    After stop(), nothing more is sent.
    """

    done = Signal(object)
    failed = Signal(str)
    progress = Signal(float)  # 0 to 1, if the work calls show_progress()
    _ended = Signal(object, object)
    _went_on = Signal(float)

    def __init__(self, work: Callable[["Task"], object]):
        super().__init__()
        self._work = work
        self.cancel = threading.Event()
        self.ended = threading.Event()  # the work is over, whatever came of it
        self._ended.connect(self._report)
        self._went_on.connect(self._report_progress)

    def start(self) -> "Task":
        _running.add(self)
        QThreadPool.globalInstance().start(QRunnable.create(self._run))
        return self

    def stop(self) -> None:
        self.cancel.set()

    def show_progress(self, part: float) -> None:
        """For the work to call, from its own thread."""
        self._went_on.emit(part)

    @Slot(float)
    def _report_progress(self, part: float) -> None:
        if not self.cancel.is_set():
            self.progress.emit(part)

    def _run(self) -> None:
        result = problem = None
        try:
            result = self._work(self)
        except Cancelled:
            self.cancel.set()
        except MouseError as error:
            log.warning("%s", error)
            problem = str(error)
        except Exception:
            log.exception("unexpected error in the background")
            problem = PROBLEM
        self.ended.set()
        self._ended.emit(result, problem)

    @Slot(object, object)
    def _report(self, result, problem) -> None:
        _running.discard(self)
        if self.cancel.is_set():
            return
        if problem is None:
            self.done.emit(result)
        else:
            self.failed.emit(problem)


def stop_all() -> None:
    """For closing the app: ask everything to stop, and wait for it."""
    for task in list(_running):
        task.stop()
    QThreadPool.globalInstance().waitForDone(10_000)
