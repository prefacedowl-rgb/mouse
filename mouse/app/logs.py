"""A log file on this computer, for finding out what went wrong. Nothing is ever sent."""

import logging
import platform
import sys
import threading
from collections.abc import Callable
from logging.handlers import RotatingFileHandler
from pathlib import Path

from mouse.core.paths import data_folder

PROBLEM = "Something went wrong inside Mouse. Your work is autosaved. If it happens again, choose Help › Open log folder."


def log_folder() -> Path:
    return data_folder("logs")


def start_logging(show_problem: Callable[[str], None]) -> None:
    """Send every unexpected error to the log, and show the user a plain message instead."""
    handler = RotatingFileHandler(log_folder() / "mouse.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
    logging.info("Mouse started on %s, Python %s", platform.platform(), platform.python_version())

    def note(kind, error, trace):
        if issubclass(kind, KeyboardInterrupt):
            return
        logging.critical("unexpected error", exc_info=(kind, error, trace))
        show_problem(PROBLEM)

    sys.excepthook = note
    threading.excepthook = lambda info: logging.critical(
        "unexpected error in a thread", exc_info=(info.exc_type, info.exc_value, info.exc_traceback)
    )
