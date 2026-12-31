"""Finds out who plays the face for a whole recording: the user in their own video, or their Mouth Set."""

import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from mouse.film.actor import Actor, VideoActor
from mouse.film.head import HeadTrack, follow_head


@dataclass(frozen=True, eq=False)
class Played:
    head: HeadTrack
    make_actor: Callable[[bool], Actor]  # with whether to mirror
    note: str = ""


def _clock(seconds: float) -> str:
    return f"{int(seconds) // 60}:{seconds % 60:04.1f}"


def play_video(path: Path, seconds: float, progress: Callable[[float], None] = lambda part: None,
               cancel: threading.Event | None = None) -> Played:  # fmt: skip
    head = follow_head(path, seconds, progress, cancel)
    gone = ", ".join(f"{_clock(a)} to {_clock(b)}" for a, b in head.gaps[:3]) + ("…" if len(head.gaps) > 3 else "")
    return Played(head, lambda mirror: VideoActor(path, mirror), f"Your face can’t be seen from {gone}. The object has no face there." if gone else "")
