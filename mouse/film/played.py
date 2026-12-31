"""Finds out who plays the face for a whole recording: the user in their own video, or their Mouth Set."""

import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile

from mouse.audio.loudness import measure_loudness
from mouse.film import mouth_set
from mouse.film.actor import Actor, VideoActor
from mouse.film.head import HeadTrack, follow_head
from mouse.film.mouth import MouthActor, head_from_voice
from mouse.lipsync.closures import RATE, LipEar, with_closures
from mouse.lipsync.rhubarb import find_mouth_shapes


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


def play_voice(wav: Path, language: str, script: str = "", progress: Callable[[float], None] = lambda part: None,
               cancel: threading.Event | None = None) -> Played:  # fmt: skip
    """`wav` is the 16 kHz mono file. The face comes from the Mouth Set of this computer."""
    mouths = mouth_set.load(progress=lambda part: progress(part * 0.4), cancel=cancel)
    found = find_mouth_shapes(wav, language, lambda part: progress(0.4 + part * 0.6), cancel, script)
    timeline = found.mouth
    ear = LipEar.learn(mouths.sounds[mouth_set.LIPS_SAY], mouths.sounds[mouth_set.TONGUE_SAYS])
    if ear is not None:
        timeline = with_closures(timeline, _hear(ear, wav))
    loudness = measure_loudness(wav, smooth_seconds=0.05)
    note = ""
    if found.guessed:
        note = f"The words from {_clock(found.guessed[0][0])} could not be understood, so the mouth only follows the loudness there."
    return Played(head_from_voice(loudness, timeline.length / timeline.rate), lambda mirror: MouthActor(mouths, timeline, loudness, mirror), note)


def _hear(ear: LipEar, wav: Path) -> list[tuple[float, float]]:
    """A piece at a time, so that an hour of sound doesn't fill the memory."""
    spans, piece, edge = [], 120 * RATE, RATE
    with soundfile.SoundFile(wav) as sound:
        for begin in range(0, len(sound), piece):
            start = max(0, begin - edge)
            sound.seek(start)
            samples = sound.read(begin + piece + edge - start, dtype="float32")
            for first, last in ear.closures(np.asarray(samples)):
                if begin <= start + last * RATE < begin + piece:
                    spans.append((start / RATE + first, start / RATE + last))
    return spans
