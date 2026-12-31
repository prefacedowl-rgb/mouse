"""Long recordings: splitting, joining, failures, cancelling and saved results."""

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile

from mouse.core.errors import Cancelled, MouseError
from mouse.lipsync import rhubarb
from mouse.lipsync.chunks import split_points, write_chunk
from mouse.lipsync.rhubarb import find_mouth_shapes

RATE = 16000
SECONDS = 250.37


@pytest.fixture
def long_wav(tmp_path):
    """A beep at the start of every second, with silence between."""
    clock = np.arange(int(SECONDS * RATE)) / RATE
    noise = np.random.default_rng(1).normal(0, 0.0003, len(clock))
    sound = 0.4 * np.sin(2 * np.pi * 300 * clock) * (clock % 1 < 0.5) + noise
    soundfile.write(tmp_path / "long.wav", sound, RATE)
    return tmp_path / "long.wav"


def fake_run(piece, result, recognizer, threads, progress, cancel, script=""):
    """Stands in for Rhubarb: open exactly while the chunk is loud."""
    sound, rate = soundfile.read(piece)
    step = rate // 100
    loud = np.abs(sound[: len(sound) // step * step].reshape(-1, step)).max(axis=1) > 0.05
    edges = [0, *(np.flatnonzero(np.diff(loud.astype(int))) + 1)]
    cues = [{"start": int(e) / 100, "value": "D" if loud[e] else "X"} for e in edges]
    result.write_text(json.dumps({"mouthCues": cues}))


def test_chunks_cover_everything_and_cut_in_silence(long_wav, tmp_path):
    points = split_points(long_wav)
    lengths = np.diff(points) / RATE
    assert points[0] == 0 and points[-1] == int(SECONDS * RATE)
    assert len(lengths) == 4 and lengths.min() >= 15 and lengths.max() <= 75
    whole = soundfile.read(long_wav, dtype="int16")[0]
    pieces = []
    for i, (start, end) in enumerate(zip(points, points[1:])):
        write_chunk(long_wav, start, end, tmp_path / f"{i}.wav")
        pieces.append(soundfile.read(tmp_path / f"{i}.wav", dtype="int16")[0])
        if end < points[-1]:
            assert np.abs(whole[end - 1600 : end + 1600]).max() < 200
    assert (np.concatenate(pieces) == whole).all()


def test_short_audio_is_not_split(tmp_path):
    soundfile.write(tmp_path / "a.wav", np.zeros(RATE * 70), RATE)
    assert split_points(tmp_path / "a.wav") == [0, RATE * 70]


def test_nothing_drifts_at_the_joins(long_wav, monkeypatch):
    monkeypatch.setattr(rhubarb, "_run", fake_run)
    steps = []
    result = find_mouth_shapes(long_wav, progress=steps.append)
    mouth = result.mouth
    assert result.guessed == () and mouth.length == int(SECONDS * RATE)
    opens = [s / RATE for s, shape in zip(mouth.starts, mouth.shapes) if shape == "D"]
    closes = [s / RATE for s, shape in zip(mouth.starts, mouth.shapes) if shape == "X"]
    assert np.abs(np.array(opens) - np.arange(251)).max() <= 0.01
    assert np.abs(np.array(closes) - (np.arange(250) + 0.5)).max() <= 0.01
    assert steps == sorted(steps) and steps[-1] == 1.0


def test_a_failed_chunk_is_retried_once(long_wav, monkeypatch):
    calls, lock = {}, threading.Lock()

    def fail_first(piece, *rest):
        with lock:
            calls[piece] = calls.get(piece, 0) + 1
        if calls[piece] == 1:
            raise rhubarb._ChunkFailed("test")
        fake_run(piece, *rest)

    monkeypatch.setattr(rhubarb, "_run", fail_first)
    assert find_mouth_shapes(long_wav).guessed == ()
    assert set(calls.values()) == {2}


def test_a_chunk_that_keeps_failing_follows_loudness(long_wav, monkeypatch):
    second = split_points(long_wav)[1:3]
    length = second[1] - second[0]

    def fail_second(piece, *rest):
        if soundfile.info(piece).frames == length and abs(soundfile.read(piece)[0][0] - first_sample) < 1e-9:
            raise rhubarb._ChunkFailed("test")
        fake_run(piece, *rest)

    first_sample = soundfile.read(long_wav, start=second[0], stop=second[0] + 1)[0][0]
    monkeypatch.setattr(rhubarb, "_run", fail_second)
    result = find_mouth_shapes(long_wav)
    assert result.guessed == ((second[0] / RATE, second[1] / RATE),)
    inside = range(int(second[0] / RATE) + 2, int(second[1] / RATE) - 2)
    assert all(result.mouth.shape_at(t + 0.25) == "D" and result.mouth.shape_at(t + 0.8) == "X" for t in inside)
    # A guess is never saved: the next run does that chunk properly.
    monkeypatch.setattr(rhubarb, "_run", fake_run)
    assert find_mouth_shapes(long_wav).guessed == ()


def test_unchanged_audio_is_not_processed_twice(long_wav, monkeypatch):
    monkeypatch.setattr(rhubarb, "_run", fake_run)
    first = find_mouth_shapes(long_wav)
    monkeypatch.setattr(rhubarb, "_run", lambda *a: pytest.fail("processed again"))
    assert find_mouth_shapes(long_wav) == first


def test_a_missing_program_is_an_error_not_a_guess(long_wav, monkeypatch):
    def missing(name):
        raise MouseError("A part of Mouse is missing")

    monkeypatch.setattr(rhubarb, "program", missing)
    with pytest.raises(MouseError, match="missing"):
        find_mouth_shapes(long_wav)


def test_cancel_stops_every_chunk_quickly(long_wav):
    cancel = threading.Event()
    threading.Timer(1.0, cancel.set).start()
    started = time.monotonic()
    with pytest.raises(Cancelled):
        find_mouth_shapes(long_wav, "en", cancel=cancel)
    assert time.monotonic() - started < 4
    if sys.platform != "win32":
        running = subprocess.run(["ps", "-axo", "ppid,command"], capture_output=True, text=True).stdout
        ours = [line for line in running.splitlines()[1:] if int(line.split()[0]) == os.getpid()]
        assert not [line for line in ours if "rhubarb" in line]


def test_long_audio_tool(tmp_path):
    root = Path(__file__).parents[1]
    target = tmp_path / "long.wav"
    subprocess.run([sys.executable, root / "tools/make_long_audio.py", root / "samples/voice.wav", "0.5", target], check=True)
    assert soundfile.info(target).duration == pytest.approx(30, abs=0.001)
