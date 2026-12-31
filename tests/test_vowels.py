"""Rhubarb often guesses a wrong vowel, such as teeth together during "hot". The sound decides."""

import json

import numpy as np
import pytest
import soundfile
from scipy.signal import lfilter

from mouse.lipsync import rhubarb
from mouse.lipsync.rhubarb import find_mouth_shapes
from mouse.lipsync.vowels import check_vowels

RATE = 16000
VOWELS = {"ah": (750, 1200, 2500), "ee": (300, 2250, 2900), "oo": (330, 900, 2400), "oh": (500, 950, 2500)}
RIGHT = {"ah": "CD", "ee": "BCG", "oo": "EF", "oh": "EF"}


def say(vowel: str, seconds: float, size: float = 1.0) -> np.ndarray:
    """A made-up voice: buzzing vocal cords, then the mouth's resonances. `size` above 1 is a smaller speaker."""
    clock = np.arange(round(seconds * RATE))
    sound = np.zeros(len(clock))
    sound[:: round(RATE / (120 * size))] = 1
    sound = lfilter([1], [1, -0.95], sound)
    for pitch, width in zip((*VOWELS[vowel], 3600), (70, 90, 130, 200)):
        near = np.exp(-np.pi * width / RATE)
        sound = lfilter([1], [1, -2 * near * np.cos(2 * np.pi * pitch * size / RATE), near**2], sound)
    return 0.4 * sound / np.abs(sound).max()


def quiet(seconds: float) -> np.ndarray:
    return np.random.default_rng(1).normal(0, 0.0003, round(seconds * RATE))


def shape_at(cues, seconds):
    return [shape for start, shape in cues if start <= seconds][-1]


@pytest.mark.parametrize("size", [0.95, 1.0, 1.2])
def test_a_wrong_vowel_is_corrected(size):
    """Fails without the check: every vowel here is given a mouth that can't make it."""
    order, sound, wrong = ["ah", "ee", "oo", "oh", "ah", "ee"], [quiet(0.3)], [(0.0, "X")]
    for vowel in order:
        wrong.append((sum(map(len, sound)) / RATE, "D" if vowel == "ee" else "B"))
        sound += [say(vowel, 0.25, size), quiet(0.15)]
    cues = check_vowels(wrong, np.concatenate(sound), RATE)
    for (start, _), vowel in zip(wrong[1:], order):
        assert shape_at(cues, start + 0.12) in RIGHT[vowel], vowel
    assert all(b[0] - a[0] >= 0.0449 for a, b in zip(cues, cues[1:]))  # nothing flickers


def test_right_vowels_and_silence_are_left_alone():
    sound = np.concatenate([quiet(0.3), say("ah", 0.25), quiet(0.3), say("ee", 0.25), quiet(0.3)])
    cues = [(0.0, "X"), (0.29, "D"), (0.55, "X"), (0.84, "B"), (1.1, "X")]
    assert check_vowels(cues, sound, RATE) == cues
    assert check_vowels([(0.0, "X")], quiet(2), RATE) == [(0.0, "X")]
    assert check_vowels([(0.0, "X")], np.zeros(RATE), RATE) == [(0.0, "X")]
    assert check_vowels([(0.0, "B")], np.zeros(40), RATE) == [(0.0, "B")]


def test_pa_pa_pa_keeps_every_closed_mouth():
    """Rhubarb closes the lips a little before the sound stops. That is right, and must survive."""
    sound, cues, closed = [quiet(0.2)], [(0.0, "X")], []
    for _ in range(8):
        now = sum(map(len, sound)) / RATE
        cues += [(now, "B"), (now + 0.12, "A")]
        closed.append(now + 0.12)
        sound += [say("ah", 0.18), quiet(0.05)]
    result = check_vowels(cues, np.concatenate(sound), RATE)
    assert [start for start, shape in result if shape == "A"] == closed
    assert sum(shape in "CD" for _, shape in result) >= 8
    assert all(any(shape_at(result, n / 30) == "A" for n in range(int(t * 30), int((t + 0.11) * 30) + 1)) for t in closed)


def test_closed_lips_in_the_middle_of_a_vowel_are_wrong():
    cues = check_vowels([(0.0, "D"), (0.4, "A"), (0.6, "D")], say("ah", 1), RATE)
    assert "A" not in {shape for _, shape in cues}


def test_long_recordings_are_corrected_at_the_right_time(tmp_path, monkeypatch):
    """The whole way through, in pieces: right mouth, within one video frame, from start to end."""
    second = np.concatenate([say("ah", 0.4), quiet(0.6)])
    soundfile.write(tmp_path / "long.wav", np.tile(second, 200), RATE, subtype="PCM_16")

    def teeth_only(piece, result, *rest):
        result.write_text(json.dumps({"mouthCues": [{"start": 0.0, "value": "B"}]}))

    monkeypatch.setattr(rhubarb, "_run", teeth_only)
    mouth = find_mouth_shapes(tmp_path / "long.wav").mouth
    opens = np.array([s / RATE for s, shape, before in zip(mouth.starts, mouth.shapes, "X" + mouth.shapes) if shape in "CD" and before not in "CD"])
    assert len(opens) == 200 and np.abs(opens - np.arange(200)).max() <= 1 / 30
