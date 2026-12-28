import threading

import numpy as np
import pytest
import soundfile

from mouse.audio.convert import RATE, convert_for_analysis
from mouse.audio.loudness import measure_loudness
from mouse.core.errors import Cancelled, MouseError
from mouse.lipsync.rhubarb import find_mouth_shapes
from mouse.lipsync.timeline import MouthTimeline


def noise(seconds, volume=0.3):
    return np.random.default_rng(1).normal(0, volume, int(seconds * 44100)).clip(-1, 1)


def test_timeline_has_no_gaps_or_overlaps():
    line = MouthTimeline.from_cues([(0.0, "X"), (0.5, "A"), (0.5, "B"), (0.7, "B"), (0.9, "C"), (9, "D")], RATE, RATE)
    assert line.starts == (0, RATE // 2, round(0.9 * RATE)) and line.shapes == "XBC"
    assert [line.shape_at(t) for t in (0, 0.49999, 0.5, 0.95, 1.0, 5)] == list("XXBCXX")
    for starts, shapes in (((1,), "A"), ((0, 0), "AB"), ((0, 5), "A"), ((0,), "Z"), ((0, RATE), "AB")):
        with pytest.raises(ValueError):
            MouthTimeline(starts, shapes, RATE, RATE)


@pytest.mark.parametrize("name", ["my voice.wav", "मेरी आवाज़.wav", "મારો અવાજ.wav", "příliš žluťoučký kůň.wav"])
def test_file_names(tmp_path, name):
    folder = tmp_path / name.replace(".wav", " folder")
    folder.mkdir()
    soundfile.write(folder / name, noise(0.5), 44100)
    assert convert_for_analysis(folder / name, folder / "out.wav") == RATE // 2


@pytest.mark.parametrize("language", ["en", "hi"])
@pytest.mark.parametrize("seconds", [0.05, 0.6])
def test_very_short_sound(tmp_path, seconds, language):
    soundfile.write(tmp_path / "a.wav", noise(seconds), 44100)
    length = convert_for_analysis(tmp_path / "a.wav", tmp_path / "b.wav")
    line = find_mouth_shapes(tmp_path / "b.wav", language).mouth
    assert line.length == length and line.starts[0] == 0


def test_silence_rests_the_mouth(tmp_path):
    soundfile.write(tmp_path / "a.wav", np.zeros(44100 * 2), 44100)
    convert_for_analysis(tmp_path / "a.wav", tmp_path / "b.wav")
    assert measure_loudness(tmp_path / "b.wav").is_silent
    assert set(find_mouth_shapes(tmp_path / "b.wav").mouth.shapes) <= {"X", "A"}


def test_damaged_and_missing_sound(tmp_path):
    (tmp_path / "bad.mp3").write_bytes(b"\x00garbage" * 500)
    for name in ("bad.mp3", "missing.mp3"):
        with pytest.raises(MouseError, match=name):
            convert_for_analysis(tmp_path / name, tmp_path / "b.wav")


def test_cancel_and_cache(tmp_path):
    soundfile.write(tmp_path / "a.wav", noise(3), 44100)
    convert_for_analysis(tmp_path / "a.wav", tmp_path / "b.wav")
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(Cancelled):
        find_mouth_shapes(tmp_path / "b.wav", "cs", cancel=cancel)
    first = find_mouth_shapes(tmp_path / "b.wav", "cs")
    steps = []
    assert find_mouth_shapes(tmp_path / "b.wav", "cs", steps.append) == first and steps[-1] == 1.0


def test_loudness_is_smooth_and_follows_the_voice(tmp_path):
    sound = np.concatenate([noise(1, 0.001), noise(1), noise(1, 0.001)])
    soundfile.write(tmp_path / "a.wav", sound, 44100)
    convert_for_analysis(tmp_path / "a.wav", tmp_path / "b.wav")
    loud = measure_loudness(tmp_path / "b.wav")
    assert loud.at(1.5) > 0.8 and loud.at(0.3) < 0.1 and loud.at(-5) < 0.1 and loud.at(99) < 0.1
    assert np.abs(np.diff(loud.levels)).max() < 0.05
