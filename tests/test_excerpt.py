import numpy as np
import pytest
import soundfile

from mouse.audio.convert import convert_for_analysis
from mouse.audio.excerpt import cut_excerpt, find_speech
from mouse.audio.loudness import Loudness


def make(tmp_path, seconds, speech_at, rate=44100):
    time = np.arange(int(seconds * rate)) / rate
    tone = 0.4 * np.sin(2 * np.pi * 300 * time) * (time >= speech_at)
    source = tmp_path / "můj hlas.wav"
    soundfile.write(source, np.column_stack([tone, tone / 2]), rate)
    convert_for_analysis(source, tmp_path / "a.wav")
    return cut_excerpt(source, tmp_path / "a.wav", tmp_path / "piece.wav")


@pytest.mark.parametrize("seconds, speech_at, start", [(10, 0, 0), (10, 1.5, 0), (30, 12, 11.8), (10, 9, 7), (1.4, 0, 0), (0.05, 0, 0)])
def test_finds_the_first_speech(tmp_path, seconds, speech_at, start):
    excerpt = make(tmp_path, seconds, speech_at)
    assert excerpt.start == pytest.approx(start, abs=0.1)
    assert excerpt.seconds == pytest.approx(min(3, seconds), abs=0.001)
    assert len(excerpt.samples) == round(excerpt.seconds * 48000) and excerpt.samples.shape[1] == 2
    assert soundfile.info(tmp_path / "piece.wav").frames == round(excerpt.seconds * 16000)
    if seconds > 3:  # the sound and the version used for the lips start together
        heard = np.flatnonzero(np.abs(excerpt.samples[:, 0]) > 3000)[0] / 48000
        seen = np.flatnonzero(np.abs(soundfile.read(tmp_path / "piece.wav")[0]) > 0.08)[0] / 16000
        assert heard == pytest.approx(max(0, speech_at - excerpt.start), abs=0.002) and seen == pytest.approx(heard, abs=0.002)


def test_silence_starts_at_the_beginning():
    assert find_speech(Loudness(np.zeros(5000, np.float32))) == 0
