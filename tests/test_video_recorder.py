"""Recording a video of the user, with drawn pictures and made-up sound instead of a camera and a microphone."""

import time

import numpy as np
import pytest
import soundfile
from pretend_camera import PretendCamera
from PySide6.QtCore import QTimer
from PySide6.QtMultimedia import QAudioFormat
from test_app import application, rest, until  # noqa: F401 (fixture)

from mouse.audio.convert import convert_for_analysis
from mouse.film.recorder import VideoRecorder
from mouse.film.video import VideoFrames, look_at
from mouse.live import camera as cameras

RATE = 48000


class FlashingCamera(PretendCamera):
    """White for the first 0.3 seconds of every second of the clock."""

    def read(self):
        good, picture = super().read()
        if good and time.monotonic() % 1 < 0.3:
            picture[:] = 255
        return good, picture


class PretendMicrophone(QTimer):
    """A tone while the camera is white. Each piece comes a little late, by a different time, as real ones do."""

    def __init__(self, listener):
        super().__init__(listener)
        self.listener, self.sent = listener, None
        kind = QAudioFormat()
        kind.setSampleRate(RATE)
        kind.setChannelCount(1)
        kind.setSampleFormat(QAudioFormat.SampleFormat.Int16)
        listener.begin(None, kind)
        self.timeout.connect(self.send)
        self.start(20)

    def send(self):
        now = time.monotonic()
        if self.sent is None:
            self.sent = now
            return
        count = int((now - self.sent) * RATE)
        clock = self.sent + np.arange(count) / RATE
        self.sent += count / RATE
        self.listener.receive((12000 * np.sin(clock * 2 * np.pi * 440) * (clock % 1 < 0.3)).astype("<i2").tobytes())


@pytest.fixture
def recorder(application, monkeypatch):
    monkeypatch.setattr(cameras, "ask_permission", lambda answer: answer(True))
    made = VideoRecorder(open_camera=lambda wish: FlashingCamera(size=(640, 360)))
    monkeypatch.setattr(made.listener, "listen", lambda: PretendMicrophone(made.listener))
    yield made
    made.close()
    rest(100)


def test_the_picture_and_the_sound_stay_together(recorder, tmp_path):
    done, problems = [], []
    recorder.finished.connect(done.append)
    recorder.failed.connect(problems.append)
    recorder.open()
    until(lambda: recorder.newest is not None)
    recorder.record(tmp_path / "já कप.mp4")
    rest(4200)
    recorder.finish()
    assert not recorder.is_open
    until(lambda: done or problems)
    assert not problems and [p.name for p in tmp_path.iterdir() if "cache" not in p.name] == ["já कप.mp4"]
    facts = look_at(done[0])
    assert facts.has_picture and facts.has_sound and 3.9 < facts.seconds < 4.6
    with VideoFrames(done[0]) as frames:
        seen = [(when, picture.mean() > 240) for picture, when in iter(frames.read, None)]
    flashes = np.array([b[0] for a, b in zip(seen, seen[1:]) if b[1] and not a[1]])
    convert_for_analysis(done[0], tmp_path / "a.wav")
    samples, rate = soundfile.read(tmp_path / "a.wav")
    loud = np.convolve(np.abs(samples), np.ones(80) / 80, "same") > 0.05
    tones = np.flatnonzero(np.diff(loud.astype(int)) == 1) / rate
    late = np.array([flash - tones[np.abs(tones - flash).argmin()] for flash in flashes])
    assert len(flashes) >= 3 and (np.abs(late) < 0.045).all(), late  # the camera itself only looks 30 times a second


def test_stopping_early_leaves_nothing_behind(recorder, tmp_path):
    recorder.open()
    until(lambda: recorder.newest is not None)
    recorder.record(tmp_path / "me.mp4")
    rest(500)
    recorder.close()
    until(recorder._tidying.ended.is_set)
    assert not recorder.is_open and not list(tmp_path.glob("me*"))


def test_a_refused_camera_says_what_to_do(recorder, monkeypatch):
    monkeypatch.setattr(cameras, "ask_permission", lambda answer: answer(False))
    problems = []
    recorder.failed.connect(problems.append)
    recorder.open()
    until(lambda: problems)
    assert problems == [cameras.REFUSED] and not recorder.is_open
