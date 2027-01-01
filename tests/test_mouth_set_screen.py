"""The guide of the Mouth Set in the real window, with a drawn person who does what it says."""

import time
from dataclasses import replace

import numpy as np
import pytest
from conftest import NO_CARD, probe
from drawn_face import draw_face
from drawn_person import LOOKS, record_set, syllables, voice
from PySide6.QtCore import QTimer
from PySide6.QtMultimedia import QAudioFormat
from test_app import application, files, rest, until as wait, window  # noqa: F401 (fixtures)
from test_export_screen import export, save_as
from test_moods_screen import FakeSound

from mouse.export.exporter import packet_sizes
from mouse.film import mouth_set as ms
from mouse.live import camera as cameras
from mouse.ui import mouth_set as screens
from mouse.ui.window import Window

RATE = 48000


def until(ready, seconds=180):
    """Recording and finding faces takes long when other tests run at the same time."""
    wait(ready, seconds)


class DrawnPerson:
    """A camera and a microphone in front of somebody who follows the guide."""

    def __init__(self, screen):
        self.screen, self.hides, self.drawn = screen, False, {}
        self.sounds = {shape: voice(look[3], 1) if look[3] else np.zeros(RATE) for shape, look in LOOKS.items()}
        self.sounds |= {ms.LIPS_SAY: syllables(True, 2), ms.TONGUE_SAYS: syllables(False, 2), ms.TALK: syllables(True, 2), ms.BLINK: np.zeros(RATE)}

    def doing(self) -> tuple[str, float]:
        now = self.screen.films.seconds
        for prompt, begin, end in self.screen._plan if now else ():
            if begin + 0.2 <= now < end:
                return prompt.shape, (now - begin) / (end - begin)
        return "X", 0.0

    def isOpened(self):
        return True

    def read(self):
        time.sleep(1 / 30)
        shape, part = self.doing()
        blink = 1.0 if shape == ms.BLINK and 0.3 < part < 0.8 else 0.0
        look = LOOKS["ADBGECFH"[int(part * 40) % 8] if shape in ms.TALKING else "X" if shape == ms.BLINK else shape]
        key = look[0], look[1], look[2], blink, self.hides
        if key not in self.drawn:
            face = draw_face(640, 480, (320, 235), 0.95, mouth=key[0], wide=key[1], teeth=key[2], blink=blink)
            self.drawn[key] = np.full_like(face, 120) if self.hides else face[..., ::-1].copy()
        return True, self.drawn[key].copy()

    def release(self):
        pass

    def listen(self):
        listener = self.screen.films.listener
        kind = QAudioFormat()
        kind.setSampleRate(RATE)
        kind.setChannelCount(1)
        kind.setSampleFormat(QAudioFormat.SampleFormat.Int16)
        listener.begin(None, kind)
        timer, sent = QTimer(listener), [time.monotonic()]

        def send():
            count = int((time.monotonic() - sent[0]) * RATE)
            sound = self.sounds[self.doing()[0]]
            at = (int(sent[0] * RATE) + np.arange(count)) % len(sound)
            sent[0] += count / RATE
            listener.receive((sound[at] * 20000).astype("<i2").tobytes())

        timer.timeout.connect(send)
        timer.start(20)
        return timer


class QuietExcerpt:
    """Silent, and always at its beginning."""

    length = seconds = 0.0

    def start(self, samples, rate):
        self.length = len(samples) / rate

    def stop(self):
        self.length = 0.0


@pytest.fixture
def guide(window, monkeypatch):
    screen = window.mouths
    person = DrawnPerson(screen)
    monkeypatch.setattr(cameras, "ask_permission", lambda answer: answer(True))
    screen.films._extra = {"open_camera": lambda wish: person}
    monkeypatch.setattr(screen.films.listener, "listen", person.listen)
    screen.person = person
    screen.sound = QuietExcerpt()
    yield screen
    screen.leave()
    rest(100)


def record(guide):
    until(lambda: guide.start_button.isEnabled() and guide.films.is_open)
    assert not guide.films.is_recording and guide.stage.is_on
    guide.start_button.click()
    assert guide.stage.sign == "Recording"
    until(lambda: not guide.films.is_open)
    until(lambda: guide.list.isVisible() or guide.stage.card is not None and guide.stage.card.title.startswith("Show"))


def test_from_a_voice_recording_through_the_guide_to_a_video(window, guide, files, tmp_path, monkeypatch):
    monkeypatch.setattr(screens, "PROMPTS", tuple(replace(p, seconds=p.seconds / 2) for p in ms.PROMPTS))
    monkeypatch.setattr(Window, "style", "real")
    window.real.sound = window.export.sound = FakeSound()
    window.home.new_button.click()
    window.use_photo(files[0])
    until(lambda: not window._busy)
    window.photo.next_button.click()
    window.voice.use_file(files[1])
    assert window.stack.currentWidget() is guide and guide.stage.card.title.startswith("Show") and not guide.films.is_open
    guide.open_camera(None)
    record(guide)
    assert ms.is_complete() and guide.set is not None and guide.next_button.isEnabled(), guide.note.message
    guide.next_button.click()
    assert window.stack.currentWidget() is window.voice  # and the recording that was chosen before is opened
    until(window.voice.next_button.isEnabled)
    assert window.voice.script.isVisible() and not guide.films.is_open
    window.voice.script.setPlainText("hello there")
    assert window.document.content.script == "hello there"
    window.voice.next_button.click()
    until(lambda: window.cutout.result is not None)
    window.cutout.next_button.click()
    until(lambda: window.real.is_ready and window.real.stage.pixels is not None)
    window.real.next_button.click()
    until(lambda: window.export.is_ready and window.export._works)
    save_as(monkeypatch, tmp_path / "out.webm")
    window.export._choose(quality="720p", file_kind="webm")
    export(window.export, 300 if NO_CARD else 60)
    found = probe(tmp_path / "out.webm")
    assert "audio" in found and len(packet_sizes(tmp_path / "out.webm")) > 10


def test_one_sound_again_and_deleting_everything(window, guide, monkeypatch):
    record_set(ms.folder())
    before = ms.takes()
    window.show_mouth_set(window.home)
    until(guide.list.isVisible)
    guide.list.option("D").click()
    until(lambda: guide._frames)
    assert guide.sound.length == pytest.approx(3.5, abs=0.3)
    guide.again_button.click()
    record(guide)
    after = ms.takes()
    assert after["D"].file != before["D"].file and {k: v for k, v in after.items() if k != "D"} == {k: v for k, v in before.items() if k != "D"}
    guide.person.hides = True  # nobody in the picture: the old one stays
    guide.list.pick("E")
    guide.again_button.click()
    record(guide)
    assert ms.takes() == after and "can’t be seen" in guide.note.message and len(list(ms.folder().glob("take-*"))) == 2
    guide.again_button.click()
    until(lambda: guide.start_button.isEnabled())
    guide.start_button.click()
    rest(300)
    guide.cancel_button.click()
    until(guide.list.isVisible)
    until(lambda: len(list(ms.folder().glob("take-*"))) == 2)
    monkeypatch.setattr(screens.Question, "ask", lambda self: "delete")
    guide.delete_button.click()
    until(lambda: not list(ms.folder().iterdir()))
    assert not ms.takes() and guide.stage.card.title.startswith("Show") and not guide.next_button.isEnabled()
