"""Live without a camera: the lips follow the microphone, with a drawn person's Mouth Set and made-up sounds."""

import os
import time
from functools import partial

import numpy as np
import pytest
from conftest import needs_card
from drawn_person import LOOKS, RATE, record_set, voice
from PySide6.QtCore import QTimer
from test_app import application, disc, files, rest, until, window  # noqa: F401 (fixtures)
from test_live import Kept

from mouse.film import mouth_set as ms
from mouse.live.engine import Engine, LiveSettings
from mouse.live.voice import LiveVoice, SoundEar
from mouse.render.live import LookSettings
from mouse.ui import go_live


@pytest.fixture(scope="session")
def mouths(tmp_path_factory):
    where = tmp_path_factory.mktemp("live set")
    record_set(where)
    return ms.build(where, ms.takes(where))


@pytest.fixture(scope="session")
def ear(mouths):
    return SoundEar.learn(mouths.sounds)


def play(live, sound, chunk=0.01, rate=RATE):
    """Hands over the sound in small pieces, and gives how far the lips are apart after each."""
    step, gaps = int(chunk * rate), []
    for i in range(0, len(sound), step):
        now = i / rate
        live.hear(sound[i : i + step].astype(np.float32), rate, now)
        gaps.append(ms.gap(live.at(now)[1].straight))
    return np.array(gaps)


def test_each_sound_gets_its_own_mouth(mouths, ear):
    for letter in "ADCEF":
        live = LiveVoice(mouths, ear)
        gaps = play(live, voice(LOOKS[letter][3], 0.5))
        widths = ms.width(live.at(0.5)[1].straight)
        assert gaps[-1] == pytest.approx(ms.gap(mouths.shapes[letter]), abs=0.35), letter
        assert widths == pytest.approx(ms.width(mouths.shapes[letter]), abs=0.5), letter


def test_the_mouth_follows_at_once_and_closes_again(mouths, ear):
    silence, ah = np.zeros(RATE // 2), voice(LOOKS["D"][3], 0.5)
    gaps = play(LiveVoice(mouths, ear), np.concatenate([silence, ah, silence]))
    half = gaps[60:95].max() / 2
    assert gaps[:49].max() < 0.3
    assert np.argmax(gaps > half) - 50 <= 6  # within 0.06 seconds of the first sound
    assert (gaps[100:] < half).argmax() <= 8 and gaps[130:].max() < 0.35


def test_noise_in_the_room_does_not_talk(mouths, ear):
    noise = np.random.default_rng(1).normal(0, 0.002, 3 * RATE)
    live = LiveVoice(mouths, ear)
    assert play(live, noise).max() < 0.4
    said = play(live, np.concatenate([noise[:RATE], voice(LOOKS["D"][3], 0.5) + noise[: RATE // 2], noise[:RATE]]))
    assert said[110:145].max() > 1.2 and said[190:].max() < 0.4


def test_other_sample_rates_and_odd_pieces(mouths, ear):
    live = LiveVoice(mouths, ear)
    for rate in (44100, 16000):
        clock = np.arange(rate // 2) / rate
        ah = np.interp(clock, np.arange(RATE) / RATE, voice(LOOKS["D"][3], 1))
        assert play(live, ah, chunk=0.0137, rate=rate)[-1] > 1.2


def test_the_head_moves_calmly(mouths, ear):
    live = LiveVoice(mouths, ear)
    play(live, voice(LOOKS["D"][3], 1))
    holds = [live.hold(t, LookSettings()) for t in np.arange(1, 60, 1 / 30)]
    sides = np.array([hold.side for hold in holds])
    assert 1 < np.abs(sides).max() < 10 and np.abs(np.diff(sides)).max() < 0.5
    assert live.hold(9, LookSettings(strength=0)).side == 0


def test_too_little_to_learn_from():
    assert SoundEar.learn({}) is None and SoundEar.learn({letter: np.zeros(32000) for letter in "ABCDEFGH"}) is None


@needs_card
def test_the_engine_without_a_camera(mouths, ear):
    y, x = np.mgrid[:400, :500]
    mask = ((((x - 250) / 220) ** 2 + ((y - 200) / 170) ** 2 < 1) * 255).astype(np.uint8)
    kept = Kept()
    engine = Engine(LiveSettings(), np.full((400, 500, 3), 150, np.uint8), mask, open_camera=lambda wish: pytest.fail("no camera is needed"),
                    make_output=lambda: kept, voice=LiveVoice(mouths, ear))  # fmt: skip
    openings = []
    engine.on_mouth = lambda when, gap: openings.append((when, gap))
    engine.start()
    try:
        ah, begin, sent = voice(LOOKS["D"][3], 1), time.monotonic(), 0
        while (now := time.monotonic()) < begin + 4:
            count = int((now - begin) * RATE)
            loud = (now - begin) % 1 > 0.5
            engine.hear((ah[np.arange(sent, count) % RATE] * loud).astype(np.float32), RATE, now)
            sent = count
            time.sleep(0.01)
        readings = engine.readings
        assert readings.fps == pytest.approx(30, abs=2) and readings.has_face and readings.delay < 0.05 and not readings.problem
        gaps = np.array([gap for when, gap in openings if when > begin + 1])
        assert gaps.max() > 1.2 and gaps.min() < 0.35
        assert engine.camera_picture is None and engine.newest[0][..., 3].max() == 255
    finally:
        engine.stop()


def test_the_screen(window, files, monkeypatch, application):  # noqa: F811
    monkeypatch.setattr(go_live, "cut_out", lambda photo: (photo.rgb, disc(photo.rgb.shape, 400, 300, 150)))
    monkeypatch.setattr(go_live.cameras, "ask_permission", lambda answer: pytest.fail("the camera must stay off"))
    monkeypatch.setattr(go_live.GoLive, "make_engine", staticmethod(partial(Engine, make_output=Kept)))
    window.home.live_button.click()
    live = window.live
    live.use_file(files[0])
    until(live.start_button.isEnabled)
    live.sources.option("voice").click()
    assert not live.camera_picker.isVisible() and "camera looks much better" in live._source_help.text() and "microphone" in live.numbers.text()
    live.start_button.click()  # there is no Mouth Set yet
    assert window.stack.currentWidget() is window.mouths and not live.is_live
    window.mouths.back_button.click()
    assert window.stack.currentWidget() is live
    record_set(ms.folder())
    timer = QTimer()

    def listen():
        ah, sent = voice(LOOKS["D"][3], 1).astype(np.float32), [0]
        timer.timeout.connect(lambda: live.listener.heard.emit(np.roll(ah, -sent[0])[:960], RATE, time.monotonic()) or sent.__setitem__(0, sent[0] + 960))
        timer.start(20)

    monkeypatch.setattr(live.listener, "listen", listen)
    live.start_button.click()
    until(lambda: live.is_live and live.stage.pixels is not None and live.engine.readings.fps > 0, 60)
    assert live.stage.sign == "Microphone is on" and live.stage.camera is None
    if os.environ.get("MOUSE_SHOTS"):
        window.grab().save(f"{os.environ['MOUSE_SHOTS']}/voice-live.png")
    live.listener.failed.emit("The microphone stopped.")
    assert not live.is_live and live.note.message == "The microphone stopped."
    timer.stop()
    until(lambda: live._stopping is None)
