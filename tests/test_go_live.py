"""The Go Live screen, with a pretend camera and a pretend microphone."""

from functools import partial

import numpy as np
import pytest
from pretend_camera import PretendCamera
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtTest import QTest
from conftest import NO_CARD
from test_app import answers, application, disc, files, make_project, middle, rest, until, window  # noqa: F401
from test_live import Kept
from test_live_parts import say_pa

from mouse.live.engine import Engine, Readings
from mouse.ui import go_live
from mouse.ui.live_guide import PAGES, Guide, KeysDialog, SyncDialog


@pytest.fixture
def live(window, files, monkeypatch):  # noqa: F811
    monkeypatch.setattr(go_live.cameras, "ask_permission", lambda answer: answer(True))
    monkeypatch.setattr(go_live, "cut_out", lambda photo: (photo.rgb, disc(photo.rgb.shape, 400, 300, 150)))
    monkeypatch.setattr(go_live.GoLive, "make_engine", staticmethod(partial(Engine, open_camera=lambda wish: PretendCamera(30), make_output=Kept)))
    window.home.live_button.click()
    screen = window.live
    assert window.stack.currentWidget() is screen and not screen.start_button.isEnabled() and screen.stage.card
    yield screen
    screen.stop()
    until(lambda: screen._stopping is None or screen._stopping.ended.is_set())


def begin(screen, files):  # noqa: F811
    screen.use_file(files[0])
    until(screen.start_button.isEnabled)
    screen.start_button.click()
    until(lambda: screen.engine and screen.engine.readings.has_face and screen.stage.pixels is not None)


def test_from_photo_to_live_and_back(window, live, files, monkeypatch):  # noqa: F811
    begin(live, files)
    assert live.object.name == "můj hrnek कप" and live.stage.card is None and live.start_button.text() == "Stop"
    until(lambda: live.stage.camera is not None)
    live.hide_camera.click()
    until(lambda: live.stage.camera is None)
    live.to_window.click()
    until(lambda: live.output.pixels is not None)
    corner = live.output.grab().toImage().pixelColor(3, 3)
    assert (corner.red(), corner.green(), corner.blue()) == (0, 177, 64)
    live.colours.option("magenta").click()
    assert live.output.colour == (255, 0, 255)
    live.press_key("hide")
    until(lambda: not live.engine.newest[0][..., 3].any())
    live.press_key("hide")
    asked = answers(monkeypatch, "cancel", "stop")
    live.back_button.click()
    assert live.is_live and window.stack.currentWidget() is live  # a stream never ends by accident
    window.close()
    assert not live.is_live and live.output is None and window.stack.currentWidget() is window.home and len(asked) == 2


def test_dragging_moves_the_face_and_is_remembered(live, files):  # noqa: F811
    begin(live, files)
    spot = middle_of(live.stage)
    QTest.mousePress(live.stage, Qt.MouseButton.LeftButton, pos=spot)
    QTest.mouseRelease(live.stage, Qt.MouseButton.LeftButton, pos=spot)
    assert live.object.middle == pytest.approx((0.5, 0.5), abs=0.01)
    live.sliders["size"].slider.setValue(130)
    assert live.engine.settings.look.size == 1.3
    live.nose.click()
    assert live.engine.settings.look.nose == 0
    kept = go_live.Shelf().objects[0]
    assert kept.size == 1.3 and kept.middle == live.object.middle


def middle_of(stage):
    return stage.picture_box().center().toPoint()


def test_changing_quality_starts_again_by_itself(live, files):  # noqa: F811
    begin(live, files)
    first = live.engine
    live.qualities.option("light").click()
    until(lambda: live.engine is not None and live.engine is not first and live.engine.newest is not None)
    assert live.engine.newest[0].shape == (540, 960, 4)


def test_a_project_gives_its_cut_out(window, live, files, tmp_path):  # noqa: F811
    from mouse.core.project_file import save_project

    make_project(window, files)
    save_project(window.document, tmp_path / "hrnek.mouse")
    window._drop_document()
    window.show_screen(live)
    live.use_file(tmp_path / "hrnek.mouse")
    until(lambda: live.object is not None and live._cutting is None)
    assert live.object.name == "hrnek"
    live.use_file(tmp_path / "missing.mouse")
    until(lambda: live._cutting is None)
    assert live.note.message
    live.remove_button.click()
    assert live.object is None and live.stage.card and not live.start_button.isEnabled()


def test_no_permission_says_what_to_do(live, files, monkeypatch):  # noqa: F811
    live.use_file(files[0])
    until(live.start_button.isEnabled)
    monkeypatch.setattr(go_live.cameras, "ask_permission", lambda answer: answer(False))
    live.start_button.click()
    assert not live.is_live and "allowed" in live.note.message and live.start_button.isEnabled()


def test_advice():
    fine = Readings(fps=30, has_face=True, face_size=300, light=120)
    from dataclasses import replace

    assert go_live.advice(fine, False) == ""
    assert "Light" in go_live.advice(fine, True)
    assert "dark" in go_live.advice(replace(fine, light=20), False)
    assert "dark" in go_live.advice(replace(fine, light=20, has_face=False), False)
    assert "can’t see" in go_live.advice(replace(fine, has_face=False), False)
    assert "closer" in go_live.advice(replace(fine, face_size=80), False)
    assert go_live.advice(replace(fine, problem="Unplugged."), True) == "Unplugged."


class PretendMicrophone(QObject):
    heard, started, failed = Signal(object, int, float), Signal(), Signal(str)
    device_id = b""

    def listen(self):
        self.started.emit()

    def stop(self):
        pass


def test_the_sync_test_gives_the_number_for_obs(window):  # noqa: F811
    class Nothing:
        on_mouth = None

    engine, microphone = Nothing(), PretendMicrophone()
    dialog = SyncDialog(window, engine, b"", microphone)
    dialog.show()
    dialog.start_button.click()
    said = say_pa(0.07)
    for now, samples in said._sound:
        microphone.heard.emit(samples, 48000, now)
    for shown, opening in said._mouth:
        engine.on_mouth(shown, opening)
    dialog._finish()
    assert dialog.result == pytest.approx(70, abs=20) and f"{dialog.result} ms" == dialog._number.text() and engine.on_mouth is None
    dialog.start_button.click()
    dialog._finish()
    assert dialog.result is None and dialog.note.message
    dialog.close()


def test_guide_and_keys(window):  # noqa: F811
    for page in PAGES:
        Guide(window, page).close()
    dialog = KeysDialog(window, True, {"hide": "Ctrl+Alt+H", "freeze": "Ctrl+Alt+H"})
    dialog._check()
    assert "same" in dialog.note.message
    dialog.fields["freeze"].clear()
    dialog._check()
    assert dialog.result() and dialog.keys["freeze"] == "" and dialog.keys["hide"] == "Ctrl+Alt+H"


def test_the_picture_goes_on_behind_other_windows(window, live, files):  # noqa: F811
    begin(live, files)
    window.showMinimized()
    rest(300)
    before = live.engine.newest[1]
    rest(1000)
    assert live.engine.newest[1] > before and live.engine.readings.fps > (0.5 if NO_CARD else 20)
    window.showNormal()


def test_colours_are_solid():
    assert all(max(c) >= 170 for c in go_live.COLOURS.values()) and np.array(list(go_live.COLOURS.values())).shape == (3, 3)
