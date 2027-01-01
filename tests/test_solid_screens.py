"""A 3D object in the real window: as a project, saved and opened again, and live."""

import os

import numpy as np
import pytest
from glb import make_mug
from conftest import NO_CARD
from test_app import answers, application, files, until, window  # noqa: F401 (fixtures)
from test_go_live import live  # noqa: F401
from test_moods_screen import FakeSound
from test_real_screen import picture_of, talking  # noqa: F401

from mouse.core.project_file import make_thumbnail, open_project, save_project
from mouse.live.shelf import Shelf
from mouse.ui.window import Window, _thumbnail


@pytest.fixture(scope="session")
def mug(tmp_path_factory):
    return make_mug(tmp_path_factory.mktemp("model") / "hrnek કપ.glb")


def keep(window, name):
    if os.environ.get("MOUSE_SHOTS"):
        window.grab().save(f"{os.environ['MOUSE_SHOTS']}/{name}.png")


def test_a_project_with_a_3d_object(window, mug, talking, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(Window, "style", "real")
    window.real.sound = window.export.sound = FakeSound()
    window.home.new_button.click()
    window.use_photo(mug)
    until(lambda: not window._busy)
    photo = window.photo
    assert photo.front.isVisible() and window.document.content.is_solid and not photo.note.isVisible()
    assert photo.change_button.text() == "Choose another object"
    first = window.document.photo().rgb
    photo.front.turn.slider.setValue(-30)
    photo.front.tilt.slider.setValue(6)
    until(lambda: window.document.content.front == (-30, 6))
    assert (window.document.photo().rgb != first).any()
    keep(window, "3d-photo")
    photo.next_button.click()
    window.voice.use_file(talking)
    until(window.voice.next_button.isEnabled)
    window.voice.next_button.click()
    real = window.real
    assert window.stack.currentWidget() is real  # there is nothing to cut out
    until(lambda: real.is_ready and real.stage.pixels is not None, 30)
    before = picture_of(real)
    real._place(0.4, 0.45)
    real._settled()
    assert window.document.content.real.middle and np.abs(picture_of(real) - before).max() > 40
    keep(window, "3d-face")
    window.document.path = tmp_path / "a.mouse"
    save_project(window.document, tmp_path / "a.mouse")
    again = open_project(tmp_path / "a.mouse", tmp_path / "again")
    assert again.content.front == (-30, 6) and (again.photo().rgb == window.document.photo().rgb).all() and again.content.real == window.document.content.real
    assert _thumbnail(again) == make_thumbnail(again.photo().rgb, again.photo().alpha)
    window.document.saved_revision = window.document.revision
    window._continue_with(again)
    assert window.stack.currentWidget() is real
    until(lambda: real.is_ready, 30)
    real.next_button.click()
    until(lambda: window.export.is_ready, 30)
    window.export.back_button.click()
    real.back_button.click()
    assert window.stack.currentWidget() is window.voice
    again.saved_revision = again.revision


def test_an_old_project_takes_photos_only(window, mug):  # noqa: F811
    window.home.new_button.click()
    window.use_photo(mug)
    until(lambda: not window._busy)
    assert "Choose one of these" in window.photo.note.message and window.document.content.photo is None


def test_a_3d_object_goes_live(live, window, mug):  # noqa: F811
    live.use_file(mug)
    until(live.start_button.isEnabled)
    assert live.front.isVisible() and live.object.front == (0, 0)
    live.front.turn.slider.setValue(-25)
    until(lambda: live.object.front == (-25, 0))
    live.start_button.click()
    until(lambda: live.engine and live.engine.readings.has_face and live.stage.pixels is not None)
    live._place_face(0.42, 0.5)
    assert live.object.middle and 0 < live.object.middle[0] < 1
    until(lambda: live.engine.readings.fps > (0.5 if NO_CARD else 20) and ("fps" if NO_CARD else "30") in live.numbers.text())
    keep(window, "3d-live")
    live.front.turn.slider.setValue(-40)  # also while live
    until(lambda: live.object.front == (-40, 0) and live._loaded[3].turn == -40)
    assert live.engine.problem is None
    again = Shelf().objects[0]
    assert again.front == (-40, 0) and again.load()[2].turn == -40
