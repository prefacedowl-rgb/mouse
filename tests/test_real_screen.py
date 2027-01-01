"""The way of a new project in the real window: a video of the user, their face on the object, and the export."""

import numpy as np
import pytest
from conftest import NO_CARD, decode, probe
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication
from talking_video import make_talking_video
from test_app import answers, application, files, until, window  # noqa: F401 (fixtures)
from test_export_screen import export, save_as
from test_moods_screen import FakeSound

from mouse.export.exporter import packet_sizes
from mouse.core.project import RealFace
from mouse.core.project_file import open_project
from mouse.ui.window import Window


@pytest.fixture(scope="session")
def talking(tmp_path_factory):
    return make_talking_video(tmp_path_factory.mktemp("me") / "já कप.mp4")


@pytest.fixture
def real(window, files, talking, monkeypatch):
    monkeypatch.setattr(Window, "style", "real")
    window.real.sound = window.export.sound = FakeSound()
    window.home.new_button.click()
    window.use_photo(files[0])
    until(lambda: not window._busy)
    window.photo.next_button.click()
    window.voice.use_file(talking)
    until(window.voice.next_button.isEnabled)
    window.voice.next_button.click()
    until(lambda: window.cutout.result is not None)
    window.cutout.next_button.click()
    until(lambda: window.real.is_ready and window.real.stage.pixels is not None, 30)
    return window.real


def picture_of(real):
    real.preview.pixels = None
    real._ask()
    until(lambda: real.preview.pixels is not None and real.preview.face == real.face)
    return real.preview.pixels.astype(int)


def test_the_whole_way_to_a_video(window, real, tmp_path, monkeypatch):
    assert window.document.content.has_video and window.stack.currentWidget() is real and not real.note.isVisible()
    real.next_button.click()
    until(lambda: window.export.is_ready and window.export._works)
    assert window.export.back_button.text() == "Your face"
    save_as(monkeypatch, tmp_path / "out.webm")
    window.export._choose(quality="720p", file_kind="webm")
    export(window.export, 300 if NO_CARD else 60)
    assert window.export.canvas.card.title == "Your video is ready"
    found = probe(tmp_path / "out.webm")
    assert "audio" in found and len(packet_sizes(tmp_path / "out.webm")) == 186
    frames = decode(tmp_path / "out.webm", int(found["video"]["width"]), int(found["video"]["height"]))
    assert len(frames) == 186 and frames[:, 0, 0, 3].max() == 0 and frames[100, 360, frames.shape[2] // 2, 3] == 255
    change = np.abs(np.diff(frames[..., :3].astype(np.int16)[:, ::4, ::4], axis=0)).mean(axis=(1, 2, 3))
    assert np.abs(np.sort(np.argsort(change)[-6:]) + 1 - [30, 42, 90, 102, 150, 162]).max() <= 1  # the mouth opens and shuts with the tone


def test_dragging_the_face_undoing_and_saving(window, real, tmp_path):
    before = picture_of(real)
    box = real.stage.picture_box()
    for kind, x in ((QEvent.Type.MouseButtonPress, 0.5), (QEvent.Type.MouseMove, 0.6), (QEvent.Type.MouseButtonRelease, 0.6)):
        at = QPointF(box.left() + x * box.width(), box.center().y())
        QApplication.sendEvent(real.stage, QMouseEvent(kind, at, real.stage.mapToGlobal(at), Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
                                                       Qt.KeyboardModifier.NoModifier))  # fmt: skip
    placed = window.document.content.real.middle
    assert placed and placed[0] > 0.55 and np.abs(picture_of(real) - before).max() > 40
    real.sliders["size"].slider.setValue(140)
    real.commit()
    real.undo()
    assert window.document.content.real == RealFace(middle=placed)
    real.undo()
    assert window.document.content.real == RealFace() and np.abs(picture_of(real) - before).max() <= 2
    real.redo()
    window._save_to(tmp_path / "a.mouse", None)
    until(lambda: not window._busy)
    again = open_project(tmp_path / "a.mouse", tmp_path / "again")
    assert again.content.real == window.document.content.real and again.content.style == "real" and again.content.has_video


def test_the_face_never_leaves_the_object(real):
    """Wherever it is dragged, and however big it is, only pixels of the object change."""
    real._set(size=1.8, nose=1.0)
    for x, y in ((0, 0), (1, 1), (0.5, 0.02), (0.98, 0.5)):
        real._place(x, y)
        real._settled()
        with_face = picture_of(real)
        renderer = real.film.with_face(real.face).renderer(720)
        renderer._live.render(real.film.head.hold(real.seconds), renderer.look, view=renderer._view)
        without = renderer.read_straight().astype(int)
        renderer.close()
        assert np.array_equal(with_face[..., 3], without[..., 3])
        mask_x, mask_y = real.face.middle
        mask = real._cutout[2]
        assert mask.any() and 0 < mask_x < 1 and 0 < mask_y < 1


def test_a_video_without_a_face_says_so(window, files, tmp_path, monkeypatch):
    monkeypatch.setattr(Window, "style", "real")
    video = make_talking_video(tmp_path / "empty.mp4", 2, gone=(0, 9))
    window.home.new_button.click()
    window.use_photo(files[0])
    until(lambda: not window._busy)
    window.photo.next_button.click()
    window.voice.use_file(video)
    until(window.voice.next_button.isEnabled)
    window.voice.next_button.click()
    until(lambda: window.cutout.result is not None)
    window.cutout.next_button.click()
    until(lambda: window.real.problem)
    assert window.real.problem.startswith("No face was found") and window.real.retry_button.isVisible() and not window.real.next_button.isEnabled()


def test_wrong_videos_are_explained(window, files, tmp_path, monkeypatch):
    monkeypatch.setattr(Window, "style", "real")
    silent = make_talking_video(tmp_path / "silent.mp4", 1, extra=("-an",))
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"nothing")
    window.home.new_button.click()
    window.use_photo(files[0])
    until(lambda: not window._busy)
    window.photo.next_button.click()
    for path, words in ((silent, "has no sound"), (broken, "has no picture")):
        window.voice.use_file(path)
        until(lambda w=words: w in window.voice.note.message)
        assert not window.voice.next_button.isEnabled()
