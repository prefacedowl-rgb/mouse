"""The Face Editor in the real window, used with the mouse and the keyboard."""

import json
import zipfile
from dataclasses import replace

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget
from test_app import application, disc, files, make_project, rest, until, window  # noqa: F401 (fixtures)

from mouse.core.placing import part_quad
from mouse.core.project_file import open_project
from mouse.render.renderer import Renderer, movement_box, render_frame
from mouse.ui import face_canvas
from mouse.ui.face_editor import Tile

SHIFT, CONTROL = Qt.KeyboardModifier.ShiftModifier, Qt.KeyboardModifier.ControlModifier


class FakeSound:
    """Silent, and its clock is moved by the test."""

    def __init__(self):
        self.now, self.length, self.plays = 0.0, 0.0, 0

    def start(self, samples, rate):
        self.now, self.length = 0.0, len(samples) / rate
        self.plays += 1

    @property
    def seconds(self):
        return min(self.now, self.length)

    def stop(self):
        self.length = 0.0


@pytest.fixture
def face(window, files):
    make_project(window, files)
    window.cutout.next_button.click()
    until(lambda: window.face.editor is not None and window.face.test is not None)
    window.face.sound = FakeSound()
    return window.face


def place(face, index) -> QPoint:
    part = face.editor.parts[index]
    width, height = face.canvas.photo_size
    return face.canvas.stage_point(QPointF(part.x * width, part.y * height)).toPoint()


def drag(face, start, by, modifier=Qt.KeyboardModifier.NoModifier, steps=5):
    canvas = face.canvas
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, modifier, start)
    for i in range(1, steps + 1):
        at = QPointF(start + by * i / steps)  # QTest.mouseMove can't hold a key down
        left = Qt.MouseButton.LeftButton
        QApplication.sendEvent(canvas, QMouseEvent(QEvent.Type.MouseMove, at, canvas.mapToGlobal(at), left, left, modifier))
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, modifier, start + by)


def names(face):
    return [face.editor.name(i) for i in face.editor.selected]


def test_clicking_selects_and_shows_the_part(face):
    assert face._choosing.isVisible() and face._rows.count() == 5
    QTest.mouseClick(face.canvas, Qt.MouseButton.LeftButton, pos=place(face, 2))
    assert names(face) == ["Left eye"] and face.part_picker.currentText() == "Left eye" and face._changing.isVisible()
    assert not face.editor.history.can_undo
    QTest.mouseClick(face.canvas, Qt.MouseButton.LeftButton, SHIFT, place(face, 4))
    assert names(face) == ["Left eye", "Lips"] and face.part_picker.currentText() == "2 parts"
    QTest.mouseClick(face.canvas, Qt.MouseButton.LeftButton, pos=QPoint(20, 60))
    assert names(face) == [] and face._choosing.isVisible()
    face._rows.itemAt(0).widget().click()
    assert names(face) == ["Left eye"]


def test_dragging_moves_a_part_and_undo_brings_it_back(face, window):
    before = face.editor.parts[4]
    drag(face, place(face, 4), QPoint(60, -35), CONTROL)
    after, per_point = window.document.content.parts[4], face.canvas.pixels_per_point
    assert (after.x - before.x) * 800 == pytest.approx(60 * per_point, abs=0.01)
    assert (after.y - before.y) * 600 == pytest.approx(-35 * per_point, abs=0.01)
    QTest.keyClick(window, Qt.Key.Key_Z, CONTROL)
    assert window.document.content.parts[4] == before and not face.undo_button.isEnabled()
    face.redo_button.click()
    assert window.document.content.parts[4] == after


def test_a_tiny_slip_while_clicking_moves_nothing(face):
    before = face.editor.parts
    drag(face, place(face, 4), QPoint(2, 1))
    assert face.editor.parts == before and names(face) == ["Lips"]


def test_corner_size_and_turn_handles(face):
    face._select([2])
    before = part_quad(face.editor.parts[2], 800, 600)
    drag(face, face.canvas.handles()[2].toPoint(), QPoint(14, 9))
    moved = part_quad(face.editor.parts[2], 800, 600) - before
    assert np.allclose(moved[2], np.array([14, 9]) * face.canvas.pixels_per_point) and np.allclose(moved[[0, 1, 3]], 0)
    assert face.straighten_button.isEnabled()
    face.straighten_button.click()
    after = part_quad(face.editor.parts[2], 800, 600)
    assert np.allclose(after - after.mean(axis=0), before - before.mean(axis=0))  # the same shape as before
    assert np.abs(after - before).max() < 3  # and it stays where the tilted part was
    size = face.sliders["size"].value
    handle = face.canvas.handles()["size"].toPoint()
    drag(face, handle, handle - place(face, 2))
    assert face.sliders["size"].value == pytest.approx(size * 2, abs=4)
    handle = face.canvas.handles()["turn"].toPoint()
    away = handle - place(face, 2)
    drag(face, handle, QPoint(-away.y(), away.x()) - away)
    assert face.sliders["turn"].value == 90


def test_tilting_the_whole_face(face, window):
    face.whole_button.click()
    assert len(names(face)) == 5 and face.part_picker.currentText() == "Whole face"
    drag(face, face.canvas.handles()[1].toPoint(), QPoint(-40, 25))
    assert all(p.corners for p in window.document.content.parts)
    window._do("undo")
    assert not any(p.corners for p in window.document.content.parts) and len(names(face)) == 5


def test_choosing_with_a_box(face):
    left, right = place(face, 2), place(face, 3)
    drag(face, left - QPoint(60, 12), right - left + QPoint(120, 24))
    assert names(face) == ["Left eye", "Right eye"]


def test_snapping_shows_a_line(face, window):
    start = place(face, 2)
    QTest.mousePress(face.canvas, Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(face.canvas, start + QPoint(-20, 4))
    assert "y" in [g.axis for g in face.canvas._guides] and face.editor.parts[2].y == pytest.approx(face.editor.parts[3].y)
    QTest.mouseRelease(face.canvas, Qt.MouseButton.LeftButton, pos=start + QPoint(-20, 4))
    assert face.canvas._guides == []
    window._do("undo")
    drag(face, start, QPoint(-20, 4), CONTROL)  # holding Ctrl or Cmd turns it off
    assert (face.editor.parts[2].y - face.editor.parts[3].y) * 600 == pytest.approx(4 * face.canvas.pixels_per_point)


def test_keys(face, window):
    face._select([4])
    face.canvas.setFocus()
    before = face.editor.parts[4]
    for _ in range(3):
        QTest.keyClick(face.canvas, Qt.Key.Key_Right)
    QTest.keyClick(face.canvas, Qt.Key.Key_Down, SHIFT)
    window._commit()
    after, per_point = window.document.content.parts[4], face.canvas.pixels_per_point
    assert (after.x - before.x) * 800 == pytest.approx(3 * per_point) and (after.y - before.y) * 600 == pytest.approx(10 * per_point)
    window._do("undo")
    assert face.editor.parts[4] == before  # a run of keys is one step
    QTest.keyClick(window, Qt.Key.Key_D, CONTROL)
    assert names(face) == ["Lips 2"]
    QTest.keyClick(face.canvas, Qt.Key.Key_Backspace)
    assert len(face.editor.parts) == 5
    QTest.keyClick(window, Qt.Key.Key_A, CONTROL)
    assert len(names(face)) == 5
    QTest.keyClick(face.canvas, Qt.Key.Key_Escape)
    assert names(face) == []


def test_sliders_colours_and_styles(face, window):
    face._select([2])
    slider = face.sliders["opacity"].slider
    QTest.mousePress(slider, Qt.MouseButton.LeftButton, pos=QPoint(slider.width() - 9, 12))
    for x in range(slider.width() - 9, slider.width() // 2, -15):
        QTest.mouseMove(slider, QPoint(x, 12))
    QTest.mouseMove(slider, QPoint(slider.width() // 2, 12))
    QTest.mouseRelease(slider, Qt.MouseButton.LeftButton, pos=QPoint(slider.width() // 2, 12))
    assert window.document.content.parts[2].opacity == pytest.approx(0.5, abs=0.01)
    face.swatches["#2F6468"].click()
    assert face._colour_name.text() == "Teal" and window.document.content.parts[2].colour == "#2F6468"
    face.tiles["eye", "clay"].click()
    assert face.tiles["eye", "clay"].isChecked() and not face.tiles["set", "paper"].isChecked()
    assert face._colour_name.text() == "Teal" and face.editor.parts[2].colour is None  # clay's own eye colour
    face.tiles["set", "toon"].click()
    assert face.tiles["set", "toon"].isChecked() and {p.style for p in window.document.content.parts} == {"toon"}
    for _ in range(4):
        window._do("undo")
    assert not face.undo_button.isEnabled() and window.document.content.parts[2].opacity == 1


def test_a_colour_from_the_photo(face):
    face._select([4])
    face.photo_colour.click()
    assert face.canvas.is_picking and "Click a colour" in face.photo_colour.text()
    QTest.mouseClick(face.canvas, Qt.MouseButton.LeftButton, pos=QPoint(12, 60))  # nothing there, so it keeps waiting
    assert face.canvas.is_picking
    QTest.mouseClick(face.canvas, Qt.MouseButton.LeftButton, pos=face.canvas.stage_point(QPointF(400, 300)).toPoint())
    assert not face.canvas.is_picking and face.editor.parts[4].colour == "#DC7828" and face._colour_name.text() == "From the photo"
    face.photo_colour.click()
    QTest.keyClick(face.canvas, Qt.Key.Key_Escape)
    assert not face.canvas.is_picking and face.photo_colour.text() == "Pick from photo" and names(face) == ["Lips"]


def test_adding_and_deleting_every_part(face, window):
    face.add_buttons["eye"].click()
    assert names(face) == ["Left eye 2"]
    face.select_all()
    face.delete_button.click()
    assert window.document.content.parts == () and face._rows.count() == 0 and not face.whole_button.isEnabled()
    face.toggle_test()
    face.stop_test()
    face.add_buttons["lips"].click()
    assert names(face) == ["Lips"]


def test_the_live_picture_is_the_exported_picture(face, window):
    """The same moment, drawn by the editor and by the export, at the same size."""
    face.select_all()
    drag(face, face.canvas.handles()[1].toPoint(), QPoint(-40, 25))
    face.toggle_test()
    face.sound.now = 0.5
    face._show_frame()
    project, canvas = face._project(), face.canvas
    canvas.grab()
    project = replace(project, rgb=window.cutout.editor.colours)
    scale = canvas.photo_box().width() * canvas.devicePixelRatioF() / 800
    area = movement_box(project)
    renderer = Renderer(project, round(min(area.width(), area.height()) * scale))
    exported = renderer.premultiplied(0.5)
    live = canvas._layer.pixels[..., [2, 1, 0, 3]]
    corner = canvas.stage_point(QPointF(area.left(), area.top())) * canvas.devicePixelRatioF()
    x, y = round(corner.x()), round(corner.y())
    left, top = max(0, -x), max(0, -y)
    piece = live[y + top : y + renderer.height, x + left : x + renderer.width].astype(int)
    exported = exported[top : top + piece.shape[0], left : left + piece.shape[1]].astype(int)
    # The two start on different fractions of a pixel, so each pixel must fit between its direct neighbours in the other.
    around, soft = np.ones((3, 3), np.uint8), exported.astype(np.uint8)
    darkest, lightest = cv2.erode(soft, around).astype(int), cv2.dilate(soft, around).astype(int)
    outside = np.maximum(darkest - piece, piece - lightest).max(axis=2)
    assert min(piece.shape[:2]) > 150 and piece[..., 3].any()
    assert (outside > 25).mean() < 0.0005, ((outside > 25).mean(), outside.max())
    moved = np.roll(piece, 3, axis=1)  # the comparison itself must notice three pixels
    assert (np.maximum(darkest - moved, moved - lightest).max(axis=2) > 25).mean() > 0.005
    face.stop_test()


def test_testing_the_voice(face):
    assert face.bar._name.text() == "First 2.0 seconds of voice.wav" and face.bar.button.isEnabled()
    face.bar.button.click()
    assert face.bar.button.text() == "Stop the voice" and face.sound.plays == 1
    shapes = []
    for now in (0.1, 0.5, 0.9):
        face.sound.now = now
        until(lambda: face.canvas.seconds == now)
        shapes.append(face.canvas.motion.at(face.canvas.seconds).shape)
    assert shapes == ["X", "D", "X"]
    face.sound.now = 5.0
    until(lambda: face.canvas.motion is None)
    assert face.bar.button.text() == "Test the voice"
    face.bar.button.click()
    QTest.mouseClick(face.canvas, Qt.MouseButton.LeftButton, pos=place(face, 2))  # touching the face stops it
    assert face.canvas.motion is None and names(face) == ["Left eye"]


def test_leaving_stops_the_voice(face, window):
    face.toggle_test()
    window.show_screen(window.cutout)
    assert face.canvas.motion is None and face.sound.length == 0


def test_editing_the_cutout_keeps_the_face(face, window):
    drag(face, place(face, 4), QPoint(50, 10), CONTROL)
    parts, picture = window.document.content.parts, face._picture
    face.cutout_button.click()
    assert window.stack.currentWidget() is window.cutout
    canvas = window.cutout.canvas
    at = canvas.photo_box().center().toPoint()
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=at)
    QTest.mouseMove(canvas, at + QPoint(30, 0))
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=at + QPoint(30, 0))
    window.cutout.next_button.click()
    until(lambda: face._picture is not picture)
    assert face._picture.mask[300, 400] == 0 and window.document.content.parts == parts
    picture = face._picture
    window.show_screen(window.cutout), window.show_screen(face)
    assert face._picture is picture  # nothing changed, so nothing is prepared again


def test_saving_and_opening_goes_back_to_the_face(face, window, tmp_path):
    face.select_all()
    drag(face, face.canvas.handles()[0].toPoint(), QPoint(20, 15))
    face._select([2])
    face.tiles["eye", "ink"].click()
    parts = window.document.content.parts
    window._save_to(tmp_path / "a.mouse", window.close_project)
    until(lambda: window.document is None)
    window.open_project(tmp_path / "a.mouse")
    until(lambda: window.face.editor is not None)
    assert window.stack.currentWidget() is window.face and not window.document.is_changed
    assert window.document.content.parts == window.face.editor.parts == parts


def test_a_face_set_that_is_not_here(face, window, tmp_path):
    window._save_to(tmp_path / "a.mouse", window.close_project)
    until(lambda: window.document is None)
    with zipfile.ZipFile(tmp_path / "a.mouse") as old, zipfile.ZipFile(tmp_path / "b.mouse", "w") as new:
        for name in old.namelist():
            data = old.read(name)
            if name == "project.json":
                project = json.loads(data)
                project["face"]["parts"][0]["style"] = "../../secret"
                data = json.dumps(project)
            new.writestr(name, data)
    assert open_project(tmp_path / "b.mouse", tmp_path / "again").content.parts[0].style == "../../secret"
    window.open_project(tmp_path / "b.mouse")
    until(lambda: window.face.editor is not None)
    assert "isn’t on this computer" in window.face.note.message and window.face.editor.parts[0].style is None


def test_eyes_follow_the_mouse_and_blink(face, monkeypatch):
    monkeypatch.setattr(face_canvas.theme, "reduced_motion", lambda: False)
    QTest.mouseMove(face.canvas, QPoint(face.canvas.width() - 5, place(face, 2).y()))
    looks = face.canvas._touches()
    assert set(looks) == {2, 3} and looks[2].gaze[0] == pytest.approx(13, abs=0.1)
    face.canvas._start_blink()
    until(lambda: face.canvas._blink == 1)
    until(lambda: face.canvas._blink == 0)
    monkeypatch.setattr(face_canvas.theme, "reduced_motion", lambda: True)
    QTest.mouseMove(face.canvas, QPoint(40, 200))
    assert face.canvas._touches() == {}
    face.canvas._start_blink()
    rest(120)
    assert face.canvas._blink == 0


def test_everything_has_a_name_and_the_keyboard_reaches_it(face, window):
    for chosen in ([], [4]):
        face._select(chosen)
        rest(20)
        wanted = {w for w in face.findChildren(QWidget) if w.isVisible() and w.isEnabled() and w.focusPolicy() & Qt.FocusPolicy.TabFocus}
        assert all(w.accessibleName() for w in wanted) and sum(isinstance(w, Tile) for w in wanted) >= 16
        reached, start = set(), None
        for _ in range(90):
            window.focusNextChild()
            now = window.focusWidget()
            if now is start:
                break
            start = start or now
            reached.add(now)
        assert wanted <= reached, [w.accessibleName() for w in wanted - reached]


def test_render_frame_still_works_from_a_plain_project(face):
    project = replace(face._project(), rgb=np.zeros((*face._picture.mask.shape, 3), np.uint8))
    assert render_frame(project, 0.5, 240)[..., 3].any()
