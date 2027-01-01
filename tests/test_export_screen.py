"""The export screen in the real window: choosing, placing, making real files, and everything that can go wrong."""

import json
import shutil
import threading
import zipfile
from dataclasses import replace

import cv2
import numpy as np
import pytest
from conftest import decode, probe
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget
from test_app import answers, application, files, make_project, quick_lips, rest, until, window  # noqa: F401 (fixtures)
from test_moods_screen import FakeSound

from mouse.animation.moods import MoodSpan
from mouse.core.errors import MouseError
from mouse.core.paths import data_folder
from mouse.core.project import Framing
from mouse.core.project_file import open_project
from mouse.export import exporter
from mouse.render.renderer import Renderer
from mouse.ui import export as export_module
from mouse.ui import moods as moods_module
from mouse.ui.smaller import Smaller
from mouse.ui.widgets import Choice

LEFT, NONE = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier


@pytest.fixture
def screen(window, files):
    go_to_export(window, files)
    return window.export


def go_to_export(window, files):
    make_project(window, files)
    window.show_screen(window.face)
    until(lambda: window.face.placed and window.face.test)
    window.face.next_button.click()
    window.moods.next_button.click()
    window.export.sound = FakeSound()
    until(lambda: window.export.is_ready and window.export._works)
    window.export._choose(quality="720p")


def size_known(screen):
    until(lambda: screen._size_key() in screen._sizes)


def save_as(monkeypatch, path):
    asked = []
    monkeypatch.setattr(export_module.QFileDialog, "getSaveFileName", lambda *a: asked.append(a) or (str(path), ""))
    return asked


def export(screen, seconds=30):
    screen.export_button.click()
    until(lambda: not screen.is_exporting, seconds)


def drag(canvas, start, end, modifier=NONE):
    QTest.mousePress(canvas, LEFT, modifier, start)
    for i in range(1, 6):
        at = QPointF(start + (end - start) * i / 5)
        QApplication.sendEvent(canvas, QMouseEvent(QEvent.Type.MouseMove, at, canvas.mapToGlobal(at), LEFT, LEFT, modifier))
    QTest.mouseRelease(canvas, LEFT, modifier, end)


@pytest.mark.parametrize("kind", ["mov", "webm", "mp4", "mask", "png"])
def test_making_each_kind(window, screen, kind, tmp_path, monkeypatch):
    ending = "mp4" if kind == "mask" else kind
    target = tmp_path / f"मेरा hrnek.{ending}"
    asked = save_as(monkeypatch, target.with_suffix(""))  # the ending is added
    screen.kinds.option(kind).click()
    if kind == "mov":  # never without knowing how large it will be
        assert not screen.export_button.isEnabled()
        size_known(screen)
    export(screen)
    assert asked[0][2].endswith(f"můj hrnek कप.{ending}") and f"*.{ending}" in asked[0][3]
    if kind == "mask":
        words = " ".join(label.text() for label in screen.canvas.card.findChildren(QWidget) if hasattr(label, "text"))
        assert "Track Matte Key" in words and (tmp_path / "मेरा hrnek_mask.mp4").is_file()
        target = tmp_path / "मेरा hrnek_color.mp4"
    title = "Your picture is ready" if kind == "png" else "Your video is ready"
    assert screen.canvas.card.title == title and target.is_file()
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".part")] and not (window.document.folder / "export.txt").exists()
    assert window.settings.get("videos folder", str, "") == str(tmp_path)
    if kind == "png":
        picture = cv2.imdecode(np.fromfile(target, np.uint8), cv2.IMREAD_UNCHANGED)
        assert picture.shape[2] == 4 and picture[0, 0, 3] == 0 and picture[picture.shape[0] // 2, picture.shape[1] // 2, 3] == 255
    else:
        assert int(probe(target)["video"]["width"]) % 2 == 0 and "audio" in probe(target)


def test_the_video_is_what_the_screen_shows(screen, tmp_path, monkeypatch):
    save_as(monkeypatch, tmp_path / "a.mp4")
    screen.kinds.option("mp4").click()
    screen.shapes.option("9:16").click()
    screen.colours.option("blue").click()
    screen.canvas.resize_object(0.5)
    screen.canvas.place(0.2, -0.25)
    screen.canvas.settled.emit()
    screen.start_at(0.5)
    canvas = screen.canvas
    box = canvas.photo_box().toRect().adjusted(2, 2, -2, -2)
    shown = canvas.grab(box).toImage().convertToFormat(canvas.grab().toImage().Format.Format_RGB888)
    shown = np.frombuffer(shown.constBits(), np.uint8).copy().reshape(shown.height(), shown.bytesPerLine())[:, : shown.width() * 3].reshape(shown.height(), -1, 3)
    export(screen)
    frame = decode(tmp_path / "a.mp4", 720, 1280)[15][..., :3]
    exact, scale = canvas.photo_box(), canvas.photo_box().width() / 720  # put the frame exactly where the screen has it
    frame = cv2.GaussianBlur(frame, (0, 0), 0.4 / scale)
    left, top = exact.left() - box.left() + scale / 2 - 0.5, exact.top() - box.top() + scale / 2 - 0.5
    frame = cv2.warpAffine(frame, np.float32([[scale, 0, left], [0, scale, top]]), shown.shape[1::-1]).astype(int)
    difference = np.abs(shown.astype(int) - frame).max(axis=2)
    outline = canvas.reach()  # the yellow corners and their lines are only on the screen
    rows, columns = np.indices(difference.shape)
    x, y = columns / difference.shape[1] * 1080, rows / difference.shape[0] * 1920
    inside = (x > outline.left() + 40) & (x < outline.right() - 40) & (y > outline.top() + 40) & (y < outline.bottom() - 40)
    outside = (x < outline.left() - 40) | (x > outline.right() + 40) | (y < outline.top() - 40) | (y > outline.bottom() + 40)
    assert (difference[inside] > 40).mean() < 0.03 and difference[outside].max() < 12


def test_choices_are_kept_in_the_project(window, screen, tmp_path):
    assert screen.key_colour != "green" and "least like" in screen._colour_note.text()  # the object has green around it, and is orange
    assert screen.kinds.value == "mp4" and screen.levels.value == "balanced" and screen.most.value() == 10 and screen._place_part.isHidden()
    screen.kinds.option("mp4").click()
    screen.shapes.option("16:9").click()
    screen.colours.option("green").click()
    screen.canvas.resize_object(1.5)
    screen.canvas.settled.emit()
    assert not screen._place_part.isHidden() and not screen._screen_part.isHidden() and screen.cut_note.message
    screen.middle_button.click()
    assert not screen.cut_note.message and window.document.content.framing == Framing("16:9")
    screen.size.slider.setValue(60)
    QTest.keyClick(screen.canvas, Qt.Key.Key_Right)
    QTest.keyClick(screen.canvas, Qt.Key.Key_Up, Qt.KeyboardModifier.ShiftModifier)
    screen.commit()
    window._save_to(tmp_path / "a.mouse", window.close_project)
    until(lambda: window.document is None)
    window.open_project(tmp_path / "a.mouse")
    until(lambda: window.face.placed and window.face.test)
    window.show_screen(window.export)
    until(lambda: screen.is_ready)
    content = window.document.content
    assert (content.file_kind, content.key_colour, content.quality) == ("mp4", "green", "720p")
    assert content.framing == Framing("16:9", 0.6, 0.01, -0.05)
    assert screen.kinds.value == "mp4" and screen.shapes.value == "16:9" and screen.colours.value == "green" and screen.size.value == 60
    assert not window.document.is_changed


def test_placing_with_the_mouse(window, screen):
    canvas, content = screen.canvas, lambda: window.document.content.framing
    middle = canvas.photo_box().center().toPoint()
    drag(canvas, middle, middle + QPoint(50, 0))
    assert content() == Framing()  # a fitted frame always follows the object
    screen.shapes.option("9:16").click()
    box = canvas.photo_box()
    middle = box.center().toPoint()
    drag(canvas, middle, middle + QPoint(40, 60))
    assert content().shift_x == pytest.approx(40 / box.width(), abs=0.01) and content().shift_y == pytest.approx(60 / box.height(), abs=0.01)
    now = canvas.stage_point(canvas.reach().center()).toPoint()
    drag(canvas, now, middle + QPoint(3, 30))  # nearly the middle snaps to it
    assert content().shift_x == 0 and content().shift_y > 0
    corner, centre = canvas.corners()[2], canvas.stage_point(canvas.reach().center())
    drag(canvas, corner.toPoint(), (centre + (corner - centre) * 0.5).toPoint())
    assert content().zoom == pytest.approx(0.5, abs=0.03) and screen.size.value == round(content().zoom * 100)
    drag(canvas, canvas.stage_point(canvas.reach().center()).toPoint(), QPoint(3000, 3000))
    assert content().shift_x == content().shift_y == 0.5  # it can't get lost


def test_the_size_and_a_full_disk(screen, tmp_path, monkeypatch):
    screen.advanced_button.click()
    screen.kinds.option("mov").click()
    size_known(screen)
    assert screen._size_text.text().startswith("About") and "free on this disk" in screen._free_text.text() and "WebM would be" in screen.space_note.message
    monkeypatch.setattr(export_module, "free_space", lambda where: 150_000_000)
    monkeypatch.setattr(exporter, "free_space", lambda where: 150_000_000)
    screen._show_size()
    assert "WebM and green screen files are much smaller" in screen.space_note.message
    save_as(monkeypatch, tmp_path / "a.mov")
    export(screen)
    assert screen.canvas.card.title == "There isn’t enough disk space", screen.canvas.card.title
    assert not list(tmp_path.glob("*.mov"))
    next(b for b in screen.canvas.card.findChildren(QWidget) if b.accessibleName() == "Use WebM instead").click()
    assert screen.kinds.value == "webm" and screen.canvas.card is None


@pytest.fixture
def slow(monkeypatch):
    """An export that waits in the middle until the test lets it go on."""
    gate = threading.Event()
    gate.set()  # until the size is known, which needs pictures as well
    really = exporter.video_frame

    def frame(renderer, seconds, kind, key):
        if seconds > 0.4 and renderer.height > 300:
            assert gate.wait(20)
        return really(renderer, seconds, kind, key)

    monkeypatch.setattr(exporter, "video_frame", frame)
    yield gate
    gate.set()


def test_pausing_and_cancelling(window, screen, tmp_path, monkeypatch, slow):
    save_as(monkeypatch, tmp_path / "a.mp4")
    screen.kinds.option("mp4").click()
    size_known(screen)
    slow.clear()
    screen.start_at(0.7)
    screen.export_button.click()
    assert screen.is_exporting and screen._bottom.currentWidget() is screen.progress
    assert not screen._side.isEnabled() and not screen.back_button.isEnabled() and not screen.canvas.can_place
    until(lambda: screen.progress.bar._part > 0)
    screen.progress.pause_button.click()
    slow.set()
    part = -1
    while part != screen.progress.bar._part:  # a few pictures were already on their way
        part = screen.progress.bar._part
        rest(400)
    assert screen.is_exporting and part < 0.6 and screen.progress.detail.text() == "Paused"
    asked = answers(monkeypatch, "keep", "stop")
    screen.progress.cancel_button.click()
    assert screen.is_exporting
    screen.progress.cancel_button.click()
    assert not screen.is_exporting and asked == ["Stop making this video?"] * 2 and screen._side.isEnabled()
    assert screen.canvas.seconds == pytest.approx(0.7)
    until(lambda: not list(tmp_path.glob(".*.part")))
    assert not (tmp_path / "a.mp4").exists()
    export(screen)  # and it can start again at once
    assert (tmp_path / "a.mp4").is_file()


def test_quitting_while_exporting_asks_first(window, screen, tmp_path, monkeypatch, slow):
    save_as(monkeypatch, tmp_path / "a.mp4")
    size_known(screen)
    slow.clear()
    screen.export_button.click()
    until(lambda: screen.progress.bar._part > 0)
    asked = answers(monkeypatch, "keep", "stop", "drop")
    window.close()
    assert window.isVisible() and screen.is_exporting
    threading.Timer(0.3, slow.set).start()
    window.close_project()
    assert window.document is None and asked[:2] == ["Stop making this video?"] * 2 and asked[2].startswith("Save")
    assert not list(tmp_path.glob("*.mp4")) and not list(tmp_path.glob(".*.part")) and not any(data_folder("unsaved").iterdir())


def test_a_failed_export_can_be_tried_again(screen, tmp_path, monkeypatch):
    save_as(monkeypatch, tmp_path / "gone" / "a.mp4")
    screen.kinds.option("mp4").click()
    export(screen)
    assert screen.canvas.card.title == "The video wasn’t made"
    (tmp_path / "gone").mkdir()
    next(b for b in screen.canvas.card.findChildren(QWidget) if b.accessibleName() == "Try again").click()
    until(lambda: not screen.is_exporting, 30)
    assert screen.canvas.card.title == "Your video is ready" and (tmp_path / "gone" / "a.mp4").is_file()


def test_an_unexpected_problem_is_said_plainly(screen, tmp_path, monkeypatch):
    save_as(monkeypatch, tmp_path / "a.mp4")
    size_known(screen)
    monkeypatch.setattr(export_module, "export_video", lambda *a: 1 / 0)
    export(screen)
    words = " ".join(label.text() for label in screen.canvas.card.findChildren(QWidget) if hasattr(label, "text"))
    assert "Something went wrong" in words and "division" not in words


def test_kinds_this_computer_cannot_make(window, screen):
    screen.show_working({"mov": [], "webm": ["libvpx-vp9"], "mp4": [], "hevc": []})
    assert not screen.kinds.option("mov").isEnabled() and screen.kinds.value == "webm" and screen.kinds.option("hevc").isHidden()
    screen.show_working({"mov": [], "webm": ["libvpx-vp9"], "mp4": ["h264_mf"]})
    assert "can’t make" in screen.kinds.option("mov").accessibleDescription()
    screen.kinds.option("mp4").click()
    assert screen.graphics.isHidden()  # there is none to use
    screen.show_working({"mov": ["prores_ks"], "webm": ["libvpx-vp9"], "mp4": ["h264_nvenc", "h264_mf"]})
    assert screen.kinds.value == "mp4" and not screen.graphics.isHidden()


def test_waiting_for_the_mouth_shapes(window, files, monkeypatch):
    gate, fail = threading.Event(), [True]

    def lips(wav, language, progress, cancel):
        progress(0.4)
        assert gate.wait(20)
        if fail:
            fail.pop()
            raise MouseError("Lip sync failed.")
        return quick_lips(wav, language)

    monkeypatch.setattr(moods_module, "find_mouth_shapes", lips)
    make_project(window, files)
    window.show_screen(window.face)
    until(lambda: window.face.placed and window.face.test)
    window.face.next_button.click()
    window.moods.next_button.click()
    screen = window.export
    until(lambda: "40%" in screen.note.message and screen._object)
    assert not screen.export_button.isEnabled() and screen.retry_button.isHidden()
    screen.shapes.option("1:1").click()  # everything else can be chosen meanwhile
    gate.set()
    until(lambda: screen.note.message == "Lip sync failed.")
    assert not screen.export_button.isEnabled() and not screen.retry_button.isHidden()
    screen.retry_button.click()
    until(lambda: screen.export_button.isEnabled())
    assert not screen.note.message and screen.retry_button.isHidden()


def test_playing(screen):
    screen.start_at(0.5)
    screen.player.button.click()
    assert screen.is_playing and screen.sound.plays == [(0.5, 0, 2, False)]
    screen.sound.position = 1.2
    until(lambda: screen.canvas.seconds == 1.2)
    screen.player.wave.moved.emit(0.25)
    assert screen.sound.plays[-1][0] == 0.5 and screen.is_playing
    screen.sound.is_over = True
    until(lambda: not screen.is_playing)


def test_an_unfinished_video_from_a_crash_is_removed(window, tmp_path):
    folder = data_folder("unsaved") / "0123"
    folder.mkdir()
    left_over = tmp_path / ".a-0123abcd.part"
    left_over.write_bytes(b"half")
    (folder / "export.txt").write_text(str(left_over), encoding="utf-8")
    window._offer_recovery()
    until(lambda: not left_over.exists())
    assert not folder.exists() and not list(data_folder("unsaved").iterdir())


def test_an_old_project_is_cut_out_and_keeps_its_face(window, files, tmp_path, monkeypatch):
    """Projects from before the background was removed: no cut-out and none of the newer settings."""
    go_to_export(window, files)
    window.moods.add_mood("happy", 0.3)
    parts, moods = window.document.content.parts, window.document.content.moods
    assert moods[0].mood == "happy"
    window._save_to(tmp_path / "new.mouse", window.close_project)
    until(lambda: window.document is None)
    old = tmp_path / "old.mouse"
    with zipfile.ZipFile(tmp_path / "new.mouse") as source, zipfile.ZipFile(old, "w") as target:
        data = json.loads(source.read("project.json"))
        for name in ("cutout", "edges", "mouth_fixes", "video"):
            del data[name]
        data["version"] = 1
        for part in data["face"]["parts"]:
            for name in ("corners", "opacity", "style"):
                part.pop(name, None)
        target.writestr("project.json", json.dumps(data))
        for name in source.namelist():
            if name.startswith(("photo", "voice")):
                target.writestr(name, source.read(name))
    window.open_project(old)
    until(lambda: window.stack.currentWidget() is window.cutout and window.cutout.editor is not None)
    window.cutout.next_button.click()
    until(lambda: window.face.placed and window.face.test)
    window.face.next_button.click()
    window.moods.next_button.click()
    until(lambda: window.export.is_ready)
    content = window.document.content
    assert content.parts == parts and content.moods == moods and isinstance(content.moods[0], MoodSpan)
    assert content.framing == Framing() and content.file_kind == "mp4"
    save_as(monkeypatch, tmp_path / "old.mp4")
    export(window.export)
    assert (tmp_path / "old.mp4").is_file()


def test_the_very_large_kind_is_tucked_away_and_asked_about(window, screen, tmp_path, monkeypatch):
    option = screen.kinds.option("mov")
    assert option.isHidden()
    screen.advanced_button.click()
    assert not option.isHidden()
    option.click()
    size_known(screen)
    until(lambda: screen._size_key("webm") in screen._sizes)
    assert "Transparent WebM would be about" in screen.space_note.message and screen._video_part.isHidden()
    key = screen._size_key()
    screen._sizes[key] = replace(screen._sizes[key], size=128_000_000_000)
    asked = answers(monkeypatch, "cancel", "webm")
    screen.export_button.click()
    screen.export_button.click()
    assert asked == ["This file will be about 128 GB"] * 2 or asked == ["This file will be about 128.0 GB"] * 2
    assert not screen.is_exporting and screen.kinds.value == "webm"
    window.document.update(file_kind="mov")
    window._save_to(tmp_path / "a.mouse", lambda: None)
    until(lambda: window._busy is None)
    assert open_project(tmp_path / "a.mouse", tmp_path / "again").content.file_kind == "mp4"  # never chosen from the start


def test_the_limit(window, screen):
    size_known(screen)
    usual = screen.plan
    assert not screen.space_note.message and "Making it takes" in screen._free_text.text()
    screen.levels.option("high").click()
    size_known(screen)
    assert screen.plan.size > usual.size
    screen.most.setValue(0.05)
    assert window.document.content.most_gb == 0.05 and window.document.content.level == "high"
    size_known(screen)
    tight = replace(screen.plan, limit=10_000_000, step=4, sensible=40_000_000)
    screen._sizes[screen._size_key()] = tight
    screen._show_size()
    assert "too small for a good picture" in screen.space_note.message and "0.042 GB" in screen.space_note.message
    screen._sizes[screen._size_key()] = replace(tight, step=1)
    screen._show_size()
    assert "a little less sharp" in screen.space_note.message
    screen._seconds = 9000
    screen.most.setValue(10)
    assert "For each hour" in screen._most_note.text() and "25" in screen._most_note.text()


def test_starting_again_smaller(window, screen, tmp_path, monkeypatch, slow):
    size_known(screen)
    slow.clear()
    save_as(monkeypatch, tmp_path / "a.mp4")
    screen.export_button.click()
    until(lambda: screen.progress.bar._part > 0)
    assert screen.progress.smaller_button.isHidden()
    step = screen._plan_now.step
    screen._growing = 6_000_000_000, 12_000_000_000, True
    screen._show_progress(0.5)
    assert not screen.progress.smaller_button.isHidden() and "12.0 GB at the end: more than your 10.0 GB" in screen.progress.detail.text()
    slow.set()
    screen.progress.smaller_button.click()
    assert screen.is_exporting and screen._plan_now.step == step + 1
    until(lambda: not screen.is_exporting, 30)
    assert (tmp_path / "a.mp4").is_file() and not list(tmp_path.glob(".*.part"))


def test_making_an_existing_video_smaller(window, files, tmp_path, monkeypatch, project, beeps):
    big = tmp_path / "big.mov"
    exporter.export_video(Renderer(project, 360), beeps, big, "mov")
    before = big.read_bytes()
    dialog = Smaller(window, window.settings, big)
    dialog.show()
    until(lambda: dialog.plan is not None)
    assert dialog.kinds.value == "webm" and "instead of" in dialog.result.text()
    monkeypatch.setattr("mouse.ui.smaller.QFileDialog.getSaveFileName", lambda *a: (str(tmp_path / "small.webm"), ""))
    dialog.start_button.click()
    until(lambda: dialog.made is not None or dialog._job is None, 30)
    assert dialog.made and dialog.result.text().startswith("Before") and big.read_bytes() == before, dialog.note.message
    assert (tmp_path / "small.webm").stat().st_size == dialog.made.size < len(before)
    assert not list(data_folder("unsaved").glob("smaller-*"))
    wanted = [w for w in dialog.findChildren(QWidget) if w.focusPolicy() & Qt.FocusPolicy.TabFocus]
    assert all(w.accessibleName() for w in wanted if not w.objectName().startswith("qt_"))
    dialog.reject()
    (tmp_path / "bad.mov").write_bytes(b"nothing")
    dialog = Smaller(window, window.settings, tmp_path / "bad.mov")
    until(lambda: dialog.note.message)
    assert "can’t read" in dialog.note.message and not dialog.start_button.isEnabled()
    dialog.reject()


def test_everything_has_a_name_and_the_keyboard_reaches_it(window, screen):
    screen.kinds.option("mp4").click()
    screen.shapes.option("9:16").click()
    screen.canvas.resize_object(2)
    screen.canvas.settled.emit()
    rest(50)
    wanted = {w for w in screen.findChildren(QWidget) if w.isVisible() and w.isEnabled() and w.focusPolicy() & Qt.FocusPolicy.TabFocus}
    assert all(w.accessibleName() for w in wanted), [w for w in wanted if not w.accessibleName()]
    reached = set()
    for _ in range(60):
        window.focusNextChild()
        reached.add(window.focusWidget())
    assert {w for w in wanted if not (isinstance(w, Choice) and not w.isChecked())} <= reached
