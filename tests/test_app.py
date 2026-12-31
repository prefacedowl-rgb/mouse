"""Drives the real window: every screen, saving, closing, recovery and errors."""

import os
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import soundfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtCore import QEventLoop, QMimeData, QPoint, QPointF, Qt, QTimer, QUrl  # noqa: E402
from PySide6.QtGui import QDropEvent  # noqa: E402
from PySide6.QtMultimedia import QAudioFormat  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from mouse.app.settings import Settings  # noqa: E402
from mouse.core.document import Document  # noqa: E402
from mouse.core.errors import Cancelled, MouseError  # noqa: E402
from mouse.core.paths import data_folder  # noqa: E402
from mouse.core.project_file import open_project  # noqa: E402
from mouse.lipsync.rhubarb import LipSync  # noqa: E402
from mouse.lipsync.timeline import MouthTimeline  # noqa: E402
from mouse.ui import cut_out, face_editor, moods, theme  # noqa: E402
from mouse.ui import window as window_module  # noqa: E402
from mouse.ui.widgets import Button, Choice, Slider  # noqa: E402
from mouse.ui.window import Window  # noqa: E402


@pytest.fixture(scope="session")
def application():
    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")
    app.styleHints().setTabFocusBehavior(Qt.TabFocusBehavior.TabFocusAllControls)
    theme.load_fonts()
    theme.use(app, False)
    return app


def disc(shape, x, y, radius):
    rows, columns = np.ogrid[: shape[0], : shape[1]]
    return np.where((rows - y) ** 2 + (columns - x) ** 2 < radius**2, 255, 0).astype(np.uint8)


@pytest.fixture
def files(tmp_path):
    mask = disc((600, 800), 400, 300, 150)[..., None]
    picture = np.where(mask, (40, 120, 220), (60, 160, 30)).astype(np.uint8)
    photo = tmp_path / "můj hrnek कप.png"
    photo.write_bytes(cv2.imencode(".png", picture)[1].tobytes())
    soundfile.write(tmp_path / "voice.wav", 0.3 * np.sin(np.arange(16000) / 10), 8000)
    return photo, tmp_path / "voice.wav"


@pytest.fixture
def window(application, tmp_path, monkeypatch):
    monkeypatch.setenv("MOUSE_DATA", str(tmp_path / "data"))
    monkeypatch.setattr(cut_out, "find_mask", lambda photo, cancel: disc(photo.rgb.shape, 400, 300, 150))
    monkeypatch.setattr(face_editor, "find_mouth_shapes", quick_lips)
    monkeypatch.setattr(moods, "find_mouth_shapes", quick_lips)
    monkeypatch.setattr(moods.VoiceSound, "play", lambda *a: pytest.fail("tests must not make a sound"))
    monkeypatch.setattr(face_editor.ExcerptSound, "start", lambda *a: pytest.fail("tests must not make a sound"))
    monkeypatch.setattr(Window, "ask", lambda self, title, *rest: pytest.fail(f"unexpected question: {title}"))
    monkeypatch.setattr(Window, "style", "drawn")  # the tests of a real face are in test_real_screen.py
    made = Window(Settings())
    made.show()
    made.activateWindow()
    QTest.qWaitForWindowActive(made)
    yield made
    made._drop_document()
    made.close()


def quick_lips(wav, language, *rest, **more):
    length = soundfile.info(wav).frames
    return LipSync(MouthTimeline.from_cues([(0, "X"), (0.4, "D"), (0.8, "X")], length, 16000))


def rest(milliseconds):
    """Let the window work. QTest.qWait would hold up the work in the background."""
    loop = QEventLoop()
    QTimer.singleShot(milliseconds, loop.quit)
    loop.exec()


def until(ready, seconds=15):
    end = time.monotonic() + seconds
    while not ready():
        assert time.monotonic() < end, "took too long"
        rest(10)


def answers(monkeypatch, *replies):
    asked, waiting = [], list(replies)

    def ask(self, title, message, options):
        asked.append(title)
        reply = waiting.pop(0)
        assert reply is None or reply in options
        return reply

    monkeypatch.setattr(Window, "ask", ask)
    return asked


def make_project(window, files, voice=True):
    window.home.new_button.click()
    window.use_photo(files[0])
    until(lambda: not window._busy)
    window.photo.next_button.click()
    if voice:
        window.voice.use_file(files[1])
        until(window.voice.next_button.isEnabled)
        window.voice.next_button.click()
    until(lambda: window.cutout.editor is not None)
    window.show_screen(window.cutout)


def drag(canvas, *points):
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=points[0])
    for point in points[1:]:
        QTest.mouseMove(canvas, point)
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=points[-1])


def middle(widget) -> QPoint:
    """The middle of the photo on the stage."""
    return widget.photo_box().center().toPoint()


def test_the_whole_way_from_photo_to_saved_and_back(window, files, tmp_path, monkeypatch):
    make_project(window, files)
    canvas = window.cutout.canvas
    drag(canvas, middle(canvas), middle(canvas) + QPoint(30, 0))
    assert window.document.painted[300, 400] == 0 and window.document.automatic[300, 400] == 255
    window.cutout.smooth.slider.setValue(50)
    target = tmp_path / "Můj hrnek कप"
    monkeypatch.setattr(window_module.QFileDialog, "getSaveFileName", lambda *a: (str(target), ""))
    window.cutout.next_button.click()
    assert window.stack.currentWidget() is window.face
    until(lambda: window.face.editor is not None)
    window.face.next_button.click()
    assert window.stack.currentWidget() is window.moods
    window.moods.next_button.click()
    assert window.stack.currentWidget() is window.export
    window.save(then=window.close_project)
    until(lambda: window.stack.currentWidget() is window.home)
    saved = target.with_name(target.name + ".mouse")
    assert saved.is_file() and window.document is None and not any(data_folder("unsaved").iterdir())
    assert [card.path for card in window.home.cards] == [saved] and not window.home.cards[0]._picture.isNull()

    window.home.cards[0].click()
    until(lambda: window.cutout.editor is not None)
    until(window.voice.next_button.isEnabled)
    assert window.stack.currentWidget() is window.face and not window.document.is_changed
    assert window.cutout.smooth.value == 50 and window.document.painted[300, 400] == 0
    assert window.document.content.voice.name == "voice.wav" and window.document.content.photo.name == files[0].name
    window.close_project()  # nothing changed, so nothing is asked
    assert window.document is None


def test_leaving_at_once_keeps_an_edge_change(window, files):
    make_project(window, files)
    window.cutout.smooth.slider.setValue(50)
    window.show_screen(window.face)  # before the half second that ends a run of arrow keys
    assert window.document.content.edges.smooth > 0


def test_closing_with_changes_asks(window, files, tmp_path, monkeypatch):
    make_project(window, files, voice=False)
    asked = answers(monkeypatch, "cancel", "save", "drop")
    window.close_project()
    assert window.document is not None and "Save" in asked[0]
    monkeypatch.setattr(window_module.QFileDialog, "getSaveFileName", lambda *a: ("", ""))
    window.close()  # “save”, but then no name is chosen
    assert window.document is not None and window.isVisible()
    window.close()
    until(lambda: not window.isVisible())
    assert window.document is None and not list(tmp_path.glob("*.mouse"))


def test_quitting_can_save_first(window, files, tmp_path, monkeypatch):
    make_project(window, files, voice=False)
    answers(monkeypatch, "save")
    monkeypatch.setattr(window_module.QFileDialog, "getSaveFileName", lambda *a: (str(tmp_path / "a.mouse"), ""))
    window.close()
    until(lambda: not window.isVisible())
    assert (tmp_path / "a.mouse").is_file() and window.document is None


def test_a_failed_save_keeps_the_project_open(window, files, tmp_path, monkeypatch):
    make_project(window, files, voice=False)
    asked = answers(monkeypatch, "ok")
    window._save_to(tmp_path / "gone" / "a.mouse", window.close_project)
    until(lambda: not window._busy)
    assert asked == ["Your project wasn’t saved"] and window.document.is_changed and window.document.path is None


def test_undo_redo_reset_and_nothing_kept(window, files):
    make_project(window, files, voice=False)
    screen, canvas = window.cutout, window.cutout.canvas
    assert not screen.undo_button.isEnabled()
    screen.size.slider.setValue(200)
    centre = middle(canvas)
    drag(canvas, *[centre + QPoint(x, y) for y in range(-160, 161, 60) for x in (-200, 200)])
    assert not window.document.painted.any()
    assert "Nothing is kept" in screen.note.message and not screen.next_button.isEnabled()
    QTest.keyClick(window, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert (window.document.painted == window.document.automatic).all() and not screen.note.message
    assert screen.next_button.isEnabled() and not screen.undo_button.isEnabled()
    screen.redo_button.click()
    assert not window.document.painted.any()
    screen.reset_button.click()
    assert window.document.painted.any()
    until(lambda: screen._finishing is None)
    assert screen.editor.mask[300, 400] == 255


def test_dragging_an_edge_slider_is_one_undo_step(window, files):
    make_project(window, files, voice=False)
    screen, slider = window.cutout, window.cutout.grow.slider
    y = 12
    QTest.mousePress(slider, Qt.MouseButton.LeftButton, pos=QPoint(slider.width() // 2, y))
    for x in range(slider.width() // 2, slider.width(), 10):
        QTest.mouseMove(slider, QPoint(x, y))
    QTest.mouseRelease(slider, Qt.MouseButton.LeftButton, pos=QPoint(slider.width(), y))
    assert screen.grow.value > 90 and window.document.content.edges.grow > 0.015
    until(lambda: screen._finishing is None)
    assert screen.editor.mask[300, 400 + 155] == 255
    screen.undo_button.click()
    assert screen.grow.value == 0 and window.document.content.edges.grow == 0 and not screen.undo_button.isEnabled()


def test_zoom_keeps_the_point_under_the_mouse(window, files):
    make_project(window, files, voice=False)
    canvas = window.cutout.canvas
    at = QPointF(middle(canvas) + QPoint(60, 40))
    before = canvas.photo_point(at)
    canvas.zoom_by(5, at)
    after = canvas.photo_point(at)
    assert canvas.zoom_percent == 500 and abs(before.x() - after.x()) < 0.01 and abs(before.y() - after.y()) < 0.01
    for _ in range(80):
        canvas.zoom_by(1.25)
    assert canvas.zoom_percent == 3200
    window.cutout.zoom.fit.click()
    assert canvas.zoom_percent == 100


def test_no_clear_object_means_painting_by_hand(window, files, monkeypatch):
    monkeypatch.setattr(cut_out, "find_mask", lambda photo, cancel: np.zeros(photo.rgb.shape[:2], np.uint8))
    make_project(window, files, voice=False)
    screen = window.cutout
    window.show_screen(screen)
    assert "No clear object" in screen.note.message and screen.brush.value == "keep" and screen.ghost.isChecked()
    assert not screen.next_button.isEnabled()
    drag(screen.canvas, middle(screen.canvas), middle(screen.canvas) + QPoint(20, 0))
    assert window.document.painted[300, 400] == 255 and screen.next_button.isEnabled() and not screen.note.message


def test_cancelling_and_failing_the_cutout(window, files, monkeypatch):
    def slow(photo, cancel):
        assert cancel.wait(10)
        raise Cancelled

    monkeypatch.setattr(cut_out, "find_mask", slow)
    window.new_project()
    window.use_photo(files[0])
    until(lambda: not window._busy)
    screen = window.cutout
    window.show_screen(screen)
    assert screen.canvas.card.title == "Finding the object…" and not screen.next_button.isEnabled()
    screen.canvas.card.findChild(Button).click()
    assert screen.canvas.card.title == "Stopped"

    def broken(photo, cancel):
        raise MouseError("Not enough memory.")

    monkeypatch.setattr(cut_out, "find_mask", broken)
    screen.canvas.card.findChildren(Button)[0].click()
    until(lambda: screen.canvas.card.title == "The object wasn’t cut out")
    screen.canvas.card.findChildren(Button)[1].click()  # paint it by hand
    assert screen.editor is not None and screen.brush.value == "keep"


def test_try_again(window, files, monkeypatch):
    make_project(window, files, voice=False)
    screen = window.cutout
    monkeypatch.setattr(cut_out, "look_closer", lambda rgb, mask, cancel: disc(mask.shape, 300, 300, 100))
    screen.again_button.click()
    until(lambda: screen._task is None and screen._finishing is None)
    assert window.document.painted[300, 300] == 255 and window.document.painted[300, 500] == 0
    monkeypatch.setattr(cut_out, "look_closer", lambda rgb, mask, cancel: np.zeros_like(mask))
    before = window.document.painted
    screen.again_button.click()
    until(lambda: screen._task is None)
    assert window.document.painted is before and "unchanged" in screen.note.message
    screen.undo_button.click()
    assert window.document.painted[300, 500] == 255


def test_picking_the_right_object_with_a_box(window, files, monkeypatch):
    make_project(window, files)
    screen, boxes = window.cutout, []

    def inside(rgb, box, kept, cancel):
        assert kept[300, 450] == 255
        boxes.append(box)
        return disc(rgb.shape, 300, 300, 80)

    monkeypatch.setattr(cut_out, "look_inside", inside)
    canvas, before = screen.canvas, window.document.painted
    screen.pick_button.click()
    assert canvas.is_boxing and "Draw a box" in screen.note.message and screen.ghost.isChecked()
    drag(canvas, middle(canvas), middle(canvas) + QPoint(1, 1))  # a slip
    assert canvas.is_boxing and not boxes and window.document.painted is before
    start, end = (canvas.stage_point(QPointF(*at)).toPoint() for at in ((200, 210), (420, 400)))
    drag(canvas, end, start)  # any direction works
    until(lambda: boxes and screen._task is None and screen._finishing is None)
    assert boxes[0] == pytest.approx((200, 210, 420, 400), abs=4)
    assert window.document.painted[300, 300] == 255 and window.document.painted[300, 450] == 0
    assert not canvas.is_boxing and not screen.note.message and screen.pick_button.text() == "Pick the object"
    screen.undo_button.click()
    assert window.document.painted[300, 450] == 255
    screen.pick_button.click()
    screen.pick_button.click()
    assert not canvas.is_boxing and not screen.note.message


def test_bad_photos_and_recordings_say_what_to_do(window, files, tmp_path):
    (tmp_path / "bad.jpg").write_bytes(b"nope")
    (tmp_path / "bad.mp3").write_bytes(b"nope")
    soundfile.write(tmp_path / "silent.wav", np.zeros(8000), 8000)
    soundfile.write(tmp_path / "tiny.wav", 0.3 * np.sin(np.arange(1600) / 10), 8000)
    window.new_project()
    window.use_photo(tmp_path / "bad.jpg")
    until(lambda: not window._busy)
    assert "damaged" in window.photo.note.message and not window.photo.next_button.isEnabled()
    window.use_photo(files[0])
    until(lambda: not window._busy)
    assert not window.photo.note.message
    window.show_screen(window.voice)
    voice = window.voice
    voice.use_file(tmp_path / "bad.mp3")
    until(lambda: bool(voice.note.message))
    assert "could not be read" in voice.note.message and voice.stage.card.title == "Drop a recording here"
    voice.use_file(tmp_path / "silent.wav")
    until(voice.next_button.isEnabled)
    assert "silent" in voice.note.message
    voice.use_file(tmp_path / "tiny.wav")
    until(lambda: voice.next_button.isEnabled() and not voice.note.message)
    good = window.document.content.voice
    voice.use_file(tmp_path / "bad.mp3")  # the good one must still be there afterwards
    until(lambda: bool(voice.note.message))
    until(voice.next_button.isEnabled)
    assert window.document.content.voice == good


def test_small_photo_warning(window, tmp_path):
    (tmp_path / "small.png").write_bytes(cv2.imencode(".png", np.zeros((499, 900, 3), np.uint8))[1].tobytes())
    window.new_project()
    window.use_photo(tmp_path / "small.png")
    until(lambda: not window._busy)
    assert "small" in window.photo.note.message and window.photo.next_button.isEnabled()


def test_another_photo_asks_before_losing_brush_strokes(window, files, monkeypatch):
    make_project(window, files, voice=False)
    drag(window.cutout.canvas, middle(window.cutout.canvas))
    painted = window.document.painted
    asked = answers(monkeypatch, "cancel", "use")
    window.use_photo(files[0])
    assert window.document.painted is painted
    window.use_photo(files[0])
    until(lambda: not window._busy and window.cutout.editor is not None)
    assert len(asked) == 2 and (window.document.painted == window.document.automatic).all()


@pytest.mark.parametrize("kind", ["Int16", "Float", "UInt8", "Int32"])
def test_recording(window, files, kind):
    """Sound is fed in directly, so this needs no microphone."""
    make_project(window, files, voice=False)
    window.show_screen(window.voice)
    voice, sound = window.voice, QAudioFormat()
    sound.setSampleRate(48000)
    sound.setChannelCount(2)
    sound.setSampleFormat(getattr(QAudioFormat.SampleFormat, kind))
    wave = 0.5 * np.sin(np.arange(48000) / 48000 * 2 * np.pi * 220)
    data = np.repeat(wave, 2)
    raw = {"Int16": lambda: (data * 32767).astype("i2"), "Float": lambda: data.astype("f4"), "UInt8": lambda: (data * 127 + 128).astype("u1"),
           "Int32": lambda: (data * 2147483000).astype("i4")}[kind]().tobytes()  # fmt: skip
    voice.recorder.begin(window.document.folder / "voice-0123abcd.wav", sound)
    voice._recording()
    for start in range(0, len(raw), 1001):  # pieces that cut samples in half
        voice.recorder.receive(raw[start : start + 1001])
    voice.stop_recording()
    until(voice.next_button.isEnabled)
    media = window.document.content.voice
    recorded, rate = soundfile.read(window.document.media_path(media))
    assert rate == 48000 and len(recorded) == 48000 and np.abs(recorded - wave).max() < 0.02
    assert media.name.startswith("Recording ")


def test_cancelled_and_empty_recordings_leave_nothing(window, files):
    make_project(window, files, voice=False)
    window.show_screen(window.voice)
    voice, sound = window.voice, QAudioFormat()
    sound.setSampleRate(48000), sound.setChannelCount(1), sound.setSampleFormat(QAudioFormat.SampleFormat.Int16)
    for data in (b"\1\2" * 500, b""):
        voice.recorder.begin(window.document.folder / "voice-0123abcd.wav", sound)
        voice._recording()
        voice.recorder.receive(data)
        voice._cancel() if data else voice.stop_recording()
        assert not list(window.document.folder.glob("voice-*")) and window.document.content.voice is None
    assert "Nothing was recorded" in voice.note.message


def test_recovery_after_a_crash(window, files, tmp_path, monkeypatch):
    make_project(window, files)
    drag(window.cutout.canvas, middle(window.cutout.canvas))
    painted = window.document.painted
    window.autosave()
    other = Window(Settings())
    assert not other.home.recovery.isVisibleTo(other)  # still open here, so it must not be offered
    crashed = tmp_path / "copy"
    shutil.copytree(window.document.folder, crashed)
    window._drop_document()
    shutil.copytree(crashed, data_folder("unsaved") / "crashed")
    (data_folder("unsaved") / "crashed" / "open.lock").unlink()
    again = Window(Settings())
    again.show()
    assert again.home.recovery.isVisible()
    again.home.recovery.keep.click()
    until(lambda: again.cutout.editor is not None)
    assert (again.document.painted == painted).all() and again.document.is_changed
    assert again.document.content.voice.name == "voice.wav"
    again._drop_document()
    again.close(), other.close()


def test_missing_and_damaged_projects(window, tmp_path, monkeypatch):
    gone, bad = tmp_path / "gone.mouse", tmp_path / "bad.mouse"
    bad.write_bytes(b"nope")
    window.settings.add_recent(bad), window.settings.add_recent(gone)
    window.show_home()
    cards = {card.path: card for card in window.home.cards}
    assert cards[gone].missing and not cards[bad].missing
    cards[bad].click()
    until(lambda: not window._busy)
    assert "damaged" in window.home.note.message and window.stack.currentWidget() is window.home
    answers(monkeypatch, "remove")
    next(card for card in window.home.cards if card.missing).click()
    assert [card.path for card in window.home.cards] == [bad]


def test_dropping_a_photo_on_home(window, files):
    data = QMimeData()
    data.setUrls([QUrl.fromLocalFile(str(files[0]))])
    window.home.dropEvent(QDropEvent(QPointF(5, 5), Qt.DropAction.CopyAction, data, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
    until(lambda: window.document is not None and window.document.content.photo is not None)
    assert window.stack.currentWidget() is window.photo


def test_saving_twice_only_keeps_real_changes(window, files, tmp_path):
    make_project(window, files, voice=False)
    window._save_to(tmp_path / "a.mouse", None)
    until(lambda: not window._busy)
    assert not window.document.is_changed and Document.recover(window.document.folder) is None
    drag(window.cutout.canvas, middle(window.cutout.canvas))
    assert window.document.is_changed
    window.save()
    until(lambda: not window._busy)
    opened = open_project(tmp_path / "a.mouse", tmp_path / "again")
    assert (opened.painted == window.document.painted).all()


def test_everything_can_be_reached_with_the_keyboard_and_has_a_name(window, files):
    make_project(window, files)
    for screen in (window.home, window.photo, window.voice, window.cutout):
        window.show_screen(screen)
        until(lambda: True)
        wanted = {w for w in screen.findChildren(QWidget) if w.isVisible() and w.isEnabled() and w.focusPolicy() & Qt.FocusPolicy.TabFocus}
        assert all(w.accessibleName() for w in wanted), [w for w in wanted if not w.accessibleName()]
        reached, start = set(), None
        for _ in range(80):
            window.focusNextChild()
            now = window.focusWidget()
            if now is start:
                break
            start = start or now
            reached.add(now)
        # Only the chosen one of a row takes the Tab key. The arrow keys go to the others.
        assert {w for w in wanted if not (isinstance(w, Choice) and not w.isChecked())} <= reached


def test_arrow_keys_move_along_a_row_of_choices(window, files):
    make_project(window, files, voice=False)
    window.show_screen(window.cutout)
    window.cutout.brush._options["erase"].setFocus()
    QTest.keyClick(window.cutout.brush._options["erase"], Qt.Key.Key_Left)
    assert window.cutout.brush.value == "keep" and window.cutout.ghost.isChecked()


def test_slider_with_arrow_keys_settles_once(application):
    slider, seen = Slider("Test", 0, 100, 10), []
    slider.settled.connect(seen.append)
    slider.show()
    for _ in range(5):
        QTest.keyClick(slider.slider, Qt.Key.Key_Right)
    assert slider.value == 15 and seen == []
    until(lambda: seen)
    assert seen == [10]


def test_a_working_microphone_is_not_mistaken_for_a_broken_one(window, files, monkeypatch):
    """A stand-in for the microphone that answers with Qt's own “no error” value."""
    from PySide6.QtCore import QBuffer
    from PySide6.QtMultimedia import QAudioSource, QMediaDevices

    from mouse.audio import recorder as module

    if QMediaDevices.defaultAudioInput().isNull():
        pytest.skip("this computer has no microphone")

    class Quiet(QAudioSource):
        def start(self):
            self.stream = QBuffer(self)
            self.stream.open(QBuffer.OpenModeFlag.ReadWrite)
            return self.stream

    monkeypatch.setattr(module, "QAudioSource", Quiet)
    recorder, problems, started = module.Recorder(), [], []
    recorder.failed.connect(problems.append)
    recorder.started.connect(lambda: started.append(True))
    recorder.start(files[0].with_name("voice-0123abcd.wav"))
    assert recorder.is_recording and started and not problems
    recorder._state_changed(recorder._source.state())  # “stopped”, without an error
    assert recorder.is_recording and not problems
    recorder.discard()
