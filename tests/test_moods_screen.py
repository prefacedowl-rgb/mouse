"""The moods screen and its timeline in the real window, used with the mouse and the keyboard."""

import threading

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QMimeData, QPoint, QPointF, Qt
from PySide6.QtGui import QDragEnterEvent, QDragMoveEvent, QDropEvent, QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget
from test_app import application, files, make_project, quick_lips, rest, until, window  # noqa: F401 (fixtures)

from mouse.animation.moods import MoodSpan
from mouse.core.errors import Cancelled, MouseError
from mouse.lipsync.rhubarb import LipSync
from mouse.lipsync.timeline import MouthFix, MouthTimeline
from mouse.ui import moods as moods_module
from mouse.ui.timeline import LABELS, MOOD_TYPE

SHIFT, CONTROL, ALT = Qt.KeyboardModifier.ShiftModifier, Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.AltModifier
NONE, LEFT = Qt.KeyboardModifier.NoModifier, Qt.MouseButton.LeftButton


class FakeSound:
    """Silent, and its clock is moved by the test."""

    def __init__(self):
        self.position, self.is_over, self.plays = 0.0, False, []

    def play(self, path, at, first, last, loop):
        assert path.is_file()
        self.position, self.is_over = at, False
        self.plays.append((round(at, 2), round(first, 2), round(last, 2), loop))

    def stop(self):
        pass


@pytest.fixture
def screen(window, files):
    make_project(window, files)
    window.show_screen(window.face)
    until(lambda: window.face.placed and window.face.test)
    window.face.next_button.click()
    window.moods.sound = FakeSound()
    until(lambda: window.moods.is_heard and window.moods.lips and window.moods.is_settled)
    return window.moods


def spot(screen, seconds, track="mood") -> QPoint:
    return QPointF(screen.timeline._x(seconds), screen.timeline._track(track).center().y()).toPoint()


def drag(screen, start, end, modifier=NONE):
    line = screen.timeline
    QTest.mousePress(line, LEFT, modifier, start)
    for i in range(1, 6):
        at = QPointF(start + (end - start) * i / 5)
        QApplication.sendEvent(line, QMouseEvent(QEvent.Type.MouseMove, at, line.mapToGlobal(at), LEFT, LEFT, modifier))
    QTest.mouseRelease(line, LEFT, modifier, end)


def saved(window):
    return [(round(m.start, 2), round(m.end, 2), m.mood) for m in window.document.content.moods]


def test_the_recording_is_two_seconds(screen):
    assert screen.editor.seconds == 2 and screen._choosing.isVisible() and not screen._mood_part.isVisible()


def test_dropping_a_mood_on_the_timeline(screen, window):
    data = QMimeData()
    data.setData(MOOD_TYPE, b"sad")
    at, line = spot(screen, 0.0), screen.timeline
    rest = Qt.DropAction.CopyAction, data, LEFT, NONE
    QApplication.sendEvent(line, QDragEnterEvent(at, *rest))
    QApplication.sendEvent(line, QDragMoveEvent(at, *rest))
    assert line._ghost == ("sad", 0.0)
    line.grab()
    QApplication.sendEvent(line, QDropEvent(QPointF(at), *rest))
    assert saved(window) == [(0, 2, "sad")] and line._ghost is None and screen.mood_picker.currentText() == "Sad"


def make_moods(screen):
    """Happy from 0.2 to 0.8, and Calm from 1.2 to 1.6."""
    screen.editor.now = screen.editor.now.__class__(moods=(MoodSpan(0.2, 0.8, "happy"), MoodSpan(1.2, 1.6, "calm")))
    screen._store()


def test_moving_and_resizing_with_the_mouse(screen, window):
    make_moods(screen)
    drag(screen, spot(screen, 0.5), spot(screen, 0.6), CONTROL)
    assert saved(window)[0][:2] == pytest.approx((0.3, 0.9), abs=0.02) and screen._mood_part.isVisible()
    drag(screen, spot(screen, 0.9) - QPoint(3, 0), spot(screen, 1.0) - QPoint(3, 0), CONTROL)
    assert saved(window)[0][:2] == pytest.approx((0.3, 1.0), abs=0.02)
    drag(screen, spot(screen, 0.3) + QPoint(3, 0), spot(screen, 0.1) + QPoint(3, 0), CONTROL)
    assert saved(window)[0][:2] == pytest.approx((0.1, 1.0), abs=0.02)
    for _ in range(3):
        window._do("undo")
    assert saved(window)[0] == (0.2, 0.8, "happy")
    drag(screen, spot(screen, 0.5), spot(screen, 0.9) - QPoint(4, 0))  # nearly touching the next one, so it snaps
    assert window.document.content.moods[0].end == window.document.content.moods[1].start


def test_the_panel_and_keys_for_a_mood(screen, window):
    make_moods(screen)
    QTest.mouseClick(screen.timeline, LEFT, pos=spot(screen, 1.4))
    assert screen.mood_picker.currentText() == "Calm" and screen._mood_time.text() == "0:01.2 to 0:01.6"
    screen.mood_picker.setCurrentIndex(screen.mood_picker.findData("angry"))
    screen.mood_picker.activated.emit(0)
    assert saved(window)[1] == (1.2, 1.6, "angry")
    QTest.keyClick(screen.timeline, Qt.Key.Key_Left)
    QTest.keyClick(screen.timeline, Qt.Key.Key_Left)
    window._commit()
    assert saved(window)[1] == (1.0, 1.4, "angry")
    QTest.keyClick(screen.timeline, Qt.Key.Key_Right, ALT)
    window._commit()
    assert saved(window)[1] == (1.0, 1.5, "angry")
    window._do("undo"), window._do("undo")
    assert saved(window)[1] == (1.2, 1.6, "angry")  # each run of keys was one step
    QTest.keyClick(screen.timeline, Qt.Key.Key_PageUp)
    assert screen.editor.mood.mood == "happy"
    QTest.keyClick(screen.timeline, Qt.Key.Key_Delete)
    assert saved(window) == [(1.2, 1.6, "angry")] and screen._choosing.isVisible()
    screen.clear_button.click()
    assert saved(window) == [] and not screen.clear_button.isEnabled()


def test_clicking_a_mood_tile_adds_it_at_the_playhead(screen, window):
    make_moods(screen)
    screen.timeline.show_playhead(1.0)
    screen.tiles["surprised"].click()
    assert saved(window)[1] == (0.8, 1.2, "surprised")


def test_a_mood_changes_the_preview(screen):
    before = screen.canvas.motion.at(1.0).corner
    screen.add_mood("happy", 0)
    until(lambda: screen.is_settled)
    assert before == 0 and screen.canvas.motion.at(1.0).corner == 9


def test_correcting_a_mouth(screen, window):
    assert screen.lips.mouth.shapes == "XDX"
    QTest.mouseClick(screen.timeline, LEFT, pos=spot(screen, 0.6, "mouth"))
    assert screen._mouth_part.isVisible() and screen.shapes["D"].isChecked() and not screen.automatic_button.isEnabled()
    screen.shapes["F"].click()
    assert window.document.content.mouth_fixes == (MouthFix(6400, 12800, "F"),) and screen.shapes["F"].isChecked()
    until(lambda: screen.is_settled)
    assert screen.canvas.motion.at(0.6).shape == "F" and screen.timeline.mouth.shapes == "XFX"
    assert window.face._project().mouth.shapes == "XFX"  # “Test the voice” uses it too
    screen.automatic_button.click()
    assert window.document.content.mouth_fixes == () and screen.shapes["D"].isChecked()
    window._do("undo")
    assert screen.timeline.mouth.shapes == "XFX"


def test_a_tiny_mouth_is_zoomed_in_on(screen):
    mouth = MouthTimeline.from_cues([(i * 0.02, "ABCD"[i % 4]) for i in range(100)], 32000, 16000)
    screen._use_lips(LipSync(mouth))
    scale = screen.timeline._scale
    QTest.mouseClick(screen.timeline, LEFT, pos=spot(screen, 1.01, "mouth"))
    assert screen.timeline._scale >= scale and screen.timeline.block == (16000, 16320)
    assert screen.timeline._start <= 1.0 <= screen.timeline._start + screen.timeline._shown


def test_playing_scrubbing_and_looping(screen):
    sound = screen.sound
    QTest.keyClick(screen.canvas, Qt.Key.Key_Space)
    assert screen.is_playing and screen.play_button.text() == "Pause" and sound.plays == [(0, 0, 2, False)]
    sound.position = 0.6
    until(lambda: screen.timeline.playhead == 0.6)
    assert screen.canvas.seconds == 0.6 and screen._clock.text() == "0:00.6 of 0:02.0"
    drag(screen, spot(screen, 0.6, "ruler"), spot(screen, 1.2, "ruler"))
    assert screen.is_playing and sound.plays[-1][0] == pytest.approx(1.2, abs=0.01)
    sound.position, sound.is_over = 2.0, True
    until(lambda: not screen.is_playing)
    assert screen.timeline.playhead == 2 and screen.play_button.text() == "Play"
    make_moods(screen)
    QTest.mouseClick(screen.timeline, LEFT, pos=spot(screen, 1.4))
    screen.loop.click()
    screen.toggle()
    assert sound.plays[-1] == (1.2, 1.2, 1.6, True)
    screen.loop.click()  # carries on without looping
    assert sound.plays[-1] == (1.2, 0, 2, False)
    screen.back.emit()
    assert not screen.is_playing


def test_scrubbing_while_stopped_does_not_play(screen):
    QTest.mouseClick(screen.timeline, LEFT, pos=spot(screen, 1.5, "sound"))
    assert screen.canvas.seconds == pytest.approx(1.5, abs=0.01) and screen.sound.plays == []
    QTest.keyClick(screen.timeline, Qt.Key.Key_Home)
    assert screen.canvas.seconds == 0


def test_the_sliders(screen, window):
    slider = screen.sliders["bounce"].slider
    for _ in range(3):
        QTest.keyClick(slider, Qt.Key.Key_Right)
    window._commit()
    assert window.document.content.bounce == pytest.approx(0.53)
    window._do("undo")
    assert window.document.content.bounce == 0.5 and screen.sliders["bounce"].value == 50


def test_zooming(screen):
    line = screen.timeline
    assert line._fits and line._x(2) == pytest.approx(LABELS + line._width)
    line.show_playhead(1.0)
    at = line._x(1.0)
    screen.zoom_in.click()
    assert line._x(1.0) == pytest.approx(at) and line._shown < 2
    line.zoom_by(3)
    left, right = line._handle()
    QTest.mousePress(line, LEFT, pos=QPointF((left + right) / 2, line._track("strip").center().y()).toPoint())
    QTest.mouseMove(line, QPoint(LABELS + 5, line.height() - 8))
    QTest.mouseRelease(line, LEFT, pos=QPoint(LABELS + 5, line.height() - 8))
    assert line._start == 0
    screen.zoom_fit.click()
    assert line._fits


def test_suggesting(screen, window, monkeypatch):
    screen.suggest()
    assert "Nothing to suggest" in screen.suggest_note.text() and saved(window) == []
    monkeypatch.setattr(moods_module, "suggest_moods", lambda *a: (MoodSpan(0, 0.5, "calm"), MoodSpan(1, 1.5, "excited")))
    screen.suggest_button.click()
    assert saved(window) == [(0, 0.5, "calm"), (1, 1.5, "excited")] and "1 Calm and 1 Excited" in screen.suggest_note.text()
    window._do("undo")
    assert saved(window) == []


def test_saving_and_opening(screen, window, tmp_path):
    make_moods(screen)
    screen.timeline.choose_mouth(0.6)
    screen.fix_mouth("G")
    content = window.document.content
    window._save_to(tmp_path / "a.mouse", window.close_project)
    until(lambda: window.document is None)
    window.open_project(tmp_path / "a.mouse")
    until(lambda: window.face.placed and window.face.test)
    window.face.next_button.click()
    until(lambda: screen.lips is not None and screen.is_heard)
    assert not window.document.is_changed and screen.editor.now.moods == content.moods and screen.timeline.mouth.shapes == "XGX"


def test_failed_lip_sync_can_be_tried_again(screen, window, monkeypatch):
    def broken(*rest):
        raise MouseError("The lip sync program could not start.")

    monkeypatch.setattr(moods_module, "find_mouth_shapes", broken)
    screen._read_lips()
    until(lambda: screen.note.message)
    assert screen.retry_button.isVisible() and screen.timeline.mouth is None
    mouth = quick_lips(screen._voice.wav, "en").mouth
    monkeypatch.setattr(moods_module, "find_mouth_shapes", lambda *rest: LipSync(mouth, ((0.0, 2.0),)))
    screen.retry_button.click()
    until(lambda: screen.timeline.mouth is not None)
    assert "0:00 to 0:02" in screen.note.message and screen.retry_button.isVisible()


def test_everything_else_works_while_lip_sync_runs(screen, window, monkeypatch):
    seen, stopped = [], threading.Event()

    def slow(wav, language, progress, cancel):
        progress(0.42)
        cancel.wait(20)
        stopped.set()
        raise Cancelled

    monkeypatch.setattr(moods_module, "find_mouth_shapes", slow)
    screen._read_lips()
    until(lambda: "42%" in screen.timeline.mouth_message)
    screen.lips = None
    screen.add_mood("sad", 0.5)
    screen.toggle()
    seen.append(screen.is_playing)
    screen.toggle()
    assert seen == [True] and saved(window)[0][2] == "sad"
    window._drop_document()
    until(stopped.is_set)


def test_an_older_recording_is_replaced(screen, window, files):
    make_moods(screen)
    window.show_screen(window.voice)
    window.voice.use_file(files[1])
    until(lambda: window.voice.next_button.isEnabled())
    window.show_screen(window.face)
    window.show_screen(window.moods)
    until(lambda: screen.lips and screen.is_heard)
    assert not screen.undo_button.isEnabled() and len(screen.editor.moods) == 2


def test_everything_has_a_name_and_the_keyboard_reaches_it(screen, window):
    make_moods(screen)
    for choose in (lambda: screen.timeline.choose(), lambda: screen.timeline.choose(0), lambda: screen.timeline.choose_mouth(0.6)):
        choose()
        rest(20)
        wanted = {w for w in screen.findChildren(QWidget) if w.isVisible() and w.isEnabled() and w.focusPolicy() & Qt.FocusPolicy.TabFocus}
        assert all(w.accessibleName() for w in wanted) and screen.timeline in wanted
        reached, start = set(), None
        for _ in range(90):
            window.focusNextChild()
            now = window.focusWidget()
            if now is start:
                break
            start = start or now
            reached.add(now)
        assert wanted <= reached, [w.accessibleName() for w in wanted - reached]


def test_drawing_an_hour_only_draws_what_is_visible(application):
    import time

    from mouse.audio.overview import Overview
    from mouse.core.timeline_editor import Expressions, TimelineEditor
    from mouse.ui.timeline import Timeline

    line = Timeline()
    line.resize(1440, line.height())
    line.show_editor(TimelineEditor(3600, Expressions(tuple(MoodSpan(i * 6, i * 6 + 4, "calm") for i in range(600)))))
    line.show_sound(Overview(np.random.default_rng(1).random(360_000), 100))
    line.show_mouth(MouthTimeline.from_cues([(i * 0.1, "ABCDX"[i % 5]) for i in range(36_000)], 3600 * 16000, 16000))
    line.grab()
    for factor in (None, 12, 12):
        line.zoom_by(factor)
        times = []
        for i in range(5):
            line._scroll_to(line._start + line._shown / 9)
            start = time.perf_counter()
            line.grab()
            times.append(time.perf_counter() - start)
        assert min(times) < 0.1  # usually 5 to 20 ms
