"""Moods and movement: a timeline under the live object."""

import uuid
from pathlib import Path

import numpy as np
from PySide6.QtCore import QMimeData, QPoint, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QDrag, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QHBoxLayout, QVBoxLayout, QWidget

from mouse.animation.moods import MOODS
from mouse.animation.motion import Motion
from mouse.animation.suggest import suggest_moods
from mouse.app.tasks import Task
from mouse.audio.convert import RATE, convert_for_listening
from mouse.audio.loudness import STEPS_PER_SECOND, Loudness, measure_loudness
from mouse.audio.overview import Overview
from mouse.audio.pitch import Pitch, measure_pitch
from mouse.audio.voice import Voice
from mouse.core.document import Document, Media
from mouse.core.project import Project
from mouse.core.timeline_editor import SLIDERS, Expressions, TimelineEditor
from mouse.lipsync.rhubarb import LipSync, find_mouth_shapes
from mouse.lipsync.timeline import REST, MouthTimeline
from mouse.render.renderer import ObjectPicture
from mouse.ui.excerpt_sound import output_format
from mouse.ui.face_art import draw_lips, draw_mood
from mouse.ui.face_canvas import FaceCanvas
from mouse.ui.face_editor import FRAME_MS, REDO_HINT, UNDO_HINT, Tile, _grid, _heading
from mouse.ui.player import clock
from mouse.ui.stage import Screen
from mouse.ui.theme import numbers
from mouse.ui.timeline import MOOD_TYPE, Timeline
from mouse.ui.voice_sound import VoiceSound
from mouse.ui.widgets import Bar, Button, Note, Picker, SidePanel, Slider, Tick, Toolbar, text
from mouse.ui.zoom_canvas import ZoomCanvas

MOOD_ORDER = sorted(MOODS, key=lambda mood: mood == "neutral")  # Neutral last
SLIDER_NAMES = {"blinking": "Blinking", "brow_movement": "Eyebrow movement", "ear_wiggle": "Ear wiggle", "bounce": "Head bounce"}
SHAPE_NAMES = {"X": "Resting", "A": "Closed, as in M, B, P", "B": "Slightly open, as in S, T, EE", "C": "Open, as in E", "D": "Wide open, as in AH",
               "E": "A little round, as in O", "F": "Small and round, as in OO, W", "G": "Teeth on lip, as in F, V", "H": "Tongue up, as in L"}  # fmt: skip


class Preview(FaceCanvas):
    """The live object, only to look at."""

    def __init__(self):
        super().__init__("Preview")

    press_tool, move_tool, release_tool, tool_cursor = ZoomCanvas.press_tool, ZoomCanvas.move_tool, ZoomCanvas.release_tool, ZoomCanvas.tool_cursor

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Space:
            event.ignore()  # the screen plays or pauses
        else:
            ZoomCanvas.keyPressEvent(self, event)

    def _draw_guides(self, painter, box) -> None:
        pass

    def _draw_handles(self, painter) -> None:
        pass


class MoodTile(Tile):
    """Drag it onto the timeline, or click it."""

    def __init__(self, mood: str, paint):
        super().__init__(mood.capitalize(), 92, paint, QSize(70, 66), label=True)
        self._mood = mood
        self.setCheckable(False)
        self.setToolTip("Drag it onto the timeline, or click to add it at the playhead")
        self._press: QPoint | None = None

    def mousePressEvent(self, event) -> None:
        self._press = event.position().toPoint() if event.button() == Qt.MouseButton.LeftButton else None
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        moved = self._press is not None and (event.position().toPoint() - self._press).manhattanLength()
        if moved and moved >= QApplication.startDragDistance():
            self._press = None
            self.setDown(False)
            self.start_drag()
        else:
            super().mouseMoveEvent(event)

    def start_drag(self) -> None:
        data = QMimeData()
        data.setData(MOOD_TYPE, self._mood.encode())
        ratio = self.devicePixelRatioF()
        picture = QPixmap(QSize(60, 60) * ratio)
        picture.setDevicePixelRatio(ratio)
        picture.fill(Qt.GlobalColor.transparent)
        painter = QPainter(picture)
        self._paint(painter, QRectF(0, 0, 60, 60))
        painter.end()
        drag = QDrag(self)
        drag.setMimeData(data)
        drag.setPixmap(picture)
        drag.setHotSpot(QPoint(30, 30))
        drag.exec(Qt.DropAction.CopyAction)


class MoodsScreen(Screen):
    back = Signal()
    next = Signal()
    save = Signal()
    changed = Signal()
    got_further = Signal()  # another part of the sound is known, or the movement changed

    def __init__(self):
        super().__init__()
        self._document: Document | None = None
        self.editor: TimelineEditor | None = None
        self.overview: Overview | None = None
        self.reading = 0.0  # how much of the lip sync is done
        self.loudness: Loudness | None = None  # these arrive one by one, in this order for a long recording
        self.playable: Path | None = None
        self.pitch: Pitch | None = None
        self.lips: LipSync | None = None
        self._of: tuple | None = None  # which recording and language they belong to
        self._voice: Voice | None = None
        self._listening: list[Task] = []
        self._reading: Task | None = None
        self._moving: Task | None = None
        self._is_stale = False
        self._resumes = False
        self.sound = VoiceSound(self)
        self._frames = QTimer(self)
        self._frames.setTimerType(Qt.TimerType.PreciseTimer)
        self._frames.setInterval(FRAME_MS)
        self._frames.timeout.connect(self._show_frame)

        self.undo_button = Button("Undo", "undo", hint=UNDO_HINT, on_click=self.undo)
        self.redo_button = Button("Redo", "redo", hint=REDO_HINT, on_click=self.redo)
        self.save_button = Button("Save", "save", on_click=self.save.emit)
        self.next_button = Button("Next: export", "next", "primary", icon_after=True, on_click=self.next.emit)
        toolbar = Toolbar(Button("Face", "back", on_click=self.back.emit), "line", self.undo_button, self.redo_button, "line", self.save_button,
                          "space", self.next_button)  # fmt: skip
        self.canvas = Preview()
        self.build(toolbar, self.canvas, self._make_right(), left=self._make_left(), below=self._make_below())
        self._show_state()

    # The columns and the timeline

    def _make_left(self) -> SidePanel:
        left = SidePanel(256, "right", (12, 14, 12, 14), 10)
        left.column.addWidget(_heading("Moods"))
        about = text("Drag one onto the timeline, or click to add it at the playhead.", 13, mute=True, wrap=True)
        about.setContentsMargins(4, 0, 4, 0)
        left.column.addWidget(about)
        grid = _grid(2)
        self.tiles: dict[str, MoodTile] = {}
        for i, mood in enumerate(MOOD_ORDER):
            tile = self.tiles[mood] = MoodTile(mood, lambda p, box, m=mood: draw_mood(p, box, self.canvas.face_set, m))
            tile.clicked.connect(lambda _=False, m=mood: self.add_mood(m, self.timeline.playhead))
            grid.addWidget(tile, i // 2, i % 2)
        left.column.addLayout(grid)
        self.suggest_button = Button("Suggest moods", "sound", "outline", on_click=self.suggest)
        self.suggest_note = text("Adds Calm where your voice is softer and Excited where it is livelier. It only measures loudness and pitch, so please check.",
                                 13, mute=True, wrap=True)  # fmt: skip
        self.clear_button = Button("Remove all moods", "bin", "outline", on_click=lambda: self._change(self.editor.clear_moods))
        group = QVBoxLayout()
        group.setContentsMargins(4, 4, 4, 0)
        group.setSpacing(8)
        for widget in (self.suggest_button, self.suggest_note, self.clear_button):
            group.addWidget(widget)
        left.column.addLayout(group)
        left.column.addStretch()
        return left

    def _make_right(self) -> SidePanel:
        side = SidePanel()
        self.note = Note()
        self.retry_button = Button("Try lip sync again", "redo", "outline", on_click=self._read_lips)
        side.add(self.note, self.retry_button, spacing=8)
        # Nothing chosen
        self._choosing = _section()
        self._choosing.layout().addWidget(text("Pick something to change", 18, 700, wrap=True))
        self._choosing.layout().addWidget(text("Click a mood or a mouth on the timeline.", mute=True, wrap=True))
        self.mouth_button = Button("Change this mouth", kind="outline", on_click=lambda: self.timeline.choose_mouth(self.timeline.playhead))
        self.mouth_button.setToolTip("The mouth at the playhead")
        self._choosing.layout().addWidget(self.mouth_button)
        side.add(self._choosing)
        # A mood
        self._mood_part = _section()
        self._mood_part.layout().addWidget(text("Selected mood", mute=True))
        self.mood_picker = Picker("Selected mood", {m: m.capitalize() for m in MOOD_ORDER}, strong=True)
        self.mood_picker.activated.connect(lambda: self._change(lambda: self.editor.change_mood(self.mood_picker.currentData())))
        self._mood_part.layout().addWidget(self.mood_picker)
        self._mood_time = text("", mute=True)
        self._mood_time.setFont(numbers())
        self._mood_part.layout().addWidget(self._mood_time)
        self.delete_button = Button("Delete", "bin", "outline", on_click=lambda: self._change(self.editor.delete))
        self._mood_part.layout().addWidget(self.delete_button)
        side.add(self._mood_part)
        # A mouth
        self._mouth_part = _section()
        self._mouth_part.layout().addWidget(text("Mouth shape", 18, 700))
        self._mouth_time = text("", mute=True)
        self._mouth_time.setFont(numbers())
        self._mouth_part.layout().addWidget(self._mouth_time)
        grid = _grid(3)
        self.shapes: dict[str, Tile] = {}
        for i, (shape, name) in enumerate(SHAPE_NAMES.items()):
            tile = self.shapes[shape] = Tile(name, 50, lambda p, box, s=shape: draw_lips(p, box, self.canvas.face_set, s), QSize(56, 42))
            tile.clicked.connect(lambda _=False, s=shape: self.fix_mouth(s))
            grid.addWidget(tile, i // 3, i % 3)
        self._mouth_part.layout().addLayout(grid)
        self._shape_name = text("", weight=600, wrap=True)
        self._mouth_part.layout().addWidget(self._shape_name)
        self.automatic_button = Button("Use the automatic shape", "undo", "outline", on_click=lambda: self.fix_mouth(None))
        self._mouth_part.layout().addWidget(self.automatic_button)
        side.add(self._mouth_part)
        # Always
        side.column.addSpacing(4)
        side.add(text("Movement", 18, 700))
        self.sliders: dict[str, Slider] = {}
        for name, label in SLIDER_NAMES.items():
            slider = self.sliders[name] = Slider(label, 0, 100, 50, "%")
            slider.changed.connect(lambda value, n=name: self._slide(n, value))
            slider.settled.connect(lambda _: self._slid())
            side.add(slider)
        side.column.addStretch()
        return side

    def _make_below(self) -> Bar:
        below = Bar("top")
        self.play_button = Button("Play", "play", "hero", on_click=self.toggle)
        self.play_button.setMinimumWidth(116)
        self._clock = text("", 14)
        self._clock.setFont(numbers(14, 600))
        self.loop = Tick("Loop")
        self.loop.setToolTip("Play the chosen mood again and again, or everything if none is chosen")
        self.loop.clicked.connect(self._replay)
        self.zoom_out = Button(icon="minus", name="Zoom the timeline out", on_click=lambda: self.timeline.zoom_by(1 / 1.6))
        self.zoom_fit = Button("Show all", name="Show the whole recording", on_click=lambda: self.timeline.fit())
        self.zoom_in = Button(icon="plus", name="Zoom the timeline in", on_click=lambda: self.timeline.zoom_by(1.6))
        row = QHBoxLayout()
        row.setContentsMargins(16, 0, 16, 0)
        row.setSpacing(16)
        row.addWidget(self.play_button)
        row.addWidget(self._clock)
        row.addWidget(self.loop)
        row.addStretch()
        zoom = QHBoxLayout()
        zoom.setSpacing(6)
        for button in (self.zoom_out, self.zoom_fit, self.zoom_in):
            zoom.addWidget(button)
        row.addLayout(zoom)
        self.timeline = Timeline()
        self.timeline.scrubbed.connect(self._scrubbed)
        self.timeline.scrub_ended.connect(self._scrub_ended)
        self.timeline.selection_changed.connect(self._show_selection)
        self.timeline.moving.connect(self._moods_moving)
        self.timeline.settled.connect(self._store)
        self.timeline.dropped.connect(self.add_mood)
        column = QVBoxLayout(below)
        column.setContentsMargins(0, 10, 0, 2)
        column.setSpacing(4)
        column.addLayout(row)
        column.addWidget(self.timeline)
        return below

    # Getting ready

    def show_document(self, document: Document | None) -> None:
        self.pause()
        self._stop_tasks()
        self._document, self.editor, self.lips, self._of, self._voice = document, None, None, None, None
        self.loudness = self.overview = self.playable = self.pitch = None
        self.canvas.clear()
        self.canvas.show_card(None)
        self.timeline.show_editor(None)
        self.note.say("")
        self._show_selection()

    def _stop_tasks(self) -> None:
        for task in (*self._listening, self._reading, self._moving):
            if task is not None:
                task.stop()
        self._listening, self._reading, self._moving, self._is_stale = [], None, None, False

    def show_face(self, editor, picture: ObjectPicture, rgb: np.ndarray, face_set: str) -> None:
        self.canvas.face_set = self.timeline.style_name = face_set
        style = next((p.style for p in editor.parts if p.kind == "lips" and p.style), face_set)
        self.timeline.style_name = style
        self.canvas.show_face(editor, picture, rgb)
        self.timeline.refresh()
        self.update()

    def use_voice(self, media: Media, voice: Voice) -> None:
        """Measure the whole recording, and find its mouth shapes, in the background."""
        document, language = self._document, self._document.content.language
        if self._of == (media.file, language):
            return
        same_sound = self._of is not None and self._of[0] == media.file
        self.pause()
        self._of, self._voice, self.lips = (media.file, language), voice, None
        if same_sound:  # only the language changed
            self._read_lips()
            return
        self._stop_tasks()
        old, self.loudness, self.playable, self.pitch = self.playable, None, None, None
        if old is not None:
            old.unlink(missing_ok=True)  # an hour of it is 160 MB
        content = document.content
        now = Expressions(content.moods, content.mouth_fixes, *(getattr(content, name) for name in SLIDERS))
        self.editor = TimelineEditor(voice.seconds, now)
        self.timeline.show_editor(self.editor)
        rate, _ = output_format()

        playable = document.folder / f"listen-{uuid.uuid4().hex[:8]}.flac"

        def convert(task: Task) -> Path:
            convert_for_listening(document.media_path(media), playable, rate, voice.seconds, task.cancel)
            return playable

        self._listen(lambda task: (measure_loudness(voice.wav), Overview(measure_loudness(voice.wav, 0.01).levels, STEPS_PER_SECOND)), self._use_loudness)
        self._listen(convert, self._use_playable)
        self._listen(lambda task: measure_pitch(voice.wav, cancel=task.cancel), self._use_pitch)
        self._read_lips()
        self._show_selection()

    def _listen(self, work, use) -> None:
        task = Task(work)
        task.done.connect(use)
        task.failed.connect(self._sound_failed)
        self._listening.append(task.start())

    def _use_loudness(self, result: tuple[Loudness, Overview]) -> None:
        self.loudness, self.overview = result
        self.timeline.show_sound(self.overview)
        self._work_out()
        self.got_further.emit()

    def _use_playable(self, playable: Path) -> None:
        self.playable = playable
        self._show_state()
        self.got_further.emit()

    def _use_pitch(self, pitch: Pitch) -> None:
        self.pitch = pitch
        self._work_out()
        self._show_state()

    @property
    def is_heard(self) -> bool:
        """Whether everything about the sound is known."""
        return None not in (self.loudness, self.playable, self.pitch)

    def try_again(self) -> None:
        """After `problem`. The window gives the recording again if that is what went wrong."""
        if self._of is not None and self._voice is not None and self.lips is None and self._reading is None:
            self._read_lips()

    @property
    def problem(self) -> str:
        """Why the video can't be made, if something here went wrong."""
        if self._reading is None and self.lips is None and self._voice is not None:
            return self.note.message
        return self.note.message if self._of is None else ""

    def _sound_failed(self, message: str) -> None:
        self._of = None  # so that coming back to this screen tries again
        self.note.say(message)
        self.got_further.emit()

    def _read_lips(self) -> None:
        if self._reading is not None:
            self._reading.stop()
        wav, language = self._voice.wav, self._of[1]
        self._say_lips("")
        self._reading = Task(lambda t: find_mouth_shapes(wav, language, t.show_progress, t.cancel))
        self._reading.progress.connect(self._show_progress)
        self._reading.done.connect(self._use_lips)
        self._reading.failed.connect(self._lips_failed)
        self._show_progress(0)
        self._reading.start()

    def _show_progress(self, part: float) -> None:
        self.reading = part
        self.timeline.show_mouth(None, f"Finding mouth shapes… {part:.0%}. You can add moods meanwhile.")
        self.got_further.emit()

    def _use_lips(self, lips: LipSync) -> None:
        self._reading, self.lips = None, lips
        if lips.guessed:
            places = ", ".join(f"{clock(a, False)} to {clock(b, False)}" for a, b in lips.guessed[:3]) + ("…" if len(lips.guessed) > 3 else "")
            self._say_lips(f"Lip sync didn’t work from {places}. The mouth follows the loudness there.")
        self._show_mouth()
        self._work_out()
        self._show_selection()

    def _lips_failed(self, message: str) -> None:
        self._reading = None
        self._say_lips(message)
        self.timeline.show_mouth(None, "No mouth shapes yet.")
        self.got_further.emit()

    def _say_lips(self, message: str) -> None:
        self.note.say(message)
        self.retry_button.setVisible(bool(message))

    @property
    def mouth(self) -> MouthTimeline | None:
        """With the user's corrections."""
        return self.lips and self.lips.mouth.corrected(self.editor.now.fixes)

    def _show_mouth(self) -> None:
        if self.lips is not None:
            self.timeline.show_mouth(self.mouth)

    # The movement of the whole recording. For an hour this takes a tenth of a second, so it is done in the background.

    def _work_out(self) -> None:
        if self.loudness is None:
            return
        if self._moving is not None:
            self._is_stale = True
            return
        project = self.project()
        self._moving = Task(lambda task: Motion(project))
        self._moving.done.connect(self._use_motion)
        self._moving.failed.connect(lambda _: self._use_motion(None))
        self._moving.start()

    def project(self) -> Project:
        """Everything about the sound and the movement. It has no picture and no face yet."""
        now, content = self.editor.now, self._document.content
        mouth = self.mouth or MouthTimeline((0,), REST, max(1, round(self._voice.seconds * RATE)), RATE)
        sliders = {name: getattr(now, name) for name in SLIDERS}
        pitch = self.pitch or Pitch(np.zeros(0, np.float32))  # until it is known, the eyebrows only follow the loudness
        nothing = np.empty((0, 0, 3), np.uint8)
        return Project(nothing, nothing[..., 0], (), mouth, self.loudness, pitch, now.moods, self.canvas.face_set,
                       seed=content.seed, **sliders)  # fmt: skip

    def _use_motion(self, motion: Motion | None) -> None:
        self._moving = None
        if motion is not None:
            self.canvas.motion = motion
            self.canvas.update()
        if self._is_stale:
            self._is_stale = False
            self._work_out()
        else:
            self.got_further.emit()

    @property
    def is_settled(self) -> bool:
        """Whether the preview shows the newest changes."""
        return self._moving is None and self.canvas.motion is not None

    # Changing things

    def _change(self, change) -> None:
        if self.editor is not None:
            self._settle()
            change()
            self._store()

    def _settle(self) -> None:
        self.timeline.finish()
        for slider in self.sliders.values():
            slider.finish()

    def add_mood(self, mood: str, at: float) -> None:
        self.timeline.block = None
        self._change(lambda: self.editor.add(mood, at))

    def suggest(self) -> None:
        found = suggest_moods(self.loudness, self.pitch, self.editor.moods)
        if not found:
            self.suggest_note.setText("Nothing to suggest: your voice stays much the same, or those places already have a mood.")
            return
        self.timeline.block = None
        self._change(lambda: self.editor.add_all(found))
        calm = sum(m.mood == "calm" for m in found)
        self.suggest_note.setText(f"Added {calm} Calm and {len(found) - calm} Excited, from loudness and pitch only. Change or undo any you don’t like.")

    def fix_mouth(self, shape: str | None) -> None:
        if self.timeline.block and self.lips:
            self._change(lambda: self.editor.fix_mouth(*self.timeline.block, shape, self.lips.mouth))

    def undo(self) -> None:
        self._change(lambda: self.editor.undo())

    def redo(self) -> None:
        self._change(lambda: self.editor.redo())

    def _slide(self, name: str, value: int) -> None:
        if self.editor is None:
            return
        if not self.editor.is_busy:
            self.timeline.finish()
            self.editor.begin()
        self.editor.set_slider(name, value / 100)
        self._work_out()

    def _slid(self) -> None:
        if self.editor is not None and self.editor.end():
            self._store()

    def _moods_moving(self) -> None:
        self._work_out()
        self._show_times()

    def _store(self) -> None:
        now = self.editor.now
        self._document.update(moods=now.moods, mouth_fixes=now.fixes, **{name: getattr(now, name) for name in SLIDERS})
        self._show_mouth()
        self.timeline.refresh()
        self._work_out()
        self._show_selection()
        self.changed.emit()

    # Showing it

    def _show_selection(self) -> None:
        editor, block = self.editor, self.timeline.block
        mood = editor.mood if editor else None
        self._choosing.setVisible(mood is None and block is None)
        self._mood_part.setVisible(mood is not None)
        self._mouth_part.setVisible(mood is None and block is not None)
        self.retry_button.setVisible(bool(self.note.message) and self._reading is None and self._voice is not None)
        if editor is not None:
            for name, slider in self.sliders.items():
                slider.set(round(getattr(editor.now, name) * 100))
            if mood is not None:
                self.mood_picker.pick(mood.mood)
            elif block is not None and self.lips is not None:
                shape = self.mouth.block_at(block[0])[2]
                self._shape_name.setText(SHAPE_NAMES[shape])
                for key, tile in self.shapes.items():
                    tile.setChecked(key == shape)
                self.automatic_button.setEnabled(editor.is_fixed(*block))
        self._show_times()
        self._show_state()

    def _show_times(self) -> None:
        mood, block = self.editor and self.editor.mood, self.timeline.block
        if mood:
            self._mood_time.setText(f"{clock(mood.start)} to {clock(mood.end)}")
        elif block:
            self._mouth_time.setText(f"At {clock(block[0] / RATE)}, for {(block[1] - block[0]) / RATE:.2f} seconds")
        if self.editor is None:
            self._clock.setText("")
        else:
            self._clock.setText(f"{clock(self.timeline.playhead)} of {clock(self.editor.seconds)}")

    def _show_state(self) -> None:
        editor = self.editor
        self.undo_button.setEnabled(bool(editor and editor.history.can_undo))
        self.redo_button.setEnabled(bool(editor and editor.history.can_redo))
        self.play_button.setEnabled(self.playable is not None)
        self.suggest_button.setEnabled(self.pitch is not None and self.loudness is not None)
        self.clear_button.setEnabled(bool(editor and editor.moods))
        self.mouth_button.setEnabled(self.lips is not None)
        for widget in (*self.tiles.values(), *self.sliders.values(), self.loop, self.zoom_in, self.zoom_out, self.zoom_fit):
            widget.setEnabled(editor is not None)

    # Playing

    @property
    def is_playing(self) -> bool:
        return self._frames.isActive()

    def toggle(self) -> None:
        self.pause() if self.is_playing else self.play()

    def play(self) -> None:
        if self.playable is None:
            return
        self._settle()
        first, last, at = 0.0, self.editor.seconds, self.timeline.playhead
        if self.loop.isChecked() and self.editor.mood:
            first, last = self.editor.mood.start, self.editor.mood.end
        if not first <= at < last - 0.02:
            at = first
        self.sound.play(self.playable, at, first, last, self.loop.isChecked())
        self._show_playing(True)
        self._frames.start()
        self._show_frame()

    def pause(self) -> None:
        if self.is_playing:
            self._frames.stop()
            self.sound.stop()
            self._show_playing(False)

    def _replay(self) -> None:
        if self.is_playing:
            self.pause()
            self.play()

    def _show_playing(self, playing: bool) -> None:
        self.play_button.icon_name = "pause" if playing else "play"
        self.play_button.setText("Pause" if playing else "Play")
        self.play_button.setAccessibleName(self.play_button.text())

    def _show_frame(self) -> None:
        over = self.sound.is_over
        self._show_moment(self.sound.position, follow=True)
        if over:
            self.pause()

    def _show_moment(self, seconds: float, follow: bool = False) -> None:
        self.canvas.seconds = seconds
        self.canvas.update()
        self.timeline.show_playhead(seconds, follow)
        self._clock.setText(f"{clock(seconds)} of {clock(self.editor.seconds)}")

    def _scrubbed(self, seconds: float) -> None:
        if self.is_playing:
            self._resumes = True
            self.pause()
        self._show_moment(seconds)

    def _scrub_ended(self) -> None:
        if self._resumes:
            self._resumes = False
            self.play()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self.toggle()
        else:
            super().keyPressEvent(event)

    # The project

    def commit(self) -> None:
        if self.editor is not None:
            self._settle()

    def leave(self) -> None:
        self.pause()
        self.commit()


def _section() -> QWidget:
    part = QWidget()
    column = QVBoxLayout(part)
    column.setContentsMargins(0, 0, 0, 0)
    column.setSpacing(8)
    return part
