"""Place your own eyes, nose and mouth on the object, and watch the whole recording with them."""

from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPainter

from mouse.app.tasks import Task
from mouse.audio.convert import convert_for_listening
from mouse.audio.loudness import STEPS_PER_SECOND, measure_loudness
from mouse.audio.overview import Overview
from mouse.audio.voice import Voice
from mouse.core.document import Document, Media
from mouse.core.history import History
from mouse.core.project import RealFace
from mouse.film import mouth_set
from mouse.film.film import Film
from mouse.film.played import Played, play_video, play_voice
from mouse.film.preview import Preview
from mouse.render.solid import Solid
from mouse.ui.excerpt_sound import output_format
from mouse.ui.player import SoundBar, clock
from mouse.ui.stage import Card, Screen, Stage
from mouse.ui.voice_sound import VoiceSound
from mouse.ui.widgets import Button, Note, SidePanel, Slider, Tick, Toolbar, checkerboard, draw_mat, text

FRAME_MS = 15
SLIDERS = {  # name in RealFace: label, lowest, highest; all in percent
    "size": ("Face size", 40, 180), "eyes": ("Eyes", 70, 160), "mouth": ("Mouth", 70, 160), "nose": ("Nose strength", 10, 100),
    "match": ("Colour match", 0, 100), "softness": ("Edge softness", 0, 100), "brightness": ("Brightness", 50, 200), "strength": ("Movement", 0, 160),
}  # fmt: skip
SYNC = 300  # milliseconds, both ways


class FilmStage(Stage):
    """The finished picture on the see-through pattern. Drag on it to move the face."""

    placing = Signal(float, float)  # fractions of the picture
    placed = Signal()

    def __init__(self):
        super().__init__("Your talking object")
        self.pixels: np.ndarray | None = None
        self._checks = checkerboard()
        self._drags = False

    def picture_box(self) -> QRectF:
        height, width = self.pixels.shape[:2]
        return self.fitted(width, height)

    def paint_middle(self, painter: QPainter) -> None:
        if self.pixels is None:
            super().paint_middle(painter)
            return
        box = self.picture_box()
        draw_mat(painter, box)
        painter.fillRect(box, self._checks)
        height, width = self.pixels.shape[:2]
        painter.drawImage(box, QImage(self.pixels.data, width, height, self.pixels.strides[0], QImage.Format.Format_RGBA8888))

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.pixels is not None and self.card is None:
            self._drags = self.picture_box().contains(event.position())
            self.mouseMoveEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drags:
            box = self.picture_box()
            self.placing.emit((event.position().x() - box.left()) / box.width(), (event.position().y() - box.top()) / box.height())

    def mouseReleaseEvent(self, event) -> None:
        if self._drags:
            self._drags = False
            self.placed.emit()


class RealFaceScreen(Screen):
    back = Signal()
    next = Signal()
    save = Signal()
    changed = Signal()
    got_further = Signal()  # something the export screen waits for is ready, or went wrong
    _drawn = Signal()

    def __init__(self):
        super().__init__()
        self._document: Document | None = None
        self._cutout: tuple | None = None  # its version, the colours, the mask, and the 3D object if it is one
        self._of: tuple | None = None  # which recording is being, or has been, looked through
        self._voice: Voice | None = None
        self._tasks: list[Task] = []
        self.played: Played | None = None
        self.playable: Path | None = None
        self.overview: Overview | None = None
        self.film: Film | None = None
        self.part, self.problem = 0.0, ""
        self._history = History()
        self._before: RealFace | None = None  # while something is being changed
        self.face = RealFace()
        self.sound = VoiceSound(self)
        self.preview = Preview(self._drawn.emit)
        self._drawn.connect(self._show_picture)
        self._frames = QTimer(self)
        self._frames.setTimerType(Qt.TimerType.PreciseTimer)
        self._frames.setInterval(FRAME_MS)
        self._frames.timeout.connect(self._show_frame)
        self.seconds = 0.0

        self.next_button = Button("Next: export", "next", "primary", icon_after=True, on_click=self.next.emit)
        self.undo_button = Button(icon="undo", name="Undo", on_click=self.undo)
        self.redo_button = Button(icon="redo", name="Redo", on_click=self.redo)
        self.save_button = Button("Save", "save", on_click=self.save.emit)
        self.back_button = Button("Cut out", "back", on_click=self.back.emit)
        toolbar = Toolbar(self.back_button, "line", self.undo_button, self.redo_button, "line", self.save_button, "space",
                          self.next_button)  # fmt: skip
        self.stage = FilmStage()
        self.stage.placing.connect(self._place)
        self.stage.placed.connect(self._settled)
        self.player = SoundBar("Play", "Pause")
        self.player.button.setMinimumWidth(116)
        self.player.button.clicked.connect(self.toggle)
        self.player.wave.moved.connect(self._scrubbed)
        self.build(toolbar, self.stage, self._make_side(), self.player)
        self._show_state()

    def _make_side(self) -> SidePanel:
        side = SidePanel()
        self.note = Note()
        self.retry_button = Button("Try again", "redo", "outline", on_click=self.try_again)
        side.add(self.note, self.retry_button, spacing=8)
        self.place_button = Button("Put the face in the middle", "reset", "outline", on_click=lambda: self._set(middle=None))
        side.add(text("Your face", 18, 700), text("Drag on the picture to move the face.", mute=True, wrap=True), self.place_button, spacing=8)
        self.sliders: dict[str, Slider] = {}
        for name, (label, low, high) in SLIDERS.items():
            slider = self.sliders[name] = Slider(label, low, high, 100, "%")
            slider.changed.connect(lambda value, n=name: self._slide(n, value / 100))
            slider.settled.connect(lambda _: self._settled())
            if name == "nose":
                self.nose = Tick("Nose")
                self.nose.clicked.connect(lambda: self._set(has_nose=self.nose.isChecked()))
                side.add(self.nose)
            side.add(slider)
        self.mirror = Tick("Mirror the face")
        self.mirror.clicked.connect(lambda: self._set(mirror=self.mirror.isChecked()))
        side.add(self.mirror)
        self.later = Slider("Lips earlier or later", -SYNC, SYNC, 0, " ms", signed=True)
        self.later.changed.connect(lambda value: self._slide("later", value))
        self.later.settled.connect(lambda _: self._settled())
        side.add(self.later, text("Only for fine-tuning. 0 is right for almost every recording.", 13, mute=True, wrap=True), spacing=4)
        self.reset_button = Button("Reset the look", "reset", "outline", on_click=self._reset)
        side.add(self.reset_button)
        side.column.addStretch()
        return side

    # What this screen gets from the others

    def show_document(self, document: Document | None) -> None:
        self.leave()
        self._stop_tasks()
        self._document, self._cutout, self._of, self._voice = document, None, None, None
        self.played = self.playable = self.overview = self.film = None
        self.part, self.problem, self.seconds = 0.0, "", 0.0
        self._history.clear()
        self.face = document.content.real if document else RealFace()
        self.back_button.setText("Your voice" if document and document.content.is_solid else "Cut out")
        self.back_button.setAccessibleName(self.back_button.text())
        self.back_button.updateGeometry()
        self.stage.pixels = None
        self.stage.show_photo(None)
        self.stage.show_card(None)
        self.player.wave.show_bars(())
        self._show_values()
        self._show_state()

    def show_object(self, version: tuple, colours: np.ndarray, mask: np.ndarray, solid: Solid | None = None) -> None:
        if self._cutout is None or self._cutout[0] != version:
            self._cutout = version, colours, mask.copy(), solid  # painting goes on in the same array later
            self._make_film()

    def use_voice(self, media: Media, voice: Voice) -> None:
        """Look through the whole recording in the background: where the head goes, and the sound."""
        document = self._document
        content = document.content
        key = media.file, *(() if content.has_video else (content.language, content.script, mouth_set.version()))
        if self._of == key or document is None:
            return
        self._stop_tasks()
        self.pause()
        old, self._of, self._voice, self.played, self.film, self.problem, self.part = self.playable, key, voice, None, None, "", 0.0
        self.playable = self.overview = None
        if old is not None:
            old.unlink(missing_ok=True)
        path, rate = document.media_path(media), output_format()[0]
        playable = document.folder / f"listen-{voice.wav.stem[-8:]}.flac"

        def listen(task: Task) -> tuple:
            overview = Overview(measure_loudness(voice.wav, 0.01).levels, STEPS_PER_SECOND)
            convert_for_listening(path, playable, rate, voice.seconds, task.cancel)
            return playable, overview

        self._run(listen, self._use_sound)
        self._run(self._player_of(path, voice), self._use_played, self._show_part)
        self._show_state()

    def _player_of(self, path: Path, voice: Voice):
        """The work that finds out who plays the face."""
        content = self._document.content
        if content.has_video:
            return lambda task: play_video(path, voice.seconds, task.show_progress, task.cancel)
        return lambda task: play_voice(voice.wav, content.language, content.script, task.show_progress, task.cancel)

    def _run(self, work, use, progress=None) -> None:
        task = Task(work)
        task.done.connect(use)
        task.failed.connect(self._failed)
        if progress:
            task.progress.connect(progress)
        self._tasks.append(task.start())

    def _stop_tasks(self) -> None:
        for task in self._tasks:
            task.stop()
        self._tasks = []

    def _use_sound(self, result: tuple) -> None:
        self.playable, self.overview = result
        self.player.wave.show_bars(self.overview.bars(0, self._voice.seconds / 500, 500))
        self._show_moment(self.seconds)
        self._show_state()
        self.got_further.emit()

    def _use_played(self, played: Played) -> None:
        self.played = played
        self._make_film()
        self.got_further.emit()

    def _show_part(self, part: float) -> None:
        self.part = part
        self._show_state()
        self.got_further.emit()

    def _failed(self, message: str) -> None:
        self._stop_tasks()
        self.problem = message
        self._show_state()
        self.got_further.emit()

    def try_again(self) -> None:
        if self.problem and self._voice is not None:
            self._of = None
            self.use_voice(self._document.content.voice, self._voice)

    def _make_film(self) -> None:
        self.film = None
        if self._cutout is not None and self.played is not None:
            _, colours, mask, solid = self._cutout
            make, mirror = self.played.make_actor, self.face.mirror
            self.film = Film(colours, mask, self.face, self.played.head, lambda: make(mirror), (round(self._voice.seconds * 16000), 16000), solid)
            self._ask()
        self._show_state()

    @property
    def is_ready(self) -> bool:
        return self.film is not None and self.playable is not None

    # Changing the look

    def _set(self, **changes) -> None:
        self._slide_all(changes)
        self._settled()

    def _slide(self, name: str, value) -> None:
        self._slide_all({name: value})

    def _slide_all(self, changes: dict) -> None:
        if self._document is None:
            return
        if self._before is None:
            self._before = self.face
        self.face = replace(self.face, **changes)
        self._ask()

    def _settled(self) -> None:
        before, self._before = self._before, None
        if before is None or before == self.face or self._document is None:
            return
        after = self.face
        self._history.add(lambda: self._use(before), lambda: self._use(after))
        self._use(after)

    def _use(self, face: RealFace) -> None:
        old, self.face = self._document.content.real, face
        self._document.update(real=face)
        if self.film is not None and (old.strength != face.strength or old.mirror != face.mirror):
            self._make_film()  # it needs more or less room now
        elif self.film is not None:
            self.film = self.film.with_face(face)
        self._show_values()
        self._ask()
        self._show_state()
        self.changed.emit()

    def undo(self) -> None:
        self.commit()
        self._history.undo()
        self._show_state()

    def redo(self) -> None:
        self.commit()
        self._history.redo()
        self._show_state()

    def _reset(self) -> None:
        self._set(**{name: getattr(RealFace(), name) for name in (*SLIDERS, "has_nose", "later")})

    def _place(self, x: float, y: float) -> None:
        if self.film is not None:
            self._slide("middle", self.film.spot(x, y, self.seconds))

    # Showing it

    def _show_values(self) -> None:
        for name, slider in self.sliders.items():
            slider.set(round(getattr(self.face, name) * 100))
        self.later.set(self.face.later)
        self.nose.setChecked(self.face.has_nose)
        self.mirror.setChecked(self.face.mirror)

    def _show_state(self) -> None:
        ready = self.film is not None
        self.note.say(self.problem or self.preview.problem or (self.played.note if self.played else ""))
        self.retry_button.setVisible(bool(self.problem))
        self.undo_button.setEnabled(self._history.can_undo)
        self.redo_button.setEnabled(self._history.can_redo)
        self.player.button.setEnabled(self.is_ready)
        self.next_button.setEnabled(self._cutout is not None and self._voice is not None and not self.problem)
        for widget in (*self.sliders.values(), self.later, self.nose, self.mirror, self.reset_button, self.place_button):
            widget.setEnabled(ready)
        self.sliders["nose"].setEnabled(ready and self.face.has_nose)
        if ready or self._document is None:
            self.stage.show_card(None)
        elif self.problem:
            self.stage.show_card(Card("Your face couldn’t be put on the object", self.problem))
        elif self._cutout is None:
            self._busy("Cutting out the object…", "This takes up to a minute, only the first time.")
        else:
            self._busy(self.waiting_for, "You can go on to the export screen meanwhile.")

    @property
    def waiting_for(self) -> str:
        words = "Following your face" if self._document.content.has_video else "Finding the mouth shapes"
        return f"{words}… {self.part:.0%}"

    def _busy(self, title: str, message: str) -> None:
        card = self.stage.card
        if card is not None and card.title.split("…")[0] == title.split("…")[0]:
            card.layout().itemAt(0).widget().setText(title)  # the moving bar doesn't start again
        else:
            self.stage.show_card(Card(title, message, busy=True))

    def _ask(self) -> None:
        if self.film is not None and self.isVisible():
            self.preview.ask(self.film, self.seconds, self.face)

    def _show_picture(self) -> None:
        if self.film is not None and self.preview.pixels is not None:
            self.stage.pixels = self.preview.pixels
            self.stage.update()
        if self.preview.problem:
            self.preview.close()
            self.note.say(self.preview.problem)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._ask()

    # Playing

    @property
    def is_playing(self) -> bool:
        return self._frames.isActive()

    def toggle(self) -> None:
        self.pause() if self.is_playing else self.play()

    def play(self) -> None:
        if not self.is_ready:
            return
        length = self._voice.seconds
        self.sound.play(self.playable, self.seconds if self.seconds < length - 0.02 else 0.0, 0.0, length, False)
        self._frames.start()
        self._show_playing(True)

    def pause(self) -> None:
        if self.is_playing:
            self._frames.stop()
            self.sound.stop()
            self._show_playing(False)

    def _show_playing(self, playing: bool) -> None:
        self.player.show_playing(playing)
        self.player.button.icon_name = "pause" if playing else "play"

    def _show_frame(self) -> None:
        over = self.sound.is_over
        self._show_moment(self.sound.position)
        if over:
            self.pause()

    def _show_moment(self, seconds: float) -> None:
        self.seconds = seconds
        length = self._voice.seconds if self._voice else 0
        self.player.wave.set_part(seconds / length if length else 0)
        name = self._document.content.voice.name if self._document and self._document.content.voice else ""
        self.player.say(name, f"{clock(seconds)} of {clock(length)}" if length else "")
        self._ask()

    def _scrubbed(self, part: float) -> None:
        playing = self.is_playing
        self.pause()
        self._show_moment(part * (self._voice.seconds if self._voice else 0))
        if playing:
            self.play()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self.toggle()
        else:
            super().keyPressEvent(event)

    def commit(self) -> None:
        for slider in (*self.sliders.values(), self.later):
            slider.finish()
        self._settled()

    def leave(self) -> None:
        self.pause()
        self.commit()
        self.preview.close()
