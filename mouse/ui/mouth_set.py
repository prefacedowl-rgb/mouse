"""Make the Mouth Set: a guided recording of about a minute, and a look at what came out of it."""

from pathlib import Path

import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter
from scipy.signal import resample_poly

from mouse.app.tasks import Task
from mouse.core.errors import MouseError
from mouse.film import mouth_set
from mouse.film.mouth_set import BY_SHAPE, PROMPTS, MouthSet, Prompt, Take, Unclear
from mouse.film.recorder import VideoRecorder
from mouse.film.video import VideoFrames, look_at
from mouse.ui import theme
from mouse.ui.devices import DevicePickers
from mouse.ui.excerpt_sound import ExcerptSound, output_format
from mouse.ui.stage import CameraStage, Card, Screen
from mouse.ui.widgets import Button, Choice, Choices, Note, Question, SidePanel, Toolbar, text

LEAD = 2.5  # seconds to get ready before the first prompt
MINUTE = round(sum(prompt.seconds for prompt in PROMPTS) + LEAD)


class GuideStage(CameraStage):
    """The camera's picture with what to do written large below the face."""

    def __init__(self):
        super().__init__("Mouth Set")
        self.words: tuple[str, str, str] | None = None  # a small line, the big one, and a hint
        self.part = 0.0

    def say(self, words: tuple[str, str, str] | None, part: float = 0.0) -> None:
        if words != self.words and words is not None:
            self.setAccessibleDescription(". ".join(words))
        self.words, self.part = words, part
        self.update()

    def paint_middle(self, painter: QPainter) -> None:
        super().paint_middle(painter)
        if self.words is None:
            return
        t = theme.now()
        height, width = self.camera.shape[:2] if self.camera is not None else (720, 1280)
        photo = self.fitted(width, height)
        flags = Qt.AlignmentFlag.AlignHCenter | Qt.TextFlag.TextWordWrap
        box = QRectF(0, 0, min(720.0, photo.width() - 32), 200)
        big = theme.font(34, 700)
        painter.setFont(big)
        tall = painter.boundingRect(box.adjusted(24, 0, -24, 0), flags, self.words[1]).height()
        if tall > 100:
            big = theme.font(24, 700)
            painter.setFont(big)
            tall = painter.boundingRect(box.adjusted(24, 0, -24, 0), flags, self.words[1]).height()
        box.setHeight(tall + 84)
        box.moveCenter(photo.center())
        box.moveBottom(photo.bottom() - 16)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(t.panel))
        painter.drawRoundedRect(box, 12, 12)
        painter.setPen(QColor(t.mute))
        painter.setFont(theme.font(14, 600))
        painter.drawText(QRectF(box.left() + 24, box.top() + 12, box.width() - 48, 20), Qt.AlignmentFlag.AlignHCenter, self.words[0])
        painter.setPen(QColor(t.ink))
        painter.setFont(big)
        painter.drawText(QRectF(box.left() + 24, box.top() + 32, box.width() - 48, tall), flags, self.words[1])
        painter.setPen(QColor(t.mute))
        painter.setFont(theme.font(14))
        painter.drawText(QRectF(box.left() + 24, box.bottom() - 46, box.width() - 48, 20), Qt.AlignmentFlag.AlignHCenter, self.words[2])
        line = QRectF(box.left() + 24, box.bottom() - 16, box.width() - 48, 6)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(t.track))
        painter.drawRoundedRect(line, 3, 3)
        painter.setBrush(QColor(theme.MUSTARD))
        painter.drawRoundedRect(QRectF(line.left(), line.top(), max(6.0, line.width() * self.part), 6), 3, 3)


class MouthSetScreen(Screen):
    back = Signal()
    ready = Signal()  # there is a complete set, and the user goes on

    def __init__(self):
        super().__init__()
        self.set: MouthSet | None = None
        self._task: Task | None = None
        self._plan: list[tuple[Prompt, float, float]] = []
        self._frames: list[tuple[np.ndarray, float]] = []
        self._is_saving = False
        self.back_button = Button("Back", "back", on_click=self.back.emit)
        self.next_button = Button("Use this Mouth Set", "next", "primary", icon_after=True, on_click=self.ready.emit)
        self.stage = GuideStage()
        self.stage.setAcceptDrops(False)
        self._heading, self._about = text("Your Mouth Set", 18, 700, wrap=True), text("", mute=True, wrap=True)
        self.note = Note()
        self.devices = DevicePickers()
        self.devices.changed.connect(self._open_again)
        self.start_button = Button("Start", "camera", "hero", on_click=self.record)
        self.cancel_button = Button("Cancel", kind="outline", on_click=self.cancel)
        self.list = Choices({p.shape: Choice(p.name, height=34) for p in PROMPTS}, "Mouth shapes", stacked=True)
        self.list.picked.connect(self.replay)
        self.play_button = Button("Play it", "play", "outline", on_click=lambda: self.replay(self.list.value))
        self.again_button = Button("Record this one again", "camera", "outline", on_click=lambda: self.open_camera(BY_SHAPE[self.list.value]))
        self.all_button = Button("Record everything again", "again", "outline", on_click=lambda: self.open_camera(None))
        self.delete_button = Button("Delete my Mouth Set", "bin", "outline", on_click=self.delete)
        side = SidePanel()
        side.add(self._heading, self._about, spacing=6)
        side.add(self.note)
        side.add(self.devices)
        side.add(self.start_button, self.cancel_button, spacing=8)
        side.add(self.list)
        side.add(self.play_button, self.again_button, self.all_button, self.delete_button, spacing=8)
        side.column.addStretch()
        self.build(Toolbar(self.back_button, "space", self.next_button), self.stage, side)
        self.films = VideoRecorder(self)
        self.films.opened.connect(self._camera_opened)
        self.films.level.connect(self.devices.wave.add_live)
        self.films.finished.connect(self._recorded)
        self.films.failed.connect(self._failed)
        self.sound = ExcerptSound(self)
        self._ticks = QTimer(self)
        self._ticks.setInterval(33)
        self._ticks.timeout.connect(self._tick)
        self._playing = QTimer(self)
        self._playing.setInterval(16)
        self._playing.timeout.connect(self._show_frame)

    # What the screen shows

    def open(self) -> None:
        self._stop()
        mouth_set.tidy()
        if mouth_set.takes():
            self._look()
        else:
            self._introduce()

    def _show(self, *widgets) -> None:
        for widget in (self.devices, self.start_button, self.cancel_button, self.list, self.play_button, self.again_button, self.all_button, self.delete_button):
            widget.setVisible(widget in widgets)
        self.next_button.setEnabled(False)

    def _introduce(self) -> None:
        self._show()
        self._heading.setText("Your Mouth Set")
        self._about.setText("Real pictures of your own mouth and eyes. With them, the object can speak any voice recording.")
        self.stage.show_card(Card("Show your mouth shapes once", f"It takes about a minute. Mouse shows you what to say, one sound after another. "
                                  "Everything stays on this computer, and you can delete it at any time. A video of yourself still looks better.",
                                  Button("Turn on the camera", "camera", "hero", on_click=lambda: self.open_camera(None)),
                                  Button("Not now", on_click=self.back.emit)))  # fmt: skip

    def _look(self, new: dict[str, Take] | None = None) -> None:
        """Find the best pictures in the recordings. New ones are only kept if a face can be seen in them."""
        self._show()
        self._heading.setText("Your Mouth Set")
        self._about.setText("")
        self.stage.is_on = False
        self.stage.say(None)
        self.stage.show_card(Card("Finding your best pictures…", "This takes a few seconds.", Button("Cancel", kind="outline", on_click=self.back.emit), busy=True))

        def work(task: Task):
            missing: list[str] = []
            if new:
                everything = mouth_set.takes() | new
                try:
                    if set(everything) >= set(BY_SHAPE):
                        mouth_set.build(mouth_set.folder(), everything, task.show_progress, task.cancel)
                    kept = new
                except Unclear as error:
                    missing = [shape for shape in error.shapes if shape in new]
                    kept = {shape: take for shape, take in new.items() if shape not in missing}
                    if not kept:
                        for take in new.values():
                            (mouth_set.folder() / take.file).unlink(missing_ok=True)
                        return None, str(error)
                mouth_set.keep(kept)
                if missing and not mouth_set.is_complete():
                    return None, str(Unclear(missing))
            if not mouth_set.is_complete():
                return None, "Some sounds are still missing. Choose one with a dash and record it."
            return mouth_set.load(progress=task.show_progress, cancel=task.cancel), ""

        self._task = Task(work)
        self._task.done.connect(self._found)
        self._task.failed.connect(self._failed)
        self._task.progress.connect(lambda part: self.stage.card and self.stage.card.layout().itemAt(0).widget().setText(f"Finding your best pictures… {part:.0%}"))
        self._task.start()

    def _found(self, result: tuple[MouthSet | None, str]) -> None:
        self.set, problem = result
        have = mouth_set.takes()
        if not have:
            self._introduce()
            self.note.say(problem)
            return
        notes = self.set.notes if self.set else {}
        self.stage.show_card(None)
        self._show(self.list, self.play_button, self.again_button, self.all_button, self.delete_button)
        self.next_button.setEnabled(self.set is not None)
        self._about.setText("Choose a sound to see it again. Anything can be recorded again on its own.")
        for prompt in PROMPTS:
            option = self.list.option(prompt.shape)
            option.setText(prompt.name + (" –" if prompt.shape not in have else " (could be better)" if prompt.shape in notes else ""))
        self.note.say(problem or " ".join(f"{BY_SHAPE[shape].name}: {note}" for shape, note in list(notes.items())[:2]))
        wrong = [prompt.shape for prompt in PROMPTS if prompt.shape not in have or prompt.shape in notes]
        self.list.pick(wrong[0] if wrong else PROMPTS[0].shape)
        self._show_choice()

    def _show_choice(self) -> None:
        self.play_button.setEnabled(self.list.value in mouth_set.takes())
        if self.set is not None:
            shape = self.list.value
            shots = [shot for shot in (*self.set.mouths, *reversed(self.set.eyes)) if shot.shape == shape]
            self.stage.show_photo(shots[0].picture if shots else self.set.picture)

    # Recording

    def open_camera(self, prompt: Prompt | None) -> None:
        """For one sound, or for all of them. Nothing is recorded before the user presses Start."""
        self._stop()
        self._prompts = (prompt,) if prompt else PROMPTS
        self.note.say("")
        self._show()
        self._heading.setText("Get ready")
        self._about.setText("Keep your whole face in the picture and look at the camera. Put a light in front of you, not behind you. Take off anything that covers your mouth.")
        self.stage.show_card(Card("Starting the camera…", "Your computer may ask if Mouse can use the camera and the microphone.",
                                  Button("Cancel", kind="outline", on_click=self.cancel), busy=True))  # fmt: skip
        self.devices.open(self.films)

    def _open_again(self) -> None:
        if self.films.is_open and not self.films.is_recording:
            self.films.close()
            self.open_camera(self._prompts[0] if len(self._prompts) == 1 else None)

    def _camera_opened(self) -> None:
        self.stage.show_card(None)
        self.stage.is_on, self.stage.camera, self.stage.sign = True, None, "Camera is on"
        self._show(self.devices, self.start_button, self.cancel_button)
        self.devices.allow_change(True)
        self.start_button.setEnabled(False)  # until the first picture
        self.start_button.setText("Start")
        self._say_ready()
        self._ticks.start()

    def _say_ready(self) -> None:
        if len(self._prompts) == 1:
            self.stage.say((self._prompts[0].name, self._prompts[0].say, self._prompts[0].how))
        else:
            self.stage.say((f"{len(PROMPTS)} short steps, {MINUTE} seconds", "Press Start, then do what it says here", "Say each sound until the next one comes."))

    def record(self) -> None:
        if not self.films.is_open or self.films.is_recording:
            return
        begin, self._plan = LEAD, []
        for prompt in self._prompts:
            self._plan.append((prompt, begin, begin + prompt.seconds))
            begin += prompt.seconds
        self._target = mouth_set.new_take()
        self.films.record(self._target)
        self.stage.sign = "Recording"
        self.devices.allow_change(False)
        self.start_button.hide()
        self._heading.setText("Recording")
        self._about.setText("Everything stays on this computer.")
        self.cancel_button.setFocus()

    def _tick(self) -> None:
        self.stage.camera = self.films.newest
        self.stage.update()
        if self.stage.camera is not None:
            self.start_button.setEnabled(True)
            self.note.say(self.films.problem or ("It’s dark. Put a light in front of you." if self.stage.camera[::16, ::16].mean() < 45 else ""))
        if not self.films.is_recording:
            return
        now = self.films.seconds
        if now >= self._plan[-1][2] + 0.2:
            self._finish()
            return
        for i, (prompt, begin, end) in enumerate(self._plan):
            if now < end:
                count = f"{i + 1} of {len(self._plan)}  •  {prompt.name}" if len(self._plan) > 1 else prompt.name
                if now < begin:
                    self.stage.say((f"Starting in {int(begin - now) + 1}", prompt.say, prompt.how))
                else:
                    self.stage.say((count, prompt.say, prompt.how), (now - begin) / (end - begin))
                return

    def _finish(self) -> None:
        self._ticks.stop()
        self._show()
        self.stage.is_on = False
        self.stage.say(None)
        self.stage.show_card(Card("Saving…", "This only takes a moment.", busy=True))
        self._is_saving = True
        self.films.finish()

    def _recorded(self, path: Path) -> None:
        if not self._is_saving:  # the user left before it was saved
            mouth_set.tidy()
            return
        self._is_saving = False
        self._look({prompt.shape: Take(path.name, begin, end) for prompt, begin, end in self._plan})

    def _failed(self, message: str) -> None:
        self._stop()
        if mouth_set.takes():
            self._found((None if not mouth_set.is_complete() or self.set is None else self.set, message))
        else:
            self._introduce()
            self.note.say(message)

    def cancel(self) -> None:
        self._stop()
        mouth_set.tidy()
        self.note.say("")
        if mouth_set.takes():
            self._look()
        else:
            self._introduce()

    # Looking at one of them

    def replay(self, shape: str) -> None:
        self._stop_playing()
        self._show_choice()
        take = mouth_set.takes().get(shape)
        if take is None:
            return
        path = mouth_set.folder() / take.file
        samples = self.set.sounds[shape] if self.set else np.zeros(int((take.end - take.begin) * 16000), np.float32)

        def work(task: Task):
            frames = []
            with VideoFrames(path, take.begin, short_side=480, mirror=True, hdr=look_at(path).hdr) as video:
                while (item := video.read()) is not None and item[1] < take.end:
                    if task.cancel.is_set():
                        break
                    frames.append((item[0], item[1] - take.begin))
            if not frames:
                raise MouseError("This recording can’t be shown. Record it again.")
            rate, channels = output_format()
            loud = np.clip(resample_poly(samples, rate, 16000) * 32767, -32768, 32767).astype("<i2")
            return frames, np.repeat(loud[:, None], channels, axis=1), rate

        self._task = Task(work)
        self._task.done.connect(self._play)
        self._task.failed.connect(self.note.say)
        self._task.start()

    def _play(self, result: tuple) -> None:
        self._frames, samples, rate = result
        self.sound.start(samples, rate)
        self._playing.start()

    def _show_frame(self) -> None:
        now = self.sound.seconds
        while len(self._frames) > 1 and self._frames[1][1] <= now:
            self._frames.pop(0)
        self.stage.show_photo(self._frames[0][0])
        if now >= self.sound.length - 0.01:
            self._stop_playing()
            self._show_choice()

    def _stop_playing(self) -> None:
        self._playing.stop()
        self.sound.stop()
        self._frames = []

    def delete(self) -> None:
        if Question(self.window(), "Delete your Mouth Set?", "The recordings of your face and voice are deleted from this computer. Projects that use only a voice recording will need a new one.",
                    {"cancel": "Keep it", "delete": "Delete it"}).ask() == "delete":  # fmt: skip
            self._stop()
            mouth_set.delete()
            self.set = None
            self.stage.show_photo(None)
            self._introduce()

    def _stop(self) -> None:
        self._is_saving = False
        self._stop_playing()
        self._ticks.stop()
        if self._task is not None:
            self._task.stop()
        self.films.close()
        self.stage.is_on, self.stage.camera = False, None
        self.stage.say(None)

    def leave(self) -> None:
        self._stop()
