"""Add the voice: a video of the user talking, or only a recording of the voice.

A video shows the user's real face on the object, so the lips always fit. For a recording alone, the face
comes from the Mouth Set. Older projects with a drawn face only use recordings.
"""

import time
import uuid
from pathlib import Path

from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import QPlainTextEdit

from mouse.app.tasks import Task
from mouse.audio.recorder import Recorder
from mouse.audio.voice import Voice, read_voice
from mouse.core.document import VIDEO_TYPES, VOICE_TYPES, Document, Media
from mouse.core.project_file import LONGEST_SCRIPT
from mouse.film import mouth_set
from mouse.film.recorder import SUFFIX, VideoRecorder
from mouse.film.video import check_video
from mouse.ui import theme
from mouse.ui.devices import DevicePickers
from mouse.ui.player import PlayerBar, clock
from mouse.ui.stage import CameraStage, Card, Screen
from mouse.ui.widgets import Button, Note, Picker, SidePanel, Toolbar, Wave, text

SILENT = "This recording is silent, so the mouth will stay still. Choose another one if that isn’t what you want."
DARK = "It’s dark, so your face will look grainy. Put a light in front of you."
LANGUAGES = {"en": "English", "other": "Another language"}


class AddVoice(Screen):
    back = Signal()
    choose = Signal()  # a recording
    choose_video = Signal()
    wants_mouth_set = Signal()  # before a recording alone can be used
    next = Signal()
    save = Signal()
    changed = Signal()
    ready = Signal()  # `current` has a recording that can be used

    def __init__(self):
        super().__init__()
        self._document: Document | None = None
        self._task: Task | None = None
        self.current: tuple[Media, Voice] | None = None
        self.next_button = Button("Next: cut out", "next", "primary", icon_after=True, on_click=self.next.emit)
        self.save_button = Button("Save", "save", on_click=self.save.emit)
        toolbar = Toolbar(Button("Photo", "back", on_click=self.back.emit), "line", self.save_button, "space", self.next_button)
        self.stage = CameraStage("Photo")
        self.stage.dropped.connect(self.use_file)
        self.player = PlayerBar()
        self.player.failed.connect(lambda message: self.note.say(message))
        self._heading, self._about = text("", 18, 700, wrap=True), text("", mute=True, wrap=True)
        self.note = Note()
        self._language_label = text("Language spoken", weight=600)
        self.language = Picker("Language spoken", LANGUAGES)
        self.language.activated.connect(self._pick_language)
        self._language_help = text("English lips also follow the words. Other languages follow the sound.", 13, mute=True, wrap=True)
        self.video_button = Button("Record a video of yourself", "camera", "outline", on_click=self.open_camera)
        self.other_video_button = Button("Choose a video", "folder", "outline", on_click=self.choose_video.emit)
        self.file_button = Button("Choose another recording", "sound", "outline", on_click=lambda: self._only_voice(self.choose.emit))
        self.record_button = Button("Record again", "microphone", "outline", on_click=lambda: self._only_voice(self.start_recording))
        self.devices = DevicePickers()
        self.devices.changed.connect(self._open_again)
        self.film_button = Button("Start recording", "camera", "hero", on_click=self.film)
        self.close_button = Button("Cancel", kind="outline", on_click=self._cancel)
        self._script_label = text("What is said (optional)", weight=600)
        self.script = QPlainTextEdit()
        self.script.setAccessibleName("What is said")
        self.script.setPlaceholderText("Type or paste the words here for more accurate lips.")
        self.script.setTabChangesFocus(True)
        self.script.setFixedHeight(110)
        self.script.textChanged.connect(self._write_script)
        self._script_note = text("", 13, mute=True, wrap=True)
        self.set_button = Button("Your Mouth Set", "camera", "outline", on_click=self.wants_mouth_set.emit)
        side = SidePanel()
        side.add(self._heading, self._about, spacing=6)
        side.add(self.note)
        side.add(self._language_label, self.language, self._language_help, spacing=6)
        side.add(self._script_label, self.script, self._script_note, spacing=6)
        side.add(self.devices)
        side.add(self.film_button, self.close_button, spacing=8)
        side.add(self.video_button, self.other_video_button, self.file_button, self.record_button, self.set_button, spacing=8)
        side.column.addStretch()
        self.build(toolbar, self.stage, side, self.player)
        self.recorder = Recorder(self)
        self.recorder.started.connect(self._recording)
        self.recorder.failed.connect(self._recording_failed)
        self.recorder.level.connect(self._level)
        self.films = VideoRecorder(self)
        self.films.opened.connect(self._camera_opened)
        self.films.level.connect(self._film_level)
        self.films.finished.connect(self._filmed)
        self.films.failed.connect(self._recording_failed)
        self._looking = QTimer(self)
        self._looking.setInterval(33)
        self._looking.timeout.connect(self._show_camera)
        self.after_mouth_set = None  # what to go on with once there is one

    def show_document(self, document: Document | None) -> None:
        self._stop()
        self._document, self.current = document, None
        if document is None:
            return
        self.stage.show_photo(document.photo().rgb if document.content.photo else None)
        self.language.pick(document.content.language if document.content.language in LANGUAGES else "other")
        self.note.say("")
        if document.content.voice:
            self._read(document.content.voice)
        else:
            self._ask()

    # What the screen shows

    def _show_ready(self, ready: bool) -> None:
        self.next_button.setEnabled(ready)
        self.player.setVisible(ready)
        real, video = self._is_real, bool(self._document and self._document.content.has_video)
        for widget in (self._language_label, self.language, self._language_help):
            widget.setVisible(ready and not video)
        for widget in (self.file_button, self.record_button):
            widget.setVisible(ready)
        self.set_button.setVisible(ready and real and not video)
        self._show_script()
        for widget in (self.video_button, self.other_video_button):
            widget.setVisible(ready and real)
        self.video_button.setText("Record a new video" if video else "Record a video of yourself")
        self.file_button.setText("Use only a voice recording" if video else "Choose another recording")
        self.record_button.setText("Record only my voice" if video else "Record again")
        self._show_camera_controls(False)

    @property
    def _is_real(self) -> bool:
        return self._document is not None and self._document.content.style == "real"

    def _show_camera_controls(self, on: bool) -> None:
        self.devices.allow_change(on)
        for widget in (self.devices, self.film_button, self.close_button):
            widget.setVisible(on)

    def _show_script(self) -> None:
        """Writing down the words only helps where the lips come from the sound, and only for English."""
        document = self._document
        on = self.player.isVisibleTo(self) and self._is_real and not document.content.has_video and document.content.language == "en"
        for widget in (self._script_label, self.script, self._script_note):
            widget.setVisible(on)
        if on and self.script.toPlainText() != document.content.script:
            self.script.setPlainText(document.content.script)

    def _write_script(self) -> None:
        words = self.script.toPlainText()
        if self._document is None or not self.script.isVisibleTo(self) or words == self._document.content.script:
            return
        if len(words) > LONGEST_SCRIPT:
            self._script_note.setText("This text is too long. Leave out what isn’t said in the recording.")
            return
        self._script_note.setText("")
        self._document.update(script=words)
        self.changed.emit()

    def _ask(self) -> None:
        self._show_ready(False)
        if self._is_real:
            self._heading.setText("Show how you talk")
            self._about.setText("Your own eyes, nose and lips go onto the object. With a video of yourself, the lips always fit your words.")
            self.stage.show_card(Card("Record or choose a video of yourself talking", "Look at the camera and keep your whole face in the picture. MP4, MOV, M4V, MKV, WebM or AVI. "
                                      "Recommended for every video you export.",
                                      Button("Record a video", "camera", "hero", on_click=self.open_camera),
                                      Button("Choose a video", "folder", "outline", on_click=self.choose_video.emit),
                                      Button("Use only a voice recording", "sound", on_click=lambda: self._only_voice(self._ask_voice))))  # fmt: skip
            return
        self._ask_voice()

    def _only_voice(self, then) -> None:
        """A recording has no face, so it needs the pictures of the Mouth Set."""
        if self._is_real and not mouth_set.is_complete():
            self.after_mouth_set = then
            self.wants_mouth_set.emit()
        else:
            then()

    def _ask_voice(self) -> None:
        self._show_ready(False)
        self._heading.setText("Give it a voice")
        self._about.setText("Add a recording of any length: a few words, or an hour.")
        self.stage.show_card(Card("Drop a recording here", "MP3, WAV, M4A, AAC, OGG or FLAC",
                                  Button("Choose a recording", "sound", "hero", on_click=self.choose.emit),
                                  Button("Record with the microphone", "microphone", on_click=self.start_recording)))  # fmt: skip

    def _show_voice(self, media: Media, voice: Voice) -> None:
        self.stage.show_card(None)
        self._heading.setText(media.name)
        self._about.setText(f"{clock(voice.seconds, False)} minutes long" if voice.seconds >= 60 else f"{voice.seconds:.1f} seconds long")
        if voice.is_silent:
            self.note.say(SILENT)
        self.player.load(self._document.media_path(media), media.name, voice.seconds, voice.bars)
        self._show_ready(True)

    # Choosing a file

    def use_file(self, path: Path) -> None:
        if self._document is not None:
            is_video = self._is_real and path.suffix.lower() in VIDEO_TYPES

            def copy(document: Document) -> Media:
                if is_video:
                    check_video(path)
                return document.copy_voice(path)

            if self._is_real and not is_video and path.suffix.lower() in VOICE_TYPES:
                self._only_voice(lambda: self._start(path.name, copy))
            else:
                self._start(path.name, copy)

    def _read(self, media: Media) -> None:
        self._start(media.name, lambda document: media)

    def _start(self, name: str, get_media) -> None:
        """Copy and check a recording in the background, then use it."""
        self._stop()
        document = self._document
        self.note.say("")
        self._show_ready(False)
        self._heading.setText(name)
        self._about.setText("")
        self.stage.is_on = False
        self.stage.show_card(Card("Listening to the recording…", "A long one can take a few seconds.",
                                  Button("Cancel", kind="outline", on_click=self._cancel), busy=True))  # fmt: skip

        def work(task: Task):
            media = get_media(document)
            wav = document.folder / f"analysis-{uuid.uuid4().hex[:8]}.wav"
            return media, read_voice(document.media_path(media), wav, task.cancel)

        self._task = Task(work)
        self._task.done.connect(self._use)
        self._task.failed.connect(self._failed)
        self._task.start()

    def _use(self, result) -> None:
        media, voice = result
        self._document.use_voice(media, voice.seconds)
        self.current = media, voice
        self.changed.emit()
        self._show_voice(media, voice)
        self.ready.emit()

    def _failed(self, message: str) -> None:
        self._go_back()
        self.note.say(message)

    def _cancel(self) -> None:
        self._stop()
        self._go_back()

    def _go_back(self) -> None:
        """To the recording there was before, or to the question if there was none."""
        if self._document.content.voice and self._heading.text() != self._document.content.voice.name:
            self._read(self._document.content.voice)
        else:
            self._ask()

    # The camera

    def open_camera(self) -> None:
        """Only turns the camera on. Nothing is recorded before the user says so."""
        if self._document is None or self.films.is_open:
            return
        self._stop()
        self.note.say("")
        self._show_ready(False)
        self._heading.setText("Get ready")
        self._about.setText("Look at the camera, keep your whole face in the picture, and put a light in front of you, not behind you.")
        self.stage.show_card(Card("Starting the camera…", "Your computer may ask if Mouse can use the camera and the microphone.",
                                  Button("Cancel", kind="outline", on_click=self._cancel), busy=True))  # fmt: skip
        self.devices.open(self.films)

    def _open_again(self) -> None:
        if self.films.is_open and not self.films.is_recording:
            self.films.close()
            self.open_camera()

    def _camera_opened(self) -> None:
        self.stage.show_card(None)
        self.stage.is_on, self.stage.camera, self.stage.sign = True, None, "Camera is on"
        self._show_camera_controls(True)
        self.film_button.setText("Start recording")
        self.film_button.icon_name = "camera"
        self._loudest = 0.0
        self._looking.start()

    def _show_camera(self) -> None:
        self.stage.camera = self.films.newest
        self.stage.update()
        if self.films.is_recording:
            self._heading.setText(clock(self.films.seconds))
        elif self.stage.camera is not None:
            self.film_button.setEnabled(True)
        if self.films.problem:
            self.note.say(self.films.problem)
        elif self.stage.camera is not None:
            self.note.say(DARK if self.stage.camera[::16, ::16].mean() < 45 else "")

    def _film_level(self, level: float) -> None:
        self._loudest = max(self._loudest, level)
        self.devices.wave.add_live(level)

    def film(self) -> None:
        """Start, and later stop."""
        if self.films.is_recording:
            self._looking.stop()
            self.stage.is_on = False
            self._show_camera_controls(False)
            self.stage.show_card(Card("Saving your video…", "This only takes a moment.", busy=True))
            self.films.finish()
            return
        self.player.unload()
        self.films.record(self._document.folder / f"voice-{uuid.uuid4().hex[:8]}{SUFFIX}")
        self.stage.sign = "Recording"
        self.film_button.setText("Stop recording")
        self.film_button.icon_name = "stop"
        self._about.setText("Speak normally. Everything stays on this computer.")
        self.devices.allow_change(False)

    def _filmed(self, path: Path) -> None:
        if self._document is not None and path.parent == self._document.folder:
            self._read(Media(path.name, time.strftime("Video %Y-%m-%d %H.%M") + SUFFIX))

    # The microphone

    def start_recording(self) -> None:
        if self._document is not None and not self.recorder.is_recording:
            self.player.unload()
            self.note.say("")
            self._target = self._document.folder / f"voice-{uuid.uuid4().hex[:8]}.wav"
            self.recorder.start(self._target)

    def _recording(self) -> None:
        self._show_ready(False)
        self.stage.is_on = False
        self._heading.setText("Recording")
        self._about.setText("Speak close to the microphone.")
        card = Card("0:00.0", "Your voice shows here as you speak.", Button("Stop recording", "stop", "hero", on_click=self.stop_recording),
                    Button("Cancel", on_click=self._cancel))  # fmt: skip
        self._voice_wave = Wave()
        self._voice_wave.live = True
        card.layout().insertWidget(2, self._voice_wave)
        self.stage.show_card(card)
        self._loudest = 0.0

    def _level(self, level: float) -> None:
        self._loudest = max(self._loudest, level)
        self._voice_wave.add_live(level)
        self.stage.card.layout().itemAt(0).widget().setText(clock(self.recorder.seconds))

    def stop_recording(self) -> None:
        path = self.recorder.stop()
        if path is None:
            self._ask()
            self.note.say("Nothing was recorded. Check your microphone, then try again.")
        else:
            self._read(Media(path.name, time.strftime("Recording %Y-%m-%d %H.%M.wav")))

    def _recording_failed(self, message: str) -> None:
        self._looking.stop()
        self._go_back()
        self.note.say(message)

    def _pick_language(self) -> None:
        self._document.update(language=self.language.currentData())
        self._show_script()
        self.changed.emit()

    def _stop(self) -> None:
        if self._task is not None:
            self._task.stop()
        self.recorder.discard()
        self.films.close()
        self._looking.stop()
        self.stage.is_on, self.stage.camera = False, None
        self.player.unload()

    def leave(self) -> None:
        if self.recorder.is_recording or self.films.is_open:
            self._cancel()
        elif self.player._is_playing():
            self.player.toggle()
