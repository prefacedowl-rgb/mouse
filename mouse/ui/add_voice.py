"""Add the voice: choose a recording, or record one with the microphone."""

import time
import uuid
from pathlib import Path

from PySide6.QtCore import Signal

from mouse.app.tasks import Task
from mouse.audio.recorder import Recorder
from mouse.audio.voice import Voice, read_voice
from mouse.core.document import Document, Media
from mouse.ui.player import PlayerBar, clock
from mouse.ui.stage import Card, Screen, Stage
from mouse.ui.widgets import Button, Note, Picker, SidePanel, Toolbar, Wave, text

SILENT = "This recording is silent, so the mouth will stay still. Choose another one if that isn’t what you want."
LANGUAGES = {"en": "English", "other": "Another language"}


class AddVoice(Screen):
    back = Signal()
    choose = Signal()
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
        self.stage = Stage("Photo")
        self.stage.dropped.connect(self.use_file)
        self.player = PlayerBar()
        self.player.failed.connect(lambda message: self.note.say(message))
        self._heading, self._about = text("", 18, 700, wrap=True), text("", mute=True, wrap=True)
        self.note = Note()
        self._language_label = text("Language spoken", weight=600)
        self.language = Picker("Language spoken", LANGUAGES)
        self.language.activated.connect(self._pick_language)
        self._language_help = text("English lips also follow the words. Other languages follow the sound.", 13, mute=True, wrap=True)
        self.file_button = Button("Choose another recording", "sound", "outline", on_click=self.choose.emit)
        self.record_button = Button("Record again", "microphone", "outline", on_click=self.start_recording)
        side = SidePanel()
        side.add(self._heading, self._about, spacing=6)
        side.add(self.note)
        side.add(self._language_label, self.language, self._language_help, spacing=6)
        side.add(self.file_button, self.record_button, spacing=8)
        side.column.addStretch()
        self.build(toolbar, self.stage, side, self.player)
        self.recorder = Recorder(self)
        self.recorder.started.connect(self._recording)
        self.recorder.failed.connect(self._recording_failed)
        self.recorder.level.connect(self._level)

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
        for widget in (self._language_label, self.language, self._language_help, self.file_button, self.record_button):
            widget.setVisible(ready)

    def _ask(self) -> None:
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
            self._start(path.name, lambda document: document.copy_voice(path))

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
        if self._document.content.voice and self._task is not None and self._heading.text() != self._document.content.voice.name:
            self._read(self._document.content.voice)
        else:
            self._ask()

    # The microphone

    def start_recording(self) -> None:
        if self._document is not None and not self.recorder.is_recording:
            self.player.unload()
            self.note.say("")
            self._target = self._document.folder / f"voice-{uuid.uuid4().hex[:8]}.wav"
            self.recorder.start(self._target)

    def _recording(self) -> None:
        self._show_ready(False)
        self._heading.setText("Recording")
        self._about.setText("Speak close to the microphone.")
        card = Card("0:00.0", "Your voice shows here as you speak.", Button("Stop recording", "stop", "hero", on_click=self.stop_recording),
                    Button("Cancel", on_click=self._cancel))  # fmt: skip
        self._live = Wave()
        self._live.live = True
        card.layout().insertWidget(2, self._live)
        self.stage.show_card(card)
        self._loudest = 0.0

    def _level(self, level: float) -> None:
        self._loudest = max(self._loudest, level)
        self._live.add_live(level)
        self.stage.card.layout().itemAt(0).widget().setText(clock(self.recorder.seconds))

    def stop_recording(self) -> None:
        path = self.recorder.stop()
        if path is None:
            self._ask()
            self.note.say("Nothing was recorded. Check your microphone, then try again.")
        else:
            self._read(Media(path.name, time.strftime("Recording %Y-%m-%d %H.%M.wav")))

    def _recording_failed(self, message: str) -> None:
        self._ask()
        self.note.say(message)

    def _pick_language(self) -> None:
        self._document.update(language=self.language.currentData())
        self.changed.emit()

    def _stop(self) -> None:
        if self._task is not None:
            self._task.stop()
        self.recorder.discard()
        self.player.unload()

    def leave(self) -> None:
        if self.recorder.is_recording:
            self._cancel()
        elif self.player._is_playing():
            self.player.toggle()
