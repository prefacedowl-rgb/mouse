"""Export: choose the kind of file, the frame and the quality, then save the video."""

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np
from PySide6.QtCore import QRectF, QStandardPaths, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QApplication, QFileDialog, QHBoxLayout, QStackedWidget, QVBoxLayout, QWidget

from mouse.app.settings import Settings
from mouse.app.tasks import Task
from mouse.audio.overview import Overview
from mouse.core.document import Document
from mouse.core.process import show_in_folder
from mouse.core.project import QUALITIES, SHAPE_RATIOS, Framing, Project
from mouse.core.project_file import MOST_GB, ZOOMS
from mouse.export.exporter import SPARE_BYTES, DiskFull, Made, check_space, export_video, free_space, names_of, save_picture, show_size, space_needed
from mouse.export.formats import FORMATS, GRAPHICS_CARD, STEPS
from mouse.export.key_colour import KEY_COLOURS, suggest_key_colour
from mouse.export.plan import GB, HOUR, USUAL_LIMIT, Plan, plan_export
from mouse.export.time_left import TimeLeft, in_words
from mouse.film.film import Film
from mouse.film.preview import Preview
from mouse.render.renderer import Movement, ObjectPicture, Renderer, frame_size
from mouse.ui import theme
from mouse.ui.face_editor import FRAME_MS
from mouse.ui.frame_canvas import FrameCanvas
from mouse.ui.player import SoundBar, clock
from mouse.ui.stage import Card, Screen
from mouse.ui.theme import INK, MUSTARD, numbers
from mouse.ui.voice_sound import VoiceSound
from mouse.ui.widgets import HINT, Amount, Bar, Button, Choice, Choices, Note, PartBar, SidePanel, Slider, Tick, Toolbar, text

KINDS = {  # the answers to “Where will you use this video?”, and what each one makes
    "mp4": ("CapCut and most editing apps", "Green screen video (MP4)"),
    "webm": ("OBS and websites", "Transparent video (WebM)"),
    "mask": ("Premiere Pro", "Two MP4s: the video and its mask"),
    "hevc": ("Apps on a Mac", "Transparent video (HEVC MOV)"),
    "png": ("Just a picture", "Transparent PNG of this moment"),
    "mov": ("ProRes 4444 (MOV)", "Only if your app asks for it"),
}
MASK_HELP = ("In Premiere Pro, put the “_color” video on a track above your background, and the “_mask” video on the track above that. Give the "
             "“_color” video the effect Track Matte Key. Set Matte to the track of the mask, and Composite Using to Matte Luma.")  # fmt: skip
HELP = {
    "webm": "Small, and nothing has to be removed. It takes longer to make.",
    "mask": MASK_HELP,
    "hevc": "On Windows the background may show as black, or the video may not open.",
    "mov": "This kind is very large: often more than 80 GB for one hour.",
}
LEVEL_NAMES = {"small": "Small", "balanced": "Balanced", "high": "High"}
SHAPE_NAMES = {"fit": "Fit", "9:16": "9:16", "1:1": "1:1", "16:9": "16:9"}
QUALITY_NAMES = {"720p": "720p", "1080p": "1080p", "4k": "4K"}
SEE_THROUGH = "Some video players show the see-through part as black. That is normal."
NOTE_FILE = "export.txt"  # remembers the unfinished video, in the project's working folder
SETTLE_MS = 600  # how long to wait after a change before measuring the size again
TELL_EVERY = 0.2  # seconds between two looks at the progress


class KindChoice(Choice):
    """A kind of file, with a line about what it is for."""

    def __init__(self, title: str, detail: str):
        super().__init__(title, height=54)
        self.setAccessibleDescription(detail)
        self._detail = detail

    def explain(self, detail: str) -> None:
        self._detail = detail
        self.setAccessibleDescription(detail)
        self.update()

    def paintEvent(self, event) -> None:
        t = theme.now()
        painter = QPainter(self)
        painter.setRenderHint(HINT)
        if not self.isEnabled():
            painter.setOpacity(0.45)
        box = QRectF(self.rect())
        if self.isChecked():
            painter.setPen(QPen(QColor(MUSTARD if t.is_dark else INK), 2))
            painter.drawRoundedRect(box.adjusted(1, 1, -1, -1), 11, 11)
            box.adjust(4, 4, -4, -4)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(t.line if self.underMouse() and self.isEnabled() else t.field))
        painter.drawRoundedRect(box, 8, 8)
        lines = QRectF(self.rect()).adjusted(14, 7, -8, -7)
        painter.setPen(QColor(t.ink))
        painter.setFont(theme.font(14, 700 if self.isChecked() else 500))
        painter.drawText(lines, Qt.AlignmentFlag.AlignTop, self.text())
        painter.setPen(QColor(t.mute))
        painter.setFont(theme.font(13))
        painter.drawText(lines, Qt.AlignmentFlag.AlignBottom, self._detail)


class ExportBar(Bar):
    """Replaces the player while a video is being made."""

    def __init__(self):
        super().__init__("top")
        self.setFixedHeight(100)
        self.title, self.detail = text("", weight=600), text("", 13, mute=True)
        self.detail.setFont(numbers(13))
        self.bar = PartBar("Progress")
        self.pause_button = Button("Pause", "pause", "outline")
        self.pause_button.setMinimumWidth(110)
        self.cancel_button = Button("Cancel", kind="outline")
        self.smaller_button = Button("Start again, smaller", "redo", "primary")
        self.smaller_button.hide()
        side = QVBoxLayout()
        side.setSpacing(8)
        side.addStretch()
        side.addWidget(self.title)
        side.addWidget(self.bar)
        side.addWidget(self.detail)
        side.addStretch()
        row = QHBoxLayout(self)
        row.setContentsMargins(20, 0, 20, 0)
        row.setSpacing(10)
        row.addLayout(side, 1)
        row.addSpacing(10)
        row.addWidget(self.smaller_button)
        row.addWidget(self.pause_button)
        row.addWidget(self.cancel_button)


@dataclass(frozen=True)
class Order:
    """Everything one export needs, so that nothing on the screen can change it meanwhile."""

    make: Callable[[int, Framing], object]  # the renderer, for a quality and a framing
    sound: Path
    kind: str
    quality: str
    framing: Framing
    key_colour: str
    graphics_card: bool
    level: str
    limit: int  # bytes

    def renderer(self):
        return self.make(QUALITIES[self.quality], self.framing)

    def plan(self, task: Task) -> Plan:
        renderer = self.renderer()
        try:
            return plan_export(renderer, self.kind, self.level, self.limit, self.key_colour, self.graphics_card, task.cancel)
        finally:
            renderer.close()


def limit_in_bytes(most_gb: float, seconds: float) -> int:
    """The number in the box counts for each hour, if the video is longer than one."""
    return int(most_gb * GB * max(1.0, seconds / HOUR))


def remarks(plan: Plan, size: str = "a lower resolution") -> str:
    """What the user should know about the quality, if the limit makes a difference to it."""
    if plan.is_poor:
        wanted = plan.sensible * 1.05 / GB  # a little more, so that it works when typed in
        return f"{show_size(plan.limit)} is too small for a good picture. Allow at least {wanted:.2g} GB, or choose {size}." if wanted < 10 else \
               f"{show_size(plan.limit)} is too small for a good picture. Allow at least {wanted:.0f} GB, or choose {size}."  # fmt: skip
    if plan.is_lower:
        return f"To stay under {show_size(plan.limit)}, the picture is made a little less sharp than you chose."
    return ""


class ExportScreen(Screen):
    back = Signal()
    save = Signal()
    changed = Signal()
    _drawn = Signal()
    retry = Signal()  # what went wrong with the sound should be tried again

    def __init__(self, settings: Settings):
        super().__init__()
        self._settings = settings
        self._document: Document | None = None
        self._object: tuple | None = None  # the cut-out's colours and mask, the parts and the face set
        self._object_key: tuple | None = None
        self._suggested: str | None = None
        self._looking: Task | None = None
        self._looking_for: tuple | None = None
        self._works: dict[str, list[str]] | None = None  # the encoders that work, once that is known
        self._sound: Project | None = None  # once everything about the recording is known
        self._film: Film | None = None  # instead of _object and _sound, for a real face
        self._playable: Path | None = None
        self._overview: Overview | None = None
        self._seconds = 0.0
        self._sizes: dict[tuple, Plan] = {}
        self._measuring: Task | None = None
        self._measured: tuple | None = None
        self._job: Task | None = None
        self._target: Path | None = None
        self._came_from = 0.0  # the moment shown before the export
        self._pause = threading.Event()
        self._left = TimeLeft()
        self._is_full = False
        self._growing: tuple[int, int, bool] | None = None  # the size so far, the size expected at the end, and whether that is too much
        self._plan_now: Plan | None = None
        self._settle_size = QTimer(self)
        self._settle_size.setSingleShot(True)
        self._settle_size.setInterval(SETTLE_MS)
        self._settle_size.timeout.connect(self._measure)
        self.sound = VoiceSound(self)
        self._frames = QTimer(self)
        self._frames.setTimerType(Qt.TimerType.PreciseTimer)
        self._frames.setInterval(FRAME_MS)
        self._frames.timeout.connect(self._show_frame)

        self.back_button = Button("Moods", "back", on_click=self.back.emit)
        self.save_button = Button("Save", "save", on_click=self.save.emit)
        self.export_button = Button("Export video…", "save", "primary", on_click=self.choose_file)
        toolbar = Toolbar(self.back_button, "line", self.save_button, "space", self.export_button)
        self.canvas = FrameCanvas()
        self.preview = Preview(self._drawn.emit)
        self._drawn.connect(self._show_picture)
        self.canvas.moving.connect(self._show_frame_size)
        self.canvas.settled.connect(self._store_framing)
        self.player = SoundBar("Play", "Pause")
        self.player.button.setMinimumWidth(116)
        self.player.button.clicked.connect(self.toggle)
        self.player.wave.moved.connect(self._scrubbed)
        self.progress = ExportBar()
        self.progress.pause_button.clicked.connect(self.toggle_pause)
        self.progress.cancel_button.clicked.connect(self.ask_to_cancel)
        self.progress.smaller_button.clicked.connect(self.start_smaller)
        self._bottom = QStackedWidget()
        self._bottom.setFixedHeight(100)
        self._bottom.addWidget(self.player)
        self._bottom.addWidget(self.progress)
        self._side = self._make_side()
        self.build(toolbar, self.canvas, self._side, below=self._bottom)
        self._show_state()

    def _make_side(self) -> SidePanel:
        side = SidePanel(300)
        self.note = Note()
        self.retry_button = Button("Try again", "redo", "outline", on_click=self.retry.emit)
        side.add(self.note, self.retry_button, spacing=8)
        self.kinds = Choices({key: KindChoice(*words) for key, words in KINDS.items()}, "Where will you use this video?", stacked=True)
        self.kinds.picked.connect(lambda kind: self._choose(file_kind=kind))
        self.kinds.option("hevc").hide()  # until this computer has shown that it can
        self._kind_note = text("", 13, mute=True, wrap=True)
        self.advanced_button = Button("Advanced: very large files", "down", icon_after=True, on_click=self._show_advanced)
        side.add(text("Where will you use this video?", 18, 700, wrap=True), self.kinds, self._kind_note, self.advanced_button, spacing=8)

        self._screen_part = QWidget()
        column = QVBoxLayout(self._screen_part)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(8)
        column.addWidget(text("Background", weight=600))
        self.colours = Choices({name: Choice(name.capitalize(), paint=_filled(rgb), height=40) for name, rgb in KEY_COLOURS.items()}, "Background colour")
        self.colours.picked.connect(lambda name: self._choose(key_colour=name))
        column.addWidget(self.colours)
        self._colour_note = text("", 13, mute=True, wrap=True)
        column.addWidget(self._colour_note)
        self.graphics = Tick("Use the graphics card (faster)")
        self.graphics.setChecked(self._settings.graphics_card)
        self.graphics.clicked.connect(self._choose_graphics)
        column.addWidget(self.graphics)
        side.add(self._screen_part)

        self.shapes = Choices({key: Choice(name) for key, name in SHAPE_NAMES.items()}, "Shape")
        self.shapes.option("fit").setAccessibleName("Fit to object")
        self.shapes.option("fit").setToolTip("Fit to object: closely around the object and its movement")
        self.shapes.picked.connect(self._choose_shape)
        self._shape_note = text("", 13, mute=True, wrap=True)
        side.add(text("Shape", weight=600), self.shapes, self._shape_note, spacing=8)
        self.size = Slider("Size of the object", round(ZOOMS[0] * 100), round(ZOOMS[1] * 100), 100, "%")
        self.size.changed.connect(self._resize)
        self.size.settled.connect(lambda _: self._store_framing())
        self.middle_button = Button("Whole object in the middle", "reset", "outline", on_click=self._put_back)
        self.cut_note = Note()
        self._place_part = QWidget()
        column = QVBoxLayout(self._place_part)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(8)
        for widget in (self.cut_note, self.size, self.middle_button):
            column.addWidget(widget)
        side.add(self._place_part)

        self.qualities = Choices({key: Choice(name) for key, name in QUALITY_NAMES.items()}, "Resolution")
        self.qualities.picked.connect(lambda quality: self._choose(quality=quality))
        self._pixels = text("", 13, mute=True)
        self._pixels.setFont(numbers(13))
        side.add(text("Resolution", weight=600), self.qualities, self._pixels, spacing=8)
        self._video_part = QWidget()
        column = QVBoxLayout(self._video_part)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(8)
        self.levels = Choices({key: Choice(name) for key, name in LEVEL_NAMES.items()}, "Quality")
        self.levels.picked.connect(lambda level: self._choose(level=level))
        self.most = Amount("Maximum file size", *MOST_GB, "GB")
        self.most.settled.connect(lambda value: self._choose(most_gb=round(value, 2)))
        self._most_note = text("", 13, mute=True, wrap=True)
        for widget in (text("Quality", weight=600), self.levels, text("Maximum file size", weight=600), self.most, self._most_note):
            column.addWidget(widget)
        column.insertSpacing(2, 8)
        side.add(self._video_part)
        self._size_text, self._free_text = text("", weight=600, wrap=True), text("", 13, mute=True, wrap=True)
        self.space_note = Note()
        side.column.addStretch()
        side.pin(self._size_text, self._free_text, self.space_note)
        return side

    # What this screen needs from the others

    def show_document(self, document: Document | None) -> None:
        self.pause()
        self.stop_export(wait=True)
        self._stop_looking()
        self._document = document
        self._object = self._object_key = self._sound = self._playable = self._suggested = self._film = None
        self._sizes.clear()
        self.canvas.clear()
        self.canvas.show_card(None)
        self.note.say("")
        self.retry_button.hide()
        self._overview = None
        self.player.wave.show_bars(())
        if document is not None:
            self.back_button.setText("Your face" if document.content.style == "real" else "Moods")
            self.back_button.setAccessibleName(self.back_button.text())
            self.back_button.updateGeometry()
            self._show_choices()
        self._show_state()

    def show_working(self, works: dict[str, list[str]]) -> None:
        """Which encoders this computer really has. Kinds that can't be made are switched off, and say so."""
        self._works = works
        for key, encoders in works.items():
            option = self.kinds.option(key)
            option.setEnabled(bool(encoders))
            option.explain(KINDS[key][1] if encoders else "This computer can’t make this kind.")
            if key == "hevc":
                option.setVisible(bool(encoders))
        self._show_choices()
        self._show_state()

    def show_object(self, version: tuple, picture: ObjectPicture, colours: np.ndarray, mask: np.ndarray, rough: Project, face_set: str) -> None:
        """`rough` has the movement settings. The sound in it may still be incomplete."""
        content = self._document.content
        key = (version, content.parts, face_set, rough.brow_movement, rough.bounce)
        if key == self._object_key or key == self._looking_for:
            return
        self._stop_looking()
        self._looking_for = key
        if self._object is None:
            self.canvas.show_card(Card("Getting the video ready…", "This only takes a moment.", busy=True))
        mask = mask.copy()  # painting goes on in the same array later
        project = replace(rough, rgb=colours, mask=mask, parts=content.parts, face_set=face_set)

        def look(task: Task):
            small = Renderer(project, 240)
            return small.area, suggest_key_colour(small.straight(0))

        def done(result) -> None:
            self._looking = self._looking_for = None
            area, self._suggested = result
            self._object, self._object_key = (colours, mask, project.parts, face_set), key
            self.canvas.show_card(None)
            self.canvas.show_scene(picture, project.parts, face_set, Movement.of(project), area)
            self._show_choices()
            self._show_state()
            self._plan_measuring()

        def failed(message: str) -> None:
            self._looking = self._looking_for = None
            self.canvas.show_card(Card("The object couldn’t be shown", message, Button("Back to Moods", "back", on_click=self.back.emit)))

        self._looking = Task(look)
        self._looking.done.connect(done)
        self._looking.failed.connect(failed)
        self._looking.start()

    def use_film(self, real) -> None:
        """Take what the screen before this one knows so far. Following the face in a long video can still be going on."""
        if self.is_exporting or real._voice is None:
            return
        self._seconds, self._playable = real._voice.seconds, real.playable
        if real.overview is not None and real.overview is not self._overview:
            self._overview = real.overview
            self.player.wave.show_bars(real.overview.bars(0, self._seconds / 500, 500))
        problem, film = real.problem, real.film
        self.note.say(problem or ("" if film else f"{real.waiting_for} You can choose everything meanwhile."))
        self.retry_button.setVisible(bool(problem))
        if film is not None and film is not self._film and film is not self._looking_for:
            self._stop_looking()
            self._looking_for = film
            if self._film is None:
                self.canvas.show_card(Card("Getting the video ready…", "This only takes a moment.", busy=True))

            def look(task: Task) -> str:
                small = film.renderer(240)
                try:
                    return suggest_key_colour(small.straight(0))
                finally:
                    small.close()

            def done(colour: str) -> None:
                self._looking = self._looking_for = None
                self._film, self._suggested, self._object_key = film, colour, (id(film), film.face)
                self._sizes.clear()
                self.canvas.show_card(None)
                self.canvas.show_area(film.area)
                self._show_choices()
                self._show_state()
                self._plan_measuring()
                self._show_moment(self.canvas.seconds)

            def failed(message: str) -> None:
                self._looking = self._looking_for = None
                self.canvas.show_card(Card("The object couldn’t be shown", message, Button("Back to your face", "back", on_click=self.back.emit)))

            self._looking = Task(look)
            self._looking.done.connect(done)
            self._looking.failed.connect(failed)
            self._looking.start()
        self._show_moment(self.canvas.seconds)
        self._show_state()

    def _show_picture(self) -> None:
        if not self.is_exporting and self._film is not None:
            self.canvas.show_pixels(self.preview.pixels)
        if self.preview.problem:
            self.preview.close()
            self.note.say(self.preview.problem)

    def _ask_picture(self) -> None:
        if self._film is not None and self.isVisible() and not self.is_exporting:
            self.preview.ask(self._film, self.canvas.seconds, self._film.face, self.canvas.framing)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._ask_picture()

    def use_sound(self, moods) -> None:
        """Take what the moods screen knows so far. Mouth shapes for a long recording can still be on their way."""
        if self.is_exporting:
            return
        editor = moods.editor
        if editor is None:
            return
        self._seconds = editor.seconds
        self.canvas.motion = moods.canvas.motion
        self.canvas.update()
        self._playable = moods.playable
        if moods.overview is not None and moods.overview is not self._overview:
            self._overview = moods.overview
            self.player.wave.show_bars(moods.overview.bars(0, self._seconds / 500, 500))
        problem = moods.problem
        self.note.say(problem or ("" if moods.lips else f"Finding mouth shapes… {moods.reading:.0%}. You can choose everything meanwhile."))
        self.retry_button.setVisible(bool(problem))
        project = moods.project() if moods.is_heard and moods.lips and moods.is_settled else None
        if project is not None and (self._sound is None or not _same_sound(project, self._sound)):
            self._sizes.clear()
            self._sound = project
            self._plan_measuring()
        elif project is None:
            self._sound = None
        self._show_moment(self.canvas.seconds)
        self._show_state()

    def start_at(self, seconds: float) -> None:
        self._show_moment(seconds)

    # Choices

    @property
    def works(self) -> dict[str, list[str]] | None:
        return self._works

    @property
    def has_graphics_card(self) -> bool:
        return any(encoder in GRAPHICS_CARD for encoder in (self._works or {}).get("mp4", []))

    def settings_changed(self) -> None:
        if self._document is not None and not self.is_exporting and self.graphics.isChecked() != self._settings.graphics_card:
            self._show_choices()
            self._plan_measuring()

    @property
    def kind(self) -> str:
        return self.kinds.value

    @property
    def key_colour(self) -> str:
        chosen = self._document.content.key_colour if self._document else "auto"
        return (self._suggested or "green") if chosen == "auto" else chosen

    def _choose(self, **changes) -> None:
        self.canvas.show_card(None)
        self._document.update(**changes)
        self._show_choices()
        self._show_state()
        self._plan_measuring()
        self.changed.emit()

    def _choose_shape(self, shape: str) -> None:
        self._choose(framing=Framing(shape))

    def _resize(self, percent: int) -> None:
        self.canvas.resize_object(percent / 100)
        self._ask_picture()
        self._show_cut()

    def _put_back(self) -> None:
        self._choose_shape(self.canvas.framing.shape)

    def _choose_graphics(self) -> None:
        self._settings.set("graphics card", self.graphics.isChecked())
        self._plan_measuring()

    def _store_framing(self) -> None:
        self._choose(framing=self.canvas.framing)

    def _show_choices(self) -> None:
        """Make the screen say what the project says."""
        if self._document is None:
            return
        content, kind = self._document.content, self._document.content.file_kind
        if not self.kinds.option(kind).isEnabled():
            kind = next(key for key in KINDS if self.kinds.option(key).isEnabled())
        self.kinds.pick(kind)
        self.shapes.pick(content.framing.shape)
        self.qualities.pick(content.quality)
        self.levels.pick(content.level)
        self.most.show_value(content.most_gb)
        self._video_part.setVisible(kind not in {"mov", "png"})
        self._kind_note.setText(HELP.get(kind, ""))
        self._kind_note.setVisible(kind in HELP)
        if kind == "mov":
            self._advanced = True
        self._show_advanced_state()
        self._screen_part.setVisible(kind == "mp4")
        self.colours.pick(self.key_colour)
        best = f"{self._suggested.capitalize()} is least like your object and its face. For fine hair, fur or spines, a transparent WebM has cleaner edges." if self._suggested else ""
        self._colour_note.setText(best)
        self._colour_note.setVisible(bool(best))
        self.graphics.setVisible(self.has_graphics_card)
        self.graphics.setChecked(self._settings.graphics_card)  # it can also be changed in Settings
        self.canvas.background = KEY_COLOURS[self.key_colour] if kind == "mp4" else None
        self.canvas.set_framing(content.framing)
        self._ask_picture()
        self.export_button.setText("Export picture…" if kind == "png" else "Export video…")
        self.export_button.setAccessibleName(self.export_button.text())
        self.export_button.updateGeometry()
        self._show_frame_size()

    _advanced = False

    def _show_advanced(self) -> None:
        self._advanced = not self._advanced or self.kind == "mov"
        self._show_advanced_state()

    def _show_advanced_state(self) -> None:
        self.kinds.option("mov").setVisible(self._advanced)
        self.advanced_button.setText("Hide very large files" if self._advanced else "Advanced: very large files")
        self.advanced_button.setAccessibleName(self.advanced_button.text())
        self.advanced_button.setVisible(self.kind != "mov")
        self.advanced_button.updateGeometry()

    def _show_frame_size(self) -> None:
        framing, fits = self.canvas.framing, self.canvas.framing.shape == "fit"
        self._ask_picture()
        self._shape_note.setText("Fit follows the object and its movement closely." if fits else "Drag the object to place it, and a corner to resize it.")
        self._place_part.setVisible(not fits)
        self.size.set(round(framing.zoom * 100))
        self._show_cut()
        if self.canvas._area is not None:
            width, height = frame_size(self.canvas._area, framing.shape, QUALITIES[self.qualities.value])
            self._pixels.setText(f"{width} × {height}" + ("" if self.kind == "png" else ", 30 frames a second"))

    def _show_cut(self) -> None:
        cut = self.canvas.is_cut_off and self.canvas.framing.shape != "fit"
        self.cut_note.say("Part of the object leaves the frame, so it will be cut off." if cut else "")

    # The size of the file

    def _order(self) -> Order | None:
        content = self._document.content if self._document else None
        rest = (content.level, limit_in_bytes(content.most_gb, self._seconds)) if content else ()
        if self._film is not None:
            return Order(self._film.renderer, self._document.media_path(content.voice), self.kind, content.quality, content.framing, self.key_colour,
                         self.graphics.isChecked(), *rest)  # fmt: skip
        if self._object is None or self._sound is None:
            return None
        colours, mask, parts, face_set = self._object
        project = replace(self._sound, rgb=colours, mask=mask, parts=parts, face_set=face_set)
        return Order(partial(Renderer, project), self._document.media_path(content.voice), self.kind, content.quality, content.framing, self.key_colour,
                     self.graphics.isChecked(), *rest)  # fmt: skip

    def _size_key(self, kind: str | None = None) -> tuple:
        content = self._document.content
        return self._object_key, kind or self.kind, content.quality, content.framing, self.key_colour, self.graphics.isChecked(), content.level, content.most_gb

    @property
    def plan(self) -> Plan | None:
        return self._sizes.get(self._size_key()) if self._document else None

    def _plan_measuring(self) -> None:
        self._stop_measuring()
        self._settle_size.start()
        self._show_size()

    def _stop_measuring(self) -> None:
        self._settle_size.stop()
        if self._measuring is not None:
            self._measuring.stop()
            self._measuring = None

    def _measure(self) -> None:
        """Make a few short pieces of the real video to see how big it will be."""
        order = self._order()
        if order is None or order.kind == "png" or self.is_exporting or not self.isVisible():
            return
        key = self._size_key()
        if key in self._sizes:  # for the very large kind, also find out how small it could be
            other = self._size_key("webm")
            if order.kind != "mov" or other in self._sizes or not (self._works or {}).get("webm"):
                return
            key, order = other, replace(order, kind="webm")

        def done(plan: Plan) -> None:
            self._measuring = None
            self._sizes[key] = plan
            self._show_size()
            self._show_state()
            if order.kind == "mov":
                self._measure()

        def failed(message: str) -> None:
            self._measuring = None
            if key == self._size_key():
                self._size_text.setText(message)

        self._measuring = Task(order.plan)
        self._measuring.done.connect(done)
        self._measuring.failed.connect(failed)
        self._measuring.start()

    def _folder(self) -> Path:
        """Where the file window starts: the folder from Settings, the last one, or the computer's own folder for videos."""
        return self._settings.save_folder("videos", Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.MoviesLocation)))

    def _show_size(self) -> None:
        self.space_note.say("")
        self._free_text.setText("")
        if self._document is not None:
            most, long = self._document.content.most_gb, self._seconds > HOUR
            self._most_note.setText(f"For each hour. That is at most {show_size(limit_in_bytes(most, self._seconds))} for this video." if long else "Mouse plans the video to stay below this.")
        if self._document is None or self.kind == "png":
            self._size_text.setText("One picture, usually a few MB" if self._document else "")
            return
        plan = self.plan
        self._size_text.setFont(theme.font(24 if self.kind == "mov" and plan else 14, 700 if self.kind == "mov" and plan else 600))
        if plan is None:
            self._size_text.setText("Working out the size…" if self._sound or self._film else "The size is shown once the face is ready.")
            return
        try:
            free = free_space(self._folder())
        except OSError:
            free = 0
        self._size_text.setText(f"About {show_size(plan.size)}" + (" for both files" if self.kind == "mask" else ""))
        self._free_text.setText(f"{clock(self._seconds, False)} long. Making it takes {in_words(plan.seconds)}. {show_size(free)} free on this disk.")
        if space_needed(plan.size, self.kind) + SPARE_BYTES > free:
            other = "WebM and green screen files are much smaller." if self.kind == "mov" else "Choose a lower quality or another disk."
            self.space_note.say(f"There isn’t enough space for this. {other}")
        elif self.kind == "mov":
            self.space_note.say(self._smaller_words())
        else:
            self.space_note.say(remarks(plan))

    def _smaller_words(self) -> str:
        small = self._sizes.get(self._size_key("webm"))
        return f"Transparent WebM would be about {show_size(small.size)}." if small else "Transparent WebM would be much smaller."

    # Making the file

    @property
    def is_exporting(self) -> bool:
        return self._job is not None

    @property
    def is_ready(self) -> bool:
        return not self.is_exporting and (self._film is not None or self._object is not None and self._sound is not None)

    @property
    def can_start(self) -> bool:
        return self.is_ready and (self.kind != "mov" or self.plan is not None)  # nobody starts a huge file without knowing it

    def choose_file(self) -> None:
        if not self.can_start:
            return
        if self.kind == "mov" and self.plan.size > USUAL_LIMIT:
            answer = self.window().ask(f"This file will be about {show_size(self.plan.size)}", self._smaller_words(),
                                       {"webm": "Use WebM instead", "go": "Make the large file", "cancel": "Cancel"})  # fmt: skip
            if answer == "webm":
                self._choose(file_kind="webm")
            if answer != "go":
                return
        self.pause()
        self.size.finish()
        self._show_state()
        ending = FORMATS[self.kind].suffix if self.kind in FORMATS else ".png"
        name = "".join("-" if c in '<>:"/\\|?*' else c for c in self._document.name)
        kinds = f"{FORMATS[self.kind].label.split(' (')[0] if self.kind in FORMATS else 'Transparent picture'} (*{ending})"
        chosen, _ = QFileDialog.getSaveFileName(self, "Export", str(self._folder() / f"{name}{ending}"), kinds)
        if not chosen:
            return
        target = Path(chosen)
        if target.suffix.lower() != ending:
            target = target.with_name(target.name + ending)
            if target.exists() and self.window().ask(f"Replace “{target.name}”?", "A file with this name is already there.",
                                                     {"replace": "Replace it", "cancel": "Cancel"}) != "replace":  # fmt: skip
                return
        if self.kind == "mask" and (there := [name.name for name in names_of(target, FORMATS["mask"]) if name.exists()]):
            if self.window().ask(f"Replace “{there[0]}”?", "A file with this name is already there.", {"replace": "Replace it", "cancel": "Cancel"}) != "replace":
                return
        self._settings.set("videos folder", str(target.parent))
        self.export_to(target)

    def export_to(self, target: Path, plan: Plan | None = None) -> None:
        order = self._order()
        if order is None or self.is_exporting:
            return
        self._stop_measuring()
        self.canvas.show_card(None)
        self._pause = pause = threading.Event()
        self._left = left = TimeLeft()
        self._is_full, self._target, self._made_now = False, target, None
        self.preview.close()
        self._came_from = self.canvas.seconds
        self._growing, self._plan_now = None, plan or self.plan
        seconds, known, note = self.canvas.seconds, self._plan_now, self._document.folder / NOTE_FILE

        def work(task: Task) -> Made:
            renderer = order.renderer()
            try:
                return make(task, renderer)
            finally:
                renderer.close()

        def make(task: Task, renderer) -> Made:
            if order.kind == "png":
                save_picture(renderer, seconds, target)
                return Made(target, "")
            told = 0.0

            def watch(size: int, expected: int, is_over: bool) -> None:
                self._growing = size, expected, is_over

            def progress(done: int, total: int) -> None:
                nonlocal told
                now = time.monotonic()
                if now - told >= TELL_EVERY or done == total:
                    told = now
                    left.note(now, done, total)
                    self._made_now = renderer.last
                    task.show_progress(done / total)

            try:
                plan = known or plan_export(renderer, order.kind, order.level, order.limit, order.key_colour, order.graphics_card, task.cancel)
                self._plan_now = plan
                if target.parent.is_dir():
                    check_space(plan.size, target.parent, order.kind)
                return export_video(renderer, order.sound, target, order.kind, order.key_colour, progress, task.cancel, pause, order.graphics_card, note, plan, watch)
            except DiskFull:
                self._is_full = True
                raise

        self._job = Task(work)
        self._job.progress.connect(self._show_progress)
        self._job.done.connect(self._made)
        self._job.failed.connect(self._not_made)
        self.progress.title.setText(f"Making “{target.name}”")
        self.progress.detail.setText("Getting ready…")
        self.progress.smaller_button.hide()
        self.progress.bar.show_part(0)
        self._show_paused()
        self._show_state()
        self.progress.pause_button.setFocus()
        self._job.start()

    def _show_progress(self, part: float) -> None:
        if not self.is_exporting:
            return
        self.progress.bar.show_part(part)
        self.canvas.seconds = part * self._seconds  # the picture shows how far it is
        if self._film is not None and self._made_now is not None:
            self.canvas.show_pixels(self._made_now)
        self.canvas.update()
        if self._pause.is_set():
            return
        left = self._left.seconds()
        words = f"{part:.0%} done" if left is None else f"{part:.0%} done, {in_words(left)} left"
        if self._growing is not None and self._growing[0]:
            size, expected, is_over = self._growing
            words += f". {show_size(size)} so far, about {show_size(expected)} at the end"
            if is_over:
                words += f": more than your {show_size(self._plan_now.limit)}"
            self.progress.smaller_button.setVisible(is_over and self._plan_now.step < STEPS - 1)
        self.progress.detail.setText(words)
        if part >= 1:
            self.progress.detail.setText("Finishing the file…")

    def toggle_pause(self) -> None:
        if not self.is_exporting:
            return
        if self._pause.is_set():
            self._left.skip()
            self._pause.clear()
        else:
            self._pause.set()
        self._show_paused()

    def _show_paused(self) -> None:
        button, paused = self.progress.pause_button, self._pause.is_set()
        button.icon_name = "play" if paused else "pause"
        button.setText("Carry on" if paused else "Pause")
        button.setAccessibleName(button.text())
        button.update()
        if paused:
            self.progress.detail.setText("Paused")

    def start_smaller(self) -> None:
        """The same video again from the beginning, with the next lower quality. It never changes in the middle of a video."""
        plan, target = self._plan_now, self._target
        self.stop_export(wait=True)
        lower = replace(plan, step=min(STEPS - 1, plan.step + 1), size=int(plan.size * 0.7))
        self._sizes[self._size_key()] = lower
        self.export_to(target, lower)

    def ask_to_cancel(self) -> None:
        if self.is_exporting and self.confirm_stop():
            self.stop_export()

    def confirm_stop(self) -> bool:
        """Ask before throwing away what is already made. Nothing is asked if there is nothing to lose."""
        if not self.is_exporting:
            return True
        answer = self.window().ask("Stop making this video?", "What is made so far will be thrown away.", {"keep": "Keep going", "stop": "Stop"})
        return answer == "stop" or not self.is_exporting

    def stop_export(self, wait: bool = False) -> None:
        """The unfinished file is removed in the background, or before going on with `wait`."""
        if self._job is None:
            return
        job, self._job = self._job, None
        job.stop()
        if wait:
            job.ended.wait(10)
        self._over()

    def _over(self) -> None:
        self._job = None
        self._show_moment(self._came_from)
        self._show_state()
        self._show_size()

    def _made(self, made: Made) -> None:
        self._over()
        is_picture = not made.encoder
        names = " and ".join(f"“{path.name}”" for path in (made.path, *made.others))
        words = f"{names} {'are' if made.others else 'is'} saved."
        usual = names_of(self._target, FORMATS["mask"])[0] if made.others else self._target
        if self._target is not None and made.path != usual:
            words = f"“{usual.name}” is open in another app, so it is saved as {names}."
        if not is_picture:
            words += f" {'Together they are' if made.others else 'It is'} {show_size(made.size)}."
        if made.others:
            words += f" {MASK_HELP}"
        elif made.path.suffix.lower() in {".mov", ".webm"}:
            words += f" {SEE_THROUGH}"
        plan, again = self._plan_now, []
        if not is_picture and plan and plan.limit and made.size > plan.limit:
            words += f" That is more than your {show_size(plan.limit)}."
            if plan.step < STEPS - 1:
                again = [Button("Make it again, smaller", "redo", "outline", on_click=self.start_smaller)]
        folder = Button("Show in folder", "folder", "hero", on_click=lambda: self._show_file(made.path))
        self.canvas.show_card(Card("Your picture is ready" if is_picture else "Your video is ready", words, folder, *again,
                                   Button("Close", on_click=lambda: self.canvas.show_card(None))))  # fmt: skip
        folder.setFocus()
        if not self.window().isActiveWindow():
            QApplication.alert(self.window())

    def _show_file(self, path: Path) -> None:
        if path.is_file():
            show_in_folder(path)
        else:
            self.window().show_problem(f"“{path.name}” isn’t there any more. It may have been moved or deleted.")

    def _not_made(self, message: str) -> None:
        self._over()
        buttons = [Button("Choose another place…", "folder", "hero", on_click=self.choose_file)]
        if self._is_full:
            for kind in ("webm", "mp4"):
                if kind != self.kind and self.kind != "webm" and self.kinds.option(kind).isEnabled():
                    label = "Use WebM instead" if kind == "webm" else "Use a green screen instead"
                    buttons.append(Button(label, kind="outline", on_click=lambda k=kind: self._choose(file_kind=k)))
        else:
            target = self._target
            buttons.append(Button("Try again", "redo", "outline", on_click=lambda: self.export_to(target)))
        buttons.append(Button("Close", on_click=lambda: self.canvas.show_card(None)))
        title = "There isn’t enough disk space" if self._is_full else "The picture wasn’t saved" if self.kind == "png" else "The video wasn’t made"
        self.canvas.show_card(Card(title, message, *buttons))
        buttons[0].setFocus()

    def _show_state(self) -> None:
        busy = self.is_exporting
        self._side.setEnabled(not busy)
        self.back_button.setEnabled(not busy)
        self.save_button.setEnabled(not busy)
        self.export_button.setEnabled(self.can_start)
        self.canvas.is_locked = busy
        self.canvas.show_cursor()
        self.canvas.update()
        self._bottom.setCurrentWidget(self.progress if busy else self.player)
        self.player.button.setEnabled(self._playable is not None)

    # Playing

    @property
    def is_playing(self) -> bool:
        return self._frames.isActive()

    def toggle(self) -> None:
        self.pause() if self.is_playing else self.play()

    def play(self) -> None:
        if self._playable is None or self.is_exporting:
            return
        at = self.canvas.seconds
        self.sound.play(self._playable, at if at < self._seconds - 0.02 else 0.0, 0.0, self._seconds, False)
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
        self.canvas.seconds = seconds
        self.canvas.update()
        self._ask_picture()
        self.player.wave.set_part(seconds / self._seconds if self._seconds else 0)
        name = self._document.content.voice.name if self._document and self._document.content.voice else ""
        self.player.say(name, f"{clock(seconds)} of {clock(self._seconds)}" if self._seconds else "")

    def _scrubbed(self, part: float) -> None:
        playing = self.is_playing
        self.pause()
        self._show_moment(part * self._seconds)
        if playing:
            self.play()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat() and not self.is_exporting:
            self.toggle()
        else:
            super().keyPressEvent(event)

    # The project

    def _stop_looking(self) -> None:
        self._stop_measuring()
        if self._looking is not None:
            self._looking.stop()
        self._looking = self._looking_for = None

    def commit(self) -> None:
        self.canvas.finish()
        self.size.finish()

    def leave(self) -> None:
        self.pause()
        self.commit()
        self._stop_measuring()
        self.preview.close()


def _filled(rgb: tuple[int, int, int]):
    return lambda painter, box: painter.fillRect(box, QColor(*rgb))


def _same_sound(a: Project, b: Project) -> bool:
    """Whether two versions of the recording's movement would give the same video."""
    return (a.mouth is b.mouth or a.mouth == b.mouth) and all(
        getattr(a, name) is getattr(b, name) or getattr(a, name) == getattr(b, name)
        for name in ("loudness", "pitch", "moods", "blinking", "brow_movement", "bounce", "seed")
    )
