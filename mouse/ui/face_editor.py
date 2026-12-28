"""The Face Editor: put a face on the object, and hear it talk for three seconds."""

import sys
import uuid
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QAbstractButton, QGridLayout, QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget

from mouse.animation.motion import Motion
from mouse.app.tasks import Task
from mouse.audio.excerpt import SECONDS, Excerpt, cut_excerpt
from mouse.audio.loudness import measure_loudness
from mouse.audio.pitch import Pitch, measure_pitch
from mouse.core.document import Document, Media
from mouse.core.errors import MouseError
from mouse.core.face_editor import KINDS, LARGEST, SMALLEST, FaceEditor
from mouse.core.project import Part, Project
from mouse.lipsync.rhubarb import find_mouth_shapes
from mouse.lipsync.timeline import MouthTimeline
from mouse.render.face_set import face_set_names, find_face_set
from mouse.render.renderer import ObjectPicture
from mouse.ui import theme
from mouse.ui.excerpt_sound import ExcerptSound, output_format
from mouse.ui.face_art import draw_part, draw_set
from mouse.ui.face_canvas import FaceCanvas
from mouse.ui.icons import draw_icon
from mouse.ui.player import SoundBar, clock
from mouse.ui.stage import Card, Screen
from mouse.ui.theme import INK, MUSTARD, font
from mouse.ui.widgets import Button, Note, Picker, SidePanel, Slider, Toolbar, ZoomButtons, text

PALETTE = {"#B9532F": "Terracotta", "#C8402F": "Brick red", "#2B2622": "Charcoal", "#2F6468": "Teal", "#2E7D5B": "Leaf green", "#F0A93B": "Mustard"}
GROUPS = (("eye", "Eyes", 52, 40), ("ear", "Ears", 62, 50), ("lips", "Lips", 44, 32), ("brow", "Eyebrows", 36, 24))  # heights of box and art
WHOLE_FACE, SOME_PARTS = "all", "some"
FRAME_MS = 33
UNDO_HINT, REDO_HINT = ("⌘Z", "⇧⌘Z") if sys.platform == "darwin" else ("Ctrl+Z", "Ctrl+Y")
SLIDERS = (("size", "Size", SMALLEST, LARGEST, "%"), ("turn", "Turn", -180, 180, "°"), ("tilt", "Tilt up or down", -45, 45, "°"),
           ("lean", "Lean left or right", -45, 45, "°"), ("shadow", "Shadow", 0, 100, "%"), ("blend", "Blend with photo", 0, 100, "%"),
           ("opacity", "Opacity", 0, 100, "%"))  # fmt: skip


@dataclass(frozen=True, eq=False)
class Test:
    """Everything needed to play three seconds."""

    excerpt: Excerpt
    mouth: MouthTimeline
    pitch: Pitch
    bars: np.ndarray


class FaceScreen(Screen):
    back = Signal()
    next = Signal()
    edit_cutout = Signal()
    save = Signal()
    changed = Signal()
    heard = Signal()  # the piece for “Test the voice” is ready, or has failed

    def __init__(self):
        super().__init__()
        self._document: Document | None = None
        self.editor: FaceEditor | None = None
        self._picture: ObjectPicture | None = None
        self._object: tuple | None = None
        self._preparing: Task | None = None
        self._listening: Task | None = None
        self._heard: tuple | None = None  # which recording and language `test` belongs to
        self.test: Test | None = None
        self.sound = ExcerptSound(self)
        self._frames = QTimer(self)
        self._frames.setTimerType(Qt.TimerType.PreciseTimer)
        self._frames.setInterval(FRAME_MS)
        self._frames.timeout.connect(self._show_frame)

        self.undo_button = Button("Undo", "undo", hint=UNDO_HINT, on_click=self.undo)
        self.redo_button = Button("Redo", "redo", hint=REDO_HINT, on_click=self.redo)
        self.mirror_button = Button("Mirror left/right", "mirror", on_click=self.mirror)
        self.mirror_button.setToolTip("Make the matching part look the same, or swap the whole face")
        self.reset_button = Button("Reset", "reset", on_click=self.reset)
        self.reset_button.setToolTip("Go back to the ordinary face")
        self.cutout_button = Button("Edit cut-out", "brush", on_click=self.edit_cutout.emit)
        self.save_button = Button("Save", "save", on_click=self.save.emit)
        self.canvas = FaceCanvas()
        self.zoom = ZoomButtons(self.canvas)
        self.next_button = Button("Next: add moods", "next", "primary", icon_after=True, on_click=self.next.emit)
        toolbar = Toolbar(Button("Projects", "back", on_click=self.back.emit), "line", self.undo_button, self.redo_button, "line", self.mirror_button,
                          self.reset_button, self.cutout_button, self.save_button, "space", self.zoom, 4,
                          self.next_button)  # fmt: skip

        self.canvas.selection_changed.connect(self._show_selection)
        self.canvas.moving.connect(self._show_values)
        self.canvas.settled.connect(self._store)
        self.canvas.touched.connect(self._pressed)
        self.canvas.colour_picked.connect(self._use_photo_colour)
        self.bar = SoundBar("Test the voice", "Stop the voice")
        self.bar.button.clicked.connect(self.toggle_test)
        self.bar.wave.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.build(toolbar, self.canvas, self._make_right(), self.bar, left=self._make_left())
        self._show_state()

    # The two columns

    def _make_left(self) -> SidePanel:
        left = SidePanel(256, "right", (12, 14, 12, 14), 10)  # the tiles bring 4 px of their own for the ring
        self.tiles: dict[tuple[str, str], Tile] = {}
        self._broken = Note()
        names, problems = [], []
        for name in face_set_names():
            try:
                find_face_set(name)
                names.append(name)
            except MouseError as error:
                problems.append(str(error))
        self._styles = names
        grid = _grid(2)
        for i, style in enumerate(names):
            tile = Tile(find_face_set(style).name, 110, lambda p, box, s=style: draw_set(p, box, s), QSize(92, 78), label=True)
            tile.clicked.connect(lambda _=False, s=style: self.use_style(KINDS, s))
            self.tiles["set", style] = tile
            grid.addWidget(tile, i // 2, i % 2)
        group = QVBoxLayout()
        group.setSpacing(4)
        group.addWidget(_heading("Face Sets"))
        group.addLayout(grid)
        left.column.addLayout(group)
        left.column.addWidget(self._broken)
        self._broken.say(" ".join(problems))
        for kind, label, height, art in GROUPS:
            grid = _grid(4)
            for i, style in enumerate(names):
                name = f"{find_face_set(style).name} {label.lower()}"
                tile = Tile(name, height, lambda p, box, k=kind, s=style: draw_part(p, box, k, s), QSize(44, art))
                tile.clicked.connect(lambda _=False, k=kind, s=style: self.use_style([k], s))
                self.tiles[kind, style] = tile
                grid.addWidget(tile, i // 4, i % 4)
            group = QVBoxLayout()
            group.setSpacing(3)
            group.addWidget(_heading(label))
            group.addLayout(grid)
            left.column.addLayout(group)
        left.column.addStretch()
        return left

    def _make_right(self) -> SidePanel:
        side = SidePanel()
        self.note = Note()
        side.add(self.note)
        # Nothing selected
        self._choosing = QWidget()
        column = QVBoxLayout(self._choosing)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(16)
        heading = QVBoxLayout()
        heading.setSpacing(6)
        heading.addWidget(text("Pick a part to change", 18, 700))
        heading.addWidget(text("Click it on the photo, or choose it here.", mute=True, wrap=True))
        column.addLayout(heading)
        self._rows = QVBoxLayout()
        self._rows.setSpacing(4)
        column.addLayout(self._rows)
        whole = QVBoxLayout()
        whole.setSpacing(6)
        self.whole_button = Button("Tilt whole face", "tilt", "outline", on_click=self.select_all)
        whole.addWidget(self.whole_button)
        whole.addWidget(text("Then drag a yellow corner, so the face sits flat on the object.", 13, mute=True, wrap=True))
        column.addLayout(whole)
        adding = QVBoxLayout()
        adding.setSpacing(8)
        adding.addWidget(text("Add a part", weight=600))
        row = _grid(4)
        row.setContentsMargins(-4, 0, -4, 0)
        self.add_buttons = {}
        for i, (kind, label) in enumerate({"eye": "Eye", "ear": "Ear", "lips": "Lips", "brow": "Eyebrow"}.items()):
            tile = Tile(f"Add {label.lower()}", 44, lambda p, box, k=kind: draw_part(p, box, k, self._style_for(k)), QSize(34, 30))
            tile.clicked.connect(lambda _=False, k=kind: self._change(lambda: self.editor.add(k)))
            self.add_buttons[kind] = tile
            row.addWidget(tile, 0, i)
        adding.addLayout(row)
        column.addLayout(adding)
        side.add(self._choosing)
        # Something selected
        self._changing = QWidget()
        column = QVBoxLayout(self._changing)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(16)
        chosen = QVBoxLayout()
        chosen.setSpacing(6)
        chosen.addWidget(text("Selected part", mute=True))
        self.part_picker = Picker("Selected part", {}, strong=True)
        self.part_picker.activated.connect(self._pick_part)
        chosen.addWidget(self.part_picker)
        column.addLayout(chosen)
        colours = QVBoxLayout()
        colours.setSpacing(8)
        self._colour_name = text("", mute=True)
        names = QHBoxLayout()
        names.addWidget(text("Colour", weight=600))
        names.addStretch()
        names.addWidget(self._colour_name)
        colours.addLayout(names)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.swatches = {}
        for colour, name in PALETTE.items():
            swatch = self.swatches[colour] = Swatch(name, colour)
            swatch.clicked.connect(lambda _=False, c=colour: self._change(lambda: self.editor.recolour(c)))
            row.addWidget(swatch)
        colours.addLayout(row)
        self.photo_colour = Button("Pick from photo", "dropper", "outline", on_click=self._pick_colour)
        colours.addWidget(self.photo_colour)
        column.addLayout(colours)
        self.sliders: dict[str, Slider] = {}
        for name, label, low, high, unit in SLIDERS:
            slider = self.sliders[name] = Slider(label, low, high, 0, unit)
            slider.changed.connect(lambda value, n=name: self._slide(n, value))
            slider.settled.connect(lambda _: self._slid())
            column.addWidget(slider)
        self.straighten_button = Button("Straighten", "straight", "outline", on_click=lambda: self._change(self.editor.straighten))
        self.straighten_button.setToolTip("Take away all tilting")
        self.duplicate_button = Button("Duplicate", "copy", "outline", on_click=self.duplicate)
        self.delete_button = Button("Delete", "bin", "outline", on_click=self.delete)
        self.forward_button = Button("Forward", "forward", "outline", on_click=lambda: self.restack(1))
        self.forward_button.setToolTip("Bring it in front of the next part")
        self.backward_button = Button("Back", "backward", "outline", on_click=lambda: self.restack(-1))
        self.backward_button.setToolTip("Send it behind the part before it")
        grid = _grid(2)
        grid.setSpacing(8)
        grid.addWidget(self.straighten_button, 0, 0, 1, 2)
        for i, button in enumerate((self.duplicate_button, self.delete_button, self.forward_button, self.backward_button)):
            grid.addWidget(button, 1 + i // 2, i % 2)
        column.addLayout(grid)
        side.add(self._changing)
        side.column.addStretch()
        self._listed, self._problem = None, ""
        return side

    # Getting ready

    def show_document(self, document: Document | None) -> None:
        self.stop_test()
        for task in (self._preparing, self._listening):
            if task is not None:
                task.stop()
        self._document, self.editor, self._picture, self._object = document, None, None, None
        self._preparing = self._listening = self._heard = self.test = None
        self.canvas.clear()
        self.canvas.show_card(None)
        self.canvas.show_photo(None)
        self.note.say("")
        self._show_voice_state()
        self._show_state()

    def wait_for_object(self, rgb: np.ndarray | None) -> None:
        """The cut-out is still being made."""
        if self._picture is None:
            self.canvas.show_photo(rgb)
            self.canvas.show_card(Card("Getting the object ready…", "This only takes a moment.", busy=True))

    def show_object(self, key: tuple, rgb: np.ndarray, colours: np.ndarray, mask: np.ndarray) -> None:
        """Use this cut-out. `key` says which version it is, so the same one isn't prepared twice."""
        if key == self._object:
            return
        self._object = key
        if self._preparing is not None:
            self._preparing.stop()
        if not mask.any():
            self._picture = None
            self.canvas.clear()
            self.canvas.show_card(Card("There is no object yet", "Nothing is kept in the cut-out. Paint it back first.",
                                       Button("Edit cut-out", "brush", "hero", on_click=self.edit_cutout.emit)))  # fmt: skip
            self._show_state()
            return
        self.wait_for_object(rgb)

        def ready(picture: ObjectPicture) -> None:
            self._preparing = None
            self._use_object(picture, rgb)

        def failed(message: str) -> None:
            self._preparing = self._object = None
            self.canvas.show_card(Card("The object couldn’t be shown", message, Button("Edit cut-out", "brush", on_click=self.edit_cutout.emit)))

        # Painting goes on in the same arrays later, so the picture keeps its own copy.
        self._preparing = Task(lambda task: ObjectPicture.for_screen(colours, mask.copy()))
        self._preparing.done.connect(ready)
        self._preparing.failed.connect(failed)
        self._preparing.start()

    def _use_object(self, picture: ObjectPicture, rgb: np.ndarray) -> None:
        self._picture = picture
        content = self._document.content
        if self.editor is None:
            face_set, parts, missing = self._known_styles(content.face_set, content.parts)
            self.canvas.face_set = face_set
            self.editor = FaceEditor(picture.mask, parts)
            if missing:
                self.note.say(f"The face set “{missing}” isn’t on this computer, so Paper Cutout is used instead.")
            if missing or content.parts is None:
                self._store()
        else:
            self.editor.use_mask(picture.mask)
        self.canvas.show_card(None)
        self.canvas.show_face(self.editor, picture, rgb)
        self._show_selection()

    def _known_styles(self, face_set: str, parts):
        """Replace face sets that this computer doesn't have."""
        missing = None
        if face_set not in self._styles:
            missing, face_set = face_set, "paper"
        if parts:
            strange = {p.style for p in parts if p.style and p.style not in self._styles}
            missing = missing or next(iter(sorted(strange)), None)
            parts = tuple(replace(p, style=None) if p.style in strange else p for p in parts)
        return face_set, parts, missing

    @property
    def placed(self) -> tuple | None:
        """The finished face, for the next screen: its editor, the object, the photo and the face set."""
        return (self.editor, self._picture, self.canvas.rgb, self.canvas.face_set) if self.editor and self._picture else None

    @property
    def is_listening(self) -> bool:
        return self._listening is not None

    # Changing the face

    def _change(self, change) -> None:
        """Do something that is one step to undo."""
        if self.editor is None:
            return
        self._settle()
        change()
        self._store()

    def _settle(self) -> None:
        """Finish anything half done: sliders, arrow keys and picking a colour."""
        self.canvas.finish()
        for slider in self.sliders.values():
            slider.finish()
        self._stop_picking()

    def _pressed(self) -> None:
        self.stop_test()
        for slider in self.sliders.values():
            slider.finish()

    def undo(self) -> None:
        if not self.canvas.is_using_tool:
            self._change(lambda: self.editor.undo())

    def redo(self) -> None:
        if not self.canvas.is_using_tool:
            self._change(lambda: self.editor.redo())

    def mirror(self) -> None:
        self._change(lambda: self.editor.mirror())

    def reset(self) -> None:
        self.canvas.fit()
        self._change(lambda: self.editor.reset())

    def duplicate(self) -> None:
        self._change(lambda: self.editor.duplicate())

    def delete(self) -> None:
        self._change(lambda: self.editor.delete())

    def restack(self, step: int) -> None:
        self._change(lambda: self.editor.restack(step))

    def select_all(self) -> None:
        self._select(range(len(self.editor.parts)) if self.editor else ())

    def use_style(self, kinds, style: str) -> None:
        self._change(lambda: self.editor.restyle(kinds, style))

    def _select(self, parts) -> None:
        if self.editor is not None:
            self._settle()
            self.stop_test()
            self.editor.select(parts)
            self._show_selection()

    def _pick_part(self) -> None:
        chosen = self.part_picker.currentData()
        if chosen == WHOLE_FACE:
            self.select_all()
        elif chosen != SOME_PARTS:
            self._select([int(chosen)])

    def _slide(self, name: str, value: int) -> None:
        if self.editor is None or not self.editor.selected:
            return
        if not self.editor.is_busy:
            self.canvas.finish()
            self.editor.begin()
        self.editor.set_value(name, value)
        self.canvas.update()

    def _slid(self) -> None:
        if self.editor is not None and self.editor.end():
            self._store()

    def _pick_colour(self) -> None:
        picking = not self.canvas.is_picking
        self._settle()
        if picking:
            self.stop_test()
            self.canvas.pick_colour(True)
            self.canvas.setFocus()
            self.photo_colour.setText("Click a colour on the object")

    def _stop_picking(self) -> None:
        self.canvas.pick_colour(False)
        self.photo_colour.setText("Pick from photo")

    def _use_photo_colour(self, colour: str) -> None:
        self._stop_picking()
        if colour:
            self._change(lambda: self.editor.recolour(colour))

    # Showing it

    def _style_for(self, kind: str) -> str:
        if self.editor is None:
            return "paper"
        default = self.canvas.face_set
        same = (p.style for p in self.editor.parts if p.kind == kind)
        return next(same, None) or next((p.style for p in self.editor.parts), None) or default

    def _show_selection(self) -> None:
        editor = self.editor
        some = bool(editor and editor.selected)
        self._choosing.setVisible(not some)
        self._changing.setVisible(some)
        if editor is None:
            return
        self._list_parts()
        self.part_picker.show_options(self._picker_options())
        if some:
            count = len(editor.selected)
            self.part_picker.pick(str(editor.selected[0]) if count == 1 else WHOLE_FACE if count == len(editor.parts) else SOME_PARTS)
            chosen = {editor.parts[i].colour for i in editor.selected}
            seen = {_seen_colour(editor.parts[i], self.canvas.face_set) for i in editor.selected}
            colour = seen.pop() if len(seen) == 1 else "mixed"
            other = "Different colours" if colour == "mixed" else "From the set" if chosen == {None} else "From the photo"
            self._colour_name.setText(PALETTE.get(colour, other))
            for value, swatch in self.swatches.items():
                swatch.setChecked(value == colour)
        self._show_values()
        self._show_state()
        self.canvas.update()

    def _picker_options(self) -> dict[str, str]:
        parts, chosen = self.editor.parts, self.editor.selected
        order = sorted(range(len(parts)), key=lambda i: KINDS.index(parts[i].kind))
        options = {str(i): self.editor.name(i) for i in order}
        if len(parts) > 1:
            options[WHOLE_FACE] = "Whole face"
        if 1 < len(chosen) < len(parts):
            options[SOME_PARTS] = f"{len(chosen)} parts"
        return options

    def _list_parts(self) -> None:
        """The design's list of parts, made again only when it changes."""
        parts = self.editor.parts
        listed = [(i, self.editor.name(i), parts[i].kind, parts[i].style or self.canvas.face_set, parts[i].colour)
                  for i in sorted(range(len(parts)), key=lambda i: KINDS.index(parts[i].kind))]  # fmt: skip
        if listed == self._listed:
            return
        self._listed = listed
        while item := self._rows.takeAt(0):
            item.widget().hide()
            item.widget().deleteLater()
        for index, name, kind, style, colour in listed:
            row = PartRow(name, kind, style, colour)
            row.clicked.connect(lambda _=False, i=index: self._select([i]))
            self._rows.addWidget(row)

    def _show_values(self) -> None:
        if self.editor is not None and self.editor.selected:
            for name, slider in self.sliders.items():
                slider.set(round(self.editor.value(name)))

    def _show_state(self) -> None:
        editor = self.editor
        ready = editor is not None and self._picture is not None
        self.undo_button.setEnabled(ready and editor.history.can_undo)
        self.redo_button.setEnabled(ready and editor.history.can_redo)
        for widget in (self.mirror_button, self.reset_button, self.zoom, self.next_button,
                       self.whole_button, *self.tiles.values(), *self.add_buttons.values()):  # fmt: skip
            widget.setEnabled(ready)
        self.whole_button.setEnabled(ready and bool(editor.parts))
        self.cutout_button.setEnabled(self._document is not None)
        self.save_button.setEnabled(self._document is not None)
        if ready:
            for (kind, style), tile in self.tiles.items():
                tile.setChecked(editor.style_of(KINDS if kind == "set" else [kind], self.canvas.face_set) == style)
            self.straighten_button.setEnabled(editor.is_tilted)
            self.forward_button.setEnabled(editor.can_restack(1))
            self.backward_button.setEnabled(editor.can_restack(-1))
        self.bar.button.setEnabled(ready and (self.test is not None or (self._listening is None and self._heard is not None)))

    def resizeEvent(self, event) -> None:
        """The smallest window has no room for the shortcuts next to Undo and Redo."""
        super().resizeEvent(event)
        for button in (self.undo_button, self.redo_button):
            button.show_hint(self.width() >= 1240)

    # Test the voice

    def use_voice(self, media: Media, wav: Path) -> None:
        """Find a piece with speech in it, and its lip shapes, in the background."""
        document = self._document
        key = media.file, document.content.language
        if key == self._heard and (self.test is not None or self._listening is not None):
            return
        self.stop_test()
        if self._listening is not None:
            self._listening.stop()
        self._heard, self.test, self._again = key, None, (media, wav)
        rate, channels = output_format()
        language = document.content.language

        def work(task: Task) -> Test:
            piece = document.folder / f"excerpt-{uuid.uuid4().hex[:8]}.wav"
            try:
                excerpt = cut_excerpt(document.media_path(media), wav, piece, rate, channels, task.cancel)
                mouth = find_mouth_shapes(piece, language, cancel=task.cancel).mouth
                return Test(excerpt, mouth, measure_pitch(piece), measure_loudness(piece, 0.01).levels)
            finally:
                piece.unlink(missing_ok=True)

        self._listening = Task(work)
        self._listening.done.connect(lambda test: self._voice_ready(test))
        self._listening.failed.connect(lambda message: self._voice_ready(None, message))
        self._listening.start()
        self._show_voice_state()
        self._show_state()

    def _voice_ready(self, test: Test | None, problem: str = "") -> None:
        self._listening, self.test, self._problem = None, test, problem
        self._show_voice_state()
        self._show_state()
        self.heard.emit()

    def _show_voice_state(self) -> None:
        voice = self._document.content.voice if self._document else None
        self.bar.wave.show_bars(self.test.bars if self.test else [])
        self.bar.wave.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        if voice is None:
            self.bar.say("Add a voice first, then you can test it here.", "")
        elif self.test is None and self._listening is None and self._heard is not None:
            self.bar.say(self._problem, "")
        elif self.test is None:
            self.bar.say("Getting the voice ready…", "")
        else:
            excerpt = self.test.excerpt
            length = f"{SECONDS:.0f} seconds" if excerpt.seconds >= SECONDS else f"{excerpt.seconds:.1f} seconds"
            where = f"First {length} of {voice.name}" if excerpt.start == 0 else f"{length} of {voice.name}, from {clock(excerpt.start, False)}"
            self.bar.say(where, f"{clock(0)} of {clock(np.ceil(excerpt.seconds), False)}")

    def toggle_test(self) -> None:
        if self._frames.isActive():
            self.stop_test()
        elif self.test is None and self._heard is not None and self._listening is None:
            self.use_voice(*self._again)  # it failed before, so try again
        elif self.test is not None and self.editor is not None:
            self._settle()
            self.canvas.motion = Motion(self._project())
            self.sound.start(self.test.excerpt.samples, self.test.excerpt.rate)
            self.bar.show_playing(True)
            self._frames.start()
            self._show_frame()

    def _project(self) -> Project:
        """The project as it would be exported, but only this piece of it."""
        content, test = self._document.content, self.test
        begin, end = test.excerpt.start, test.excerpt.start + test.excerpt.seconds
        moods = tuple(replace(m, start=max(0.0, m.start - begin), end=min(end, m.end) - begin) for m in content.moods if m.end > begin and m.start < end)
        picture, mouth = self._picture, test.mouth.corrected(content.mouth_fixes, round(begin * test.mouth.rate))
        return Project(np.empty((0, 0, 3), np.uint8), picture.mask, self.editor.parts, mouth, test.excerpt.loudness, test.pitch, moods,
                       self.canvas.face_set, content.blinking, content.brow_movement, content.ear_wiggle, content.bounce, content.seed)  # fmt: skip

    def _show_frame(self) -> None:
        seconds = self.sound.seconds
        if seconds >= self.sound.length:
            self.stop_test()
            return
        self.canvas.seconds = seconds
        self.canvas.update()
        length = self.test.excerpt.seconds
        self.bar.wave.set_part(seconds / length)
        self.bar.show_time(f"{clock(seconds)} of {clock(np.ceil(length), False)}")

    def stop_test(self) -> None:
        if self._frames.isActive():
            self._frames.stop()
            self.sound.stop()
            self.canvas.motion = None
            self.canvas.update()
            self.bar.show_playing(False)
            self._show_voice_state()

    # The project

    def commit(self) -> None:
        if self.editor is not None:
            self._settle()

    def leave(self) -> None:
        self.stop_test()
        self.commit()

    def _store(self) -> None:
        self._document.update(parts=self.editor.parts, face_set=self.canvas.face_set)
        self._show_selection()
        self.changed.emit()


class Tile(QAbstractButton):
    """One of the design's cream tiles. The chosen one has a ring around it."""

    def __init__(self, name: str, height: int, paint, art: QSize, label: bool = False):
        super().__init__()
        self._paint, self._art, self._label = paint, art, label
        self.setText(name)
        self.setAccessibleName(name)
        self.setToolTip("" if label else name)
        self.setCheckable(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)
        self.setFixedHeight(height + 8)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def nextCheckState(self) -> None:
        """What is on is decided by the face, not by the click."""

    def sizeHint(self) -> QSize:
        return QSize(52, self.height())

    def keyPressEvent(self, event) -> None:
        if event.key() in {Qt.Key.Key_Return, Qt.Key.Key_Enter} and not event.isAutoRepeat():
            self.click()
        else:
            super().keyPressEvent(event)

    def paintEvent(self, event) -> None:
        t = theme.now()
        painter = QPainter(self)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        if not self.isEnabled():
            painter.setOpacity(0.45)
        box = QRectF(self.rect()).adjusted(4, 4, -4, -4)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(t.tile))
        painter.drawRoundedRect(box, 10, 10)
        if self.isChecked() or (self.underMouse() and self.isEnabled()):
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor((MUSTARD if t.is_dark else INK) if self.isChecked() else t.track), 2))
            painter.drawRoundedRect(box.adjusted(-3, -3, 3, 3), 13, 13)
        art = QRectF(0, 0, self._art.width(), self._art.height())
        art.moveCenter(box.center())
        if self._label:
            art.moveTop(box.top() + 6)
        self._paint(painter, art)
        if self._label:
            painter.setPen(QColor(INK))
            painter.setFont(font(13, 700 if self.isChecked() else 500))
            painter.drawText(QRectF(box.left(), art.bottom() + 3, box.width(), 16), Qt.AlignmentFlag.AlignCenter, self.text())


class PartRow(QAbstractButton):
    """A part in the design's list."""

    def __init__(self, name: str, kind: str, style: str, colour: str | None):
        super().__init__()
        self._drawing = kind, style, colour
        self.setText(name)
        self.setAccessibleName(name)
        self.setFixedHeight(44)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:
        return QSize(200, 44)

    keyPressEvent = Tile.keyPressEvent

    def paintEvent(self, event) -> None:
        t = theme.now()
        painter = QPainter(self)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(t.line if self.underMouse() else t.field))
        painter.drawRoundedRect(QRectF(self.rect()), 10, 10)
        tile = QRectF(10, 5, 34, 34)
        painter.setBrush(QColor(t.tile))
        painter.drawRoundedRect(tile, 7, 7)
        kind, style, colour = self._drawing
        draw_part(painter, tile.adjusted(2, 2, -2, -2), kind, style, colour, shadow=False)
        painter.setPen(QColor(t.ink))
        painter.setFont(font(14, 500))
        painter.drawText(QRectF(56, 0, self.width() - 60, 44), Qt.AlignmentFlag.AlignVCenter, self.text())


class Swatch(QAbstractButton):
    def __init__(self, name: str, colour: str):
        super().__init__()
        self._colour = colour
        self.setAccessibleName(name)
        self.setToolTip(name)
        self.setCheckable(True)
        self.setFixedHeight(36)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    nextCheckState = Tile.nextCheckState
    keyPressEvent = Tile.keyPressEvent

    def sizeHint(self) -> QSize:
        return QSize(36, 36)

    def paintEvent(self, event) -> None:
        t = theme.now()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(t.ink if self.isChecked() else t.line), 2))
        painter.setBrush(QColor(self._colour))
        box = QRectF(self.rect())
        painter.drawRoundedRect(box.adjusted(1, 1, -1, -1), 9, 9)
        if self.isChecked():
            draw_icon(painter, "tick", QRectF(box.center().x() - 8, box.center().y() - 8, 16, 16), INK if self._colour == "#F0A93B" else "#FFFFFF")


def _heading(words: str):
    label = text(words, weight=700)
    label.setContentsMargins(4, 0, 4, 0)
    return label


def _seen_colour(part: Part, usual_set: str) -> str:
    """The part's main colour, whether chosen or from its set."""
    if part.colour is not None:
        return part.colour
    try:
        return find_face_set(part.style or usual_set).tints[part.kind].upper()
    except (MouseError, KeyError):  # the set is not on this computer
        return ""


def _grid(columns: int) -> QGridLayout:
    grid = QGridLayout()
    grid.setContentsMargins(0, 0, 0, 0)
    grid.setSpacing(0)
    for i in range(columns):
        grid.setColumnStretch(i, 1)
    return grid
