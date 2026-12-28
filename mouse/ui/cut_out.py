"""Cut out object: automatic first, then fixed by hand with brushes and edge controls."""

import sys

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Signal

from mouse.app.tasks import Task
from mouse.core.document import Document, Edges
from mouse.cutout.editor import CutoutEditor, finish
from mouse.cutout.model import has_clear_object
from mouse.cutout.service import find_mask, look_closer, look_inside
from mouse.ui.cutout_canvas import BACKDROPS, CutoutCanvas, draw_backdrop
from mouse.ui.stage import Card, Screen
from mouse.ui.widgets import Button, Choice, Choices, Note, SidePanel, Slider, Tick, Toolbar, text

EDGE_LIMIT = 0.02  # the strongest edge setting, as a fraction of the photo's shorter side
NOTHING_FOUND = "No clear object was found in this photo. Paint over the object with the Keep brush, or go back and try another photo."
DRAW_A_BOX = "Draw a box around the object you want."
HOW_LONG = "This usually takes 20 seconds to a minute."
NOTHING_KEPT = "Nothing is kept, so there is nothing to talk. Paint the object back with the Keep brush, or press Reset."


class CutOut(Screen):
    back = Signal()
    next = Signal()
    save = Signal()
    changed = Signal()
    finished = Signal()  # `result` is up to date

    def __init__(self):
        super().__init__()
        self._document: Document | None = None
        self.editor: CutoutEditor | None = None
        self._task: Task | None = None
        self._finishing: Task | None = None
        mac = sys.platform == "darwin"
        self.undo_button = Button("Undo", "undo", hint="⌘Z" if mac else "Ctrl+Z", on_click=self.undo)
        self.redo_button = Button("Redo", "redo", hint="⇧⌘Z" if mac else "Ctrl+Y", on_click=self.redo)
        self.again_button = Button("Try again", "again", on_click=self.try_again)
        self.again_button.setToolTip("Look for the object again, closer around what is kept now")
        self.reset_button = Button("Reset", "reset", on_click=self.reset)
        self.reset_button.setToolTip("Go back to the automatic cut-out")
        self.save_button = Button("Save", "save", on_click=self.save.emit)
        self.zoom_out = Button(icon="minus", name="Zoom out", on_click=lambda: self.canvas.zoom_by(1 / 1.25))
        self.zoom_text = Button("100%", name="Fit photo to window", on_click=lambda: self.canvas.fit())
        self.zoom_text.setMinimumWidth(56)
        self.zoom_in = Button(icon="plus", name="Zoom in", on_click=lambda: self.canvas.zoom_by(1.25))
        self.next_button = Button("Next: place the face", "next", "primary", icon_after=True, on_click=self.next.emit)
        toolbar = Toolbar(Button("Voice", "back", on_click=self.back.emit), "line", self.undo_button, self.redo_button, "line", self.again_button,
                          self.reset_button, self.save_button, "space", self.zoom_out, self.zoom_text, self.zoom_in, self.next_button)  # fmt: skip

        self.canvas = CutoutCanvas()
        self.canvas.zoomed.connect(lambda percent: self.zoom_text.setText(f"{percent}%"))
        self.canvas.stroke_started.connect(self._stroke_started)
        self.canvas.stroke_moved.connect(self._stroke_moved)
        self.canvas.stroke_ended.connect(self._stroke_ended)
        self.canvas.box_drawn.connect(self._box_drawn)
        self.pick_button = Button("Pick the object", "box", "outline", on_click=self.pick_object)
        self.pick_button.setToolTip("If the wrong thing was cut out, draw a box around the right one")

        self.brush = Choices({"keep": Choice("Keep", "brush"), "erase": Choice("Erase", "eraser")}, "Brush")
        self.brush.pick("erase")
        self.brush.picked.connect(self._pick_brush)
        self.size, self.softness = Slider("Brush size", 6, 200, 40), Slider("Softness", 0, 100, 30, "%")
        self.size.changed.connect(self._show_brush)
        self.smooth, self.feather = Slider("Smooth", 0, 100, 0), Slider("Feather", 0, 100, 0)
        self.grow = Slider("Shrink or grow", -100, 100, 0, signed=True)
        for slider in (self.smooth, self.feather, self.grow):
            slider.changed.connect(self._edges_moved)
            slider.settled.connect(lambda before, moved=slider: self._edges_settled(moved, before))
        labels = {"checks": "Checkerboard", "white": "White", "black": "Black", "green": "Green"}
        self.backdrop = Choices({kind: Choice(labels[kind], paint=lambda p, box, kind=kind: draw_backdrop(p, box, kind), height=36)
                                 for kind in BACKDROPS}, "Show it on")  # fmt: skip
        self.backdrop.picked.connect(self._pick_backdrop)
        self.ghost = Tick("Show removed parts faintly")
        self.ghost.toggled.connect(self._pick_ghost)
        self.note = Note()
        side = SidePanel()
        side.add(text("Cut out the object", 18, 700), text("Only what you keep will be in the video.", mute=True, wrap=True), spacing=6)
        side.add(self.pick_button, self.note, spacing=10)
        side.add(self.brush, self.size, self.softness, spacing=10)
        side.add(text("Edges", weight=700), self.smooth, self.feather, self.grow, spacing=8)
        side.add(text("Show it on", weight=700), self.backdrop, self.ghost, spacing=6)
        side.add(text("Hold Space and drag to move around. Pinch or scroll to zoom.", 13, mute=True, wrap=True))
        side.column.addStretch()
        self._tools = (self.brush, self.size, self.softness, self.smooth, self.feather, self.grow, self.ghost)
        self.build(toolbar, self.canvas, side)
        self._show_state()

    # Getting the cut-out ready. This starts as soon as there is a photo, while the user adds a voice.

    def show_document(self, document: Document | None) -> None:
        for task in (self._task, self._finishing):
            if task is not None:
                task.stop()
        self._document, self.editor, self._task, self._finishing = document, None, None, None
        self.canvas.clear()
        self.canvas.show_card(None)
        self.canvas.show_photo(None)
        self.note.say("")
        if document is not None and document.content.photo:
            self.canvas.show_photo(document.photo().rgb)
            self._prepare()
        self._show_state()

    def _prepare(self) -> None:
        document = self._document
        photo, automatic, painted, edges = document.photo(), document.automatic, document.painted, document.content.edges

        def work(task: Task):
            if painted is not None:
                return CutoutEditor(photo.rgb, automatic, painted, edges), True
            found = find_mask(photo, task.cancel)
            clear = photo.alpha is not None or has_clear_object(found)
            return CutoutEditor(photo.rgb, found, found if clear else np.zeros_like(found), edges), clear

        if painted is not None:
            self._start(work, self._ready, "Opening your cut-out…", "This only takes a moment.")
            return
        self._start(work, self._ready, "Finding the object…", HOW_LONG + " It happens on your computer, not online.")

    def _start(self, work, done, title: str, message: str) -> None:
        self._task = Task(work)
        self._task.done.connect(done)
        self._task.failed.connect(self._failed)
        self._task.start()
        self.canvas.show_card(Card(title, message, Button("Cancel", kind="outline", on_click=self.cancel), busy=True))
        self._show_state()

    def _ready(self, result) -> None:
        editor, clear = result
        self._task = None
        self._use_editor(editor)
        if not clear:
            self.paint_by_hand(NOTHING_FOUND)
        if self._document.painted is None:
            self._store()

    def _use_editor(self, editor: CutoutEditor) -> None:
        self.editor = editor
        self.canvas.show_card(None)
        self.canvas.show_cutout(editor.rgb, editor.colours, editor.mask)
        self._show_edges()
        self._show_state()
        self.finished.emit()

    @property
    def result(self) -> tuple | None:
        """The finished cut-out: a key for this version, the photo, its cleaned colours, and the mask. None while it is being made."""
        editor = self.editor
        if editor is None or self._task is not None or self._finishing is not None or editor.is_painting:
            return None
        return (id(editor), editor.version), editor.rgb, editor.colours, editor.mask

    def _failed(self, message: str) -> None:
        self._task = None
        if self.editor is not None:
            self.canvas.show_card(None)
            self.note.say(message)
        else:
            self._offer("The object wasn’t cut out", message)
        self._show_state()

    def cancel(self) -> None:
        if self._task is not None:
            self._task.stop()
            self._task = None
        if self.editor is not None:
            self.canvas.show_card(None)
        else:
            self._offer("Stopped", "You can start again, or paint over the object yourself.")
        self._show_state()

    def _offer(self, title: str, message: str) -> None:
        self.canvas.show_card(Card(title, message, Button("Start again", "again", "hero", on_click=self._prepare),
                                   Button("Paint it by hand", "brush", on_click=self._from_nothing)))  # fmt: skip

    def _from_nothing(self) -> None:
        rgb = self._document.photo().rgb
        empty = np.zeros(rgb.shape[:2], np.uint8)
        self._use_editor(CutoutEditor(rgb, empty, empty))
        self.paint_by_hand("Paint over the object with the Keep brush.")
        self._store()

    def paint_by_hand(self, message: str) -> None:
        self.brush.pick("keep")
        self._pick_brush("keep")
        self.note.say(message)

    # Painting

    def _stroke_started(self, point: QPointF) -> None:
        self._finish_sliders()
        scale = self.canvas.pixels_per_point
        self.editor.start_stroke(self.brush.value == "keep", self.size.value / 2 * scale, self.softness.value / 100)
        self._stroke_moved(point)

    def _stroke_moved(self, point: QPointF) -> None:
        if self.editor is not None and self.editor.is_painting:
            self.canvas.update_area(self.editor.stroke_to(point.x(), point.y()))

    def _stroke_ended(self) -> None:
        if self.editor is None or not self.editor.is_painting:
            return
        area = self.editor.end_stroke()
        if area is not None:
            self.canvas.update_area(area)
            self._store()

    def _pick_brush(self, kind: str) -> None:
        self.ghost.setChecked(kind == "keep")  # you need to see a part to bring it back

    def _show_brush(self) -> None:
        self.canvas.brush_size = self.size.value
        self.canvas.update()

    def change_brush_size(self, by: int) -> None:
        self.size.slider.setValue(self.size.value + by)

    def _pick_backdrop(self, kind: str) -> None:
        self.canvas.backdrop = kind
        self.canvas.update()

    def _pick_ghost(self, on: bool) -> None:
        self.canvas.ghost = on
        self.canvas.refresh()

    # Edges

    def _edges(self) -> Edges:
        smooth, feather, grow = (slider.value / 100 * EDGE_LIMIT for slider in (self.smooth, self.feather, self.grow))
        return Edges(smooth, feather, grow)

    def _edges_moved(self) -> None:
        if self.editor is not None:
            self.editor.set_edges(self._edges())
            self._finish()

    def _edges_settled(self, slider: Slider, before: int) -> None:
        if self.editor is None:
            return
        now = self._edges()
        name = {self.smooth: "smooth", self.feather: "feather", self.grow: "grow"}[slider]
        old = Edges(**{**now.__dict__, name: before / 100 * EDGE_LIMIT})
        self.editor.set_edges(now, before=old)
        self._store()

    def _show_edges(self) -> None:
        edges = self.editor.edges
        for slider, value in ((self.smooth, edges.smooth), (self.feather, edges.feather), (self.grow, edges.grow)):
            slider.set(round(value / EDGE_LIMIT * 100))

    def _finish_sliders(self) -> None:
        for slider in (self.smooth, self.feather, self.grow):
            slider.finish()

    def _finish(self) -> None:
        """Work out the whole picture again in the background. Only the newest result is shown."""
        if self._finishing is not None:
            return  # when that one is done, it starts again if anything has changed
        editor = self.editor
        version, painted, edges = editor.version, editor.painted.copy(), editor.edges

        def done(result) -> None:
            self._finishing = None
            if self.editor is not editor:
                return
            if editor.version == version:
                editor.use(*result)
                self.canvas.show_cutout(editor.rgb, editor.colours, editor.mask)
                self._show_state()
                self.finished.emit()
            elif not editor.is_painting:
                self._finish()

        self._finishing = Task(lambda task: finish(editor.rgb, painted, edges))
        self._finishing.done.connect(done)
        self._finishing.failed.connect(lambda message: (setattr(self, "_finishing", None), self.note.say(message)))
        self._finishing.start()

    # Undo, redo, try again, reset

    def undo(self) -> None:
        self._step(lambda: self.editor.history.undo())

    def redo(self) -> None:
        self._step(lambda: self.editor.history.redo())

    def reset(self) -> None:
        self._step(lambda: self.editor.reset())

    def _step(self, change) -> None:
        if self.editor is None or self.editor.is_painting or self._task is not None:
            return
        self._finish_sliders()
        change()
        self._show_edges()
        self._finish()
        self._store()

    def try_again(self) -> None:
        if self.editor is None or self._task is not None:
            return
        self._finish_sliders()
        rgb, painted = self.editor.rgb, self.editor.painted.copy()
        self._start(lambda task: look_closer(rgb, painted, task.cancel), self._found_again, "Looking closer…", HOW_LONG)

    def pick_object(self) -> None:
        """Turn on drawing a box, or off again."""
        on = not self.canvas.is_boxing
        self.canvas.start_box(on)
        self.ghost.setChecked(on)  # the right object may be hidden now
        self._show_pick()

    def _show_pick(self) -> None:
        on = self.canvas.is_boxing
        self.pick_button.setText("Stop picking" if on else "Pick the object")
        self.pick_button.setAccessibleName(self.pick_button.text())
        if on:
            self.note.say(DRAW_A_BOX)
        elif self.note.message == DRAW_A_BOX:
            self.note.say("")

    def _box_drawn(self, box: QRectF) -> None:
        rgb, kept = self.editor.rgb, self.editor.painted.copy()
        height, width = rgb.shape[:2]
        left, top, right, bottom = max(0, int(box.left())), max(0, int(box.top())), min(width, int(box.right()) + 1), min(height, int(box.bottom()) + 1)
        if min(right - left, bottom - top) < max(16, 0.02 * min(height, width)):
            return  # a click or a slip: wait for a real box
        self._finish_sliders()
        self.canvas.start_box(False)
        self.ghost.setChecked(False)
        self._show_pick()
        area = left, top, right, bottom
        self._start(lambda task: look_inside(rgb, area, kept, task.cancel), self._found_again, "Looking inside your box…", HOW_LONG)

    def _found_again(self, mask: np.ndarray) -> None:
        self._task = None
        self.canvas.show_card(None)
        if has_clear_object(mask):
            self.editor.replace(mask, mask, self.editor.edges)
            self._finish()
            self._store()
        else:
            self.note.say("No clear object was found this time, so your cut-out is unchanged. Use the brushes to fix it.")
        self._show_state()

    # The project

    def commit(self) -> None:
        if self.editor is not None:
            self._stroke_ended()
            self._finish_sliders()

    def leave(self) -> None:
        self.commit()

    def _store(self) -> None:
        """Put the cut-out into the project."""
        self._document.update(edges=self.editor.edges)
        self._document.set_masks(self.editor.automatic, self.editor.painted.copy())
        if self.editor.painted.any():
            if self.note.message in {NOTHING_KEPT, NOTHING_FOUND}:
                self.note.say("")
        elif not self.note.message:
            self.note.say(NOTHING_KEPT)
        self._show_state()
        self.changed.emit()

    @property
    def has_own_changes(self) -> bool:
        """Whether there is hand work that choosing another photo would lose."""
        d = self._document
        return d is not None and d.painted is not None and d.painted.any() and (d.painted is not d.automatic) and (d.painted != d.automatic).any()

    def _show_state(self) -> None:
        editor, free = self.editor, self._task is None
        ready = editor is not None and free
        self.canvas.can_paint = ready
        self.undo_button.setEnabled(ready and editor.history.can_undo)
        self.redo_button.setEnabled(ready and editor.history.can_redo)
        if not ready and self.canvas.is_boxing:
            self.canvas.start_box(False)
            self._show_pick()
        for widget in (self.pick_button, self.again_button, self.reset_button, self.zoom_out, self.zoom_text, self.zoom_in, *self._tools):
            widget.setEnabled(ready)
        self.next_button.setEnabled(ready and bool(editor.painted.any()))
        self.save_button.setEnabled(self._document is not None)
