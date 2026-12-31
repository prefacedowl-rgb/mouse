"""Add a photo of the object, or a 3D model of it."""

from pathlib import Path

from PySide6.QtCore import Signal

from mouse.core.document import Document
from mouse.core.photo import Photo
from mouse.ui.front import FrontPicker
from mouse.ui.stage import Card, Screen, Stage
from mouse.ui.widgets import Button, Note, SidePanel, Toolbar, text

SMALL = "This photo is small (under 500 pixels on its shorter side), so your video may look soft. A bigger photo will look better."


class AddPhoto(Screen):
    back = Signal()
    choose = Signal()
    chosen = Signal(Path)
    turned = Signal(Photo)  # another side of a 3D object is its front now
    next = Signal()
    save = Signal()
    _takes_models = True

    def __init__(self):
        super().__init__()
        self.next_button = Button("Next: add a voice", "next", "primary", icon_after=True, on_click=self.next.emit)
        self.save_button = Button("Save", "save", on_click=self.save.emit)
        toolbar = Toolbar(Button("Projects", "back", on_click=self.back.emit), "line", self.save_button, "space", self.next_button)
        self.stage = Stage("Photo")
        self.stage.dropped.connect(self.chosen)
        self._heading, self._about = text("", 18, 700, wrap=True), text("", mute=True, wrap=True)
        self.note = Note()
        self.change_button = Button("Choose another photo", "photo", "outline", on_click=self.choose.emit)
        self.front = FrontPicker()
        self.front.turned.connect(self._turned)
        side = SidePanel()
        side.add(self._heading, self._about, spacing=6)
        side.add(self.front)
        side.add(self.note, self.change_button)
        side.column.addStretch()
        self.build(toolbar, self.stage, side)

    def _turned(self, photo: Photo) -> None:
        self.stage.show_photo(photo.rgb)
        self.turned.emit(photo)

    def show_document(self, document: Document) -> None:
        self._takes_models = document.content.style == "real"
        self.next_button.setText("Next: your face and voice" if document.content.style == "real" else "Next: add a voice")
        self.next_button.setAccessibleName(self.next_button.text())
        self.next_button.updateGeometry()
        self.show_photo(document.photo() if document.content.photo else None, document.content.photo.name if document.content.photo else "")

    def show_photo(self, photo: Photo | None, name: str) -> None:
        self.stage.show_photo(photo.rgb if photo else None)
        self.front.show_photo(photo)
        self.next_button.setEnabled(photo is not None)
        self.save_button.setEnabled(photo is not None)
        self.change_button.setVisible(photo is not None)
        self.change_button.setEnabled(True)
        self.change_button.setText("Choose another object" if photo is not None and photo.solid is not None else "Choose another photo")
        self.change_button.setAccessibleName(self.change_button.text())
        self.change_button.updateGeometry()
        if photo is None:
            self._heading.setText("Choose an object")
            self._about.setText("One thing that stands out from its background works best: a mug, a shoe, a cactus.")
            self.note.say("")
            self.stage.show_card(Card("Drop a photo here", "JPG, PNG or WebP, or a 3D model as GLB" if self._takes_models else "JPG, PNG or WebP", Button("Choose a photo", "photo", "hero", on_click=self.choose.emit)))
            return
        height, width = photo.rgb.shape[:2]
        self._heading.setText(name)
        self._about.setText(f"{width} × {height} pixels" if photo.solid is None else "A 3D object. It can turn to the side as far as you do.")
        self.note.say(SMALL if photo.is_small and photo.solid is None else "")
        self.stage.show_card(None)

    def show_opening(self, name: str) -> None:
        self.stage.show_card(Card(f"Opening “{name}”…", "A big photo can take a second.", busy=True))
        for button in (self.next_button, self.save_button, self.change_button):
            button.setEnabled(False)

    def show_problem(self, message: str) -> None:
        self.note.say(message)
