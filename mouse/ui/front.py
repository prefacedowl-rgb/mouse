"""Choose which side of a 3D object is its front."""

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QVBoxLayout, QWidget

from mouse.app.tasks import Task
from mouse.core.photo import Photo
from mouse.ui.widgets import Slider, text


class FrontPicker(QWidget):
    """Two sliders. `turned` brings the object seen from its new front. Drawing it takes a moment, so only the newest wish counts."""

    turned = Signal(Photo)

    def __init__(self):
        super().__init__()
        self._photo: Photo | None = None
        self._task: Task | None = None
        self.turn, self.tilt = Slider("Turn it", -180, 180, 0, "°", signed=True), Slider("Tilt it", -90, 90, 0, "°", signed=True)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(8)
        for widget in (text("Its front", 18, 700), text("Turn it so that you look at the side where the face should be.", mute=True, wrap=True), self.turn, self.tilt):
            column.addWidget(widget)
        for slider in (self.turn, self.tilt):
            slider.changed.connect(lambda _: self._work())

    def show_photo(self, photo: Photo | None) -> None:
        """Hidden unless this is a 3D object."""
        if self._task is not None:
            self._task.stop()
            self._task = None
        self._photo = photo if photo is not None and photo.solid is not None else None
        self.setVisible(self._photo is not None)
        if self._photo is not None:
            turn = round(self._photo.solid.turn)
            self.turn.set(turn - 360 if turn > 180 else turn)
            self.tilt.set(round(self._photo.solid.tilt))

    def _work(self) -> None:
        if self._photo is None or self._task is not None:
            return
        photo, wish = self._photo, (self.turn.value, self.tilt.value)
        self._task = Task(lambda task: photo.turned(*wish))
        self._task.done.connect(self._done)
        self._task.failed.connect(lambda _: setattr(self, "_task", None))
        self._task.start()

    def _done(self, photo: Photo) -> None:
        self._task, self._photo = None, photo
        self.turned.emit(photo)
        if (self.turn.value, self.tilt.value) != (photo.solid.turn, photo.solid.tilt):
            self._work()
