"""Choosing a camera and a microphone, for every screen that records."""

from PySide6.QtCore import Signal
from PySide6.QtMultimedia import QMediaDevices
from PySide6.QtWidgets import QVBoxLayout, QWidget

from mouse.film.recorder import VideoRecorder
from mouse.live.camera import camera_order
from mouse.ui.widgets import Picker, Wave, text


class DevicePickers(QWidget):
    """Two lists, and a line that moves with the sound."""

    changed = Signal()

    def __init__(self):
        super().__init__()
        self.camera, self.microphone, self.wave = Picker("Camera", {}), Picker("Microphone", {}), Wave()
        self.wave.live = True
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(6)
        self._pickers = text("Camera", weight=600), self.camera, text("Microphone", weight=600), self.microphone
        for widget in (*self._pickers, self.wave):
            column.addWidget(widget)
        for picker in (self.camera, self.microphone):
            picker.activated.connect(lambda _: self.changed.emit())

    def allow_change(self, on: bool) -> None:
        for widget in self._pickers:
            widget.setVisible(on)

    def refresh(self) -> None:
        for picker, devices, name in ((self.camera, QMediaDevices.videoInputs(), "camera"), (self.microphone, QMediaDevices.audioInputs(), "microphone")):
            wanted = picker.currentData()
            picker.show_options({d.id().data().hex(): d.description() for d in devices} or {"": f"No {name} found"})
            picker.pick(wanted)

    def open(self, recorder: VideoRecorder) -> None:
        """Turn the chosen ones on."""
        self.refresh()
        number, order = max(0, self.camera.currentIndex()), camera_order([d.id().data() for d in QMediaDevices.videoInputs()])
        recorder.open(order[number] if number < len(order) else 0, bytes.fromhex(self.microphone.currentData() or ""))
