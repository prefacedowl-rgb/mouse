"""Step 2's test window: your real eyes, nose and mouth on an object, live.

    .venv/bin/python tools/real_face.py                      the box
    .venv/bin/python tools/real_face.py --photo potato.jpg   any object

The camera starts only when you press "Start camera". Nothing is saved except the pictures you ask for.
"""

import argparse
import hashlib
import sys
import threading
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PySide6.QtCore import Qt, QTimer  # noqa: E402
from PySide6.QtGui import QColor, QImage, QPainter  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication, QCheckBox, QComboBox, QFormLayout, QHBoxLayout, QLabel, QMessageBox, QPushButton, QSlider, QVBoxLayout, QWidget,
)  # fmt: skip

from mouse.core.errors import MouseError  # noqa: E402
from mouse.core.paths import cache_folder  # noqa: E402
from mouse.core.photo import load_photo  # noqa: E402
from mouse.render.live import LiveRenderer, LookSettings  # noqa: E402
from mouse.tracking.face import Face, FaceTracker  # noqa: E402
from mouse.tracking.steady import HeadMovement  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class Camera:
    """Reads and tracks in the background. Only the newest picture is kept, so nothing can queue up."""

    def __init__(self, number: int, source=None):
        self._source = source or cv2.VideoCapture(number)
        if not self._source.isOpened():
            raise MouseError("The camera could not be used. Allow it in System Settings, Privacy & Security, Camera, then start again.")
        if source is None:
            for setting, value in ((cv2.CAP_PROP_FRAME_WIDTH, 1280), (cv2.CAP_PROP_FRAME_HEIGHT, 720), (cv2.CAP_PROP_FPS, 30)):
                self._source.set(setting, value)
        self.mirror, self.failed, self.tracking = True, False, 0.0
        self._newest: tuple[np.ndarray, Face | None, float] | None = None
        self._lock, self._stop = threading.Lock(), threading.Event()
        self._tracker = FaceTracker()
        self._thread = threading.Thread(target=self._work, daemon=True)
        self._thread.start()

    def _work(self) -> None:
        misses = 0
        while not self._stop.is_set():
            good, picture = self._source.read()
            seconds = time.monotonic()
            if not good:
                misses += 1
                self.failed = misses > 50
                time.sleep(0.02)
                continue
            misses, self.failed = 0, False
            picture = cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)
            if self.mirror:
                picture = cv2.flip(picture, 1)
            face = self._tracker.track(picture, seconds)
            self.tracking = time.monotonic() - seconds
            with self._lock:
                self._newest = picture, face, seconds

    def take(self) -> tuple[np.ndarray, Face | None, float] | None:
        with self._lock:
            newest, self._newest = self._newest, None
        return newest

    def close(self) -> None:
        self._stop.set()
        self._thread.join(3)
        if not self._thread.is_alive():
            self._source.release()


class Preview(QWidget):
    def __init__(self, owner: "RealFace"):
        super().__init__()
        self.owner, self.pixels, self.back = owner, None, "Checks"
        self.setMinimumSize(640, 480)

    def show_pixels(self, pixels: np.ndarray) -> None:
        self.pixels = np.ascontiguousarray(pixels)
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        if self.back == "Checks":
            for y in range(0, self.height(), 16):
                for x in range(0, self.width(), 16):
                    painter.fillRect(x, y, 16, 16, QColor("#ffffff" if (x + y) // 16 % 2 else "#dcdcdc"))
        else:
            painter.fillRect(self.rect(), QColor({"Green": "#00c000", "Dark": "#202225"}[self.back]))
        if self.pixels is not None:
            high, wide = self.pixels.shape[:2]
            image = QImage(self.pixels.data, wide, high, wide * 4, QImage.Format.Format_RGBA8888_Premultiplied)
            scale = min(self.width() / wide, self.height() / high)
            painter.translate((self.width() - wide * scale) / 2, (self.height() - high * scale) / 2)
            painter.scale(scale, scale)
            painter.drawImage(0, 0, image)

    def mouseMoveEvent(self, event) -> None:
        self.owner.move_face(event.position().x(), event.position().y())

    mousePressEvent = mouseMoveEvent


class RealFace(QWidget):
    def __init__(self, renderer: LiveRenderer, number: int):
        super().__init__()
        self.setWindowTitle("Mouse: real face test")
        self.renderer, self.number, self.camera = renderer, number, None
        self.settings, self.head = LookSettings(), HeadMovement()
        self.preview, self.light = Preview(self), QLabel()
        self.button = QPushButton("Start camera")
        self.button.clicked.connect(self.toggle)
        neutral = QPushButton("Set my neutral position")
        neutral.clicked.connect(self.head.set_neutral)
        save = QPushButton("Save a picture")
        save.clicked.connect(self.save)
        self.nose, mirror = QCheckBox("Nose"), QCheckBox("Mirror")
        self.nose.setChecked(True)
        mirror.setChecked(True)
        self.mirror = mirror
        back = QComboBox()
        back.addItems(["Checks", "Green", "Dark"])
        back.currentTextChanged.connect(self._set_back)
        self.numbers, self.message = QLabel(), QLabel()
        self.numbers.setWordWrap(True)
        self.message.setWordWrap(True)
        form = QFormLayout()
        self.sliders = {}
        for name, label, low, high in (("size", "Face size", 0.5, 1.6), ("eyes", "Eyes", 0.7, 1.6), ("mouth", "Mouth", 0.7, 1.6),
                                       ("nose", "Nose strength", 0, 1), ("softness", "Edge softness", 0, 1), ("match", "Colour match", 0, 1),
                                       ("calm", "Noise reduction", 0, 1), ("strength", "Movement", 0, 1.6)):  # fmt: skip
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, 100)
            slider.setValue(round((getattr(self.settings, name) - low) / (high - low) * 100))
            self.sliders[name] = slider, low, high
            form.addRow(label, slider)
        side = QVBoxLayout()
        for widget in (self.light, self.button, neutral, self.nose, mirror, back):
            side.addWidget(widget)
        side.addLayout(form)
        for widget in (QLabel("Drag on the object to move the face."), save, self.message, self.numbers):
            side.addWidget(widget)
        side.addStretch()
        box = QWidget()
        box.setLayout(side)
        box.setFixedWidth(300)
        row = QHBoxLayout(self)
        row.addWidget(self.preview, 1)
        row.addWidget(box)
        self.resize(1180, 680)
        self._last: tuple | None = None
        self._times: deque[float] = deque(maxlen=60)
        self._delays: deque[float] = deque(maxlen=60)
        self._seen = -1.0
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self.step)
        self.timer.start(5)
        self._say_state()
        self.preview.show_pixels(renderer.draw(self.head.at(time.monotonic()), self.settings))

    def _say_state(self) -> None:
        on = self.camera is not None
        self.light.setText("● CAMERA ON" if on else "Camera off")
        self.light.setStyleSheet("font-weight: bold; color: %s" % ("#d02020" if on else "#777"))
        self.button.setText("Stop camera" if on else "Start camera")

    def _set_back(self, name: str) -> None:
        self.preview.back = name
        self.preview.update()

    def toggle(self) -> None:
        if self.camera is not None:
            self.camera.close()
            self.camera = None
        else:
            try:
                self.camera = Camera(self.number)
            except MouseError as error:
                QMessageBox.warning(self, "Camera", str(error))
        self._say_state()

    def step(self) -> None:
        now = time.monotonic()
        newest = self.camera.take() if self.camera else None
        if newest is None and (self.camera is None or now - (self._times[-1] if self._times else 0) < 0.05):
            if now - self._seen > 3 or self._seen < 0:
                return
        for name, (slider, low, high) in self.sliders.items():
            setattr(self.settings, name, low + (high - low) * slider.value() / 100)
        if not self.nose.isChecked():
            self.settings.nose = 0
        if newest is not None:
            self.camera.mirror = self.mirror.isChecked()
            picture, face, taken = newest
            self.head.update(face, picture.shape[0], taken)
            if face is not None:
                self._seen, self._last = now, newest
                self.renderer.show_face(picture, face, self.settings)
        lost = now - self._seen
        self.renderer.fade_face(1 - (lost - 0.35) / 0.5 if self._seen >= 0 else 0)
        self.preview.show_pixels(self.renderer.draw(self.head.at(now, self.settings.strength), self.settings))
        self.message.setText(self._advice(lost))
        if newest is not None:
            self._delays.append(time.monotonic() - newest[2])
            self._times.append(now)
            if len(self._times) > 5:
                rate = (len(self._times) - 1) / (self._times[-1] - self._times[0])
                self.numbers.setText(f"{rate:.0f} pictures a second\n{np.median(self._delays) * 1000:.0f} ms from getting a camera picture to a finished one"
                                     f"\nCamera: {newest[0].shape[1]} x {newest[0].shape[0]}")  # fmt: skip

    def _advice(self, lost: float) -> str:
        if self.camera is None:
            return ""
        if self.camera.failed:
            return "The camera stopped sending pictures."
        if self._seen < 0 or lost > 1:
            return "I can’t see your face. Look at the camera, and put a light in front of you."
        if self._last[1].scale * 14 < 150:
            return "Move closer to the camera for a sharper face."
        if self._last[0][::8, ::8].mean() < 45:
            return "It’s dark, so the face will look grainy. Add a light in front of you."
        return ""

    def move_face(self, x: float, y: float) -> None:
        """Works while the object is held straight; close enough for this test when it isn't."""
        r, p = self.renderer, self.preview
        scale = min(p.width() / r.width, p.height() / r.height)
        frame = np.array([r.width, r.height]) / min(r.width, r.height)
        spot = np.array([x - p.width() / 2, y - p.height() / 2]) / scale / (min(r.width, r.height) / 2)
        spot = spot / (0.72 * min(frame / r.half)) / r.half
        self.settings.middle = tuple(float(v) for v in np.clip(spot / 2 + 0.5, 0.05, 0.95))

    def save(self) -> None:
        folder = ROOT / "out" / "real-face"
        folder.mkdir(parents=True, exist_ok=True)
        name = folder / time.strftime("face-%H%M%S.png")
        pixels = self.preview.pixels
        image = QImage(pixels.data, pixels.shape[1], pixels.shape[0], pixels.shape[1] * 4, QImage.Format.Format_RGBA8888_Premultiplied)
        image.save(str(name))
        self.button.setToolTip(str(name))
        QMessageBox.information(self, "Saved", f"Saved to {name}")

    def closeEvent(self, event) -> None:
        self.timer.stop()
        if self.camera:
            self.camera.close()


def cut(photo: Path) -> tuple[np.ndarray, np.ndarray]:
    """Cutting out takes a while, so the result is kept."""
    from mouse.cli import cut_out

    saved = cache_folder("cutout") / f"live-{hashlib.sha256(photo.read_bytes()).hexdigest()[:24]}.npz"
    if saved.is_file():
        with np.load(saved) as data:
            return data["rgb"], data["mask"]
    print("Cutting out the object. This takes up to a minute, only the first time…", flush=True)
    rgb, mask = cut_out(load_photo(photo))
    np.savez(saved, rgb=rgb, mask=mask)
    return rgb, mask


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--photo", type=Path, default=ROOT / "samples" / "box.jpg")
    parser.add_argument("--camera", type=int, default=0, help="0 is the first camera, 1 the next one")
    options = parser.parse_args()
    try:
        rgb, mask = cut(options.photo)
    except (MouseError, OSError) as error:
        print(error, file=sys.stderr)
        return 1
    app = QApplication(sys.argv[:1])
    window = RealFace(LiveRenderer(rgb, mask), options.camera)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
