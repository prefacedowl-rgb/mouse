"""Go Live: the camera drives the object, and OBS or another app shows it."""

import logging
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPoint, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtMultimedia import QMediaDevices
from PySide6.QtWidgets import QWidget

from mouse.app.settings import Settings
from mouse.app.tasks import Task
from mouse.audio.recorder import Listener
from mouse.core.errors import MouseError
from mouse.core.photo import Photo, load_photo
from mouse.core.model import MODEL_TYPES
from mouse.core.project_file import SUFFIX, open_project
from mouse.cutout.edges import clean_edge_colours
from mouse.cutout.mask import adjust_edges
from mouse.cutout.service import cut_out
from mouse.film import mouth_set
from mouse.live import camera as cameras
from mouse.live.engine import QUALITIES, Engine, LiveSettings, Readings
from mouse.live.hotkeys import ACTIONS, USUAL, Hotkeys
from mouse.live.shelf import LiveObject, Shelf
from mouse.live.voice import LiveVoice, SoundEar
from mouse.render.live import LookSettings
from mouse.ui import theme
from mouse.ui.front import FrontPicker
from mouse.ui.live_guide import VIA, Guide, KeysDialog, SyncDialog
from mouse.ui.stage import Card, Screen, Stage, draw_camera_sign
from mouse.ui.widgets import Button, Choice, Choices, Note, Picker, SidePanel, Slider, Tick, Toolbar, checkerboard, draw_mat, text

log = logging.getLogger(__name__)
COLOURS = {"green": (0, 177, 64), "blue": (0, 71, 187), "magenta": (255, 0, 255)}
SLIDERS = {  # name in LookSettings: label, lowest, highest, usual; all in percent
    "size": ("Face size", 50, 160, 100), "eyes": ("Eyes", 70, 160, 100), "mouth": ("Mouth", 70, 160, 100), "nose": ("Nose strength", 10, 100, 80),
    "match": ("Colour match", 0, 100, 90), "softness": ("Edge softness", 0, 100, 50), "brightness": ("Brightness", 50, 200, 100),
    "strength": ("Movement", 0, 160, 100),
}  # fmt: skip
SUGGEST_AFTER = 5  # seconds of dropped pictures before Mouse suggests "Light"


def as_image(pixels: np.ndarray) -> QImage:
    height, width = pixels.shape[:2]
    kind = QImage.Format.Format_RGBA8888 if pixels.shape[2] == 4 else QImage.Format.Format_RGB888
    return QImage(pixels.data, width, height, pixels.strides[0], kind)


class LiveStage(Stage):
    """The object on the design's paper frame, with the camera small in a corner."""

    placed = Signal(float, float)  # where the face was dragged to, as fractions of the picture

    def __init__(self):
        super().__init__("Live picture")
        self.pixels: np.ndarray | None = None
        self.camera: np.ndarray | None = None
        self.sign = "Camera is on"
        self.is_on = False
        self._checks = checkerboard()

    def picture_box(self) -> QRectF:
        height, width = self.pixels.shape[:2] if self.pixels is not None and self.is_on else (720, 1280)
        return self.fitted(width, height)

    def paint_middle(self, painter: QPainter) -> None:
        box = self.picture_box()
        draw_mat(painter, box)
        painter.fillRect(box, self._checks)
        if self.pixels is not None:
            if self.is_on:
                painter.drawImage(box, as_image(self.pixels))
            else:  # not live yet: just the object, as large as it will be
                height, width = self.pixels.shape[:2]
                scale = 0.72 * min(box.width() / width, box.height() / height)
                still = QRectF(0, 0, width * scale, height * scale)
                still.moveCenter(box.center())
                painter.drawImage(still, as_image(self.pixels))
        if self.is_on:
            corner = QRectF(box.right() - 172, box.bottom() - 112, 160, 100)
            if self.camera is not None:
                height, width = self.camera.shape[:2]
                corner = QRectF(box.right() - 12 - 160, box.bottom() - 12 - 160 * height / width, 160, 160 * height / width)
                painter.fillRect(corner.adjusted(-3, -3, 3, 3), QColor(theme.now().mat))
                painter.drawImage(corner, as_image(self.camera))
            draw_camera_sign(painter, box, self.sign)

    def mousePressEvent(self, event) -> None:
        self.mouseMoveEvent(event)

    def mouseMoveEvent(self, event) -> None:
        box = self.picture_box()
        if self.is_on and event.buttons() & Qt.MouseButton.LeftButton and box.contains(event.position()):
            self.placed.emit((event.position().x() - box.left()) / box.width(), (event.position().y() - box.top()) / box.height())


class OutputWindow(QWidget):
    """Only the object on one colour, without a frame, for any app that can capture a window."""

    closed = Signal()

    def __init__(self):
        super().__init__(None, Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint)
        self.setWindowTitle("Mouse Output")
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.resize(960, 540)
        self.pixels: np.ndarray | None = None
        self.colour = COLOURS["green"]
        self._grip = QPoint()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.fillRect(self.rect(), QColor(*self.colour))
        if self.pixels is not None:
            image = as_image(self.pixels)
            scale = min(self.width() / image.width(), self.height() / image.height())
            place = QRectF(0, 0, image.width() * scale, image.height() * scale)
            place.moveCenter(QRectF(self.rect()).center())
            painter.drawImage(place, image)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.windowHandle():
            self.windowHandle().startSystemMove()

    def closeEvent(self, event) -> None:
        self.closed.emit()
        super().closeEvent(event)


class GoLive(Screen):
    back = Signal()
    choose_photo = Signal()
    choose_project = Signal()
    wants_mouth_set = Signal()
    _allowed = Signal(bool)
    _key = Signal(str)

    make_engine = staticmethod(Engine)
    _is_model = False  # what is being opened

    def __init__(self, settings: Settings):
        super().__init__()
        self._settings = settings
        self._saved = settings.get("live", dict, {})
        self.shelf = Shelf()
        self.engine: Engine | None = None
        self.output: OutputWindow | None = None
        self._cutting: Task | None = None
        self._stopping: Task | None = None
        self._preparing: Task | None = None  # the Mouth Set, when there is no camera
        self._loaded: tuple | None = None  # its key, colours and mask, and the 3D object if it is one
        self._newest, self._dropping = 0.0, 0
        self._warned: list[str] = []
        self._allowed.connect(self._start_allowed)
        self._key.connect(self.press_key)
        self._hotkeys: Hotkeys | None = None

        self.back_button = Button("Projects", "back", on_click=self.back.emit)
        self.guide_button = Button("Setup guide", on_click=self.show_guide)
        self.sync_button = Button("Sync test", "microphone", on_click=self.show_sync)
        self.keys_button = Button("Hotkeys", on_click=self.show_keys)
        self.stage = LiveStage()
        self.stage.placed.connect(self._place_face)
        self.stage.dropped.connect(self.use_file)
        self.build(Toolbar(self.back_button, "line", self.guide_button, self.sync_button, self.keys_button, "space"), self.stage, self._make_side())
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(8)
        self._timer.timeout.connect(self._show_newest)
        self._slow = QTimer(self)
        self._slow.setInterval(500)
        self._slow.timeout.connect(self._show_readings)
        self._devices = QMediaDevices(self)
        self._devices.videoInputsChanged.connect(self._list_devices)
        self._devices.audioInputsChanged.connect(self._list_devices)
        self.listener = Listener(self)
        self.listener.heard.connect(self._heard)
        self.listener.failed.connect(self._microphone_failed)
        self._list_devices()
        self._list_objects(self._saved.get("object"))
        self._show_state()

    def _make_side(self) -> SidePanel:
        saved, side = self._saved, SidePanel(320)
        self.note = Note()
        self.object_picker = Picker("Object", {})
        self.object_picker.activated.connect(lambda _: self._pick_object(self.object_picker.currentData()))
        self.add_button = Button("Add a photo or 3D model…", "photo", "outline", on_click=self.choose_photo.emit)
        self.project_button = Button("From a project…", "folder", "outline", on_click=self.choose_project.emit)
        self.remove_button = Button("Remove this object", "bin", "outline", on_click=self.remove_object)
        side.add(self.note)
        side.add(text("Object", 18, 700), self.object_picker, self.add_button, self.project_button, self.remove_button, spacing=8)

        self.front = FrontPicker()
        self.front.turned.connect(self._use_front)
        side.add(self.front)
        self.camera_picker, self.microphone_picker = Picker("Camera", {}), Picker("Microphone", {})
        self.camera_picker.activated.connect(lambda _: self._changed(restart=True))
        self.microphone_picker.activated.connect(lambda _: self._changed(restart=self.by_voice))
        self.mirror = Tick("Mirror")
        self.mirror.setChecked(saved.get("mirror", True) is not False)
        self.hide_camera = Tick("Hide camera preview")
        self.hide_camera.setChecked(saved.get("hide camera") is True)
        self.sources = Choices({"camera": Choice("Camera"), "voice": Choice("Only my voice")}, "What moves the face")
        self.sources.pick("voice" if saved.get("source") == "voice" else "camera")
        self.sources.picked.connect(lambda _: self._changed(restart=True))
        self._source_help = text("", 13, mute=True, wrap=True)
        self.set_button = Button("Your Mouth Set", "camera", "outline", on_click=self.wants_mouth_set.emit)
        side.add(text("What moves the face", 18, 700), self.sources, self._source_help, self.set_button, self.camera_picker, self.mirror, self.hide_camera, spacing=8)
        self._microphone_help = text("", 13, mute=True, wrap=True)
        side.add(text("Microphone", weight=600), self.microphone_picker, self._microphone_help, spacing=8)

        self.to_obs = Tick(f"OBS, through {VIA} (transparent)")
        self.to_obs.setChecked(saved.get("to obs", True) is not False)
        self.to_window = Tick("Mouse Output window")
        self.colours = Choices({name: Choice(name.capitalize(), height=40) for name in COLOURS}, "Colour of the output window")
        self.colours.pick(saved.get("colour") if saved.get("colour") in COLOURS else "green")
        self.colours.picked.connect(lambda _: self._changed())
        self.to_window.clicked.connect(self._show_output)
        side.add(text("Output", 18, 700), self.to_obs, self.to_window, self.colours, spacing=8)

        self.qualities = Choices({key: Choice(q.label) for key, q in QUALITIES.items()}, "Quality")
        self.qualities.pick(saved.get("quality") if saved.get("quality") in QUALITIES else "balanced")
        self.rates = Choices({"30": Choice("30"), "60": Choice("60")}, "Pictures a second")
        self.rates.pick("60" if saved.get("fps") == 60 else "30")
        for choices in (self.qualities, self.rates):
            choices.picked.connect(lambda _: self._changed(restart=True))
        side.add(text("Quality", 18, 700), self.qualities, text("Pictures a second", weight=600), self.rates, spacing=8)

        self.neutral_button = Button("Set my neutral position", "reset", "outline", on_click=lambda: self.press_key("recentre"))
        self.nose = Tick("Nose")
        self.nose.setChecked(saved.get("nose on", True) is not False)
        side.add(text("Face", 18, 700), text("Drag on the picture to move the face.", 13, mute=True), self.neutral_button, self.nose, spacing=8)
        self.sliders: dict[str, Slider] = {}
        for name, (label, low, high, usual) in SLIDERS.items():
            value = saved.get(name)
            made = Slider(label, low, high, value if isinstance(value, int) and low <= value <= high else usual, "%")
            made.changed.connect(lambda _: self._changed())
            self.sliders[name] = made
            side.add(made)
        for tick in (self.hide_camera, self.to_obs, self.nose):
            tick.clicked.connect(lambda _: self._changed())
        self.mirror.clicked.connect(lambda _: self._changed(restart=self.by_voice))
        side.column.addStretch()

        self.start_button = Button("Start", "play", "hero", on_click=self.toggle)
        self.start_button.setSizePolicy(self.start_button.sizePolicy().Policy.Expanding, self.start_button.sizePolicy().Policy.Fixed)
        self.numbers = text("", 13, mute=True, wrap=True)
        self.numbers.setFont(theme.numbers(13))
        side.pin(self.start_button, self.numbers, spacing=8)
        return side

    # What the user chose

    @property
    def is_live(self) -> bool:
        return self.engine is not None

    @property
    def by_voice(self) -> bool:
        return self.sources.value == "voice"

    @property
    def object(self) -> LiveObject | None:
        key = self.object_picker.currentData()
        return next((o for o in self.shelf.objects if o.key == key), None)

    def look(self) -> LookSettings:
        values = {name: slider.value / 100 for name, slider in self.sliders.items()}
        if not self.nose.isChecked():
            values["nose"] = 0.0
        return LookSettings(**values, middle=self.object.middle if self.object else None)

    def live_settings(self) -> LiveSettings:
        number = max(0, self.camera_picker.currentIndex())
        ids = [d.id().data() for d in QMediaDevices.videoInputs()]
        order = cameras.camera_order(ids)
        return LiveSettings(order[number] if number < len(order) else 0, self.qualities.value, int(self.rates.value), self.mirror.isChecked(),
                            self.look(), self.to_obs.isChecked())  # fmt: skip

    def _changed(self, restart: bool = False) -> None:
        if self.object is not None and self.sliders["size"].value / 100 != self.object.size:
            self.object.size = self.sliders["size"].value / 100
            self.shelf.save()
        self._remember()
        self._show_state()
        if self.output is not None:
            self.output.colour = COLOURS[self.colours.value]
            self.output.update()
        if self.engine is None:
            return
        if restart:
            self.stop(then=self.start)
        else:
            self.engine.settings = self.live_settings()

    def _remember(self) -> None:
        self._saved = {**self._saved, "object": self.object_picker.currentData(), "camera": self.camera_picker.currentData(),
                       "microphone": self.microphone_picker.currentData(), "source": self.sources.value, "mirror": self.mirror.isChecked(), "hide camera": self.hide_camera.isChecked(),
                       "to obs": self.to_obs.isChecked(), "colour": self.colours.value, "quality": self.qualities.value, "fps": int(self.rates.value),
                       "nose on": self.nose.isChecked(), **{name: s.value for name, s in self.sliders.items()}}  # fmt: skip
        self._settings.set("live", self._saved)

    def _list_devices(self) -> None:
        for picker, devices, name in ((self.camera_picker, QMediaDevices.videoInputs(), "camera"),
                                      (self.microphone_picker, QMediaDevices.audioInputs(), "microphone")):  # fmt: skip
            wanted = picker.currentData() or self._saved.get(name)
            picker.show_options({d.id().data().hex(): d.description() for d in devices} or {"": f"No {name} found"})
            picker.pick(wanted)

    # Objects

    def _list_objects(self, key: str | None = None) -> None:
        self.object_picker.show_options({o.key: o.name for o in self.shelf.objects} or {"": "No object yet"})
        self._pick_object(key)

    def _pick_object(self, key: str | None) -> None:
        self.object_picker.pick(key)
        chosen, self._loaded = self.object, None
        if chosen is not None:
            try:
                self._loaded = (chosen.key, *chosen.load())
                self.note.say("")
            except Exception as error:
                log.exception("live object")
                self.note.say(str(error))
            self.sliders["size"].set(round(chosen.size * 100))
        self.front.show_photo(Photo(*self._loaded[1:]) if self._loaded else None)
        if self._loaded and self.engine is not None:
            self.engine.settings = self.live_settings()
            self.engine.use_object(*self._loaded[1:])
        if self.engine is None:
            self.stage.pixels = np.ascontiguousarray(np.dstack(self._loaded[1:3])) if self._loaded else None
            self.stage.update()
        self._remember()
        self._show_state()

    def use_file(self, path: Path) -> None:
        """A photo, a 3D model, or a project whose object is used."""
        if self._cutting is not None:
            return

        def work(task: Task):
            if path.suffix.lower() == SUFFIX:
                with tempfile.TemporaryDirectory() as folder:
                    document = open_project(path, Path(folder) / "project")
                    mask, edges = document.painted, document.content.edges
                    if document.content.is_solid:
                        return self.shelf.add_solid(path.stem, document.media_path(document.content.photo), document.content.front)
                    if mask is None or not mask.any():
                        return self.shelf.add(path.stem, *cut_out(document.photo()))
                    mask = adjust_edges(mask, edges.smooth, edges.feather, edges.grow)
                    return self.shelf.add(path.stem, clean_edge_colours(document.photo().rgb, mask), mask)
            if path.suffix.lower() in MODEL_TYPES:
                load_photo(path)  # a broken one should be reported now
                return self.shelf.add_solid(path.stem, path, (0.0, 0.0))
            return self.shelf.add(path.stem, *cut_out(load_photo(path)))

        def done(made: LiveObject) -> None:
            self._cutting = None
            self._list_objects(made.key)

        def failed(message: str) -> None:
            self._cutting = None
            self._show_state()
            self.note.say(message)

        self._is_model = path.suffix.lower() in MODEL_TYPES
        self._cutting = Task(work)
        self._cutting.done.connect(done)
        self._cutting.failed.connect(failed)
        self._cutting.start()
        self._show_state()

    def remove_object(self) -> None:
        if self.object is not None and not self.is_live:
            self.shelf.remove(self.object)
            self._list_objects()

    def _use_front(self, photo: Photo) -> None:
        """Another side of the 3D object is its front now. The face goes to the middle of it."""
        thing = self.object
        thing.front, thing.middle = (photo.solid.turn, photo.solid.tilt), None
        self.shelf.save()
        self._loaded = (thing.key, photo.rgb, photo.alpha, photo.solid)
        if self.engine is not None:
            self.engine.settings = self.live_settings()
            self.engine.use_object(*self._loaded[1:])
        else:
            self.stage.pixels = np.ascontiguousarray(np.dstack(self._loaded[1:3]))
            self.stage.update()

    def _place_face(self, x: float, y: float) -> None:
        if self._loaded is None or self.engine is None:
            return
        width, height = QUALITIES[self.engine.settings.quality].picture
        mask = self._loaded[2]
        half = np.array(mask.shape[::-1]) / max(mask.shape)
        frame = np.array([width, height]) / min(width, height)
        units = (np.array([x, y]) * 2 - 1) * frame / (0.72 * min(frame / half))
        if self._loaded[3] is not None:
            self.object.middle = self._loaded[3].spot(self.engine.held, units[0], -units[1])
        else:
            self.object.middle = tuple(float(v) for v in np.clip(units / half / 2 + 0.5, 0.05, 0.95))
        self.engine.settings = self.live_settings()
        self.shelf.save()

    # Going live

    def toggle(self) -> None:
        if self.is_live:
            self.stop()
        else:
            self.start()

    def start(self) -> None:
        if self.is_live or self._loaded is None or self._stopping is not None or self._preparing is not None:
            return
        self.note.say("")
        if self.by_voice:
            self._prepare_voice()
            return
        self.start_button.setEnabled(False)
        cameras.ask_permission(self._allowed.emit)  # macOS answers on another thread

    def _start_allowed(self, granted: bool) -> None:
        if not granted:
            self._show_state()
            self.note.say(cameras.REFUSED)
            return
        if self._loaded is None or self.is_live:
            return
        self._begin()

    def _prepare_voice(self) -> None:
        if not mouth_set.is_complete():
            self._show_state()
            self.wants_mouth_set.emit()
            return
        mirror = self.mirror.isChecked()

        def work(task: Task) -> LiveVoice:
            mouths = mouth_set.load(cancel=task.cancel)
            ear = SoundEar.learn(mouths.sounds)
            if ear is None:
                raise MouseError("Your voice is too quiet in your Mouth Set. Record it again, closer to the microphone.")
            return LiveVoice(mouths, ear, mirror)

        def done(voice: LiveVoice) -> None:
            self._preparing = None
            if self._loaded is None:
                self._show_state()
                return
            self._begin(voice)
            self.listener.device_id = bytes.fromhex(self.microphone_picker.currentData() or "")
            self.listener.listen()

        def failed(message: str) -> None:
            self._preparing = None
            self._show_state()
            self.note.say(message)

        self._preparing = Task(work)
        self._preparing.done.connect(done)
        self._preparing.failed.connect(failed)
        self._preparing.start()
        self._show_state()

    def _heard(self, mono: np.ndarray, rate: int, now: float) -> None:
        if self.engine is not None:
            self.engine.hear(mono, rate, now)

    def _microphone_failed(self, message: str) -> None:
        self.stop()
        self.note.say(message)

    def _begin(self, voice: LiveVoice | None = None) -> None:
        self.engine = self.make_engine(self.live_settings(), *self._loaded[1:], **({"voice": voice} if voice else {}))
        self.engine.start()
        self.stage.sign = "Microphone is on" if voice else "Camera is on"
        self._newest, self._dropping = 0.0, 0
        self.stage.is_on, self.stage.pixels, self.stage.camera = True, None, None
        self._timer.start()
        self._slow.start()
        self._use_keys()
        self._show_state()

    def stop(self, then=None) -> None:
        """The camera goes off at once; waiting for its driver happens in the background."""
        if self.engine is None:
            return
        engine, self.engine = self.engine, None
        self.listener.stop()
        self._timer.stop()
        self._slow.stop()
        if self._hotkeys is not None:
            self._hotkeys.off()
        self.stage.is_on, self.stage.camera = False, None
        self.stage.pixels = np.ascontiguousarray(np.dstack(self._loaded[1:3])) if self._loaded else None
        self.stage.update()
        if self.output is not None:
            self.output.pixels = None
            self.output.update()

        def ended(*_) -> None:
            self._stopping = None
            self._show_state()
            if then is not None:
                then()

        self._stopping = Task(lambda task: engine.stop())
        self._stopping.done.connect(ended)
        self._stopping.failed.connect(ended)
        self._stopping.start()
        self._show_state()

    def leave(self) -> None:
        if self._preparing is not None:
            self._preparing.stop()
            self._preparing = None
        self.stop()
        if self.output is not None:
            self.output.close()

    def _show_output(self, on: bool) -> None:
        if on and self.output is None:
            self.output = OutputWindow()
            self.output.colour = COLOURS[self.colours.value]
            self.output.closed.connect(self._output_closed)
            self.output.show()
        elif not on and self.output is not None:
            self.output.close()

    def _output_closed(self) -> None:
        gone, self.output = self.output, None
        self.to_window.setChecked(False)
        if gone is not None:
            gone.deleteLater()

    def _show_newest(self) -> None:
        newest = self.engine.newest if self.engine else None
        if newest is None or newest[1] == self._newest:
            return
        pixels, self._newest = newest
        if self.output is not None:
            self.output.pixels = pixels
            self.output.update()
        if self.isVisible() and not self.window().isMinimized():
            self.stage.pixels = pixels
            self.stage.camera = None if self.hide_camera.isChecked() else self.engine.camera_picture
            self.stage.update()

    def _show_readings(self) -> None:
        if self.engine is None:
            return
        now = self.engine.readings
        self.numbers.setText(f"{now.fps:.0f} fps  ·  {now.delay * 1000:.0f} ms delay  ·  {now.dropped} dropped")
        self._dropping = self._dropping + 1 if now.share_dropped > 0.1 else 0
        self.note.say(advice(now, self._dropping * 0.5 >= SUGGEST_AFTER and self.qualities.value != "light")
                      or (f"These hotkeys belong to another program: {', '.join(self._warned)}. Choose others." if self._warned else ""))  # fmt: skip

    def _show_source(self) -> None:
        voice = self.by_voice
        for widget in (self.camera_picker, self.hide_camera):
            widget.setVisible(not voice)
        self.set_button.setVisible(voice)
        self._source_help.setText("The lips are guessed from the sound, a moment late. The camera looks much better: it sees your real lips and head." if voice
                                  else "Best: your real lips, eyes and head.")  # fmt: skip
        self._microphone_help.setText("Moves the lips. Your voice goes to OBS directly." if voice else "Only for the sync test. Your voice goes to OBS directly.")

    def _show_state(self) -> None:
        self._show_source()
        busy, live = self._cutting is not None, self.is_live
        self.start_button.setText("Stop" if live else "Start")
        self.start_button.icon_name = "stop" if live else "play"
        self.start_button.setEnabled(live or (self._loaded is not None and not busy and self._stopping is None and self._preparing is None))
        self.start_button.update()
        self.sync_button.setEnabled(live)
        self.neutral_button.setEnabled(live)
        self.object_picker.setEnabled(bool(self.shelf.objects))
        self.remove_button.setEnabled(self.object is not None and not live)
        self.add_button.setEnabled(not busy)
        self.project_button.setEnabled(not busy)
        if not live:
            self.numbers.setText("Getting your Mouth Set ready…" if self._preparing is not None else
                                 f"Mouse uses your {'microphone' if self.by_voice else 'camera'} only while it is live. Nothing is saved.")  # fmt: skip
        if busy:
            self.stage.show_card(Card("Opening the 3D model…", "A big one can take a few seconds.", busy=True) if self._is_model else
                                 Card("Cutting out the object…", "This takes up to a minute, only the first time.", busy=True))
        elif self.object is None and self.stage.card is None:
            self.stage.show_card(Card("Which object should talk?", "Choose a photo or a 3D model of it, or take it from a project.",
                                      Button("Choose a photo…", "photo", "hero", on_click=self.choose_photo.emit)))  # fmt: skip
        elif self.object is not None:
            self.stage.show_card(None)

    # Keys, guide and sync test

    def press_key(self, action: str) -> None:
        if self.engine is None:
            return
        if action == "hide":
            self.engine.hidden = not self.engine.hidden
        elif action == "freeze":
            self.engine.frozen = not self.engine.frozen
        elif action == "recentre":
            self.engine.recentre()
        elif action == "switch" and len(self.shelf.objects) > 1:
            index = [o.key for o in self.shelf.objects].index(self.object.key)
            self._pick_object(self.shelf.objects[(index + 1) % len(self.shelf.objects)].key)

    def _use_keys(self) -> None:
        self._warned = []
        if self._saved.get("keys on") is not True:
            return
        if self._hotkeys is None:
            self._hotkeys = Hotkeys(self._key.emit)
        saved = self._saved.get("keys")
        keys = {a: saved.get(a, "") for a in ACTIONS} if isinstance(saved, dict) else USUAL
        self._warned = [ACTIONS[action] for action in self._hotkeys.use({a: k for a, k in keys.items() if isinstance(k, str)})]

    def show_keys(self) -> None:
        keys = self._saved.get("keys")
        window = KeysDialog(self, self._saved.get("keys on") is True, keys if isinstance(keys, dict) else USUAL)
        if window.exec():
            self._saved |= {"keys on": window.use.isChecked(), "keys": window.keys}
            self._remember()
            if self._hotkeys is not None:
                self._hotkeys.off()
            if self.is_live:
                self._use_keys()
        window.deleteLater()

    def show_guide(self) -> None:
        window = Guide(self, "obs" if self.to_obs.isChecked() else "window")
        window.exec()
        window.deleteLater()

    def show_sync(self) -> None:
        if self.engine is None:
            return
        window = SyncDialog(self, self.engine, bytes.fromhex(self.microphone_picker.currentData() or ""))
        window.exec()
        window.deleteLater()


def advice(now: Readings, too_slow: bool) -> str:
    """What to do about a picture that isn't good, most important first."""
    if now.problem:
        return now.problem
    if now.fps == 0:
        return ""
    if not now.has_face:
        return ("It’s too dark to see your face. Put a light in front of you." if now.light < 45
                else "I can’t see your face. Look at the camera. Glasses with strong reflections, a hand or a mask can hide it.")  # fmt: skip
    if now.light < 45:
        return "It’s dark, so the face looks grainy. Put a light in front of you."
    if now.face_size < 130:
        return "Move closer to the camera for a sharper face."
    if too_slow:
        return "This computer can’t keep up. Choose the quality “Light”, or 30 pictures a second."
    return ""
