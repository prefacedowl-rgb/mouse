"""Records the microphone into a WAV file, a little at a time."""

import sys
import time
import wave
from pathlib import Path

import numpy as np
from PySide6.QtCore import QCoreApplication, QMicrophonePermission, QObject, Qt, Signal
from PySide6.QtMultimedia import QAudioFormat, QAudioSource, QMediaDevices, QtAudio

RATE = 48000
REFUSED = (
    "Mouse isn’t allowed to use the microphone. Open System Settings › Privacy & Security › Microphone, switch Mouse on, then try again."
    if sys.platform == "darwin"
    else "Mouse isn’t allowed to use the microphone. Open Settings › Privacy & security › Microphone, let desktop apps use it, then try again."
)


class Recorder(QObject):
    level = Signal(float)  # 0 to 1, for drawing
    started = Signal()
    failed = Signal(str)

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._source: QAudioSource | None = None
        self._file: wave.Wave_write | None = None
        self.seconds = 0.0
        self.device_id = b""  # empty: the computer's usual microphone

    @property
    def is_recording(self) -> bool:
        return self._file is not None

    def start(self, target: Path) -> None:
        """Ask for permission if needed, then record into `target`."""
        application = QCoreApplication.instance()
        # Run from source, there is no app for macOS to give permission to: it asks for the terminal instead.
        if not getattr(sys, "frozen", False):
            self._open(target)
            return
        permission = QMicrophonePermission()
        status = application.checkPermission(permission)
        if status == Qt.PermissionStatus.Undetermined:
            application.requestPermission(permission, self, lambda answer: self._answered(answer.status(), target))
        else:
            self._answered(status, target)

    def _answered(self, status: Qt.PermissionStatus, target: Path) -> None:
        if status == Qt.PermissionStatus.Granted:
            self._open(target)
        else:
            self.failed.emit(REFUSED)

    def _open(self, target: Path) -> None:
        device = next((d for d in QMediaDevices.audioInputs() if d.id().data() == self.device_id), QMediaDevices.defaultAudioInput())
        if device.isNull():
            self.failed.emit("No microphone was found. Plug one in, or choose a recording instead.")
            return
        wanted = QAudioFormat()
        wanted.setSampleRate(RATE)
        wanted.setChannelCount(1)
        wanted.setSampleFormat(QAudioFormat.SampleFormat.Int16)
        if not device.isFormatSupported(wanted):
            wanted = device.preferredFormat()
        self.begin(target, wanted)
        self._source = QAudioSource(device, wanted, self)
        self._source.stateChanged.connect(self._state_changed)
        self._stream = self._source.start()
        if self._source.error() != QtAudio.Error.NoError or self._stream is None:
            self._give_up("The microphone could not be started. Close other apps that use it, then try again.")
            return
        self._stream.readyRead.connect(lambda: self.receive(self._stream.readAll().data()))
        self.started.emit()

    def begin(self, target: Path, sound: QAudioFormat) -> None:
        self._target, self._format, self.seconds, self._left = target, sound, 0.0, b""
        self._file = wave.open(str(target), "wb")
        self._file.setnchannels(1)
        self._file.setsampwidth(2)
        self._file.setframerate(sound.sampleRate())

    def receive(self, data: bytes) -> None:
        mono = self._samples(data) if self._file is not None and data else ()
        if len(mono) == 0:
            return
        try:
            self._file.writeframes((mono * 32767).astype("<i2").tobytes())
        except OSError:
            self._give_up("The recording could not be saved. Free some disk space, then try again.")
            return
        self.seconds += len(mono) / self._format.sampleRate()
        self.level.emit(float(min(1.0, np.abs(mono).max() * 1.4)))

    def _samples(self, data: bytes) -> np.ndarray:
        size = self._format.bytesPerFrame()
        data = self._left + data
        whole = len(data) // size * size
        data, self._left = data[:whole], data[whole:]
        return _to_mono(data, self._format)

    def stop(self) -> Path | None:
        """Finish and return the file, or None if nothing was recorded."""
        if self._file is None:
            return None
        if self._source is not None:
            source, self._source = self._source, None
            source.stop()
            source.deleteLater()
        self._file.close()
        self._file = None
        if self.seconds == 0:
            self._target.unlink(missing_ok=True)
            return None
        return self._target

    def discard(self) -> None:
        path = self.stop()
        if path is not None:
            path.unlink(missing_ok=True)

    def _state_changed(self, state: QtAudio.State) -> None:
        if self._source is not None and state == QtAudio.State.StoppedState and self._source.error() != QtAudio.Error.NoError:
            self._give_up("The microphone stopped. Check that it is still plugged in, then try again.")

    def _give_up(self, message: str) -> None:
        self.discard()
        self.failed.emit(message)


class Listener(Recorder):
    """Hands over the sound at once and never saves it. `heard` gives samples from -1 to 1, their rate, and when they came."""

    heard = Signal(object, int, float)

    def begin(self, target, sound: QAudioFormat) -> None:
        self._format, self.seconds, self._left, self._on = sound, 0.0, b"", True

    _on = False

    @property
    def is_recording(self) -> bool:
        return self._on

    def listen(self) -> None:
        self.start(None)

    def receive(self, data: bytes) -> None:
        now = time.monotonic()
        mono = self._samples(data) if self._on and data else ()
        if len(mono):
            self.seconds += len(mono) / self._format.sampleRate()
            self.level.emit(float(min(1.0, np.abs(mono).max() * 1.4)))
            self.heard.emit(mono, self._format.sampleRate(), now)

    def stop(self) -> None:
        self._on = False
        if self._source is not None:
            source, self._source = self._source, None
            source.stop()
            source.deleteLater()

    discard = stop


def _to_mono(data: bytes, sound: QAudioFormat) -> np.ndarray:
    kinds = QAudioFormat.SampleFormat
    kind, middle, full = {
        kinds.UInt8: ("u1", 128, 128),
        kinds.Int16: ("i2", 0, 32768),
        kinds.Int32: ("i4", 0, 2147483648),
        kinds.Float: ("f4", 0, 1),
    }[sound.sampleFormat()]
    samples = (np.frombuffer(data, kind).astype(np.float32) - middle) / full
    return np.clip(samples.reshape(-1, sound.channelCount()).mean(axis=1), -1, 1)
