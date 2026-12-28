"""Plays a short piece of sound and says exactly how far it is, so that the lips can follow it."""

import numpy as np
from PySide6.QtCore import QBuffer, QByteArray, QElapsedTimer, QIODevice, QObject
from PySide6.QtMultimedia import QAudioFormat, QAudioSink, QMediaDevices, QtAudio

_KINDS = QAudioFormat.SampleFormat


def output_format() -> tuple[int, int]:
    """Sample rate and channels that this computer's speakers take."""
    device = QMediaDevices.defaultAudioOutput()
    if device.isNull() or device.isFormatSupported(_format(48000, 2, _KINDS.Int16)):
        return 48000, 2
    best = device.preferredFormat()
    return best.sampleRate(), best.channelCount()


def _format(rate: int, channels: int, kind: QAudioFormat.SampleFormat) -> QAudioFormat:
    result = QAudioFormat()
    result.setSampleRate(rate)
    result.setChannelCount(channels)
    result.setSampleFormat(kind)
    return result


class ExcerptSound(QObject):
    """If there are no speakers, time still runs, without sound."""

    _has_sent_all = True

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._sink: QAudioSink | None = None
        self._watch = QElapsedTimer()
        self.length = 0.0

    def start(self, samples: np.ndarray, rate: int) -> None:
        self.stop()
        self.length = len(samples) / rate
        self._watch.start()
        self._heard = self._since = 0.0
        device = QMediaDevices.defaultAudioOutput()
        if device.isNull():
            return
        sound = _format(rate, samples.shape[1], _KINDS.Int16)
        if not device.isFormatSupported(sound):
            sound = _format(rate, samples.shape[1], device.preferredFormat().sampleFormat())
        self._data = QByteArray(_as(samples, sound.sampleFormat()).tobytes())
        self._buffer = QBuffer(self._data, self)
        self._buffer.open(QIODevice.OpenModeFlag.ReadOnly)
        self._sink = QAudioSink(device, sound, self)
        self._sink.setBufferFrameCount(rate // 20)  # small, so that the sound starts at once
        self._sink.start(self._buffer)
        if self._sink.error() != QtAudio.Error.NoError:
            self._drop()

    @property
    def is_silent(self) -> bool:
        """Whether nothing can be heard because the speakers can't be used."""
        return self._sink is None

    @property
    def seconds(self) -> float:
        """The moment being heard now. The sound decides, and the clock only fills in between its steps."""
        now = self._watch.nsecsElapsed() / 1e9
        if self._sink is None:
            return min(now, self.length)
        if self._sink.error() not in (QtAudio.Error.NoError, QtAudio.Error.UnderrunError):
            self._drop()
            return min(now, self.length)
        heard = self._sink.processedUSecs() / 1e6
        if heard != self._heard:
            self._heard, self._since = heard, now
        ended = self._has_sent_all and self._sink.state() in (QtAudio.State.IdleState, QtAudio.State.StoppedState)
        if self._heard == 0 and not ended:
            return 0.0
        return min(self._heard + min(now - self._since, 10.0 if ended else 0.05), self.length)

    def stop(self) -> None:
        self._drop()
        self.length = 0.0

    def _drop(self) -> None:
        if self._sink is not None:
            sink, self._sink = self._sink, None
            sink.stop()
            sink.deleteLater()
            self._buffer.deleteLater()


def _as(samples: np.ndarray, kind: QAudioFormat.SampleFormat) -> np.ndarray:
    if kind == _KINDS.Float:
        return (samples / 32768).astype("f4")
    if kind == _KINDS.Int32:
        return samples.astype("i4") << 16
    if kind == _KINDS.UInt8:
        return (samples // 256 + 128).astype("u1")
    return samples
