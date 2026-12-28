"""Plays a recording of any length from any moment, a little at a time, and says exactly what is being heard."""

import math
from pathlib import Path

import numpy as np
import soundfile
from PySide6.QtCore import QObject, Qt, QTimer
from PySide6.QtMultimedia import QAudioSink, QMediaDevices, QtAudio

from mouse.ui.excerpt_sound import ExcerptSound, _as, _format, output_format

AHEAD = 0.4  # seconds of sound kept ready
FEED_MS = 40


class VoiceSound(ExcerptSound):
    """`position` is the moment of the recording being heard now."""

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._file: soundfile.SoundFile | None = None
        self._feeder = QTimer(self)
        self._feeder.setTimerType(Qt.TimerType.PreciseTimer)
        self._feeder.setInterval(FEED_MS)
        self._feeder.timeout.connect(self._feed)
        self._from, self._first, self._last, self._loops = 0.0, 0.0, 0.0, False

    def play(self, path: Path, at: float, first: float, last: float, loop: bool) -> None:
        """Play from `at` up to `last`. With `loop`, carry on from `first`, again and again."""
        self.stop()
        self._file = soundfile.SoundFile(path)
        rate = self._file.samplerate
        last = min(last, self._file.frames / rate)
        self._from, self._first, self._last, self._loops = min(at, last), first, last, loop
        self._next, self._end = round(self._from * rate), round(last * rate)
        self._has_sent_all = False
        self.length = math.inf if loop else last - self._from
        self._heard = self._since = 0.0
        self._watch.start()
        device = QMediaDevices.defaultAudioOutput()
        if device.isNull():
            return
        channels = output_format()[1]
        sound = _format(rate, channels, device.preferredFormat().sampleFormat())
        if not device.isFormatSupported(sound):
            return  # these speakers were connected later and work differently: time runs without sound
        self._channels, self._kind, self._waiting = channels, sound.sampleFormat(), b""
        self._sink = QAudioSink(device, sound, self)
        self._sink.setBufferFrameCount(round(rate * AHEAD))
        self._pipe = self._sink.start()
        if self._pipe is None or self._sink.error() != QtAudio.Error.NoError:
            self._drop()
            return
        self._feed()
        self._feeder.start()

    @property
    def position(self) -> float:
        now = self._from + self.seconds
        if self._loops and now >= self._last:
            return self._first + (now - self._last) % max(0.01, self._last - self._first)
        return min(now, self._last)

    @property
    def is_over(self) -> bool:
        return self.seconds >= self.length

    def _feed(self) -> None:
        if self._sink is None:
            return
        while (room := self._sink.bytesFree()) > 0:
            if not self._waiting:
                self._waiting = self._read()
                if not self._waiting:
                    self._has_sent_all = True
                    self._feeder.stop()
                    return
            sent = self._pipe.write(self._waiting[:room])
            if sent <= 0:
                return
            self._waiting = self._waiting[sent:]

    def _read(self) -> bytes:
        if self._next >= self._end:
            if not self._loops:
                return b""
            self._next = round(self._first * self._file.samplerate)
        self._file.seek(self._next)
        samples = self._file.read(min(self._file.samplerate // 10, self._end - self._next), dtype="int16", always_2d=True)
        if not len(samples):
            return b""
        self._next += len(samples)
        if samples.shape[1] != self._channels:
            samples = samples[:, np.arange(self._channels) % samples.shape[1]]
        return _as(samples, self._kind).tobytes()

    def _drop(self) -> None:
        self._feeder.stop()
        if self._sink is not None:
            sink, self._sink, self._pipe = self._sink, None, None
            sink.stop()
            sink.deleteLater()

    def stop(self) -> None:
        super().stop()
        if self._file is not None:
            self._file.close()
            self._file = None
