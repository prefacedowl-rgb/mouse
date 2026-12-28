"""The design's bottom bar: a big play button, the sound bars and a clock."""

from pathlib import Path

import numpy as np
from PySide6.QtCore import QUrl, Signal
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout

from mouse.ui import theme
from mouse.ui.widgets import Bar, Button, Wave, text


def clock(seconds: float, tenths: bool = True) -> str:
    whole = int(seconds * 10) / 10
    hours, rest = divmod(whole, 3600)
    minutes, rest = divmod(rest, 60)
    tail = f"{rest:04.1f}" if tenths else f"{int(rest):02d}"
    return f"{int(hours)}:{int(minutes):02d}:{tail}" if hours else f"{int(minutes)}:{tail}"


class SoundBar(Bar):
    """What all bottom bars share."""

    def __init__(self, play: str, stop: str):
        super().__init__("top")
        self.setFixedHeight(100)
        self._labels = play, stop
        self.button = Button(play, "play", "hero")
        self.wave = Wave()
        self._name, self._clock = text("", 13, mute=True), text("", 13, mute=True)
        self._clock.setFont(theme.numbers(13))
        under = QHBoxLayout()
        under.addWidget(self._name)
        under.addStretch()
        under.addWidget(self._clock)
        side = QVBoxLayout()
        side.setSpacing(4)
        side.addStretch()
        side.addWidget(self.wave)
        side.addLayout(under)
        side.addStretch()
        row = QHBoxLayout(self)
        row.setContentsMargins(20, 0, 20, 0)
        row.setSpacing(20)
        row.addWidget(self.button)
        row.addLayout(side, 1)

    def say(self, name: str, time: str) -> None:
        self._name.setText(name)
        self._clock.setText(time)

    def show_time(self, time: str) -> None:
        self._clock.setText(time)

    def show_playing(self, playing: bool) -> None:
        self.button.icon_name = "stop" if playing else "play"
        self.button.setText(self._labels[playing])
        self.button.setAccessibleName(self.button.text())
        self.button.update()


class PlayerBar(SoundBar):
    """Plays a whole recording."""

    failed = Signal(str)

    def __init__(self):
        super().__init__("Play the voice", "Stop the voice")
        self.button.clicked.connect(self.toggle)
        self.wave.moved.connect(self._seek)
        self._seconds = 0.0
        self._player: QMediaPlayer | None = None

    def load(self, source: Path, name: str, seconds: float, bars: np.ndarray) -> None:
        self.unload()
        self._seconds = seconds
        self._name.setText(name)
        self.wave.show_bars(bars)
        self._player = QMediaPlayer(self)
        self._output = QAudioOutput(self)
        self._player.setAudioOutput(self._output)
        self._player.positionChanged.connect(self._moved)
        self._player.playbackStateChanged.connect(self._state_changed)
        self._player.errorOccurred.connect(lambda *_: self.failed.emit("This recording can’t be played here, but it can still be used."))
        self._player.setSource(QUrl.fromLocalFile(str(source)))
        self._moved(0)

    def unload(self) -> None:
        """Stop, and let go of the file."""
        if self._player is not None:
            player, self._player = self._player, None
            player.stop()
            player.setSource(QUrl())
            player.deleteLater()
            self._output.deleteLater()
        self._state_changed()

    def toggle(self) -> None:
        if self._player is None:
            return
        if self._is_playing():
            self._player.stop()
        else:
            self._player.play()

    def _is_playing(self) -> bool:
        return self._player is not None and self._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState

    def _state_changed(self) -> None:
        self.show_playing(self._is_playing())

    def _seek(self, part: float) -> None:
        if self._player is not None:
            self._player.setPosition(round(part * self._seconds * 1000))
            self._moved(round(part * self._seconds * 1000))

    def _moved(self, milliseconds: int) -> None:
        seconds = min(self._seconds, milliseconds / 1000)
        self.wave.set_part(seconds / self._seconds if self._seconds else 0)
        self.show_time(f"{clock(seconds)} of {clock(self._seconds, False)}")
