"""The setup guide for OBS and other streaming apps, and the sync test."""

import sys

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QKeySequence, QPainter
from PySide6.QtWidgets import QDialog, QFrame, QHBoxLayout, QKeySequenceEdit, QScrollArea, QStackedWidget, QVBoxLayout, QWidget

from mouse.audio.recorder import Listener
from mouse.live.hotkeys import ACTIONS, USUAL, parse
from mouse.live.sync import SyncTest
from mouse.ui import theme
from mouse.ui.widgets import BusyBar, Button, Choice, Choices, FocusRing, Note, Tick, text

MAC = sys.platform == "darwin"
VIA = "Syphon" if MAC else "Spout"

_OBS_MAC = [
    ("Press Start in Mouse", "The object goes out under the name “Mouse”. Leave Mouse open. It may be minimised or covered."),
    ("Add it in OBS", "Under Sources, press + and choose “Syphon Client”. Give it a name and press OK."),
    ("Choose Mouse", "In its settings, choose “Mouse” under Source, and switch on “Allow Transparency”."),
    ("Place it over the game", "In the Sources list, drag it above your game. Then drag and resize it in the picture."),
]
_OBS_WINDOWS = [
    ("Install the free Spout2 plugin", "This is needed once. Get “Spout2 Plugin for OBS” by Off World Live from obsproject.com/forum/resources, close OBS, "
     "install it, and open OBS again. The newest versions need OBS 33 or newer. Mouse never installs it for you."),
    ("Press Start in Mouse", "The object goes out under the name “Mouse”. Leave Mouse open. It may be minimised or behind your game."),
    ("Add it in OBS", "Under Sources, press + and choose “Spout2 Capture”. Give it a name and press OK."),
    ("Choose Mouse", "Under Spout Senders, choose “Mouse”. Under Composite mode, choose “Premultiplied Alpha”. That makes the background transparent."),
    ("Place it over the game", "In the Sources list, drag it above your game. Then drag and resize it in the picture."),
]  # fmt: skip
_WINDOW = [
    ("Switch on “Mouse Output window”", "It shows only the object, on one solid colour. Choose a colour that is not in the object. Leave it open: "
     "other windows may cover it, but don’t minimise it."),
    ("Capture the window", "In OBS, Streamlabs, TikTok LIVE Studio or another app, add a window capture and choose “Mouse Output”."),
    ("Remove the colour", "Add a Chroma Key filter (also called green screen) to it, and choose the same colour as in Mouse."),
    ("Place it over the game", "Put it above your game in the list of sources."),
]  # fmt: skip
_CALLS = [
    ("First set up OBS", "Follow the steps for OBS, so that you see your object there."),
    ("Start the virtual camera", "In OBS, press “Start Virtual Camera”, under Controls. The first time, OBS may ask for permission."),
    ("Choose it in your call", "In Discord, Zoom, Teams and similar, open the video settings and choose “OBS Virtual Camera”."),
    ("The picture looks mirrored?", "Many apps mirror only your own view. The others see it the right way round."),
]
_PROBLEMS = [
    ("Nothing or black in OBS", "Check that Mouse says it is live. Then open the source’s settings in OBS and choose “Mouse” again."
     + (" If it stays empty on a Mac, open OBS’s Settings, Advanced, and set Renderer to OpenGL: OBS’s newer Metal renderer has an open fault with Syphon."
        if MAC else "")),
    ("The background isn’t transparent", "In the source’s settings, switch on “Allow Transparency”." if MAC
     else "In the source’s settings, set Composite mode to “Premultiplied Alpha”. It starts as “Opaque”."),
    *([] if MAC else [("A laptop with two graphics chips", "Mouse and OBS must use the same one. Open Windows Settings, System, Display, Graphics. "
                       "Add Mouse and OBS, and set both to “High performance”. Then restart both.")]),
    ("The game becomes slower", "Choose the quality “Light” in Mouse, and 30 pictures a second."),
    ("Lips and voice don’t match", "Do the sync test in Mouse, and put its number into OBS."),
    ("Nothing helps", "Use “Mouse Output window”. It works with every app that can capture a window."),
]  # fmt: skip
PAGES = {"obs": ("OBS", _OBS_MAC if MAC else _OBS_WINDOWS), "window": ("Other apps", _WINDOW), "calls": ("Discord, Zoom", _CALLS), "problems": ("Problems", _PROBLEMS)}


class _Dialog(QDialog):
    def __init__(self, parent: QWidget, title: str, width: int):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setFixedWidth(width)
        self.column = QVBoxLayout(self)
        self.column.setContentsMargins(24, 22, 24, 20)
        self.column.setSpacing(14)
        self.column.addWidget(text(title, 18, 700))
        self.ring: FocusRing | None = None

    def finish(self, *buttons: QWidget) -> None:
        foot = QHBoxLayout()
        foot.setSpacing(8)
        for button in buttons[:-1]:
            foot.addWidget(button)
        foot.addStretch()
        foot.addWidget(buttons[-1])
        self.column.addLayout(foot)
        self.ring = FocusRing(self)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self.ring:
            QTimer.singleShot(0, self.ring, self.ring.place)

    def paintEvent(self, event) -> None:
        QPainter(self).fillRect(self.rect(), QColor(theme.now().panel))


class Guide(_Dialog):
    def __init__(self, parent: QWidget, page: str = "obs"):
        super().__init__(parent, "Setup guide", 620)
        self.pages, stack = Choices({key: Choice(name) for key, (name, _) in PAGES.items()}, "Guide for"), QStackedWidget()
        for _, steps in PAGES.values():
            stack.addWidget(_steps(steps, numbered=steps is not _PROBLEMS))
        self.pages.picked.connect(lambda key: stack.setCurrentIndex(list(PAGES).index(key)))
        self.pages.pick(page)
        stack.setCurrentIndex(list(PAGES).index(page))
        stack.setFixedHeight(400)
        self.column.addWidget(self.pages)
        self.column.addWidget(stack)
        self.finish(text("Mouse never changes anything in OBS.", 13, mute=True), Button("Done", kind="primary", on_click=self.accept))


def _steps(steps: list[tuple[str, str]], numbered: bool) -> QWidget:
    inside = QWidget()
    column = QVBoxLayout(inside)
    column.setContentsMargins(0, 4, 12, 4)
    column.setSpacing(14)
    for number, (title, words) in enumerate(steps, 1):
        part = QVBoxLayout()
        part.setSpacing(2)
        part.addWidget(text(f"{number}. {title}" if numbered else title, 14, 700, wrap=True))
        body = text(words, wrap=True)
        body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        part.addWidget(body)
        column.addLayout(part)
    column.addStretch()
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.Shape.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    area.setWidget(inside)
    area.viewport().setAutoFillBackground(False)
    return area


class SyncDialog(_Dialog):
    """Compares the sound of "pa pa pa" with the lips in the finished picture."""

    SECONDS = 7

    def __init__(self, parent: QWidget, engine, device_id: bytes, listener: Listener | None = None):
        super().__init__(parent, "Sync test", 520)
        self._engine = engine
        self._words = text("Your microphone goes straight to OBS, but the picture needs a moment longer. This test measures how much.\n\n"
                           "Look at the camera and press Start test. Then say “pa … pa … pa …” clearly, with a short pause between each, "
                           "until the bar is gone.\n\nThe sound is only used for this measurement. It isn’t saved.", wrap=True)  # fmt: skip
        self._number = text("", 40, 700)
        self._number.setFont(theme.numbers(40, 700))
        self._how, self.note, self._busy = text("", wrap=True), Note(), BusyBar()
        self._number.hide()
        self._how.hide()
        self._busy.hide()
        for widget in (self._words, self._number, self._how, self.note, self._busy):
            self.column.addWidget(widget)
        self.start_button = Button("Start test", "microphone", "primary", on_click=self.start)
        self.finish(Button("Close", kind="outline", on_click=self.accept), self.start_button)
        self.listener = listener or Listener(self)
        self.listener.device_id = device_id
        self.listener.heard.connect(self._heard)
        self.listener.started.connect(self._begin)
        self.listener.failed.connect(self._failed)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._finish)
        self._test: SyncTest | None = None
        self.result: int | None = None

    def start(self) -> None:
        self.note.say("")
        self.start_button.setEnabled(False)
        self.listener.listen()

    def _begin(self) -> None:
        self._test = SyncTest()
        self._engine.on_mouth = self._test.see
        self._words.setText("Listening. Say “pa … pa … pa …”")
        self._number.hide()
        self._how.hide()
        self._busy.show()
        self._timer.start(self.SECONDS * 1000)

    def _heard(self, samples, rate: int, now: float) -> None:
        if self._test is not None:
            self._test.hear(samples, rate, now)

    def _failed(self, message: str) -> None:
        self._end()
        self.note.say(message)

    def _end(self) -> None:
        self._timer.stop()
        self.listener.stop()
        self._engine.on_mouth = None
        self._busy.hide()
        self.start_button.setText("Try again")
        self.start_button.setEnabled(True)

    def _finish(self) -> None:
        self._end()
        test, self._test = self._test, None
        self.result = test.result()
        if self.result is None:
            self._words.setText("That didn’t give a clear answer.")
            self.note.say(test.advice())
            return
        shown = max(0, self.result)
        self._words.setText("The lips are later than your voice by")
        self._number.setText(f"{shown} ms")
        self._number.show()
        self._how.setText("Put this into OBS once:\n1. In OBS, open the Edit menu and choose Advanced Audio Properties.\n"
                          f"2. Find your microphone, and type {shown} under Sync Offset.\n"
                          "3. Change only the microphone, not the game’s sound.\n\nDo the test again if you change the camera, the quality or the pictures a second.")  # fmt: skip
        self._how.show()
        self.adjustSize()

    def done(self, answer: int) -> None:
        self._end()
        super().done(answer)


class KeysDialog(_Dialog):
    changed = Signal()

    def __init__(self, parent: QWidget, on: bool, keys: dict[str, str]):
        super().__init__(parent, "Hotkeys", 460)
        self.use = Tick("Use these keys everywhere, also in a game")
        self.use.setChecked(on)
        self.column.addWidget(self.use)
        self.fields = {}
        for action, name in ACTIONS.items():
            row = QHBoxLayout()
            field = QKeySequenceEdit(QKeySequence(keys.get(action, USUAL[action]), QKeySequence.SequenceFormat.PortableText))
            field.setMaximumSequenceLength(1)
            field.setClearButtonEnabled(True)
            field.setAccessibleName(name)
            field.setFixedWidth(170)
            row.addWidget(text(name))
            row.addStretch()
            row.addWidget(field)
            self.fields[action] = field
            self.column.addLayout(row)
        self.note = Note()
        self.column.addWidget(self.note)
        self.column.addWidget(text("Click a field and press the keys you want. Mouse only learns of these keys, never of anything else you type.", 13, mute=True, wrap=True))
        self.finish(Button("Cancel", kind="outline", on_click=self.reject), Button("Done", kind="primary", on_click=self._check))

    @property
    def keys(self) -> dict[str, str]:
        return {action: field.keySequence().toString(QKeySequence.SequenceFormat.PortableText) for action, field in self.fields.items()}

    def _check(self) -> None:
        keys = {a: k for a, k in self.keys.items() if k}
        wrong = next((k for k in keys.values() if parse(k) is None), None)
        if wrong:
            self.note.say(f"“{wrong}” can’t be used. Hold Ctrl, Alt or Command together with a letter or number, or use F1 to F12.")
        elif len(set(keys.values())) < len(keys):
            self.note.say("Two of these are the same. Give each its own keys.")
        else:
            self.accept()
            return
        self.adjustSize()
