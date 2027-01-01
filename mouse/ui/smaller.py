"""“Make a video smaller”: turns a large video that Mouse exported into one of the small kinds. The original is never changed."""

import shutil
import time
import uuid
from pathlib import Path

from PySide6.QtCore import QLockFile, QTimer
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QDialog, QFileDialog, QHBoxLayout, QVBoxLayout, QWidget

from mouse.app.settings import Settings
from mouse.app.tasks import Task
from mouse.core.errors import MouseError
from mouse.core.paths import data_folder
from mouse.core.process import show_in_folder
from mouse.core.project_file import MOST_GB
from mouse.export.existing import ExistingVideo, Facts, check_copy, look_at
from mouse.export.exporter import Made, check_space, export_video, free_space, names_of, show_size
from mouse.export.formats import FORMATS
from mouse.export.key_colour import suggest_key_colour
from mouse.export.plan import Plan, plan_export
from mouse.export.time_left import TimeLeft, in_words
from mouse.ui import theme
from mouse.ui.export import HELP, KINDS, LEVEL_NAMES, NOTE_FILE, TELL_EVERY, KindChoice, limit_in_bytes, remarks
from mouse.ui.player import clock
from mouse.ui.theme import numbers
from mouse.ui.widgets import Amount, Button, Choice, Choices, FocusRing, Note, PartBar, Question, text

OFFERED = ("webm", "mask", "mp4")  # those that keep the transparency first
HOLDS = {"webm": "Keeps the transparent background.", "mask": "Keeps the transparency in the second file.",
         "mp4": "Puts a flat colour behind the object. You remove it in your editing app."}  # fmt: skip


class Smaller(QDialog):
    def __init__(self, parent: QWidget, settings: Settings, video: Path, works: dict[str, list[str]] | None = None):
        super().__init__(parent)
        self.setWindowTitle("Make a video smaller")
        self._settings, self.video = settings, video
        self._facts: Facts | None = None
        self._key = "green"
        self._plans: dict[tuple, Plan] = {}
        self._measuring: Task | None = None
        self._job: Task | None = None
        self.made: Made | None = None
        self._growing: tuple[int, int, bool] | None = None
        self._settle = QTimer(self)
        self._settle.setSingleShot(True)
        self._settle.setInterval(400)
        self._settle.timeout.connect(self._measure)

        column = QVBoxLayout(self)
        column.setContentsMargins(24, 22, 24, 20)
        column.setSpacing(16)
        self._before = text("Looking at the video…", 13, mute=True, wrap=True)
        self._before.setFont(numbers(13))
        head = QVBoxLayout()
        head.setSpacing(4)
        head.addWidget(text("Make a video smaller", 18, 700))
        head.addWidget(text(video.name, weight=600, wrap=True))
        head.addWidget(self._before)
        column.addLayout(head)

        self._choices = QWidget()
        inside = QVBoxLayout(self._choices)
        inside.setContentsMargins(0, 0, 0, 0)
        inside.setSpacing(8)
        self.kinds = Choices({key: KindChoice(*KINDS[key]) for key in OFFERED}, "Where will you use this video?", stacked=True)
        for key in OFFERED:
            if works and not works.get(key):
                self.kinds.option(key).setEnabled(False)
                self.kinds.option(key).explain("This computer can’t make this kind.")
        self.kinds.pick(next(key for key in OFFERED if self.kinds.option(key).isEnabled()))
        self.levels = Choices({key: Choice(name) for key, name in LEVEL_NAMES.items()}, "Quality")
        self.levels.pick("balanced")
        self.most = Amount("Maximum file size", *MOST_GB, "GB")
        self.most.show_value(10)
        self._most_note, self._kind_note = text("", 13, mute=True, wrap=True), text("", 13, mute=True, wrap=True)
        for signal in (self.kinds.picked, self.levels.picked, self.most.settled):
            signal.connect(lambda _: self._changed())
        row = QHBoxLayout()
        row.setSpacing(16)
        for title, widget, share in (("Quality", self.levels, 3), ("Maximum file size", self.most, 2)):
            part = QVBoxLayout()
            part.setSpacing(8)
            part.addWidget(text(title, weight=600))
            part.addWidget(widget)
            part.addStretch()
            row.addLayout(part, share)
        inside.addWidget(text("Where will you use this video?", weight=600))
        inside.addWidget(self.kinds)
        inside.addWidget(self._kind_note)
        inside.addSpacing(8)
        inside.addLayout(row)
        inside.addWidget(self._most_note)
        column.addWidget(self._choices)

        self.bar = PartBar("Progress")
        self.bar.hide()
        self.result, self.detail, self.note = text("", weight=600, wrap=True), text("", 13, mute=True, wrap=True), Note()
        foot = QVBoxLayout()
        foot.setSpacing(6)
        for widget in (self.bar, self.result, self.detail, self.note):
            foot.addWidget(widget)
        column.addLayout(foot)
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addStretch()
        self.cancel_button = Button("Cancel", kind="outline", on_click=self.reject)
        self.start_button = Button("Make it smaller…", "save", "primary", on_click=self.choose_file)
        self.folder_button = Button("Show in folder", "folder", "primary", on_click=lambda: show_in_folder(self.made.path))
        self.folder_button.hide()
        for button in (self.cancel_button, self.folder_button, self.start_button):
            row.addWidget(button)
        column.addLayout(row)
        self.setFixedWidth(520)
        self.ring = FocusRing(self)
        self._show()

        def look(task: Task) -> tuple[Facts, str]:
            facts = look_at(video)
            source = ExistingVideo(video)
            try:
                return facts, suggest_key_colour(source.straight(0))
            finally:
                source.close()

        self._looking = Task(look)
        self._looking.done.connect(self._looked)
        self._looking.failed.connect(self._cannot)
        self._looking.start()

    def _looked(self, found: tuple[Facts, str]) -> None:
        self._facts, self._key = found
        self._before.setText(f"Now {show_size(self._facts.size)}, {clock(self._facts.seconds, False)} long, {self._facts.width} × {self._facts.height}")
        self._changed()

    def _cannot(self, message: str) -> None:
        self._before.setText("")
        self._choices.hide()
        self.note.say(message)
        self.cancel_button.setText("Close")
        self._show()

    # What it will be

    def _choice(self) -> tuple[str, str, int]:
        return self.kinds.value, self.levels.value, limit_in_bytes(self.most.value(), self._facts.seconds)

    @property
    def plan(self) -> Plan | None:
        return self._plans.get(self._choice()) if self._facts else None

    def _changed(self) -> None:
        if self._facts is None:
            return
        if self._measuring is not None:
            self._measuring.stop()
            self._measuring = None
        self._settle.start()
        self._show()

    def _measure(self) -> None:
        if self._facts is None or self.plan is not None or self._job is not None:
            return
        choice, key = self._choice(), self._key
        use_card = self._settings.graphics_card

        def work(task: Task) -> Plan:
            source = ExistingVideo(self.video)
            try:
                return plan_export(source, choice[0], choice[1], choice[2], key, use_card, task.cancel)
            finally:
                source.close()

        def done(plan: Plan) -> None:
            self._measuring = None
            self._plans[choice] = plan
            self._show()

        def failed(message: str) -> None:
            self._measuring = None
            self.result.setText("")
            self.note.say(message)

        self._measuring = Task(work)
        self._measuring.done.connect(done)
        self._measuring.failed.connect(failed)
        self._measuring.start()

    def _show(self) -> None:
        ready = self._facts is not None
        kind = self.kinds.value
        self._kind_note.setText(" ".join(filter(None, (HOLDS[kind], HELP.get(kind, "") if kind == "mask" else ""))))
        self._choices.setEnabled(ready and self._job is None)
        self.start_button.setEnabled(self.plan is not None and self._job is None)
        if ready and self._job is None and self.made is None:
            long = self._facts.seconds > 3600
            self._most_note.setText(f"For each hour. That is at most {show_size(self._choice()[2])} for this video." if long else "Mouse plans the video to stay below this.")
            plan = self.plan
            self.note.say("")
            self.detail.setText("")
            if plan is None:
                self.result.setText("Working out the size…")
            else:
                self.result.setText(f"About {show_size(plan.size)} instead of {show_size(self._facts.size)}")
                self.detail.setText(f"Making it takes {in_words(plan.seconds)}. Your original stays as it is.")
                if plan.size > self._facts.size * 0.9:
                    self.note.say("This would hardly be smaller than the video you have.")
                else:
                    self.note.say(remarks(plan, "the quality Small"))
        self.adjustSize()

    # Making it

    def choose_file(self) -> None:
        plan = self.plan
        if plan is None or self._job is not None:
            return
        kind = FORMATS[plan.kind]
        start = self._settings.save_folder("videos", self.video.parent) / f"{self.video.stem} (smaller){kind.suffix}"
        chosen, _ = QFileDialog.getSaveFileName(self, "Save the smaller video", str(start), f"{kind.label.split(' (')[0]} (*{kind.suffix})")
        if not chosen:
            return
        target, typed = Path(chosen), Path(chosen)
        if target.suffix.lower() != kind.suffix:
            target = target.with_name(target.name + kind.suffix)
        there = [name for name in names_of(target, kind) if name.exists()]
        if any(name.samefile(self.video) for name in there):
            self.note.say("Choose another name. Your original is never replaced.")
            return
        if there and there != [typed]:  # the file window has asked about the name that was typed
            if Question(self, f"Replace “{there[0].name}”?", "A file with this name is already there.", {"replace": "Replace it", "cancel": "Cancel"}).ask() != "replace":
                return
        self._settings.set("videos folder", str(target.parent))
        self.make(target)

    def make(self, target: Path) -> None:
        plan, facts, key, left = self.plan, self._facts, self._key, TimeLeft()
        use_card = self._settings.graphics_card

        def work(task: Task) -> Made:
            told = 0.0

            def progress(done: int, total: int) -> None:
                nonlocal told
                now = time.monotonic()
                if now - told >= TELL_EVERY or done == total:
                    told = now
                    left.note(now, done, total)
                    task.show_progress(done / total)

            def watch(size: int, expected: int, is_over: bool) -> None:
                self._growing = size, expected, is_over

            # A folder like that of an open project: if the computer stops, the next start finds it and tidies up.
            folder = data_folder("unsaved") / f"smaller-{uuid.uuid4().hex[:8]}"
            folder.mkdir()
            lock = QLockFile(str(folder / "open.lock"))
            lock.setStaleLockTime(0)
            lock.tryLock(0)
            source = ExistingVideo(self.video)
            try:
                if target.parent.is_dir():
                    check_space(plan.size, target.parent, plan.kind)
                made = export_video(source, self.video if facts.sound else None, target, plan.kind, key, progress, task.cancel, None, use_card, folder / NOTE_FILE, plan, watch,
                                    may_restart=True)  # fmt: skip
                try:
                    check_copy(facts, made, plan.kind)
                except MouseError:
                    for path in (made.path, *made.others):
                        path.unlink(missing_ok=True)
                    raise
                return made
            finally:
                source.close()
                lock.unlock()
                shutil.rmtree(folder, ignore_errors=True)

        def show(part: float) -> None:
            self.bar.show_part(part)
            seconds, words = left.seconds(), f"{part:.0%} done"
            if seconds is not None:
                words += f", {in_words(seconds)} left"
            if self._growing and self._growing[0]:
                words += f". {show_size(self._growing[0])} so far, about {show_size(self._growing[1])} at the end"
            self.detail.setText("Finishing and checking the new file…" if part >= 1 else words)

        def done(made: Made) -> None:
            self._job, self.made = None, made
            self.bar.hide()
            self._choices.hide()
            names = " and ".join(f"“{path.name}”" for path in (made.path, *made.others))
            self.result.setText(f"Before {show_size(facts.size)}, now {show_size(made.size)}")
            self.detail.setText(f"{names} {'are' if made.others else 'is'} saved, with the same length, number of pictures and sound. Your original is unchanged.")
            self.start_button.hide()
            self.folder_button.show()
            self.folder_button.setFocus()
            self.cancel_button.setText("Close")
            self._show()

        def failed(message: str) -> None:
            self._job = None
            self.bar.hide()
            self._show()
            self.note.say(message)
            self.adjustSize()

        self._growing = None
        self._job = Task(work)
        self._job.progress.connect(show)
        self._job.done.connect(done)
        self._job.failed.connect(failed)
        self.bar.show_part(0)
        self.bar.show()
        self.note.say("")
        self.result.setText(f"Making “{target.name}”")
        self.detail.setText("Getting ready…")
        self._show()
        self._job.start()

    def reject(self) -> None:
        if self._job is not None:
            answer = Question(self, "Stop making this video?", "What is made so far will be thrown away. Your original stays.", {"keep": "Keep going", "stop": "Stop"}).ask()
            if answer != "stop" and self._job is not None:
                return
        for task in (self._job, self._measuring, self._looking):
            if task is not None:
                task.stop()
        if self._job is not None:
            self._job.ended.wait(10)
            self._job = None
        self._settle.stop()
        super().reject()

    def paintEvent(self, event) -> None:
        QPainter(self).fillRect(self.rect(), QColor(theme.now().panel))

    def showEvent(self, event) -> None:
        super().showEvent(event)
        QTimer.singleShot(0, self.ring, self.ring.place)
