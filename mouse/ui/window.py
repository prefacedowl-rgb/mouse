"""The main window: moves between screens, and opens, saves and autosaves projects."""

import copy
import logging
import os
import shutil
import sys
import uuid
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QLockFile, QPoint, QRectF, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QDesktopServices, QGuiApplication, QKeySequence, QPainter
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QMenu, QMenuBar, QStackedWidget, QVBoxLayout, QWidget

from mouse.app.logs import log_folder
from mouse.app.settings import Settings
from mouse.app.tasks import Task, stop_all
from mouse.core.document import OBJECT_TYPES, PHOTO_TYPES, VIDEO_TYPES, VOICE_TYPES, Document
from mouse.core.paths import data_folder
from mouse.core.project_file import SUFFIX, make_thumbnail, open_project, save_project
from mouse.cutout.edges import clean_edge_colours
from mouse.cutout.mask import adjust_edges
from mouse.export.exporter import rescue
from mouse.export.formats import what_works
from mouse.ui import theme
from mouse.ui.add_photo import AddPhoto
from mouse.ui.add_voice import AddVoice
from mouse.ui.cut_out import CutOut
from mouse.ui.export import NOTE_FILE, ExportScreen
from mouse.ui.face_editor import FaceScreen
from mouse.ui.go_live import GoLive
from mouse.ui.home import Home
from mouse.ui.icons import draw_logo
from mouse.ui.mac import hide_system_title
from mouse.ui.moods import MoodsScreen
from mouse.ui.mouth_set import MouthSetScreen
from mouse.ui.opening import Opening
from mouse.ui.preferences import Preferences
from mouse.ui.real_face import RealFaceScreen
from mouse.ui.smaller import Smaller
from mouse.ui.widgets import Bar, FocusRing, Question, text

log = logging.getLogger(__name__)
AUTOSAVE_SECONDS = 30
MAC = sys.platform == "darwin"


class TitleBar(Bar):
    """The design's 40 px title row. The computer's own close and minimise buttons sit on top of it."""

    def __init__(self):
        super().__init__("")
        self.setFixedHeight(40)
        self._name = text("", weight=600 if MAC else 400, mute=not MAC)
        row = QHBoxLayout(self)
        row.setSpacing(9)
        row.setContentsMargins(80 if MAC else 43, 0, 80 if MAC else 150, 0)
        if MAC:
            self._name.setAlignment(Qt.AlignmentFlag.AlignCenter)
            row.addWidget(self._name, 1)
        else:
            brand = text("Mouse", 16, 700)
            brand.setFont(theme.font(16, 700, theme.NAME_FONT))
            row.addWidget(brand)
            row.addWidget(self._name)
            row.addStretch()

    def show_name(self, name: str) -> None:
        self._name.setText(name)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if not MAC:
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            draw_logo(painter, QRectF(14, 10, 20, 20), theme.now().ink, theme.now().panel)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.window().windowHandle():
            self.window().windowHandle().startSystemMove()

    def mouseDoubleClickEvent(self, event) -> None:
        window = self.window()
        window.showNormal() if window.isMaximized() else window.showMaximized()


def hide_windows_title(window: QWidget) -> None:
    """QWidget always turns the title back on, so this has to be told to the window underneath it."""
    window.winId()  # makes it
    handle = window.windowHandle()
    # Python's ~ also drops the highest flags, such as CustomizeWindowHint, so this uses plain numbers.
    handle.setFlags(Qt.WindowType(handle.flags().value & ~Qt.WindowType.WindowTitleHint.value))


class Window(QWidget):
    def __init__(self, settings: Settings):
        super().__init__()
        self.settings = settings
        self.document: Document | None = None
        self._lock: QLockFile | None = None
        self._busy: Task | None = None  # opening or saving
        self.setWindowTitle("Mouse")
        hints = Qt.WindowType
        flags = self.windowFlags() | hints.ExpandedClientAreaHint | hints.NoTitleBarBackgroundHint
        if sys.platform == "win32":  # keep Windows' buttons, but not its icon and title, which would lie over the design's
            flags |= hints.CustomizeWindowHint | hints.WindowSystemMenuHint | hints.WindowMinMaxButtonsHint | hints.WindowCloseButtonHint
        self.setWindowFlags(flags)
        self.setAttribute(Qt.WidgetAttribute.WA_ContentsMarginsRespectsSafeArea, False)
        self.setMinimumSize(1100, 700)
        self.title = TitleBar()
        self.stack = QStackedWidget()
        self.home, self.photo, self.voice, self.cutout, self.face = Home(), AddPhoto(), AddVoice(), CutOut(), FaceScreen()
        self.real = RealFaceScreen()  # the face step of new projects; the Face Editor and Moods are for older ones
        self.moods, self.export, self.live, self.mouths = MoodsScreen(), ExportScreen(settings), GoLive(settings), MouthSetScreen()
        for screen in (self.home, self.live, self.photo, self.voice, self.cutout, self.real, self.face, self.moods, self.export, self.mouths):
            self.stack.addWidget(screen)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        column.addWidget(self.title)
        column.addWidget(self.stack, 1)
        self._connect()
        self._make_actions()
        if sys.platform == "win32":
            hide_windows_title(self)
        self.ring = FocusRing(self)
        self._autosave = QTimer(self)
        self._autosave.setInterval(AUTOSAVE_SECONDS * 1000)
        self._autosave.timeout.connect(self.autosave)
        self._autosave.start()
        size = settings.get("window", list, [])
        self.resize(QSize(*size) if len(size) == 2 and all(isinstance(n, int) and n > 0 for n in size) else QSize(1440, 900))
        self._fit_on_screen()
        self._rescuing: set[Task] = set()
        self._offer_recovery()
        self.show_home()
        self._checking = Task(lambda task: what_works())  # which kinds of video this computer can really make
        self._checking.done.connect(self.export.show_working)
        self._checking.start()

    def _fit_on_screen(self) -> None:
        room = self.screen().availableGeometry()
        self.resize(self.size().boundedTo(room.size()))
        self.move(room.center() - QPoint(self.width() // 2, self.height() // 2))

    def _connect(self) -> None:
        home, photo, voice, cutout, face = self.home, self.photo, self.voice, self.cutout, self.face
        moods, export = self.moods, self.export
        home.new.connect(self.new_project)
        home.live.connect(lambda: self.show_screen(self.live))
        self.live.back.connect(self._leave_live)
        self.live.wants_mouth_set.connect(self._mouth_set_for_live)
        self.live.choose_photo.connect(self._photo_for_live)
        self.live.choose_project.connect(self._project_for_live)
        home.dropped.connect(self._dropped_on_home)
        home.open_file.connect(self.choose_project)
        home.open_recent.connect(self.open_project)
        home.smaller.connect(self.make_smaller)
        home.find_missing.connect(self.find_missing)
        home.remove_recent.connect(self._forget)
        home.help.connect(self._show_help)
        home.settings.connect(self.show_settings)
        home.recovery.recover.connect(self._recover)
        home.recovery.drop.connect(self._drop_recovery)
        photo.back.connect(self.close_project)
        photo.choose.connect(self.choose_photo)
        photo.chosen.connect(self.use_photo)
        photo.turned.connect(self._use_front)
        photo.next.connect(lambda: self.show_screen(voice))
        voice.back.connect(lambda: self.show_screen(photo))
        voice.choose.connect(self.choose_voice)
        voice.next.connect(lambda: self.show_screen(self.real if self.is_solid else cutout))
        cutout.back.connect(lambda: self.show_screen(voice))
        cutout.next.connect(lambda: self.show_screen(self.face_step))
        cutout.finished.connect(self._feed_face)
        real = self.real
        voice.choose_video.connect(self.choose_video)
        voice.wants_mouth_set.connect(lambda: self.show_mouth_set(voice))
        self.mouths.back.connect(self._leave_mouth_set)
        self.mouths.ready.connect(self._use_mouth_set)
        real.back.connect(lambda: self.show_screen(voice if self.is_solid else cutout))
        real.next.connect(self._go_to_export)
        real.got_further.connect(self._feed_export)
        real.changed.connect(self._show_name)
        voice.ready.connect(self._feed_voice)
        face.back.connect(self.close_project)
        face.edit_cutout.connect(lambda: self.show_screen(cutout))
        face.next.connect(lambda: self.show_screen(moods))
        face.heard.connect(self._feed_moods)
        moods.back.connect(lambda: self.show_screen(face))
        moods.next.connect(self._go_to_export)
        moods.got_further.connect(self._feed_export)
        cutout.finished.connect(self._feed_export)
        export.back.connect(lambda: self.show_screen(real if self.is_real else moods))
        export.retry.connect(self._retry_sound)
        export.changed.connect(self._show_name)
        for screen in (photo, voice, cutout, real, face, moods, export):
            screen.save.connect(lambda: self.save())
        voice.changed.connect(self._show_name)
        cutout.changed.connect(self._show_name)
        face.changed.connect(self._show_name)
        moods.changed.connect(self._show_name)

    def _make_actions(self) -> None:
        """The Mac's menu bar. On Windows the same shortcuts work, and the design shows no menu."""
        keys = QKeySequence.StandardKey

        def action(label: str, run: Callable[[], None], shortcut=None) -> QAction:
            made = QAction(label, self)
            made.triggered.connect(lambda: run())
            if shortcut is not None:
                made.setShortcut(QKeySequence(shortcut))
            self.addAction(made)
            return made

        menus = {
            "File": [action("New", self.new_project, keys.New), action("Open…", self.choose_project, keys.Open), None,
                     action("Save", self.save, keys.Save), action("Save as…", self.save_as, "Ctrl+Shift+S"), None,
                     action("Back to projects", self.close_project, "Ctrl+Shift+H"), None,
                     action("Settings…", self.show_settings, "Ctrl+,")],
            "Edit": [action("Undo", lambda: self._do("undo"), "Ctrl+Z"), action("Redo", lambda: self._do("redo"), "Ctrl+Shift+Z" if MAC else "Ctrl+Y"), None,
                     action("Select the whole face", lambda: self._on_face(self.face.select_all), "Ctrl+A"),
                     action("Duplicate part", lambda: self._on_face(self.face.duplicate), "Ctrl+D"),
                     action("Delete part", lambda: self._on_face(self.face.delete)),
                     action("Bring forward", lambda: self._on_face(lambda: self.face.restack(1)), "Ctrl+]"),
                     action("Send back", lambda: self._on_face(lambda: self.face.restack(-1)), "Ctrl+[")],
            "View": [action("Zoom in", lambda: self._zoom(1.25), "Ctrl+="),
                     action("Zoom out", lambda: self._zoom(1 / 1.25), "Ctrl+-"),
                     action("Fit photo to window", lambda: self._zoom(None), "Ctrl+0"), None,
                     action("Smaller brush", lambda: self._brush(-6), "["),
                     action("Bigger brush", lambda: self._brush(6), "]")],
            "Help": [action("Open log folder", self.open_logs)],
        }  # fmt: skip
        menus["File"][-1].setMenuRole(QAction.MenuRole.PreferencesRole)  # the Mac shows it in the Mouse menu
        self._help = QMenu(self)
        self._help.addAction(menus["Help"][0])
        if MAC:
            self._menu_bar = QMenuBar()
            for name, actions in menus.items():
                menu = self._menu_bar.addMenu(name)
                for item in actions:
                    menu.addAction(item) if item else menu.addSeparator()

    def _do(self, what: str) -> None:
        run = getattr(self.stack.currentWidget(), what, None)
        if run is not None:
            run()

    def _zoom(self, factor: float | None) -> None:
        if self.stack.currentWidget() is self.moods:
            self.moods.timeline.zoom_by(factor)
            return
        canvas = getattr(self.stack.currentWidget(), "canvas", None)
        if canvas is not None and canvas.photo_size:
            canvas.zoom_by(factor) if factor else canvas.fit()

    def _brush(self, by: int) -> None:
        if self.stack.currentWidget() is self.cutout and self.cutout.canvas.can_paint:
            self.cutout.change_brush_size(by)

    def _on_face(self, run: Callable[[], None]) -> None:
        if self.stack.currentWidget() is self.face:
            run()

    def _show_help(self) -> None:
        button = self.home.help_button
        self._help.popup(button.mapToGlobal(button.rect().bottomLeft()))

    def show_settings(self) -> None:
        window = Preferences(self, self.settings, self.export.has_graphics_card)
        window.open_logs.connect(self.open_logs)
        window.exec()
        window.deleteLater()
        self.export.settings_changed()

    def play_opening(self) -> None:
        self.opening = Opening(self)
        self.opening.start()

    def open_logs(self) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(log_folder())))

    # Moving between screens

    @property
    def is_real(self) -> bool:
        """New projects have the user's own face. Older ones keep their drawn face."""
        return self.document is not None and self.document.content.style == "real"

    @property
    def is_solid(self) -> bool:
        """A 3D object needs no cutting out."""
        return self.document is not None and self.document.content.is_solid

    @property
    def face_step(self) -> QWidget:
        return self.real if self.is_real else self.face

    def show_screen(self, screen: QWidget) -> None:
        current = self.stack.currentWidget()
        if current is not screen and current is not self.home:
            current.leave()
        self.stack.setCurrentWidget(screen)
        self._feed_face()
        self._feed_moods()
        self._feed_export()
        self._show_name()

    def _feed_face(self) -> None:
        """Give the Face Editor the newest cut-out and voice, once it is on screen and they are ready."""
        result = self.cutout.result if self.document is not None else None
        if self.is_solid:
            photo = self.document.photo()
            self.real.show_object((self.document.content.photo.file, id(photo)), photo.rgb, photo.alpha, photo.solid)
        elif self.is_real and result is not None:
            version, _, colours, mask = result
            self.real.show_object(version, colours, mask)
        if self.document is None or self.stack.currentWidget() is not self.face:
            return
        if result is None:
            self.face.wait_for_object(self.document.photo().rgb)
        else:
            self.face.show_object(*result)
        self._feed_voice()

    def _feed_voice(self) -> None:
        """This starts as soon as there is a voice, so that it is ready when the user gets to the face."""
        if self.voice.current is not None:
            media, voice = self.voice.current
            if self.is_real:
                self.real.use_voice(media, voice)
            else:
                self.face.use_voice(media, voice.wav)

    def _feed_moods(self) -> None:
        """Lip sync for the whole recording starts in the Face Editor, once its short piece is done, because it can take minutes."""
        screen = self.stack.currentWidget()
        if self.is_real:
            self._feed_voice()
            return
        if self.document is None or self.voice.current is None or screen not in (self.face, self.moods, self.export) or self.face.is_listening:
            return
        if screen is self.moods and self.face.placed:
            self.moods.show_face(*self.face.placed)
        media, voice = self.voice.current
        self.moods.use_voice(media, voice)

    def _photo_for_live(self) -> None:
        path = self._pick_file("Choose a photo or a 3D model", f"Photos and 3D models ({_patterns(OBJECT_TYPES)})", "photos")
        if path:
            self.live.use_file(path)

    def _project_for_live(self) -> None:
        path = self._pick_file("Take the object from a project", f"Mouse projects (*{SUFFIX})", "projects")
        if path:
            self.live.use_file(path)

    def _leave_live(self) -> bool:
        """Never end a stream by accident."""
        if self.live.is_live and self.ask("Stop the live picture?", "Your object will disappear from OBS and other apps.",
                                          {"stop": "Stop", "cancel": "Stay live"}) != "stop":  # fmt: skip
            return False
        self.show_home()
        return True

    def show_mouth_set(self, before: QWidget) -> None:
        self._before_mouths = before
        self.show_screen(self.mouths)
        self.mouths.open()

    def _mouth_set_for_live(self) -> None:
        if not self.live.is_live or self.ask("Stop the live picture?", "Your object will disappear from OBS and other apps.",
                                             {"stop": "Stop", "cancel": "Stay live"}) == "stop":  # fmt: skip
            self.show_mouth_set(self.live)

    def _leave_mouth_set(self) -> None:
        self.voice.after_mouth_set = None
        self.show_screen(self._before_mouths)

    def _use_mouth_set(self) -> None:
        then, self.voice.after_mouth_set = self.voice.after_mouth_set, None
        self.show_screen(self._before_mouths)
        if then is not None and self._before_mouths is self.voice:
            then()

    def _go_to_export(self) -> None:
        moment = self.real.seconds if self.is_real else self.moods.timeline.playhead  # the export screen shows the same moment
        self.show_screen(self.export)
        self.export.start_at(moment)

    def _feed_export(self) -> None:
        if self.document is None or self.stack.currentWidget() is not self.export:
            return
        if self.is_real:
            self.export.use_film(self.real)
            return
        cutout, face = self.cutout.result, self.face.placed
        if cutout and face and self.moods.loudness is not None:
            version, _, colours, mask = cutout
            _, picture, _, face_set = face
            self.export.show_object(version, picture, colours, mask, self.moods.project(), face_set)
        self.export.use_sound(self.moods)

    def _retry_sound(self) -> None:
        self._feed_moods()
        (self.real if self.is_real else self.moods).try_again()
        self._feed_export()

    def show_home(self) -> None:
        self.home.show_projects([(path, self.settings.thumbnail(path)) for path in self.settings.recent])
        self.show_screen(self.home)

    def _show_name(self) -> None:
        document = self.document if self.stack.currentWidget() is not self.home else None
        name = document.name if document else "Mouse" if MAC else ""
        self.setWindowTitle(f"{document.name}[*]" if document else "Mouse[*]")
        self.setWindowModified(bool(document and document.is_changed))
        self.title.show_name(name + ("  •  Not saved" if document and document.is_changed else ""))

    # Projects

    def _new_folder(self) -> Path:
        return data_folder("unsaved") / uuid.uuid4().hex

    def _use(self, document: Document) -> None:
        self.document = document
        self._lock = QLockFile(str(document.folder / "open.lock"))
        self._lock.setStaleLockTime(0)
        self._lock.tryLock(0)
        self.photo.show_document(document)
        self.voice.show_document(document)
        self.cutout.show_document(None if self.is_solid else document)
        self.real.show_document(document)
        self.face.show_document(document)
        self.moods.show_document(document)
        self.export.show_document(document)

    def _drop_document(self) -> None:
        """Close the project and delete its working folder."""
        document, self.document = self.document, None
        for screen in (self.export, self.voice, self.cutout, self.real, self.face, self.moods):
            screen.show_document(None)
        if self._lock is not None:
            self._lock.unlock()
            self._lock = None
        if document is not None:
            document.close()

    style = "real"  # of new projects

    def new_project(self) -> None:
        def begin() -> None:
            document = Document.new(self._new_folder())
            document.content = replace(document.content, quality=self.settings.quality, style=self.style)
            self._use(document)
            self.show_screen(self.photo)

        if not self._busy:
            self._leave_project(begin)

    def close_project(self) -> None:
        if not self._busy:
            self._leave_project(self.show_home)

    def _leave_project(self, then: Callable[[], None]) -> None:
        """Offer to save first if there are changes. `then` runs unless the user cancels."""
        document = self.document
        if document is None:
            then()
            return
        if not self.export.confirm_stop():
            return
        self.export.stop_export(wait=True)
        self._commit()
        if document.is_changed and document.content.photo:
            answer = self.ask(f"Save “{document.name}”?", "If you don’t save, your changes will be lost.",
                              {"save": "Save", "cancel": "Cancel", "drop": "Don’t save"})  # fmt: skip
            if answer == "save":
                self.save(then=lambda: self._leave_project(then))
                return
            if answer != "drop":
                return
        self._drop_document()
        then()

    def ask(self, title: str, message: str, answers: dict[str, str]) -> str | None:
        return Question(self, title, message, answers).ask()

    def show_problem(self, message: str, title: str = "That didn’t work") -> None:
        self.ask(title, message, {"ok": "OK"})

    def _commit(self) -> None:
        current = self.stack.currentWidget()
        if current is not self.home:
            current.commit()

    # Opening

    def choose_project(self) -> None:
        path = self._pick_file("Open a project", f"Mouse projects (*{SUFFIX})", "projects")
        if path:
            self.open_project(path)

    def make_smaller(self) -> None:
        path = self._pick_file("Choose a video that Mouse exported", "Videos from Mouse (*.mov *.webm)", "videos")
        if path and not self._busy:
            dialog = Smaller(self, self.settings, path, self.export.works)
            dialog.exec()
            dialog.deleteLater()

    def open_project(self, path: Path) -> None:
        if self._busy:
            return

        def begin() -> None:
            self.show_home()
            self.home.note.say("")
            self.home.show_busy(f"Opening “{path.stem}”…")
            self._busy = Task(lambda task: open_project(path, self._new_folder()))
            self._busy.done.connect(self._opened)
            self._busy.failed.connect(self._open_failed)
            self._busy.start()

        self._leave_project(begin)

    def _opened(self, document: Document) -> None:
        self._busy = None
        self.home.show_busy(None)
        self.settings.add_recent(document.path)
        self._continue_with(document)

    def _continue_with(self, document: Document) -> None:
        """Go to the first step that still needs something."""
        self._use(document)
        content = document.content
        kept = document.painted is not None and document.painted.any()
        self.show_screen(self.photo if not content.photo else self.voice if not content.voice else self.face_step if kept or self.is_solid else self.cutout)

    def _open_failed(self, message: str) -> None:
        self._busy = None
        self.home.show_busy(None)
        self.home.note.say(message)
        self.show_home()

    def find_missing(self, path: Path) -> None:
        answer = self.ask(f"“{path.stem}” isn’t there any more", f"It was in {path.parent}. It may have been moved, renamed or deleted.",
                          {"find": "Find it…", "remove": "Remove from this list", "cancel": "Cancel"})  # fmt: skip
        if answer == "remove":
            self._forget(path)
        elif answer == "find":
            found = self._pick_file(f"Find “{path.stem}”", f"Mouse projects (*{SUFFIX})", "projects")
            if found:
                self._forget(path)
                self.open_project(found)

    def _forget(self, path: Path) -> None:
        self.settings.remove_recent(path)
        self.show_home()

    # Saving

    def save(self, then: Callable[[], None] | None = None) -> None:
        if self.document is None or self._busy or not self.document.content.photo:
            return
        self._commit()
        if self.document.path is None:
            self.save_as(then)
        elif self.document.is_changed or not self.document.path.is_file():
            self._save_to(self.document.path, then)
        elif then:
            then()

    def save_as(self, then: Callable[[], None] | None = None) -> None:
        if self.document is None or self._busy or not self.document.content.photo:
            return
        self._commit()
        folder = self.settings.save_folder("projects", Path.home() / "Documents")
        name = "".join("-" if c in '<>:"/\\|?*' else c for c in self.document.name)
        chosen, _ = QFileDialog.getSaveFileName(self, "Save project", str(folder / f"{name}{SUFFIX}"), f"Mouse projects (*{SUFFIX})")
        if not chosen:
            return
        path = Path(chosen)
        if path.suffix.lower() != SUFFIX:
            path = path.with_name(path.name + SUFFIX)
            if path.exists() and self.ask(f"Replace “{path.name}”?", "A project with this name is already there.",
                                          {"replace": "Replace it", "cancel": "Cancel"}) != "replace":  # fmt: skip
                return
        self.settings.set("projects folder", str(path.parent))
        self._save_to(path, then)

    def _save_to(self, path: Path, then: Callable[[], None] | None) -> None:
        document, still = self.document, copy.copy(self.document)

        def work(task: Task):
            revision = save_project(still, path)
            return revision, _thumbnail(still)

        def done(result) -> None:
            self._busy = None
            document.path, (document.saved_revision, thumbnail) = path, result
            document._autosaved_revision = -1  # so that recovery knows it is saved
            document.autosave()
            self.settings.add_recent(path, thumbnail)
            self._show_name()
            if then:
                then()

        def failed(message: str) -> None:
            self._busy = None
            self._show_name()
            self.show_problem(message, "Your project wasn’t saved")

        self._busy = Task(work)
        self._busy.done.connect(done)
        self._busy.failed.connect(failed)
        self._busy.start()
        self.title.show_name(f"{path.stem}  •  Saving…")

    def autosave(self) -> None:
        if self.document is None or not self.document.content.photo:
            return
        try:
            self.document.autosave()
        except OSError:
            log.exception("autosave failed")

    # Recovery

    def _offer_recovery(self) -> None:
        """Look for working folders that no running Mouse is using."""
        self.home.recovery.hide()
        for folder in sorted(data_folder("unsaved").iterdir()):
            if not folder.is_dir():
                continue
            lock = QLockFile(str(folder / "open.lock"))
            lock.setStaleLockTime(0)
            if not lock.tryLock(0):
                continue  # open in another window
            lock.unlock()
            if (folder / NOTE_FILE).is_file():
                note = folder.with_name(f"{folder.name}.txt")
                os.replace(folder / NOTE_FILE, note)
                self._rescue(note)
            document = Document.recover(folder)
            if document is None:
                shutil.rmtree(folder, ignore_errors=True)
            else:
                self.home.recovery.offer(folder, document.name)
                return

    def _rescue(self, note: Path) -> None:
        """An export was cut off. Keep as much of the video as can be played; putting it together can take a while."""

        def done(saved: list[Path]) -> None:
            self._rescuing.discard(task)
            if saved:
                names = " and ".join(f"“{path.name}”" for path in saved)
                self.home.note.say(f"Mouse stopped while it was making a video. What was done is saved as {names}, in the same folder.")

        task = Task(lambda task: rescue(note))
        self._rescuing.add(task)
        task.done.connect(done)
        task.start()

    def _recover(self, folder: Path) -> None:
        document = Document.recover(folder)
        if document is None:
            self.home.note.say("That work could not be recovered.")
        else:
            self.home.recovery.hide()
            self._continue_with(document)

    def _drop_recovery(self, folder: Path) -> None:
        answer = self.ask("Delete this unsaved work?", "This can’t be undone.", {"cancel": "Keep it", "drop": "Delete it"})
        if answer == "drop":
            shutil.rmtree(folder, ignore_errors=True)
            self._offer_recovery()

    # Photos and recordings

    def _pick_file(self, title: str, kinds: str, memory: str) -> Path | None:
        folder = self.settings.get(f"{memory} folder", str, "") or str(Path.home())
        chosen, _ = QFileDialog.getOpenFileName(self, title, folder, kinds)
        if not chosen:
            return None
        self.settings.set(f"{memory} folder", str(Path(chosen).parent))
        return Path(chosen)

    def choose_photo(self) -> None:
        if self.is_real:
            path = self._pick_file("Choose a photo or a 3D model", f"Photos and 3D models ({_patterns(OBJECT_TYPES)})", "photos")
        else:
            path = self._pick_file("Choose a photo", f"Photos ({_patterns(PHOTO_TYPES)})", "photos")
        if path:
            self.use_photo(path)

    def _dropped_on_home(self, path: Path) -> None:
        if path.suffix.lower() == SUFFIX:
            self.open_project(path)
        elif not self._busy:
            self.new_project()
            self.use_photo(path)

    def use_photo(self, path: Path) -> None:
        if self.document is None or self._busy:
            return
        if self.cutout.has_own_changes and self.ask(
            "Use another photo?", "Your brush strokes belong to this photo, so they will be lost.", {"use": "Use another photo", "cancel": "Cancel"}
        ) != "use":  # fmt: skip
            return
        document = self.document

        def failed(message: str) -> None:
            self._busy = None
            self.photo.show_document(document)
            self.photo.show_problem(message)

        self.photo.show_opening(path.name)
        self._busy = Task(lambda task: document.copy_photo(path))
        self._busy.done.connect(self._photo_ready)
        self._busy.failed.connect(failed)
        self._busy.start()

    def _photo_ready(self, result) -> None:
        self._busy = None
        self.document.use_photo(*result)
        self.photo.show_document(self.document)
        self.voice.stage.show_photo(self.document.photo().rgb)
        self.cutout.show_document(None if self.is_solid else self.document)
        self.real.show_document(self.document)
        self.face.show_document(self.document)
        self.moods.show_document(self.document)
        self.export.show_document(self.document)
        self._show_name()

    def _use_front(self, photo) -> None:
        self.document.use_front(photo)
        self.voice.stage.show_photo(photo.rgb)
        self.real.show_document(self.document)
        self.export.show_document(self.document)
        self._show_name()

    def choose_voice(self) -> None:
        path = self._pick_file("Choose a recording", f"Recordings ({_patterns(VOICE_TYPES)})", "recordings")
        if path:
            self.voice.use_file(path)

    def choose_video(self) -> None:
        path = self._pick_file("Choose a video of yourself talking", f"Videos ({_patterns(VIDEO_TYPES)})", "videos of me")
        if path:
            self.voice.use_file(path)

    # Closing

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if QGuiApplication.platformName() == "cocoa":
            hide_system_title(int(self.winId()))

    def closeEvent(self, event) -> None:
        if self._busy:
            event.ignore()
            self._busy.done.connect(lambda: QTimer.singleShot(0, self.close))
            return
        if self.stack.currentWidget() is self.live and not self._leave_live():
            event.ignore()
            return
        if self.document is not None:
            event.ignore()
            self._leave_project(lambda: QTimer.singleShot(0, self.close))  # closing again only works after this event
            return
        self.settings.set("window", [self.width(), self.height()])
        self._autosave.stop()
        stop_all()
        event.accept()


def _patterns(types: tuple[str, ...]) -> str:
    return " ".join(f"*{t} *{t.upper()}" for t in types)


def _thumbnail(document: Document) -> bytes:
    rgb, mask, edges = document.photo().rgb, document.painted, document.content.edges
    if document.content.is_solid:
        return make_thumbnail(rgb, document.photo().alpha)
    if mask is not None and mask.any():
        mask = adjust_edges(mask, edges.smooth, edges.feather, edges.grow)
        return make_thumbnail(clean_edge_colours(rgb, mask), mask)
    return make_thumbnail(rgb, None)
