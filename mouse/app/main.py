"""Starts the app."""

import sys
from pathlib import Path


def main() -> int:
    from mouse.cutout.service import WORKER_FLAG

    if sys.argv[1:2] == [WORKER_FLAG]:
        from mouse.cutout.worker import main as find_object

        return find_object(sys.argv[2:])

    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtWidgets import QApplication

    from mouse.app.logs import start_logging
    from mouse.app.settings import Settings
    from mouse.ui import theme
    from mouse.ui.icons import app_icon
    from mouse.ui.window import Window

    class Application(QApplication):
        """A Mac doesn't put a double-clicked project in sys.argv: it sends it, perhaps while Mouse is still starting."""

        window, waiting = None, None

        def event(self, event) -> bool:
            if event.type() == QEvent.Type.FileOpen and event.file().lower().endswith(".mouse"):
                self.waiting = Path(event.file())
                self.open_waiting()
                return True
            return super().event(event)

        def open_waiting(self) -> None:
            if self.window is not None and self.waiting is not None:
                path, self.waiting = self.waiting, None
                self.window.open_project(path)

    application = Application(sys.argv)
    application.setApplicationName("Mouse")
    application.setStyle("Fusion")
    application.styleHints().setTabFocusBehavior(Qt.TabFocusBehavior.TabFocusAllControls)
    application.setWindowIcon(app_icon())
    theme.load_fonts()
    settings = Settings()
    theme.choose(settings.theme)
    window = Window(settings)
    start_logging(window.show_problem)
    window.show()
    if len(sys.argv) > 1 and Path(sys.argv[1]).suffix == ".mouse":
        window.open_project(Path(sys.argv[1]))
    elif settings.plays_opening and not theme.reduced_motion():
        window.play_opening()
    application.window = window
    application.open_waiting()
    return application.exec()
