"""Starts the app."""

import sys
from pathlib import Path


def main() -> int:
    from mouse.cutout.service import WORKER_FLAG

    if sys.argv[1:2] == [WORKER_FLAG]:
        from mouse.cutout.worker import main as find_object

        return find_object(sys.argv[2:])

    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from mouse.app.logs import start_logging
    from mouse.app.settings import Settings
    from mouse.ui import theme
    from mouse.ui.icons import app_icon
    from mouse.ui.window import Window

    application = QApplication(sys.argv)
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
    return application.exec()
