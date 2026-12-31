"""The tests run without a real window, so what only happens on a real Mac is asked for here."""

import ast
import os
from collections import Counter
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtGui import QGuiApplication  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from mouse.app.settings import Settings  # noqa: E402
from mouse.ui import window as window_file  # noqa: E402


@pytest.fixture(scope="module")
def application():
    yield QApplication.instance() or QApplication([])


def test_showing_the_window_on_a_mac(application, monkeypatch, tmp_path):
    monkeypatch.setenv("MOUSE_DATA", str(tmp_path))
    asked = []
    monkeypatch.setattr(window_file, "hide_system_title", asked.append)
    made = window_file.Window(Settings())
    monkeypatch.setattr(QGuiApplication, "platformName", lambda: "cocoa")
    made.show()
    assert asked == [int(made.winId())]
    made.close()


def test_no_name_is_defined_twice_in_a_file():
    for path in Path(window_file.__file__).parents[1].rglob("*.py"):
        names = Counter()
        for part in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(part, ast.ImportFrom):
                names.update(alias.asname or alias.name for alias in part.names)
            elif isinstance(part, (ast.FunctionDef, ast.ClassDef)):
                names[part.name] += 1
        twice = [name for name, count in names.items() if count > 1]
        assert not twice, f"{path.name} defines {twice} twice"
