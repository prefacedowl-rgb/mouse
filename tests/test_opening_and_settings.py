"""The opening animation, Settings, the light and dark theme, and the ring that shows where the keyboard is."""

from pathlib import Path

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog
from test_app import application, files, make_project, rest, until, window  # noqa: F401 (fixtures)

from mouse.app.settings import Settings
from mouse.ui import theme
from mouse.ui.opening import LEAVES
from mouse.ui.preferences import Preferences
from mouse.ui.widgets import Question


@pytest.fixture
def settings_window(window):
    made = Preferences(window, window.settings, has_graphics_card=True)
    made.show()
    yield made
    made.close()
    theme.choose("light")


# The opening


def test_the_opening_ends_by_itself_and_uncovers_home(window):
    window.play_opening()
    opening = window.opening
    ended = []
    opening.ended.connect(lambda: ended.append(True))
    assert opening.isVisible() and opening.geometry() == window.rect()
    window.resize(window.width() + 60, window.height())
    rest(50)
    assert opening.geometry() == window.rect()
    until(lambda: ended, LEAVES / 1000 + 5)
    assert window.childAt(window.rect().center()) is not opening


@pytest.mark.parametrize("skip", [lambda w: QTest.keyClick(w, Qt.Key.Key_Space), lambda w: QTest.mouseClick(w, Qt.MouseButton.LeftButton)])
def test_a_key_or_click_skips_the_opening(window, skip):
    window.play_opening()
    ended = []
    window.opening.ended.connect(lambda: ended.append(True))
    skip(window.opening)
    assert ended and window.stack.currentWidget() is window.home  # and it didn't press what lies underneath


def test_closing_during_the_opening(window):
    window.play_opening()
    window.close()
    rest(100)


def test_every_moment_of_the_opening_can_be_drawn(window):
    window.play_opening()
    opening = window.opening
    opening._timer.stop()
    for moment in range(0, LEAVES + 1, 50):
        opening.moment = moment
        assert not opening.grab().isNull()
    opening.finish()


# Settings


def test_settings_are_kept(window, settings_window, tmp_path, monkeypatch):
    folder = tmp_path / "Můj फ़ोल्डर"
    folder.mkdir()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a: str(folder))
    assert not settings_window.last_button.isVisible()
    settings_window.folder_button.click()
    settings_window.themes.option("dark").click()
    settings_window.qualities.option("4k").click()
    settings_window.graphics.click()
    settings_window.opening.click()
    assert folder.name in settings_window._folder.text() and settings_window.last_button.isVisible()
    kept = Settings()
    assert (kept.theme, kept.quality, kept.graphics_card, kept.plays_opening, kept.chosen_folder) == ("dark", "4k", False, False, folder)
    settings_window.last_button.click()
    assert Settings().chosen_folder is None


def test_the_theme_changes_at_once(window, settings_window):
    settings_window.themes.option("dark").click()
    dark = window.grab().toImage().pixelColor(5, 5)
    settings_window.themes.option("light").click()
    light = window.grab().toImage().pixelColor(5, 5)
    assert dark.name().upper() == theme.DARK.panel and light.name().upper() == theme.LIGHT.panel


def test_a_chosen_theme_does_not_follow_the_computer(application):
    hints = QApplication.styleHints()
    try:
        theme.choose("dark")
        hints.colorSchemeChanged.emit(Qt.ColorScheme.Light)
        assert theme.now().is_dark
        theme.choose("auto")
        hints.colorSchemeChanged.emit(Qt.ColorScheme.Dark)
        assert theme.now().is_dark
        hints.colorSchemeChanged.emit(Qt.ColorScheme.Light)
        assert not theme.now().is_dark
    finally:
        theme.choose("light")


def test_the_theme_can_change_again_and_again(window):
    try:
        for dark in [True, False] * 20:
            theme.choose("dark" if dark else "light")
            rest(5)
            assert theme.now().is_dark == dark
    finally:
        theme.choose("light")


def test_the_save_folder_is_used_and_a_missing_one_is_not(window, tmp_path):
    settings, chosen, last = window.settings, tmp_path / "chosen", tmp_path / "last"
    last.mkdir()
    settings.set("projects folder", str(last))
    settings.set("save folder", str(chosen))
    assert settings.save_folder("projects", Path.home()) == last  # its disk may be disconnected
    chosen.mkdir()
    assert settings.save_folder("projects", Path.home()) == settings.save_folder("videos", Path.home()) == chosen
    assert window.export._folder() == chosen


def test_damaged_settings_fall_back(window):
    for name, value in (("theme", "purple"), ("quality", "8k"), ("save folder", 5), ("graphics card", "yes"), ("opening", None)):
        window.settings.set(name, value)
    s = Settings()
    assert (s.theme, s.quality, s.chosen_folder, s.graphics_card, s.plays_opening) == ("auto", "1080p", None, True, True)


def test_a_new_project_uses_the_chosen_quality(window, files):
    window.settings.set("quality", "720p")
    make_project(window, files, voice=False)
    assert window.document.content.quality == "720p"


def test_a_new_empty_project_with_another_quality_closes_without_a_question(window):
    window.settings.set("quality", "4k")
    window.home.new_button.click()
    assert window.document.content.quality == "4k"
    window.close_project()  # a question would fail the test
    assert window.document is None


# The keyboard


def test_the_ring_is_shown_in_every_window(window):
    for made in (Preferences(window, window.settings, True), Question(window, "Save?", "Words", {"yes": "Yes", "no": "No"})):
        made.show()
        made.activateWindow()
        QTest.qWaitForWindowActive(made)
        QTest.keyClick(made, Qt.Key.Key_Tab)
        rest(30)
        around = made.focusWidget()
        assert made.ring.isVisible() and made.ring.geometry().center() == around.mapTo(made, around.rect().center())
        QTest.mouseClick(made, Qt.MouseButton.LeftButton, pos=QPoint(2, 2))
        assert not made.ring.isVisible()
        made.close()
