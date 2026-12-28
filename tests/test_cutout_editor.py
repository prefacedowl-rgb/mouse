"""Brushes, edge controls, undo and redo on the cut-out."""

import numpy as np
import pytest

from mouse.core.document import Edges
from mouse.cutout.editor import CutoutEditor, finish

EDGES = [Edges(), Edges(0.01, 0.005, 0.01), Edges(0, 0.01, -0.02)]


@pytest.fixture
def scene():
    rows, columns = np.mgrid[:300, :400]
    mask = np.clip(100 - np.hypot(rows - 150, columns - 200) + 0.5, 0, 1)
    rgb = mask[..., None] * (220, 120, 40) + (1 - mask[..., None]) * (30, 160, 60)
    rgb += np.random.default_rng(1).normal(0, 6, rgb.shape)
    return np.clip(rgb, 0, 255).astype(np.uint8), np.rint(mask * 255).astype(np.uint8)


def editor_of(scene, edges=Edges()):
    rgb, mask = scene
    return CutoutEditor(rgb, mask, mask, edges)


def paint(editor, keep, *points, radius=20, softness=0.5):
    editor.start_stroke(keep, radius, softness)
    for point in points:
        editor.stroke_to(*point)
    return editor.end_stroke()


def test_erase_and_keep(scene):
    editor = editor_of(scene)
    paint(editor, False, (200, 150), (260, 150))
    assert editor.mask[150, 200] == editor.mask[150, 230] == editor.mask[150, 260] == 0  # no gaps between points
    assert editor.mask[150, 130] == 255
    paint(editor, True, (30, 30))
    assert editor.mask[30, 30] == 255 and editor.mask[30, 80] == 0


def test_softness(scene):
    for softness, softest in ((0.0, 3), (1.0, 40)):
        editor = editor_of(scene)
        paint(editor, False, (200, 150), radius=40, softness=softness)
        row = editor.mask[150, 200:245]
        partly = int(((row > 5) & (row < 250)).sum())
        assert partly <= 3 if softness == 0 else partly > 25
        assert (np.diff(row.astype(int)) >= 0).all()


def test_going_over_one_spot_in_one_stroke_does_not_build_up(scene):
    once, many = editor_of(scene), editor_of(scene)
    paint(once, False, (200, 150))
    paint(many, False, *[(200, 150)] * 9)
    assert (once.painted == many.painted).all()


@pytest.mark.parametrize("edges", EDGES)
def test_local_updates_match_doing_everything_again(scene, edges):
    """Only the area around a stroke is worked out again, and the result must be the same."""
    editor = editor_of(scene, edges)
    for keep, points in ((False, [(110, 150), (140, 200)]), (True, [(5, 5), (60, 90)]), (False, [(399, 299), (300, 150)])):
        paint(editor, keep, *points)
    colours, mask = finish(editor.rgb, editor.painted, edges)
    assert np.abs(mask.astype(int) - editor.mask).max() <= 1
    visible = mask > 8
    assert np.abs(colours.astype(int) - editor.colours)[visible].max() <= 2


@pytest.mark.parametrize("edges", EDGES)
def test_undo_and_redo_are_exact(scene, edges):
    editor = editor_of(scene, edges)
    states = [(editor.painted.copy(), editor.edges)]

    def note():
        states.append((editor.painted.copy(), editor.edges))

    paint(editor, False, (200, 150), (250, 180)), note()
    editor.set_edges(Edges(0.02), before=editor.edges), note()
    paint(editor, True, (20, 20)), note()
    editor.replace(np.zeros_like(editor.painted), np.zeros_like(editor.painted), Edges()), note()
    editor.reset(), note()
    for painted, wanted in reversed(states[:-1]):
        editor.history.undo()
        assert (editor.painted == painted).all() and editor.edges == wanted
    assert not editor.history.can_undo and (editor.automatic == scene[1]).all()
    for painted, wanted in states[1:]:
        editor.history.redo()
        assert (editor.painted == painted).all() and editor.edges == wanted


def test_reset_goes_back_to_the_automatic_cutout(scene):
    editor = editor_of(scene, Edges(0.01))
    paint(editor, False, (200, 150))
    editor.reset()
    assert (editor.painted == scene[1]).all() and editor.edges == Edges()


def test_a_slider_drag_is_one_undo_step(scene):
    editor = editor_of(scene)
    for grow in (0.001, 0.002, 0.003):
        editor.set_edges(Edges(grow=grow))
    editor.set_edges(Edges(grow=0.003), before=Edges())
    editor.history.undo()
    assert editor.edges == Edges() and not editor.history.can_undo


def test_the_photo_and_given_masks_are_never_changed(scene):
    rgb, mask = scene[0].copy(), scene[1].copy()
    editor = editor_of(scene)
    paint(editor, False, (200, 150))
    paint(editor, True, (0, 0))
    assert (scene[0] == rgb).all() and (scene[1] == mask).all()


def test_strokes_outside_the_photo_do_nothing(scene):
    editor = editor_of(scene)
    assert paint(editor, True, (-500, -500), (-400, 900)) is None and not editor.history.can_undo


def test_hand_painting_from_nothing(scene):
    rgb = scene[0]
    empty = np.zeros(rgb.shape[:2], np.uint8)
    editor = CutoutEditor(rgb, empty, empty)
    paint(editor, True, (150, 150), (250, 150), radius=30, softness=0)
    assert editor.mask[150, 200] == 255 and (editor.colours[150, 200] == rgb[150, 200]).all()
