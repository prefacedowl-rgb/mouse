"""The Face Editor's changes, without a window."""

from dataclasses import replace

import numpy as np
import pytest

from mouse.core.face_editor import FaceEditor
from mouse.core.placing import CORNERS, HALF_SIZE, apply, can_be_drawn, full_matrix, part_quad, quad_to_quad, transform
from mouse.core.project import Part

WIDTH, HEIGHT = 900, 600
LIPS = 6


@pytest.fixture
def mask():
    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    mask[60:560, 200:700] = 255
    return mask


@pytest.fixture
def editor(mask):
    return FaceEditor(mask)


def quads(editor):
    return np.array([part_quad(p, WIDTH, HEIGHT) for p in editor.parts])


def gesture(editor, *changes):
    editor.begin()
    for change in changes:
        change()
    return editor.end()


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("corners", [(), ((0.2, 0.1), (-0.3, 0), (0, -0.2), (0.1, 0.1))])
def test_any_plane_change_moves_a_part_exactly(flip, corners):
    part = Part("eye", "L", 0.4, 0.5, 1.3, 20, 10, -8, flip, corners=corners)
    change = quad_to_quad([(0, 0), (900, 0), (900, 600), (0, 600)], [(30, 10), (820, 60), (800, 500), (10, 590)])
    moved = transform(part, change, WIDTH, HEIGHT)
    assert np.allclose(part_quad(moved, WIDTH, HEIGHT), apply(change, part_quad(part, WIDTH, HEIGHT)))
    inside = [(10, -20), (-30, 5)]
    before = apply(full_matrix(part, WIDTH, HEIGHT), inside)
    assert np.allclose(apply(full_matrix(moved, WIDTH, HEIGHT), inside), apply(change, before))


def test_dragging_a_corner_moves_only_that_corner(editor):
    editor.select([4])
    before = editor.frame.copy()
    gesture(editor, lambda: editor.drag_corner(1, 5, 5), lambda: editor.drag_corner(1, -12, 9))
    assert np.allclose(editor.frame[1], before[1] + (-12, 9))
    assert np.allclose(np.delete(editor.frame, 1, 0), np.delete(before, 1, 0))


@pytest.mark.parametrize("chosen", [[4], [2], [LIPS], range(7)])
@pytest.mark.parametrize("way", [(4000, 0), (0, 4000), (-4000, -4000), (900, -700)])
def test_a_corner_can_never_tear_a_part(editor, chosen, way):
    editor.select(chosen)
    for corner in range(4):
        gesture(editor, lambda: editor.drag_corner(corner, *way))
        assert all(can_be_drawn(p) for p in editor.parts) and np.isfinite(quads(editor)).all()


def test_tilting_the_whole_face_moves_every_part_together(editor):
    editor.select_all()
    old_frame, old = editor.frame.copy(), quads(editor)
    gesture(editor, lambda: editor.drag_corner(1, -60, 40))
    change = quad_to_quad(old_frame, editor.frame)
    assert np.allclose(quads(editor), [apply(change, q) for q in old], atol=1e-6)
    assert np.allclose(editor.frame[1], old_frame[1] + (-60, 40))
    editor.undo()
    assert np.allclose(quads(editor), old) and editor.frame == pytest.approx(old_frame)


def test_moving_a_group_stays_on_the_photo(editor):
    editor.select([4, 5])
    gap = editor.parts[5].x - editor.parts[4].x
    gesture(editor, lambda: editor.move(5000, -5000))
    assert max(p.x for p in editor.parts) == pytest.approx(1) and editor.parts[4].y == editor.parts[5].y == pytest.approx(0)
    assert editor.parts[5].x - editor.parts[4].x == pytest.approx(gap)


def test_snapping_lines_parts_up(editor):
    gesture(editor, lambda: editor.select([4]), lambda: editor.begin(), lambda: editor.move(3, 40))
    level = editor.parts[5].y * HEIGHT
    editor.begin()
    guides = editor.move(0, -37, snap=6)
    assert editor.parts[4].y == pytest.approx(editor.parts[5].y) and [(g.axis, round(g.at)) for g in guides] == [("y", round(level))]
    assert editor.move(0, -25, snap=6) == []
    editor.end()


def test_group_sliders_add_up_and_come_back(editor):
    editor.select_all()
    old = quads(editor)
    for name, value in (("size", 150), ("turn", 30), ("tilt", 12), ("lean", -9), ("turn", 0), ("lean", 0), ("tilt", 0), ("size", 100)):
        gesture(editor, lambda: editor.set_value(name, value))
        assert editor.value(name) == value
    assert np.allclose(quads(editor), old, atol=1e-6)


def test_group_turn_and_size_keep_plain_numbers(editor):
    editor.select_all()
    size, turn = editor.parts[0].size, editor.parts[0].turn
    gesture(editor, lambda: editor.set_value("size", 120))
    gesture(editor, lambda: editor.turn_by(29, snap=3))
    assert editor.parts[0].size == pytest.approx(size * 1.2) and editor.parts[0].turn == pytest.approx(turn + 30)
    assert all(p.corners == () for p in editor.parts)


def test_sizes_match_the_design_and_stop_at_its_limits(editor):
    shown = []
    for i in range(7):
        editor.select([i])
        shown.append(round(editor.value("size")))
    assert shown == [106, 106, 88, 88, 106, 106, 112]
    gesture(editor, lambda: editor.size_by(100))
    assert editor.value("size") == pytest.approx(220)
    gesture(editor, lambda: editor.size_by(0))
    assert editor.value("size") == pytest.approx(30)


def test_one_gesture_is_one_undo_step(editor):
    start = editor.parts
    editor.select([LIPS])
    gesture(editor, *[lambda i=i: editor.move(i, i) for i in range(20)])
    gesture(editor, lambda: editor.set_value("opacity", 40))
    assert not gesture(editor, lambda: editor.move(5, 0), lambda: editor.move(0, 0))  # back where it began
    end = editor.parts
    editor.undo(), editor.undo()
    assert editor.parts == start and not editor.history.can_undo
    editor.redo(), editor.redo()
    assert editor.parts == end and editor.selected == (LIPS,)


def test_mirror_one_part_and_the_whole_face(editor):
    editor.select([4])
    gesture(editor, lambda: editor.set_value("size", 150), lambda: editor.end(), lambda: editor.begin(), lambda: editor.set_value("turn", 20))
    gesture(editor, lambda: editor.drag_corner(0, -8, -5))
    editor.mirror()
    left, right = part_quad(editor.parts[4], WIDTH, HEIGHT), part_quad(editor.parts[5], WIDTH, HEIGHT)
    middle = np.array([(p.x * WIDTH, p.y * HEIGHT) for p in editor.parts[4:6]])
    flipped = (left - middle[0]) * (-1, 1) + middle[1]
    assert np.allclose(right[[1, 0, 3, 2]], flipped)
    editor.select([])
    before = editor.parts
    editor.mirror(), editor.mirror()
    assert np.allclose(quads(editor), [part_quad(p, WIDTH, HEIGHT) for p in before])


def test_ears_mirror_through_their_flip(editor):
    editor.select([0])
    gesture(editor, lambda: editor.drag_corner(0, -8, -5))
    editor.mirror()
    left, right = part_quad(editor.parts[0], WIDTH, HEIGHT), part_quad(editor.parts[1], WIDTH, HEIGHT)
    shift = np.array([(p.x * WIDTH, p.y * HEIGHT) for p in editor.parts[:2]])
    assert np.allclose(right, (left - shift[0]) * (-1, 1) + shift[1])  # both are drawn flipped, so corners keep their order


def test_add_duplicate_delete_and_names(editor):
    editor.select([4])
    editor.delete()
    assert len(editor.parts) == 6 and editor.selected == ()
    editor.add("eye")
    assert editor.name(6) == "Left eye" and editor.selected == (6,)
    editor.duplicate()
    assert editor.name(7) == "Left eye 2" and editor.parts[7].x > editor.parts[6].x
    editor.add("lips")
    lips = [p for p in editor.parts if p.kind == "lips"]
    assert len(lips) == 2 and (lips[0].x, lips[0].y) != (lips[1].x, lips[1].y)
    editor.select_all()
    editor.delete()
    assert editor.parts == ()
    editor.mirror(), editor.duplicate(), editor.reset()
    assert len(editor.parts) == 7
    for _ in range(6):
        editor.undo()
    assert len(editor.parts) == 7 and not editor.history.can_undo


def test_restacking(editor):
    kinds = [p.kind for p in editor.parts]
    editor.select([0, 1])
    assert editor.can_restack(1) and not editor.can_restack(-1)
    editor.restack(1)
    assert editor.selected == (1, 2) and editor.parts[0].kind == "brow"
    for _ in range(10):
        editor.restack(1)
    assert editor.selected == (5, 6) and not editor.can_restack(1)
    for _ in range(5):
        editor.undo()
    assert [p.kind for p in editor.parts] == kinds and not editor.history.can_undo


def test_restyling_uses_the_sets_own_colours(editor):
    editor.select([4])
    editor.recolour("#112233")
    editor.restyle(["eye"], "clay")
    assert [p.style for p in editor.parts] == [None] * 4 + ["clay"] * 2 + [None] and editor.parts[4].colour is None
    assert editor.style_of(["eye"], "paper") == "clay" and editor.style_of(["ear"], "paper") == "paper"
    assert editor.style_of(["eye", "ear"], "paper") is None


def test_a_changed_cutout_leaves_the_face_alone(editor, mask):
    parts = editor.parts
    mask = mask.copy()
    mask[:, :350] = 0
    editor.use_mask(mask)
    assert editor.parts == parts
    editor.reset()
    assert editor.parts != parts


def test_straighten(editor):
    editor.select([0, 1])
    assert not editor.is_tilted
    gesture(editor, lambda: editor.drag_corner(2, 9, 9))
    assert editor.is_tilted
    editor.straighten()
    assert not editor.is_tilted and all(p.corners == () for p in editor.parts)


def test_cancelling_a_gesture(editor):
    before = editor.parts
    editor.select([1])
    editor.begin()
    editor.move(30, 30)
    editor.cancel()
    assert editor.parts == before and not editor.history.can_undo


def test_corners_and_boxes_agree():
    assert len(CORNERS) == 4 and set(HALF_SIZE) == {"eye", "ear", "lips", "brow"}
    assert can_be_drawn(replace(Part("eye", "L", 0.5, 0.5, 1), corners=((0, 0),) * 4))
    assert not can_be_drawn(replace(Part("eye", "L", 0.5, 0.5, 1), corners=((2, 0), (-2, 0), (0, 0), (0, 0))))
