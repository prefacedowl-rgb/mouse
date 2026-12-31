from dataclasses import replace

import numpy as np
import pytest

from mouse.animation.moods import MOODS, MoodSpan
from mouse.core.errors import MouseError
from mouse.core.paths import FACE_SETS
from mouse.render.face_set import load_face_set, parse_path
from mouse.render.renderer import SHAPE_RATIOS, Framing, Renderer, render_frame

MOMENTS = [i / 10 for i in range(0, 62, 2)] + [1.1, 1.2, 1.3]


def test_same_inputs_same_pixels(project):
    first = render_frame(project, 1.2, 360)
    renderer = Renderer(project, 360)
    renderer.straight(4.0)
    assert (renderer.straight(1.2) == first).all()


@pytest.mark.parametrize("shape", SHAPE_RATIOS)
def test_nothing_is_cut_off(project, shape):
    moods = tuple(MoodSpan(i * 0.88, (i + 1) * 0.88, mood) for i, mood in enumerate(MOODS))
    project = replace(project, moods=moods)
    renderer = Renderer(project, 360, Framing(shape))
    assert renderer.width % 2 == renderer.height % 2 == 0 and min(renderer.width, renderer.height) == 360
    for moment in MOMENTS:
        alpha = renderer.straight(moment)[..., 3]
        assert not (alpha[0].any() or alpha[-1].any() or alpha[:, 0].any() or alpha[:, -1].any())


def test_parts_that_reach_past_the_object_stay_solid(project):
    renderer = Renderer(replace(project, bounce=0.0), 360)
    parts = [replace(p, x=x) for p, x in zip((q for q in project.parts if q.kind == "eye"), (0.24, 0.76))]
    renderer = Renderer(replace(project, bounce=0.0, parts=tuple(parts)), 360)
    height, width = project.mask.shape
    outside = 0
    for part in parts:
        x, y = part.x * width, part.y * height
        outside += project.mask[int(y), int(x)] == 0
        point = renderer._to_frame.mapXY(x, y)
        assert renderer.straight(0)[int(point.y()), int(point.x()), 3] == 255
    assert outside == 2


def test_shadows_never_fall_on_the_empty_area(project):
    def alpha(strength):
        parts = tuple(replace(p, shadow=strength) for p in project.parts)
        return Renderer(replace(project, parts=parts), 360).straight(0)

    without, with_shadow = alpha(0.0), alpha(1.0)
    assert (without[..., 3] == with_shadow[..., 3]).all()
    assert (without != with_shadow).any()


def test_edges_keep_the_object_colour(project):
    frame = Renderer(replace(project, parts=()), 360).straight(1.2).astype(int)
    edge = (frame[..., 3] > 40) & (frame[..., 3] < 215)
    assert edge.any()
    assert np.abs(frame[edge][:, :3] - (230, 140, 40)).max() <= 8


def test_no_bounce_means_no_movement(project):
    still = Renderer(replace(project, bounce=0.0, parts=()), 360)
    moving = Renderer(replace(project, parts=()), 360)
    assert (still.straight(0) == still.straight(1.2)).all()
    assert (moving.straight(0) != moving.straight(1.2)).any()


@pytest.mark.parametrize("folder", sorted(FACE_SETS.iterdir()), ids=lambda p: p.name)
def test_face_sets_load_and_draw(project, folder):
    assert load_face_set(folder).name
    pictures = {Renderer(replace(project, face_set=folder.name), 240).straight(t).tobytes() for t in (0, 1.2)}
    assert len(pictures) == 2


def test_broken_face_sets_say_what_is_missing(tmp_path):
    (tmp_path / "face.json").write_text('{"parts": {"eye": {}, "lips": {"mouths": {"A": {}}}}}')
    with pytest.raises(MouseError, match="brow, mouth shape B"):
        load_face_set(tmp_path)
    with pytest.raises(ValueError):
        parse_path("M0 0a5 5 0 0 1 3 3")
