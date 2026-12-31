"""Finding a face, straightening it, and putting it on an object. The faces are drawn."""

import math
import subprocess
import sys

import numpy as np
import pytest
from drawn_face import draw_face

from mouse.render.live import LiveRenderer, LookSettings
from mouse.tracking.face import LIPS, RIGHT_EYE, FaceTracker, head_shape
from mouse.tracking.steady import LIMIT, HeadMovement, Hold, OneEuro, angles, soft_limit


@pytest.fixture(scope="module")
def tracker():
    return FaceTracker()


def find(tracker, **how):
    tracker._area = None
    face = tracker.track(draw_face(**how), 0.0)
    assert face is not None, how
    return face


def test_the_head_shape_has_no_holes():
    head = head_shape()
    assert head.points.shape == (468, 3) and head.triangles.max() == 467
    corners = {tuple(sorted(t)) for t in head.triangles.tolist()}
    assert len(corners) == len(head.triangles) == 2 * 468 - 2 - 36  # a sheet with 36 points round its edge and no gaps


@pytest.mark.parametrize("skin", [(244, 208, 180), (224, 172, 140), (150, 100, 72), (92, 58, 42), (58, 38, 30)])
def test_points_are_right_for_every_skin(tracker, skin):
    face = find(tracker, skin=skin, mouth=0.6)
    assert np.abs(face.points[list(RIGHT_EYE)].mean(axis=0) - (578, 342)).max() < 6
    assert np.abs(face.points[list(LIPS)].mean(axis=0) - (640, 498)).max() < 8


def test_mouth_and_eyes_open_and_close(tracker):
    gap = lambda face: np.linalg.norm(face.straight[13] - face.straight[14])  # noqa: E731
    eye = lambda face: np.linalg.norm(face.straight[159] - face.straight[145])  # noqa: E731
    assert gap(find(tracker, mouth=0)) < 0.3 < 1.2 < gap(find(tracker, mouth=1))
    assert eye(find(tracker, blink=1)) < 0.5 < 1.0 < eye(find(tracker, blink=0))


@pytest.mark.parametrize("turn", [-25, 0, 20])
def test_a_tilted_head_gives_the_same_straight_face(tracker, turn):
    level, tilted = find(tracker, mouth=0.5), find(tracker, mouth=0.5, turn=turn)
    assert angles(tilted.turn)[2] == pytest.approx(-turn, abs=3)
    assert np.abs(level.straight[list(LIPS), :2] - tilted.straight[list(LIPS), :2]).max() < 0.7
    assert np.abs(tilted.to_picture(tilted.straight) - tilted.points).max() < 1e-6


def test_no_face(tracker):
    tracker._area = None
    assert tracker.track(np.full((480, 640, 3), 128, np.uint8), 0.0) is None
    assert tracker.track(np.random.default_rng(1).integers(0, 255, (480, 640, 3), np.uint8), 0.0) is None


def test_smoothing_calms_shaking_but_follows_quick_moves():
    calm, noise = OneEuro(1.2, 0.05), np.random.default_rng(1).normal(0, 0.3, 200)
    shown = [float(calm(np.array([v]), i / 30)[0]) for i, v in enumerate(noise)]
    assert np.std(shown[50:]) < np.std(noise[50:]) * 0.5
    quick = [float(calm(np.array([40.0]), (200 + i) / 30)[0]) for i in range(8)]
    assert quick[4] > 32


def test_a_lost_face_never_jumps(tracker):
    level, tilted = find(tracker), find(tracker, turn=18)
    head, shown = HeadMovement(), []
    for i in range(240):  # straight, tilted, gone from 2 to 5 seconds, then back
        now = i / 30
        face = None if 2 < now < 5 else level if now < 0.5 else tilted
        head.update(face, 720, now)
        shown.append(head.at(now).lean)
    steps = np.abs(np.diff(shown))
    assert steps[60:].max() < 3.5  # while it is lost, and as it returns
    assert abs(shown[140]) < 0.01 and abs(shown[-1]) > 12


def test_turning_eases_into_its_limit():
    values = [soft_limit(v, LIMIT) for v in range(0, 90)]
    assert values[5] == pytest.approx(5, abs=0.2) and max(values) < LIMIT and all(b > a for a, b in zip(values, values[1:]))


@pytest.fixture(scope="module")
def renderer():
    y, x = np.mgrid[:400, :500]
    mask = ((((x - 250) / 220) ** 2 + ((y - 200) / 170) ** 2 < 1) * 255).astype(np.uint8)
    rgb = np.zeros((400, 500, 3), np.uint8)
    rgb[:] = (190, 150, 90)
    return LiveRenderer(rgb, mask, 640, 480)


def fresh(renderer):
    from mouse.render.live import KINDS

    renderer._skins, renderer._places = [OneEuro(0.8, 0) for _ in KINDS], [OneEuro(0.9, 0.25) for _ in KINDS]


@pytest.mark.parametrize("hold", [Hold(), Hold(side=23, nod=-15, lean=20, right=0.1), Hold(side=-23, nod=18, up=-0.1, nearer=1.15)])
@pytest.mark.parametrize("middle", [None, (0.1, 0.2), (0.95, 0.5)])
def test_the_face_never_shows_outside_the_object(tracker, renderer, hold, middle):
    settings = LookSettings(middle=middle, size=1.3)
    renderer.fade_face(0)
    without = renderer.draw(hold, settings).copy()
    fresh(renderer)
    renderer.show_face(draw_face(mouth=1), find(tracker, mouth=1), settings)
    with_face = renderer.draw(hold, settings)
    assert np.abs(with_face.astype(int) - without).max() > 40 or middle  # there really is a face
    assert (with_face[..., 3] == without[..., 3]).all()  # exactly the same outline
    assert (with_face[..., :3] <= with_face[..., 3:].astype(int) + 1).all()  # colours are ready-multiplied: no bright edge
    assert without[0, 0, 3] == 0 and without[240, 320, 3] == 255


@pytest.mark.parametrize("skin", [(244, 208, 180), (150, 100, 72), (92, 58, 42)])
def test_skin_takes_the_colour_of_the_object(tracker, renderer, skin):
    """No grey, green or pink stains: beside the eyes and the mouth, only the object's own colour is left."""
    settings = LookSettings(match=1.0, nose=0)
    fresh(renderer)
    renderer.show_face(draw_face(skin=skin, blink=1), find(tracker, skin=skin, blink=1), settings)
    made = renderer.draw(Hold(), settings)[..., :3].astype(float)
    renderer.fade_face(0)
    own = renderer.draw(Hold(), settings)[..., :3].astype(float)
    colour = lambda p: p / np.maximum(p.sum(axis=-1, keepdims=True), 60)  # noqa: E731
    stain = np.abs(colour(made) - colour(own)).max(axis=-1)[:225]  # above the mouth
    assert np.percentile(stain, 99.5) < 0.045
    assert math.isfinite(stain.max())


def test_mouse_never_loads_mediapipes_reporting():
    code = "import sys, mouse.tracking.face as f; f.FaceTracker(); sys.exit('mediapipe' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_onnx_runtime_sends_nothing(tmp_path):
    """From 1.29 on it has a part that sends usage reports to Microsoft. That part must not be there at all."""
    from pathlib import Path

    from mouse.core.onnx import onnxruntime

    parts = [p for p in Path(onnxruntime.__file__).parent.rglob("*") if p.suffix in {".so", ".dylib", ".dll", ".pyd"}]
    assert parts and not [p.name for p in parts if any(word in p.read_bytes() for word in (b"cpp-client-telemetry", b"Microsoft12Applications", b"ORT_DISABLE_TELEMETRY"))]
    code = "import numpy as np; from mouse.tracking.face import FaceTracker; FaceTracker().track(np.zeros((480, 640, 3), np.uint8), 0.0)"
    import os

    home = {name: str(tmp_path) for name in ("HOME", "APPDATA", "LOCALAPPDATA", "USERPROFILE")}
    subprocess.run([sys.executable, "-c", code], check=True, env={**os.environ, **home})
    left = [p for p in tmp_path.rglob("*") if p.is_file() and "mouse" not in str(p.relative_to(tmp_path)).lower()]
    assert not left  # no identity number, no waiting reports
