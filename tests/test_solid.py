"""3D objects: reading .glb files, turning them, and keeping the face on them."""

import json
import struct

import numpy as np
import pytest
from conftest import needs_card
from drawn_face import draw_face
from glb import make_mug, mug_picture, write_glb

from mouse.core.errors import MouseError
from mouse.core.model import load_model
from mouse.core.photo import load_photo
from mouse.film.film import Film
from mouse.film.head import STEPS, make_track
from mouse.render.live import LookSettings
from mouse.render.solid import SolidRenderer
from mouse.tracking.face import FaceTracker
from mouse.tracking.steady import SOLID_LIMIT, Hold, hold_of


@pytest.fixture(scope="module")
def mug(tmp_path_factory):
    return make_mug(tmp_path_factory.mktemp("mug") / "મારો hrnek.glb")


@pytest.fixture(scope="module")
def solid(mug):
    return load_photo(mug, (-25, 5)).solid


@pytest.fixture(scope="module")
def renderer(solid):
    made = SolidRenderer(solid, 480, 480)
    picture = draw_face(mouth=1)
    made.show_face(picture, FaceTracker().track(picture, 0.0), LookSettings())
    yield made
    made.release()


def square(z=0.0, size=1.0):
    return {"points": np.array([[-size, -size, z], [size, -size, z], [size, size, z], [-size, size, z]]), "faces": np.array([[0, 1, 2], [0, 2, 3]])}


def test_a_model_is_read_and_fits_in_its_view(mug, solid):
    model = load_model(mug)
    painted, plain = sorted(model.pieces, key=lambda piece: piece.picture is None)
    assert painted.picture.shape == (1024, 1024, 4) and plain.picture is None
    far = max(np.linalg.norm(p.corners[:, :3], axis=1).max() for p in model.pieces)
    assert far == pytest.approx(1, abs=1e-4)
    mask = solid.view.mask
    assert mask.any() and not mask[0].any() and not mask[-1].any() and not mask[:, 0].any() and not mask[:, -1].any()


def test_colours_come_out_as_the_model_has_them(mug):
    view = load_photo(mug).solid.view
    middle = np.argwhere(view.mask > 250).mean(axis=0).astype(int)
    assert np.abs(view.plain[middle[0], middle[1] - 60].astype(int) - np.median(mug_picture(), axis=(0, 1))).max() < 30


def test_parts_move_with_the_parts_they_belong_to(tmp_path):
    """A small square on an arm: moved, turned and made smaller by the nodes above it."""
    half = np.sqrt(0.5)
    nodes = [{"mesh": 0, "children": [1]}, {"translation": [3, 0, 0], "rotation": [0, 0, half, half], "children": [2]}, {"mesh": 1, "translation": [1, 0, 0], "scale": [0.5] * 3}]
    model = load_model(write_glb(tmp_path / "a.glb", [square(), square()], nodes))
    big, small = (p.corners[:, :3] for p in model.pieces)
    unit = np.ptp(big[:, 0]) / 2
    assert np.ptp(small[:, 0]) / unit == pytest.approx(1, abs=1e-4)
    assert (small.mean(axis=0) - big.mean(axis=0)) / unit == pytest.approx([3, 1, 0], abs=1e-4)  # one step along the turned arm is up


def test_the_face_follows_the_surface_and_hides_behind_it(renderer):
    look = LookSettings()

    def difference(side):
        renderer.fade_face(0)
        without = renderer.draw(Hold(side=side), look).copy()
        renderer.fade_face(1)
        with_face = renderer.draw(Hold(side=side), look)
        assert (with_face[..., 3] == without[..., 3]).all()  # exactly the same outline
        assert (with_face[..., :3] <= with_face[..., 3:].astype(int) + 1).all()
        return np.abs(with_face.astype(int) - without).max(axis=2) > 25

    ahead, side, behind = difference(0), difference(50), difference(180)
    assert ahead.sum() > 1500 and 200 < side.sum() < ahead.sum() and not behind.any()
    assert np.nonzero(side)[1].mean() > np.nonzero(ahead)[1].mean() + 40


def test_a_head_that_turns_far_turns_the_object_far():
    assert 45 < hold_of(np.array([60, 0, 0, 0, 0, 0]), SOLID_LIMIT).side < 60
    assert hold_of(np.array([60, 0, 0, 0, 0, 0])).side < 23


def test_the_object_stays_inside_the_picture_and_the_pointer_finds_its_place(solid):
    seconds = np.arange(0, 4, 1 / STEPS)
    places = np.column_stack([60 * np.sin(seconds * 3), 30 * np.sin(seconds * 5), 25 * np.sin(seconds * 2), 5 * np.sin(seconds), 5 * np.cos(seconds), 0.1 * np.sin(seconds)])
    head = make_track(seconds, places, 4)
    from mouse.core.project import RealFace

    film = Film(solid.view.rgb, solid.view.mask, RealFace(), head, NoActor, (64000, 16000), solid)
    renderer = film.renderer(360)
    try:
        for when in np.arange(0, 4, 0.25):
            alpha = renderer.straight(when)[..., 3]
            assert alpha.any() and not (alpha[0].any() or alpha[-1].any() or alpha[:, 0].any() or alpha[:, -1].any())
    finally:
        renderer.close()
    # A place on the front, seen while the object is turned, is found again under the pointer.
    from mouse.render.live import with_room
    from mouse.tracking.steady import rotation

    view, hold = solid.view, head.hold(0.5, 1.0, SOLID_LIMIT)
    rows, columns = np.nonzero(view.mask > 250)
    row, column = int(np.median(rows)), int(np.median(columns)) - 100
    flat = (np.array([column, row]) + 0.5 - 768) / 768 / 0.96
    points, away = solid._placed(np.array([[flat[0], -flat[1], view.depth[row, column]]]))
    held = rotation(hold) @ points[0]
    seen = held[:2] * away / (away - held[2]) * hold.nearer + (hold.right, hold.up)
    area = film.area
    spot = film.spot((seen[0] * 1000 - area.left()) / area.width(), (-seen[1] * 1000 - area.top()) / area.height(), 0.5)
    shape = with_room(view.mask, 0, view.mask).shape
    left, top = np.argwhere(view.mask > 0).min(axis=0)[::-1]
    pad = (np.array(shape[::-1]) - (np.ptp(np.nonzero(view.mask)[1]) + 1, np.ptp(np.nonzero(view.mask)[0]) + 1)) / 2
    assert np.abs(np.array(spot) * shape[::-1] - (np.array([column, row]) - (left, top) + pad)).max() < 14


class NoActor:
    def at(self, seconds):
        return None

    def close(self):
        pass


def broken(tmp_path, change):
    path = write_glb(tmp_path / "x.glb", [square()])
    data = path.read_bytes()
    size = struct.unpack_from("<I", data, 12)[0]
    text = json.loads(data[20 : 20 + size])
    change(text)
    made = json.dumps(text).encode()
    made += b" " * (-len(made) % 4)
    path.write_bytes(data[:12] + struct.pack("<II", len(made), 0x4E4F534A) + made + data[20 + size :])
    return path


@pytest.mark.parametrize("change", [
    lambda t: t["accessors"][0].update(count=10**6),
    lambda t: t["accessors"][0].update(byteOffset=-4),
    lambda t: t["bufferViews"][0].update(byteOffset=10**9),
    lambda t: t["nodes"].__setitem__(0, {"mesh": 7}),
    lambda t: t["nodes"].__setitem__(0, {"mesh": 0, "children": [0]}),
    lambda t: t["nodes"].__setitem__(0, {"mesh": 0, "scale": [0, 0, 0]}),
    lambda t: t["nodes"].__setitem__(0, {"mesh": 0, "translation": "far"}),
    lambda t: t.update(scenes=[]) or t.update(nodes=[]),
    lambda t: t["buffers"][0].update(uri="other.bin"),
    lambda t: t["buffers"][0].update(uri="../../etc/passwd"),
    lambda t: t.update(extensionsRequired=["KHR_draco_mesh_compression"]),
])  # fmt: skip
def test_damaged_and_unusual_models_are_explained(tmp_path, change):
    with pytest.raises(MouseError, match="“x.glb”"):
        load_model(broken(tmp_path, change))


def test_not_a_model_at_all(tmp_path, mug):
    for name, data in (("a.glb", b""), ("b.glb", b"glTF" + b"\0" * 40), ("c.glb", mug.read_bytes()[:50_000]), ("d.glb", b"\x89PNG" * 50)):
        (tmp_path / name).write_bytes(data)
        with pytest.raises(MouseError, match=name):
            load_model(tmp_path / name)
    with pytest.raises(MouseError, match="not found"):
        load_model(tmp_path / "no.glb")


@needs_card
def test_simple_graphics_without_smoothing_are_enough(solid, monkeypatch):
    """Some computers, such as those without a graphics card, look at only one spot of each pixel."""
    from mouse.render import live
    from mouse.render import solid as solid_drawing

    view = solid.view
    pictures = []
    for spots in (4, 0):
        monkeypatch.setattr(live, "smoothing", lambda gl: spots)
        monkeypatch.setattr(solid_drawing, "smoothing", lambda gl: spots)
        for make in (lambda: SolidRenderer(solid, 320, 180), lambda: live.LiveRenderer(view.plain, view.mask, 320, 180)):
            made = make()
            made.render(Hold(side=10), LookSettings())
            pictures.append(made.read_straight().astype(int))
            made.release()
    for smooth, simple in zip(pictures[:2], pictures[2:]):
        assert (smooth[..., 3] == 255).mean() > 0.05
        assert abs((smooth[..., 3] - simple[..., 3]).mean()) < 2


def test_graphics_that_are_too_old_are_explained(solid, monkeypatch):
    import moderngl

    def refuse(**_):
        raise ValueError("no")

    monkeypatch.setattr(moderngl, "create_standalone_context", refuse)
    with pytest.raises(MouseError, match="graphics"):
        SolidRenderer(solid, 320, 180)
