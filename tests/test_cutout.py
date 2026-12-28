import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from mouse.core.errors import Cancelled, MouseError
from mouse.core.photo import load_photo
from mouse.cutout import service
from mouse.cutout.edges import clean_edge_colours
from mouse.cutout.find import find_object, tidy
from mouse.cutout.mask import adjust_edges
from mouse.cutout.model import MODELS, CutoutModel, has_clear_object
from mouse.cutout.sharpen import sharpen_edges

MODEL_FOLDER = Path(__file__).parents[1] / "assets" / "models"


def disc(size=400, radius=120, softness=6):
    y, x = np.mgrid[:size, :size]
    distance = np.hypot(x - size / 2, y - size / 2)
    return np.rint(np.clip((radius - distance) / softness + 0.5, 0, 1) * 255).astype(np.uint8)


def test_edges_lose_the_background_colour():
    mask = disc()
    alpha = mask[..., None] / 255
    orange, blue = np.array([220, 120, 40]), np.array([20, 60, 230])
    photo = np.rint(orange * alpha + blue * (1 - alpha)).astype(np.uint8)
    cleaned = clean_edge_colours(photo, mask).astype(int)
    edge = (mask > 25) & (mask < 230)
    before = np.abs(photo.astype(int)[edge] - orange).mean()
    after = np.abs(cleaned[edge] - orange).mean()
    assert before > 40 and after < 4
    assert (cleaned[mask == 255] == photo[mask == 255]).all()


def test_edge_controls():
    mask = disc()
    assert adjust_edges(mask) is mask
    area = lambda m: (m > 127).sum()
    assert area(adjust_edges(mask, grow=0.02)) > area(mask) > area(adjust_edges(mask, grow=-0.02))
    soft = lambda m: ((m > 10) & (m < 245)).sum()
    assert soft(adjust_edges(mask, feather=0.02)) > 2 * soft(mask)
    smoothed = adjust_edges(mask, smooth=0.01)
    assert abs(int(area(smoothed)) - int(area(mask))) < 0.02 * area(mask)


def test_shrinking_keeps_an_object_that_touches_the_photo_side():
    mask = np.zeros((200, 200), np.uint8)
    mask[100:] = 255
    assert (adjust_edges(mask, grow=-0.05)[-1] == 255).all()


def test_no_clear_object():
    assert has_clear_object(disc())
    assert not has_clear_object(np.zeros((100, 100), np.uint8))
    assert not has_clear_object(np.full((100, 100), 90, np.uint8))


def seen_small(truth, size=64):
    """What a model would answer: right, but at a low resolution."""
    height, width = truth.shape
    return np.clip(cv2.resize(cv2.resize(truth, (size, size), interpolation=cv2.INTER_AREA), (width, height), interpolation=cv2.INTER_CUBIC), 0, 1)


def thin_object():
    """A disc with four wires, on a background of another colour."""
    truth = disc(softness=1).astype(np.float32) / 255
    for x in (60, 120, 280, 340):
        truth[40:360, x : x + 5] = 1
    truth[200:204, 60:340] = 1
    noise = np.random.default_rng(1).normal(0, 3, (400, 400, 3))
    photo = np.array([200, 90, 40]) * truth[..., None] + np.array([70, 120, 160]) * (1 - truth[..., None]) + noise
    return truth, np.clip(photo, 0, 255).astype(np.uint8)


def test_edges_follow_the_full_size_photo():
    truth, photo = thin_object()
    soft = seen_small(truth)
    fitted = sharpen_edges(photo, soft, 64)
    assert np.abs(fitted - truth).mean() < 0.5 * np.abs(soft - truth).mean()
    empty = np.zeros((400, 400), np.float32)
    assert sharpen_edges(photo, empty, 64) is empty


def test_an_edge_never_moves_far():
    soft = seen_small(disc(softness=1).astype(np.float32) / 255, 200)
    stripes = np.zeros((400, 400, 3), np.uint8)
    stripes[:, ::14] = 255  # nothing to do with the object
    changed = np.abs(sharpen_edges(stripes, soft, 200) - soft) > 0.02
    assert not (changed & (cv2.dilate(((soft > 0.02) & (soft < 0.98)).astype(np.uint8), np.ones((7, 7))) == 0)).any()


def test_tidying_makes_the_inside_solid_and_drops_specks():
    soft = disc(softness=1).astype(np.float32) / 255
    soft[180:220, 180:220] = 0.7  # a ghostly patch inside
    soft[150, 150] = 0.1  # a pinhole
    soft[20:24, 20:24] = 1  # a speck
    soft[380:, :] = 0.3  # a faint shadow
    soft[240:260, 200:220] = 0  # a real hole, like a handle
    result = tidy(soft)
    assert (result[180:220, 180:220] == 1).all() and result[150, 150] == 1
    assert result[20:24, 20:24].max() == 0 and result[385:].max() == 0
    assert result[245:255, 205:215].max() == 0


def test_small_objects_get_a_second_closer_look():
    truth, photo = thin_object()
    big, wide = np.zeros((1200, 1600), np.float32), np.full((1200, 1600, 3), (70, 120, 160), np.uint8)
    big[500:900, 700:1100], wide[500:900, 700:1100] = truth, photo
    seen = []

    def look(rgb):
        seen.append(rgb.shape[:2])
        return seen_small(big if len(seen) == 1 else big[_where(rgb, wide)], 256)

    mask = find_object(wide, look, 256)
    assert seen[0] == (1200, 1600) and max(seen[1]) < 500 and len(seen) == 2
    assert np.abs(mask / 255 - big).mean() < 0.4 * np.abs(seen_small(big, 256) - big).mean()

    seen.clear()

    def confused(rgb):  # the closer look finds something else, so the first look is kept
        seen.append(1)
        return seen_small(big, 256) if len(seen) == 1 else np.zeros(rgb.shape[:2], np.float32)

    assert find_object(wide, confused, 256)[700, 900] == 255


def test_a_box_hides_the_wrong_object(monkeypatch):
    photo, kept = np.full((400, 600, 3), 200, np.uint8), np.zeros((400, 600), np.uint8)
    photo[:, 250:], kept[:, 250:] = (255, 0, 0), 255  # a big red thing that reaches into the box
    photo[100:300, 60:200] = 0
    seen = []

    def model(rgb, cancel):
        seen.append(rgb)
        return np.full(rgb.shape[:2], 255, np.uint8)

    monkeypatch.setattr(service, "_run_model", model)
    found = service.look_inside(photo, (40, 80, 300, 320), kept)
    assert (seen[0][..., 1] == seen[0][..., 0]).all()  # no red left
    assert found[200, 100] == 255 and found[:, 250:].max() == 0 and found[:60].max() == 0
    seen.clear()
    assert service.look_inside(photo, (220, 0, 600, 400), kept)[200, 400] == 255  # the box is around it, so it is wanted
    assert (seen[0][200, 200] == (255, 0, 0)).all()


def _where(piece, whole):
    """Where a piece of a photo came from."""
    height, width = piece.shape[:2]
    score = cv2.matchTemplate(whole, piece, cv2.TM_SQDIFF)
    row, column = np.unravel_index(score.argmin(), score.shape)
    return slice(row, row + height), slice(column, column + width)


def test_photo_transparency_rotation_and_names(tmp_path):
    folder = tmp_path / "फोटो ફોટો příliš žluťoučký"
    folder.mkdir()
    see_through = Image.new("RGBA", (60, 40), (255, 0, 0, 255))
    see_through.paste((0, 0, 0, 0), (0, 0, 30, 40))
    see_through.save(folder / "a b.png")
    photo = load_photo(folder / "a b.png")
    assert photo.alpha is not None and photo.alpha[0, 0] == 0 and photo.is_small
    turned = Image.new("RGB", (60, 40))
    exif = turned.getexif()
    exif[0x0112] = 6
    turned.save(folder / "c.jpg", exif=exif)
    photo = load_photo(folder / "c.jpg")
    assert photo.rgb.shape == (60, 40, 3) and photo.alpha is None


def test_bad_photos_give_clear_messages(tmp_path):
    (tmp_path / "bad.jpg").write_bytes(b"not a photo")
    for name in ("bad.jpg", "missing.jpg"):
        with pytest.raises(MouseError, match=name):
            load_photo(tmp_path / name)


@pytest.mark.parametrize("name", MODELS)
def test_model_finds_a_simple_object_and_can_be_cancelled(name):
    if not (MODEL_FOLDER / MODELS[name].file_name).is_file():
        pytest.skip("model not downloaded")
    model = CutoutModel(name, MODEL_FOLDER)
    alpha = disc(softness=2)[..., None] / 255
    photo = (np.array([200, 60, 40]) * alpha + np.array([225, 228, 230]) * (1 - alpha)).astype(np.uint8)
    mask = model.find_object(photo)
    assert mask.shape == (400, 400) and mask[200, 200] > 240 and mask[5, 5] < 15
    timer = threading.Timer(0.3, model.cancel)
    timer.start()
    started = time.monotonic()
    with pytest.raises(Cancelled):
        model.find_object(photo)
    assert time.monotonic() - started < 3
