import threading
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mouse.core.errors import Cancelled, MouseError
from mouse.core.photo import load_photo
from mouse.cutout.edges import clean_edge_colours
from mouse.cutout.mask import adjust_edges
from mouse.cutout.model import MODELS, CutoutModel, has_clear_object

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
