"""Saving, opening, autosave and recovery."""

import json
import zipfile
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
import soundfile

from mouse.animation.moods import MoodSpan
from mouse.core.document import Document, Edges
from mouse.core.errors import MouseError
from mouse.core.history import History
from mouse.core.project import Framing, default_face
from mouse.core.project_file import VERSION, make_thumbnail, open_project, save_project

NAME = "mluvící krabice बोलता डिब्बा બોક્સ"


@pytest.fixture
def photo(tmp_path):
    picture = np.random.default_rng(1).integers(0, 255, (240, 320, 3), np.uint8)
    path = tmp_path / f"{NAME}.png"
    path.write_bytes(cv2.imencode(".png", picture)[1].tobytes())
    return path


@pytest.fixture
def document(tmp_path, photo):
    document = Document.new(tmp_path / "work")
    document.use_photo(*document.copy_photo(photo))
    soundfile.write(tmp_path / "můj hlas.wav", np.random.default_rng(1).normal(0, 0.1, 4000), 8000)
    mask = np.zeros((240, 320), np.uint8)
    mask[40:200, 60:260] = 255
    painted = mask.copy()
    painted[40:60, 60:80] = 90
    parts = (replace(default_face(mask)[0], colour="#2F6468", tilt=12.5, style="clay", opacity=0.4, corners=((0.1, 0), (0, -0.2), (0.05, 0), (0, 0))), *default_face(mask)[1:])
    document.update(voice=document.copy_voice(tmp_path / "můj hlas.wav"), language="hi", edges=Edges(0.004, 0.002, -0.003), parts=parts,
                    face_set="toon", moods=(MoodSpan(0, 1.25, "happy"), MoodSpan(1.25, 3, "sad")), blinking=0.1, bounce=0.0, seed=7)  # fmt: skip
    document.set_masks(mask, painted)
    return document


def assert_same(a: Document, b: Document):
    without = {"photo": None, "voice": None}
    assert replace(a.content, **without) == replace(b.content, **without)
    for kind in ("photo", "voice"):
        x, y = getattr(a.content, kind), getattr(b.content, kind)
        assert x.name == y.name and a.media_path(x).read_bytes() == b.media_path(y).read_bytes()
    assert (a.automatic == b.automatic).all() and (a.painted == b.painted).all()


def rewrite(path: Path, change=None, **files):
    """Make a changed copy of a project: edit its JSON, or replace files inside it."""
    with zipfile.ZipFile(path) as archive:
        inside = {name: archive.read(name) for name in archive.namelist()}
    if change:
        data = json.loads(inside["project.json"])
        change(data)
        inside["project.json"] = json.dumps(data).encode()
    inside.update({name.replace("__", "."): data for name, data in files.items()})
    target = path.with_name("changed.mouse")
    with zipfile.ZipFile(target, "w") as archive:
        for name, data in inside.items():
            if data is not None:
                archive.writestr(name, data)
    return target


def test_save_and_reopen_changes_nothing(document, photo, tmp_path):
    original = photo.read_bytes()
    target = tmp_path / f"{NAME}.mouse"
    document.saved_revision = save_project(document, target)
    assert not document.is_changed
    opened = open_project(target, tmp_path / "again")
    assert_same(document, opened)
    assert opened.name == NAME and not opened.is_changed
    assert opened.media_path(opened.content.photo).read_bytes() == original
    save_project(opened, tmp_path / "second.mouse")
    with zipfile.ZipFile(target) as a, zipfile.ZipFile(tmp_path / "second.mouse") as b:
        assert {n: a.read(n) for n in a.namelist()} == {n: b.read(n) for n in b.namelist()}
    assert not list(tmp_path.glob("*.part")) and not list(tmp_path.glob(".*.part"))


def test_a_project_with_only_a_photo(photo, tmp_path):
    document = Document.new(tmp_path / "work")
    document.use_photo(*document.copy_photo(photo))
    save_project(document, tmp_path / "a.mouse")
    opened = open_project(tmp_path / "a.mouse", tmp_path / "again")
    assert opened.content.voice is None and opened.painted is None


def test_version_1_projects_still_open(document, tmp_path):
    """They have no cut-out, and keep their face, moods and recording."""
    save_project(document, tmp_path / "a.mouse")

    def older(data):
        data["version"] = 1
        del data["cutout"], data["edges"]

    old = rewrite(tmp_path / "a.mouse", older, **{"cutout-automatic__png": None, "cutout-painted__png": None})
    opened = open_project(old, tmp_path / "again")
    assert opened.painted is None and opened.content.edges == Edges()
    assert opened.content.parts == document.content.parts and opened.content.moods == document.content.moods


def set_photo(name):
    return lambda data: data["photo"].update(file=name)


@pytest.mark.parametrize(
    "change",
    [set_photo("../photo.png"), set_photo("/etc/passwd"), set_photo("C:\\photo.png"), set_photo("photo.exe"), set_photo("photo/../../x.png"),
     set_photo("voice.wav"), set_photo("photo-12345678.png"), lambda d: d.update(version="2"), lambda d: d.update(version=0),
     lambda d: d.update(app="Other"), lambda d: d["face"]["parts"][0].update(x=float("nan")), lambda d: d["face"]["parts"][0].update(kind="nose"),
     lambda d: d["face"]["parts"][0].update(size=1e9), lambda d: d["face"]["parts"][0].update(corners=[[1, 2]]),
     lambda d: d["face"]["parts"][0].update(corners=[[2, 0], [-2, 0], [0, 0], [0, 0]]), lambda d: d["face"]["parts"][0].update(style=5), lambda d: d["face"].update(parts=5),
     lambda d: d["moods"][0].update(mood="joyful"), lambda d: d["moods"][0].update(end=-1),
     lambda d: d["sliders"].update(blinking=True), lambda d: d["edges"].update(grow=5), lambda d: d.update(face=[]), lambda d: d.update(seed=-1)],
)  # fmt: skip
def test_wrong_values_are_refused(document, tmp_path, change):
    save_project(document, tmp_path / "a.mouse")
    before = {p for p in tmp_path.rglob("*")}
    bad = rewrite(tmp_path / "a.mouse", change)
    with pytest.raises(MouseError, match="damaged"):
        open_project(bad, tmp_path / "again")
    assert {p for p in tmp_path.rglob("*")} - before == {bad}


def test_damaged_files_are_refused(document, tmp_path):
    good = tmp_path / "a.mouse"
    save_project(document, good)
    data = good.read_bytes()
    middle = len(data) // 2
    small = cv2.imencode(".png", np.zeros((5, 5), np.uint8))[1].tobytes()
    (tmp_path / "text.mouse").write_text("hello")
    (tmp_path / "empty.mouse").write_bytes(b"")
    (tmp_path / "half.mouse").write_bytes(data[:middle])
    (tmp_path / "flipped.mouse").write_bytes(data[:middle] + bytes(b ^ 255 for b in data[middle : middle + 50]) + data[middle + 50 :])
    bad = [tmp_path / f"{n}.mouse" for n in ("text", "empty", "half", "flipped")]
    for path in bad:
        with pytest.raises(MouseError, match="damaged"):
            open_project(path, tmp_path / "again")
    for files in ({"cutout-painted__png": small}, {"cutout-painted__png": b"x"}, {"photo__png": None}, {"project__json": b"[" * 100000}):
        with pytest.raises(MouseError, match="damaged"):
            open_project(rewrite(good, **files), tmp_path / "again")
    with pytest.raises(MouseError, match="could not be opened"):
        open_project(rewrite(good, photo__png=b"not a photo"), tmp_path / "again")
    with pytest.raises(MouseError, match="newer Mouse"):
        open_project(rewrite(good, lambda d: d.update(version=VERSION + 1)), tmp_path / "again")
    with pytest.raises(MouseError, match="not found"):
        open_project(tmp_path / "gone.mouse", tmp_path / "again")
    assert not (tmp_path / "again").exists()


def test_a_failed_save_keeps_the_old_file(document, tmp_path):
    target = tmp_path / "a.mouse"
    save_project(document, target)
    before = target.read_bytes()
    document.media_path(document.content.voice).unlink()
    with pytest.raises(MouseError, match="could not be saved"):
        save_project(document, target)
    assert target.read_bytes() == before and not list(tmp_path.glob(".*"))
    with pytest.raises(MouseError):
        save_project(document, tmp_path / "no folder" / "a.mouse")


def test_autosave_and_recovery(document, tmp_path):
    assert document.autosave() and not document.autosave()
    recovered = Document.recover(document.folder)
    assert_same(document, recovered)
    assert recovered.is_changed and recovered.path is None
    document.saved_revision = document.revision  # as after saving
    document._autosaved_revision = -1
    document.autosave()
    assert Document.recover(document.folder) is None


@pytest.mark.parametrize("damage", ["session", "photo", "mask", "nothing"])
def test_recovery_ignores_what_it_cannot_use(document, damage):
    document.autosave()
    if damage == "session":
        (document.folder / "session.json").write_text("{")
    elif damage == "photo":
        document.media_path(document.content.photo).unlink()
    elif damage == "mask":
        (document.folder / "painted.png").write_bytes(b"x")
    assert (Document.recover(document.folder) is None) == (damage != "nothing")


def test_a_new_photo_clears_the_old_cutout(document, photo):
    document.use_photo(*document.copy_photo(photo))
    assert document.painted is None and document.content.parts is None and document.content.voice is not None


def test_unsupported_and_missing_files(document, tmp_path):
    (tmp_path / "a.gif").write_bytes(b"GIF89a")
    for path, text in ((tmp_path / "a.gif", "JPG, PNG"), (tmp_path / "gone.jpg", "not found")):
        with pytest.raises(MouseError, match=text):
            document.copy_photo(path)
    with pytest.raises(MouseError, match="MP3, WAV"):
        document.copy_voice(tmp_path / "a.gif")
    assert document.content.photo is not None


def test_big_photos_are_shrunk_for_work_only(tmp_path):
    big = np.zeros((3000, 6000, 3), np.uint8)
    (tmp_path / "big.jpg").write_bytes(cv2.imencode(".jpg", big)[1].tobytes())
    document = Document.new(tmp_path / "work")
    document.use_photo(*document.copy_photo(tmp_path / "big.jpg"))
    assert document.photo().rgb.shape == (2048, 4096, 3)
    assert document.media_path(document.content.photo).read_bytes() == (tmp_path / "big.jpg").read_bytes()


def test_thumbnail(document):
    picture = cv2.imdecode(np.frombuffer(make_thumbnail(document.photo().rgb, document.painted), np.uint8), cv2.IMREAD_UNCHANGED)
    assert picture.shape[2] == 4 and picture.shape[0] <= 300 and picture.shape[1] <= 400


def test_history():
    seen, history = [], History()
    for i in range(500):
        history.add(lambda i=i: seen.append(-i), lambda i=i: seen.append(i))
    history.undo(), history.undo(), history.redo()
    assert seen == [-499, -498, 498]
    history.add(lambda: seen.append("a"), lambda: seen.append("b"))
    assert not history.can_redo
    for _ in range(600):
        history.undo()
    assert not history.can_undo and history.can_redo


def test_the_choices_for_the_video_are_saved_and_checked(document, tmp_path):
    document.update(file_kind="webm", quality="4k", key_colour="magenta", framing=Framing("9:16", 1.5, -0.2, 0.5))
    save_project(document, tmp_path / "a.mouse")
    opened = open_project(tmp_path / "a.mouse", tmp_path / "again").content
    assert (opened.file_kind, opened.quality, opened.key_colour, opened.framing) == ("webm", "4k", "magenta", Framing("9:16", 1.5, -0.2, 0.5))
    for i, wrong in enumerate(({"kind": "exe"}, {"shape": "2:1"}, {"zoom": 0}, {"shift_x": 9}, {"quality": 1080}, {"key_colour": "red"})):
        with pytest.raises(MouseError, match="damaged"):
            open_project(rewrite(tmp_path / "a.mouse", lambda d: d["video"].update(wrong)), tmp_path / f"wrong{i}")
