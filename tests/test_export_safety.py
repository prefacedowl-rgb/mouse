"""What happens when an export is paused, runs out of space, or can't put its file where it should go."""

import json
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
from conftest import decode, probe

from mouse.core.awake import stay_awake
from mouse.core.errors import MouseError
from mouse.core.paths import program
from mouse.export import exporter, formats
from mouse.export.exporter import DiskFull, check_space, export_video, frame_count, rescue, save_picture, space_needed
from mouse.export.formats import encoder_works, h264_candidates, what_works
from mouse.export.plan import plan_export
from mouse.export.time_left import TimeLeft, in_words
from mouse.render.renderer import Renderer


@pytest.fixture
def folder(tmp_path):
    made = tmp_path / "vidéa वीडियो"
    made.mkdir()
    return made


def test_pausing_stands_still_and_then_finishes(project, beeps, folder):
    pause, done, made = threading.Event(), [], []
    renderer = Renderer(project, 240)

    def note(now, total):
        done.append(now)
        if now == 40:
            pause.set()

    worker = threading.Thread(target=lambda: made.append(export_video(renderer, beeps, folder / "a.mp4", "mp4", progress=note, pause=pause)))
    worker.start()
    while not pause.is_set():
        time.sleep(0.01)
    time.sleep(0.5)
    assert done[-1] == 40 and not (folder / "a.mp4").exists()
    pause.clear()
    worker.join(30)
    assert done == list(range(1, frame_count(renderer) + 1)) and made[0].path == folder / "a.mp4"
    assert int(probe(folder / "a.mp4")["video"]["nb_frames"]) == frame_count(renderer)
    assert [p.name for p in folder.iterdir()] == ["a.mp4"]


def test_a_filling_disk_stops_the_export(project, beeps, folder, monkeypatch):
    plan = plan_export(Renderer(project, 240), "mov")
    left = iter([10**12] * 3)
    monkeypatch.setattr(exporter, "free_space", lambda where: next(left, 1000))
    reached = []
    with pytest.raises(DiskFull, match="became full"):
        export_video(Renderer(project, 240), beeps, folder / "a.mov", "mov", plan=plan, progress=lambda done, total: reached.append(done))
    assert 60 <= reached[-1] <= 100 and not list(folder.iterdir())


def test_too_little_space_is_known_before_starting(folder, monkeypatch):
    monkeypatch.setattr(exporter, "free_space", lambda where: 3 * 10**9)
    check_space(2 * 10**9, folder)
    with pytest.raises(DiskFull, match="needs about 75.0 GB, and this disk has 3.0 GB free"):
        check_space(75 * 10**9, folder)
    assert space_needed(1000, "mp4") == 2000 and space_needed(1000, "webm") == 1000  # an MP4 is there twice while it is finished
    with pytest.raises(DiskFull, match="while it is being made"):
        check_space(2 * 10**9, folder, "mp4")


def test_a_video_that_is_open_elsewhere_is_not_lost(project, beeps, folder, monkeypatch):
    target = folder / "a.mp4"
    target.write_bytes(b"open in a player")
    (folder / "a (2).mp4").write_bytes(b"another one")
    really = exporter.os.replace

    def put(source, name):
        if name == target:
            raise PermissionError("in use")
        really(source, name)

    monkeypatch.setattr(exporter.os, "replace", put)
    made = export_video(Renderer(project, 240), beeps, target, "mp4")
    assert made.path == folder / "a (3).mp4" and made.path.stat().st_size > 1000
    assert target.read_bytes() == b"open in a player" and len(list(folder.iterdir())) == 3


@pytest.mark.skipif(sys.platform == "win32", reason="Windows keeps a folder while a file in it is being written")
def test_a_folder_that_disappears(project, beeps, folder):
    with pytest.raises(MouseError, match="disappeared"):
        export_video(Renderer(project, 240), beeps, folder / "a.webm", "webm", progress=lambda done, total: done == 20 and shutil.rmtree(folder))


@pytest.mark.skipif(sys.platform == "win32", reason="Windows folders have no such setting")
def test_a_folder_that_is_locked(project, beeps, folder):
    folder.chmod(0o500)
    try:
        for save in (lambda r: export_video(r, beeps, folder / "a.mov", "mov"), lambda r: save_picture(r, 0, folder / "a.png")):
            with pytest.raises(MouseError, match="can’t save in"):
                save(Renderer(project, 240))
    finally:
        folder.chmod(0o700)


def test_the_next_encoder_takes_over(project, beeps, folder, monkeypatch):
    good = next(e for e in h264_candidates() if encoder_works(e, "yuv420p"))
    monkeypatch.setitem(formats._QUALITY, "h264_broken", (1,) * formats.STEPS)
    monkeypatch.setattr(exporter, "working_encoders", lambda kind, card: ["h264_broken", good])
    renderer = Renderer(project, 240)
    assert export_video(renderer, beeps, folder / "a.mp4", "mp4").encoder == good
    assert len(decode(folder / "a.mp4", renderer.width, renderer.height)) == frame_count(renderer)
    monkeypatch.setattr(exporter, "working_encoders", lambda kind, card: ["h264_broken"])
    with pytest.raises(MouseError, match="could not be made"):
        export_video(renderer, beeps, folder / "b.mp4", "mp4")
    assert [p.name for p in folder.iterdir()] == ["a.mp4"]


def test_the_graphics_card_can_be_switched_off(project, beeps, folder):
    assert export_video(Renderer(project, 240), beeps, folder / "a.mp4", "mp4", graphics_card=False).encoder == h264_candidates(False)[0]


def test_this_computer_can_make_everything():
    works = what_works()
    assert all(works[key] for key in ("mp4", "webm", "mask", "mov"))


@pytest.mark.parametrize("encoder", [*formats._QUALITY, *formats._BITS, "prores_ks"])
def test_ffmpeg_knows_every_setting(encoder):
    """Most computers don't have all these graphics cards, but FFmpeg can still say which settings each encoder has."""
    help_text = subprocess.run([program("ffmpeg"), "-v", "error", "-h", f"encoder={encoder.split(':')[0]}"], capture_output=True, text=True).stdout
    if f"Encoder {encoder.split(':')[0]}" not in help_text:
        pytest.skip("not in this computer's FFmpeg")
    for cap in (None, 8_000_000):
        options = formats.video_options(encoder, 1920, 1080, 30, 1, cap)
        assert len(options) % 2 == 0
        for name, value in zip(options[::2], options[1::2]):
            if name in {"-c:v", "-b:v", "-maxrate", "-bufsize", "-g", "-global_quality", "-q:v", "-profile:v", "-vendor"}:
                continue
            assert f"  {name} " in help_text, name
            if not value.lstrip("-").replace(".", "").isdigit():
                assert f"     {value} " in help_text, (name, value)


def test_unfinished_videos_are_cleared_after_a_crash(project, beeps, folder, tmp_path):
    note, seen = tmp_path / "export.txt", []
    export_video(Renderer(project, 240), beeps, folder / "a.mp4", "mp4", note=note, progress=lambda *a: seen or seen.append(note.read_text(encoding="utf-8")))
    assert not note.exists()
    left_over = Path(json.loads(seen[0])["files"][0])
    assert left_over.parent == folder
    left_over.write_bytes(b"half a video")
    note.write_text(str(left_over), encoding="utf-8")
    assert not rescue(note)
    assert not left_over.exists() and not note.exists()
    note.write_text(str(folder / "a.mp4"), encoding="utf-8")  # never anything else, whatever the note says
    assert not rescue(note)
    assert not rescue(note)
    assert (folder / "a.mp4").exists()


@pytest.mark.parametrize("kind", ["mp4", "webm", "mask"])
def test_what_was_done_before_a_crash_is_saved(project, beeps, folder, tmp_path, kind):
    """A copy of the unfinished files, from the middle of an export, is what a power cut leaves."""
    note, ending = tmp_path / "export.txt", "webm" if kind == "webm" else "mp4"
    renderer, kept = _longer(Renderer(project, 240), 20), {}

    def look(done, total):
        if done == 540:
            kept["note"] = json.loads(note.read_text(encoding="utf-8"))
            for name in kept["note"]["files"]:
                kept[name] = Path(name).read_bytes()

    export_video(renderer, beeps, folder / f"a.{ending}", kind, note=note, progress=look)
    for name in kept["note"]["files"]:
        Path(name).write_bytes(kept[name])
    note.write_text(json.dumps(kept["note"]), encoding="utf-8")
    saved = rescue(note)
    assert len(saved) == (2 if kind == "mask" else 1) and "(unfinished)" in saved[0].name and not note.exists()
    counts = {len(decode(path, renderer.width, renderer.height)) for path in saved}
    assert min(counts) >= 150 and max(counts) - min(counts) <= 1
    assert not [path for path in folder.iterdir() if path.suffix == ".part"]


def _longer(renderer, seconds):
    renderer.length = seconds * 1000, 1000
    return renderer


def test_an_export_that_gets_too_big_starts_again_smaller(project, beeps, folder, monkeypatch):
    monkeypatch.setattr(exporter._Watcher, "SURE", 90)
    renderer = _longer(Renderer(project, 480), 12)
    plan = plan_export(renderer, "mp4", "high")
    told = []
    size = export_video(renderer, beeps, folder / "a.mp4", "mp4", plan=plan).size
    wrong = replace(plan, limit=int(size * 0.8))  # as if the size had been guessed wrong
    made = export_video(renderer, beeps, folder / "a.mp4", "mp4", plan=wrong, watch=lambda *a: told.append(a))
    assert any(over for _, _, over in told) and made.size > wrong.limit  # without permission it only says so
    told.clear()
    made = export_video(renderer, beeps, folder / "b.mp4", "mp4", plan=wrong, watch=lambda *a: told.append(a), may_restart=True)
    assert made.size <= wrong.limit and told[-1][0] > 0
    assert len(decode(made.path, renderer.width, renderer.height)) == 360


def test_a_picture(project, folder):
    renderer = Renderer(project, 240)
    save_picture(renderer, 1.2, folder / "obrázek.png")
    picture = cv2.imdecode(np.fromfile(folder / "obrázek.png", np.uint8), cv2.IMREAD_UNCHANGED)
    assert np.array_equal(cv2.cvtColor(picture, cv2.COLOR_BGRA2RGBA), renderer.straight(1.2))
    assert picture[0, 0, 3] == 0 and [p.name for p in folder.iterdir()] == ["obrázek.png"]


@pytest.mark.skipif(sys.platform != "darwin", reason="only the Mac uses a helper program")
def test_the_computer_stays_awake():
    def helpers():
        return subprocess.run(["pgrep", "-P", str(exporter.os.getpid()), "caffeinate"], capture_output=True, text=True).stdout.split()

    with stay_awake():
        assert len(helpers()) == 1
    assert not helpers()


def test_time_left():
    left = TimeLeft()
    assert left.seconds() is None
    for second in range(11):
        left.note(100 + second, 30 * second, 3000)
    assert left.seconds() == pytest.approx(90)
    left.skip()  # paused for an hour
    left.note(3710, 300, 3000)
    left.note(3711, 330, 3000)
    assert left.seconds() == pytest.approx(89, abs=0.5)
    left.note(3712, 1, 3000)  # another encoder started again
    assert left.seconds() is None
    assert [in_words(s) for s in (3, 42, 62, 100, 3500, 3700, 5400, 7300)] == [
        "a few seconds", "about 40 seconds", "about 1 minute", "about 2 minutes", "about 58 minutes", "about 1 hour", "about 1 h 30 min", "about 2 hours"]  # fmt: skip
