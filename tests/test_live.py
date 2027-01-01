"""Live: camera to OBS, with a pretend camera."""

import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from conftest import needs_card
from pretend_camera import PretendCamera

from mouse.live.camera import camera_order
from mouse.live.engine import Engine, LiveSettings
from mouse.live.outputs import on_colour
from mouse.live.slot import Slot


class Kept:
    """An output that remembers what it was given."""

    def __init__(self):
        self.sent, self.closed = [], False

    def send(self, renderer, pixels):
        self.sent.append((time.monotonic(), pixels))
        del self.sent[:-400]

    def close(self):
        self.closed = True


@pytest.fixture(scope="module")
def thing():
    y, x = np.mgrid[:400, :500]
    mask = ((((x - 250) / 220) ** 2 + ((y - 200) / 170) ** 2 < 1) * 255).astype(np.uint8)
    rgb = np.zeros((400, 500, 3), np.uint8)
    rgb[:] = (190, 150, 90)
    return rgb, mask


def wait_for(what, seconds=15.0):
    end = time.monotonic() + seconds
    while not what():
        assert time.monotonic() < end, "waited too long"
        time.sleep(0.02)


def test_only_the_newest_is_kept():
    slot = Slot()
    for i in range(5):
        slot.put(i)
    assert slot.take(0) == 4 and slot.dropped == 4 and slot.take(0) is None
    threading.Timer(0.05, slot.put, ("late",)).start()
    assert slot.take(2) == "late"


@needs_card
def test_live_keeps_up_and_recovers(thing):
    camera, kept = PretendCamera(30), Kept()
    engine = Engine(LiveSettings(), *thing, open_camera=lambda wish: camera, make_output=lambda: kept).start()
    try:
        wait_for(lambda: engine.readings.has_face and engine.readings.fps > 25)
        assert engine.readings.delay < 0.08
        face = kept.sent[-1][1]
        now = time.monotonic() - camera.begin
        camera.gone = now, now + 1.6  # nobody there
        wait_for(lambda: not engine.readings.has_face)
        wait_for(lambda: engine.readings.has_face)
        now = time.monotonic() - camera.begin
        camera.unplugged = now, now + 2.5
        wait_for(lambda: engine.readings.problem)
        sent = len(kept.sent)
        time.sleep(0.4)
        assert len(kept.sent) > sent or sent == 400  # OBS still gets the object
        wait_for(lambda: engine.readings.problem is None and engine.readings.fps > 20)
        engine.hidden = True
        wait_for(lambda: not kept.sent[-1][1][..., 3].any())
        engine.hidden = False
        wait_for(lambda: kept.sent[-1][1][..., 3].any())
        engine.frozen = True
        time.sleep(0.3)
        still = kept.sent[-1][1]
        time.sleep(0.3)
        assert (kept.sent[-1][1] == still).all()
        engine.frozen = False
        engine.use_object(thing[0][:, ::-1] // 2, thing[1])
        wait_for(lambda: kept.sent[-1][1][360, 640, 0] < 150)
        assert face.shape == (720, 1280, 4)
    finally:
        engine.stop()
    assert kept.closed and not any(t.is_alive() for t in engine._threads) and engine.newest is None


def test_transparent_edges_have_the_objects_own_colour(thing):
    from mouse.render.live import LiveRenderer, LookSettings
    from mouse.tracking.steady import Hold

    renderer = LiveRenderer(*thing, 640, 480)
    renderer.render(Hold(side=12, lean=9), LookSettings())
    pixels = renderer.read_straight()
    edge = (pixels[..., 3] > 0) & (pixels[..., 3] < 255)
    assert edge.sum() > 300
    off = np.abs(pixels[edge][:, :3].astype(int) - (190, 150, 90)).max(axis=1) * (pixels[edge][:, 3] / 255)
    assert off.max() < 4  # what anyone can see of black, white or green in it
    premultiplied = renderer.read().astype(int)
    assert np.abs(premultiplied[..., :3] - pixels[..., :3].astype(int) * pixels[..., 3:] / 255).max() < 2
    assert (on_colour(pixels, (0, 177, 64))[0, 0] == (0, 177, 64)).all()
    renderer.release()


def test_a_problem_with_the_output_is_told(thing):
    from mouse.core.errors import MouseError

    def broken():
        raise MouseError("No way in.")

    engine = Engine(LiveSettings(), *thing, open_camera=lambda wish: PretendCamera(30), make_output=broken).start()
    wait_for(lambda: engine.readings.problem == "No way in.")
    engine.stop()


@pytest.mark.skipif(sys.platform != "darwin", reason="Syphon is for the Mac")
def test_another_program_receives_real_transparency(thing, tmp_path):
    from Foundation import NSDate, NSRunLoop

    engine = Engine(LiveSettings(), *thing, open_camera=lambda wish: PretendCamera(30)).start()
    target = tmp_path / "got.npz"
    receiver = subprocess.Popen([sys.executable, str(Path(__file__).with_name("syphon_receiver.py")), "2", str(target)])
    while receiver.poll() is None:
        NSRunLoop.currentRunLoop().runUntilDate_(NSDate.dateWithTimeIntervalSinceNow_(0.05))
    engine.stop()
    assert receiver.returncode == 0 and engine.problem is None
    got = np.load(target)
    assert len(got["arrived"]) > 45
    last = got["last"]
    assert last[5, 5, 3] == 0 and last[360, 400, 3] == 255 and np.abs(last[360, 400, :3].astype(int) - (190, 150, 90)).max() < 30


def test_cameras_get_the_right_number(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    assert camera_order([b"c", b"a", b"b"]) == [2, 0, 1]
    monkeypatch.setattr(sys, "platform", "win32")
    assert camera_order([b"c", b"a", b"b"]) == [0, 1, 2]
