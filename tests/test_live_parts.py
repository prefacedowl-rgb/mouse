"""The sync test, hotkeys and the shelf of live objects."""

import sys

import numpy as np
import pytest

from mouse.live.hotkeys import USUAL, Hotkeys, parse
from mouse.live.sync import SyncTest


def say_pa(delay, fps=30, noise=0.002, pace=0.45, count=8, late=0.0, seed=1):
    """Someone saying "pa" with the lips shown `delay` seconds late."""
    rate, begin, dice = 48000, 1000.0, np.random.default_rng(seed)
    when = 0.6 + pace * np.arange(count) + dice.uniform(-0.04, 0.04, count)
    t = np.arange(int(rate * (when[-1] + 1))) / rate
    sound = dice.normal(0, noise, len(t))
    for w in when:
        after = t - w
        sound += np.where((after > 0) & (after < 0.2), 0.3 * np.sin(2 * np.pi * 180 * after) * np.exp(-after * 12), 0)
    test = SyncTest()
    for i in range(0, len(t), 480):  # handed over in pieces, sometimes late
        piece = sound[i : i + 480]
        test.hear(piece, rate, begin + (i + len(piece)) / rate + dice.uniform(0, late))
    for k in range(int(t[-1] * fps)):
        taken = k / fps
        opening = max((np.interp(taken - w, [0, 0.07, 0.15, 0.24], [0, 1, 1, 0]) for w in when), default=0)
        test.see(begin + taken + delay, 0.05 + 1.2 * opening + dice.normal(0, 0.01))
    return test


@pytest.mark.parametrize("delay", [0.0, 0.04, 0.07, 0.15, 0.3])
@pytest.mark.parametrize("fps", [30, 60])
def test_the_sync_test_finds_the_delay(delay, fps):
    found = say_pa(delay, fps, late=0.02).result()
    assert found == pytest.approx(delay * 1000, abs=20)


def test_the_sync_test_says_what_is_missing():
    assert SyncTest().result() is None and "louder" in SyncTest().advice()
    closed = say_pa(0.07)
    closed._mouth = [(t, 0.05) for t, _ in closed._mouth]
    assert closed.result() is None and "lips" in closed.advice()
    silent = say_pa(0.07)
    silent._sound = [(t, s * 0.001) for t, s in silent._sound]
    assert silent.result() is None and "louder" in silent.advice()


def test_keys():
    assert parse("Ctrl+Alt+H") == (frozenset({"Ctrl", "Alt"}), "H")
    assert parse("F9") == (frozenset(), "F9")
    assert parse("H") is None and parse("Shift+H") is None and parse("Ctrl+Ü") is None and parse("") is None
    assert all(parse(k) for k in USUAL.values())


@pytest.mark.skipif(sys.platform != "darwin", reason="the Mac's own hot keys")
def test_mac_hotkeys_arrive():
    import ctypes

    came = []
    keys = Hotkeys(came.append)
    assert keys.use({"hide": "Ctrl+Alt+Shift+F11", "switch": "H"}) == ["switch"]
    mac = keys._system
    carbon, event = mac._carbon, ctypes.c_void_p()
    carbon.CreateEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_double, ctypes.c_uint32, ctypes.c_void_p]
    carbon.CreateEvent(None, int.from_bytes(b"keyb", "big"), 5, 0.0, 0, ctypes.byref(event))
    which = mac._Id(int.from_bytes(b"Mous", "big"), 0)
    carbon.SetEventParameter.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_ulong, ctypes.c_void_p]
    carbon.SetEventParameter(event, int.from_bytes(b"----", "big"), int.from_bytes(b"hkid", "big"), ctypes.sizeof(which), ctypes.byref(which))
    carbon.SendEventToEventTarget.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    carbon.SendEventToEventTarget(event, carbon.GetApplicationEventTarget())
    assert came == ["hide"]
    keys.off()


def test_the_shelf_keeps_objects(tmp_path, monkeypatch):
    from mouse.core.errors import MouseError
    from mouse.live.shelf import Shelf

    monkeypatch.setenv("MOUSE_DATA", str(tmp_path / "कप"))
    rgb, mask = np.full((60, 80, 3), (10, 200, 30), np.uint8), np.zeros((60, 80), np.uint8)
    with pytest.raises(MouseError):
        Shelf().add("nothing", rgb, mask)
    mask[10:50, 20:70] = 255
    shelf = Shelf()
    made = shelf.add("můj hrnek कप", rgb, mask)
    made.size, made.middle = 1.3, (0.4, 0.6)
    shelf.save()
    again = Shelf().objects
    assert again == [made]
    colours, shape, solid = again[0].load()
    assert colours.shape == (40, 50, 3) and tuple(colours[5, 5]) == (10, 200, 30) and shape.all()
    made.picture.write_bytes(b"broken")
    with pytest.raises(MouseError):
        made.load()
    shelf.remove(made)
    assert not Shelf().objects and not made.picture.exists()
    (tmp_path / "कप" / "live-objects" / "objects.json").write_text('[{"key": "../x", "name": 1}, 5]')
    assert Shelf().objects == []
