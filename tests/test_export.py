import os
import subprocess
import sys
import threading
from dataclasses import replace

import numpy as np
import pytest
from conftest import LENGTH, RATE, SPEAKING, decode, decode_sound, probe

from mouse.core.errors import Cancelled, MouseError
from mouse.export.exporter import FPS, estimate_size, export_video, frame_count
from mouse.export.key_colour import KEY_COLOURS, suggest_key_colour
from mouse.render.renderer import Renderer

EXPECTED = {
    "mov": ("prores", "yuva444p12le yuva444p10le", "pcm_s16le"),
    "webm": ("vp9", "yuv420p yuva420p", "opus"),
    "mp4": ("h264", "yuv420p", "aac"),
}


@pytest.mark.parametrize("kind", EXPECTED)
def test_video(project, beeps, tmp_path, kind):
    renderer = Renderer(replace(project, bounce=0.0), 360)
    target = tmp_path / f"mluvící krabice बोलता डिब्बा બોક્સ.{kind}"
    export_video(renderer, beeps, target, kind, "blue")
    streams, frames = probe(target), decode(target, renderer.width, renderer.height)

    video, pixels, sound = EXPECTED[kind]
    assert streams["video"]["codec_name"] == video and streams["audio"]["codec_name"] == sound
    assert streams["video"]["pix_fmt"] in pixels.split()

    # Lengths match within one frame.
    heard = decode_sound(target)
    assert len(frames) == frame_count(renderer) == int(np.ceil(LENGTH * FPS))
    assert abs(len(heard) / RATE - len(frames) / FPS) <= 1 / FPS

    # Alpha, or a flat background.
    corners = frames[:, [0, 0, -1, -1], [0, -1, 0, -1]].astype(int)
    middle = frames[:, renderer.height // 2, renderer.width // 2].astype(int)
    if kind == "mp4":
        assert np.abs(corners[..., :3] - KEY_COLOURS["blue"]).max() <= 4
    else:
        assert corners[..., 3].max() == 0 and middle[..., 3].min() == 255

    # The mouth opens and closes with the sound at the start, middle and end.
    lips = next(p for p in project.parts if p.kind == "lips")
    height, width = project.mask.shape
    at = renderer._to_frame.mapXY(lips.x * width, lips.y * height)
    box = frames[:, int(at.y()) - 4 : int(at.y()) + 8, int(at.x()) - 6 : int(at.x()) + 6, :3].astype(int)
    changed = np.abs(box - box[0]).mean(axis=(1, 2, 3)) > 15
    flips = np.flatnonzero(np.diff(changed.astype(int))) + 1
    assert list(flips) == [round(t * FPS) for pair in SPEAKING for t in pair]
    loud = np.array([np.abs(heard[int(i * RATE / FPS) : int((i + 1) * RATE / FPS)]).max() > 0.1 for i in range(len(frames) - 1)])
    beeping = np.flatnonzero(np.diff(loud.astype(int))) + 1
    assert np.abs(beeping - flips).max() <= 1


@pytest.mark.parametrize("kind", ["mov", "webm"])
def test_no_dark_or_bright_line_around_the_object(project, beeps, tmp_path, kind):
    renderer = Renderer(replace(project, parts=()), 360)
    target = tmp_path / f"a.{kind}"
    export_video(renderer, beeps, target, kind)
    frame = decode(target, renderer.width, renderer.height)[36].astype(int)  # while it bounces
    edge = (frame[..., 3] > 60) & (frame[..., 3] < 250)
    assert edge.any()
    assert np.abs(frame[edge][:, :3] - (230, 140, 40)).mean() < 12


@pytest.mark.parametrize("kind", EXPECTED)
def test_cancel_leaves_nothing_behind(project, beeps, tmp_path, kind):
    folder = tmp_path / "videos"
    folder.mkdir()
    (folder / f"a.{kind}").write_bytes(b"an earlier video")
    cancel = threading.Event()
    with pytest.raises(Cancelled):
        export_video(Renderer(project, 240), beeps, folder / f"a.{kind}", kind,
                     progress=lambda done, total: done == 20 and cancel.set(), cancel=cancel)  # fmt: skip
    assert [p.name for p in folder.iterdir()] == [f"a.{kind}"]
    assert (folder / f"a.{kind}").read_bytes() == b"an earlier video"
    running = subprocess.run(["ps", "-axo", "command"], capture_output=True, text=True).stdout
    assert str(folder) not in running


def test_bad_sound_fails_cleanly(project, tmp_path):
    (tmp_path / "bad.wav").write_bytes(b"nonsense" * 100)
    with pytest.raises(MouseError):
        export_video(Renderer(project, 240), tmp_path / "bad.wav", tmp_path / "a.mov", "mov")
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_file()) == ["bad.wav"]


@pytest.mark.parametrize("kind", EXPECTED)
def test_size_estimate(project, beeps, tmp_path, kind):
    renderer = Renderer(project, 360)
    expected = estimate_size(renderer, kind)
    export_video(renderer, beeps, tmp_path / f"a.{kind}", kind)
    assert 0.5 < expected / (tmp_path / f"a.{kind}").stat().st_size < 2.5


@pytest.mark.parametrize("colour, never", [((20, 190, 70), "green"), ((20, 70, 200), "blue"), ((240, 30, 230), "magenta")])
def test_key_colour_is_unlike_the_object(colour, never):
    frame = np.full((50, 50, 4), (*colour, 255), np.uint8)
    assert suggest_key_colour(frame) != never


@pytest.mark.parametrize("kind", ["webm", "mp4"])
def test_memory_stays_flat(project, beeps, kind, tmp_path):
    """Peak memory after 1500 frames is the same as after 300."""
    script = """
import resource, sys
from pathlib import Path
import mouse.export.exporter as exporter
from mouse.render.renderer import Renderer
from conftest import make_project
exporter.frame_count = lambda renderer: 1500
peaks = {}
def note(done, total):
    if done in (300, 1500):
        peaks[done] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
exporter.export_video(Renderer(make_project(), 240), Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], progress=note)
print(peaks[1500] / peaks[300])
"""
    out = subprocess.run([sys.executable, "-c", script, beeps, tmp_path / f"a.{kind}", kind],
                         capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})  # fmt: skip
    assert out.returncode == 0, out.stderr
    assert float(out.stdout) < 1.05
