import os
import subprocess
import sys
import threading
from dataclasses import replace

import numpy as np
import pytest
from conftest import LENGTH, RATE, SPEAKING, decode, decode_sound, probe

from mouse.core.errors import Cancelled, MouseError
from mouse.core.paths import program
from mouse.export.exporter import FPS, export_video, frame_count, names_of
from mouse.export.formats import FORMATS, working_encoders
from mouse.export.key_colour import KEY_COLOURS, suggest_key_colour
from mouse.export.plan import plan_export, usual_limit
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
    plan = plan_export(renderer, kind)
    made = export_video(renderer, beeps, tmp_path / f"a.{kind}", kind, plan=plan)
    assert made.size == (tmp_path / f"a.{kind}").stat().st_size
    assert 0.6 < plan.size / made.size < 1.6 and plan.seconds > 0  # very short and tiny: the sound and the file's own lists count most
    assert not plan.is_poor and not plan.is_lower


def test_video_and_mask(project, beeps, tmp_path):
    """The same length, pictures and size; together they give the object back."""
    renderer = Renderer(project, 360)
    made = export_video(renderer, beeps, tmp_path / "můj.mp4", "mask")
    assert [made.path, *made.others] == names_of(tmp_path / "můj.mp4", FORMATS["mask"]) == [tmp_path / "můj_color.mp4", tmp_path / "můj_mask.mp4"]
    assert names_of(made.path, FORMATS["mask"]) == [made.path, *made.others] and made.size == sum(p.stat().st_size for p in tmp_path.glob("*.mp4") if p.stem.startswith("můj"))
    colour, mask = (decode(path, renderer.width, renderer.height) for path in (made.path, *made.others))
    assert len(colour) == len(mask) == frame_count(renderer)
    assert "audio" in probe(made.path) and "audio" not in probe(made.others[0])
    exact = renderer.straight(36 / FPS)
    assert np.abs(mask[36][..., 0].astype(int) - exact[..., 3]).mean() < 1.5 and mask[:, 0, 0, 0].max() <= 2 and mask[36][..., 0].max() >= 253
    solid = exact[..., 3] == 255
    assert np.abs(colour[36][solid][:, :3].astype(int) - exact[solid][:, :3]).mean() < 6


@pytest.mark.skipif(sys.platform != "darwin", reason="Apple's own encoder")
def test_hevc_keeps_the_transparency(project, beeps, tmp_path):
    try:
        working_encoders(FORMATS["hevc"])
    except MouseError:
        pytest.skip("this Mac can't")
    renderer = Renderer(project, 360)
    made = export_video(renderer, beeps, tmp_path / "a.mov", "hevc")
    frames = decode(made.path, renderer.width, renderer.height)
    assert len(frames) == frame_count(renderer) and frames[:, 0, 0, 3].max() == 0 and frames[:, renderer.height // 2, renderer.width // 2, 3].min() == 255


@pytest.mark.parametrize("kind", ["mp4", "webm", "mask"])
def test_a_small_limit_is_kept(project, beeps, tmp_path, kind):
    renderer = Renderer(project, 720)
    usual = plan_export(renderer, kind, "high")
    limit = int(usual.size * 0.75)
    plan = plan_export(renderer, kind, "high", limit)
    assert plan.is_lower and plan.size < limit
    assert export_video(renderer, beeps, tmp_path / f"a{FORMATS[kind].suffix}", kind, plan=plan, may_restart=True).size <= limit


def test_a_far_too_small_limit_says_what_would_do(project):
    plan = plan_export(Renderer(project, 720), "webm", "high", 20_000)
    assert plan.is_poor and plan.sensible > 20_000


def test_ten_gigabytes_for_every_hour():
    assert usual_limit(60) == usual_limit(3600) == 10_000_000_000 and usual_limit(9000) == 25_000_000_000


def test_a_whole_picture_every_two_seconds(project, beeps, tmp_path):
    for kind in ("mp4", "webm"):
        made = export_video(Renderer(project, 240), beeps, tmp_path / f"a.{kind}", kind)
        flags = subprocess.run([program("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=flags", "-of", "csv=p=0", made.path], capture_output=True, text=True)
        whole = [number for number, line in enumerate(flags.stdout.split()) if line.startswith("K")]
        assert whole[0] == 0 and max(np.diff([*whole, frame_count(Renderer(project, 240))])) <= 60


@pytest.mark.parametrize("colour, never", [((20, 190, 70), "green"), ((20, 70, 200), "blue"), ((240, 30, 230), "magenta")])
def test_key_colour_is_unlike_the_object(colour, never):
    frame = np.full((50, 50, 4), (*colour, 255), np.uint8)
    assert suggest_key_colour(frame) != never


@pytest.mark.parametrize("kind", ["webm", "mp4"])
def test_memory_stays_flat(project, beeps, kind, tmp_path):
    """Peak memory after 1500 frames is the same as after 300."""
    script = """
import sys
from pathlib import Path
import mouse.export.exporter as exporter
from mouse.render.renderer import Renderer
from conftest import make_project, peak_memory
exporter.frame_count = lambda renderer: 1500
peaks = {}
def note(done, total):
    if done in (300, 1500):
        peaks[done] = peak_memory()
exporter.export_video(Renderer(make_project(), 240), Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], progress=note)
print(peaks[1500] / peaks[300])
"""
    out = subprocess.run([sys.executable, "-c", script, beeps, tmp_path / f"a.{kind}", kind],
                         capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})  # fmt: skip
    assert out.returncode == 0, out.stderr
    assert float(out.stdout) < 1.05
