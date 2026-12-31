"""A video of the user, from its uneven picture times to the finished film."""

import json
import subprocess
import zipfile

import cv2
import numpy as np
import pytest
import soundfile
from talking_video import SPEAKING, make_talking_video

from mouse.audio.convert import AAC
from mouse.core.document import Content, Document
from mouse.core.errors import MouseError
from mouse.core.paths import program
from mouse.core.project import Framing, RealFace
from mouse.core.project_file import content_from_json, content_to_json, open_project
from mouse.export.formats import FORMATS
from mouse.film.actor import VideoActor
from mouse.film.film import Film
from mouse.film.head import STEPS, HeadTrack, follow_head, make_track
from mouse.film.video import VideoFrames, check_video, look_at


def uneven(seconds: float, seed: int = 3) -> np.ndarray:
    """Like a phone in changing light: between 17 and 60 pictures a second, with one long stop."""
    gaps = np.random.default_rng(seed).uniform(1 / 60, 1 / 17, int(seconds * 60))
    gaps[40] = 0.4
    times = np.concatenate([[0], np.cumsum(gaps)]).round(3)
    return times[times < seconds]


@pytest.fixture(scope="module")
def phone(tmp_path_factory):
    times = uneven(6.2)
    return make_talking_video(tmp_path_factory.mktemp("phone") / "मेरा já.mp4", times=times), times


def openness(face) -> float:
    return float(np.linalg.norm(face.straight[13] - face.straight[14]))


def test_every_picture_keeps_its_real_time(phone):
    path, times = phone
    with VideoFrames(path) as frames:
        found = np.array([when for _, when in iter(frames.read, None)])
    assert len(found) == len(times) and np.abs(found - times).max() < 0.0011
    with VideoFrames(path, begin=3.0) as frames:
        assert frames.read()[1] == pytest.approx(times[times >= 3.0][0], abs=0.0011)


def test_each_moment_gets_the_picture_shown_then(phone):
    path, times = phone
    shut_or_open = {when: any(a <= when + 1e-6 < b for a, b in SPEAKING) for when in times}
    actor = VideoActor(path)
    face, moments = None, [*np.arange(0, 6.2, 1 / 30), 3.2, 0.5, 5.1, 0.0]  # forwards, then jumping about
    for moment in moments:
        new = actor.at(moment)
        if new is not None:
            face = new[1]
        shown = times[times <= moment + 1 / 120][-1]
        assert (openness(face) > 1.0) == shut_or_open[shown], moment
    actor.close()


def test_a_video_shorter_than_its_sound_keeps_its_last_picture(phone):
    actor = VideoActor(phone[0])
    assert actor.at(60.0) is not None and actor.at(61.0) is None and actor.at(0.1) is not None
    actor.close()


def test_a_sideways_phone_and_a_big_one(tmp_path):
    path = make_talking_video(tmp_path / "a.mp4", 1, size=(640, 360))
    turned = tmp_path / "turned.mp4"
    subprocess.run([program("ffmpeg"), "-v", "error", "-display_rotation", "90", "-i", path, "-c", "copy", turned], check=True)
    with VideoFrames(turned, short_side=180) as frames:
        assert frames.read()[0].shape == (320, 180, 3)


def test_hdr_phones_look_ordinary(tmp_path):
    """The white of paper, middle grey and skin, as an HDR (HLG) phone stores them, come out in ordinary colours."""
    colours = np.array([[203, 203, 203], [40, 40, 40], [110, 70, 50]]) / 1000  # nits on a 1000 nit screen, of ordinary colours
    wider = np.linalg.inv(np.array([[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083], [-0.0182, -0.1006, 1.1187]]))
    screen = colours @ wider.T
    scene = screen * (screen @ (0.2627, 0.6780, 0.0593))[:, None] ** (1 / 1.2 - 1)
    a, b, c = 0.17883277, 0.28466892, 0.55991073
    signal = np.where(scene <= 1 / 12, np.sqrt(3 * scene), a * np.log(np.maximum(12 * scene - b, 1e-6)) + c)
    picture = np.repeat(np.repeat(np.rint(signal * 65535).astype(np.uint16)[None], 120, 1), 180, 0).reshape(180, 360, 3)
    raw = tmp_path / "hdr.mp4"
    subprocess.run([program("ffmpeg"), "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", "360x180", "-r", "30", "-i", "-", "-vf",
                    "scale=out_color_matrix=bt2020nc:out_range=tv,format=yuv420p10le,setparams=color_trc=arib-std-b67:color_primaries=bt2020:colorspace=bt2020nc", "-c:v", "libx265", "-x265-params", "log-level=none", "-crf", "8",
                    "-color_trc", "arib-std-b67", "-color_primaries", "bt2020", "-colorspace", "bt2020nc", raw],
                   input=picture.tobytes() * 5, check=True)  # fmt: skip
    hdr = look_at(raw).hdr
    assert hdr == "hlg"
    with VideoFrames(raw, hdr=hdr) as frames:
        seen = frames.read()[0][90, (60, 180, 300)].astype(int)
    light = colours * 1000 / 203
    wanted = np.where(light <= 0.0031308, 12.92 * light, 1.055 * light ** (1 / 2.4) - 0.055) * 255
    assert np.abs(seen[1:] - wanted[1:]).max() <= 12, (seen, wanted)
    assert 215 <= seen[0].min() and np.ptp(seen[0]) <= 6  # paper stays white, with room above it for highlights


def test_the_head_is_followed_without_delay_and_rests_where_no_face_is():
    times = np.arange(0, 10, 1 / 15)
    places = np.zeros((len(times), 6))
    places[:, 0] = 12 * np.sin(times * 2 * np.pi * 0.5) + 4
    places[(times > 6) & (times < 8)] = np.nan
    track = make_track(times, places, 10)
    wanted = 12 * np.sin(np.arange(0, 5.5, 0.1) * 2 * np.pi * 0.5)
    assert np.abs([track.hold(s).side - w for s, w in zip(np.arange(0, 5.5, 0.1), wanted)]).max() < 2.2
    assert track.presence(5.9) > 0.95 and track.presence(7.2) == 0 and track.presence(8.2) == 1 and abs(track.hold(7.4).side) < 1.5
    assert len(track.gaps) == 1 and 6 < track.gaps[0][0] < 7 and 7.7 < track.gaps[0][1] < 8.1
    assert np.abs(np.diff(track.moved[:, 0])).max() < 60 / STEPS  # degrees in one step: no jumps


def test_the_object_stays_inside_the_picture_however_it_moves():
    mask = np.zeros((300, 400), np.uint8)
    cv2.ellipse(mask, (200, 150), (170, 90), 0, 0, 360, 255, -1)
    rgb = np.full((300, 400, 3), 150, np.uint8)
    seconds = np.arange(0, 4, 1 / STEPS)
    moved = np.column_stack([30 * np.sin(seconds * 3), 20 * np.sin(seconds * 5), 25 * np.sin(seconds * 2), 9 * np.sin(seconds * 4),
                             6 * np.cos(seconds * 3), 0.15 * np.sin(seconds)]).astype(np.float32)  # fmt: skip

    class Nobody:
        def at(self, seconds):
            return None

        def close(self):
            pass

    film = Film(rgb, mask, RealFace(strength=1.3), HeadTrack(moved, np.ones(len(moved))), Nobody, (64000, 16000))
    for shape in ("fit", "9:16"):
        renderer = film.renderer(240, Framing(shape))
        for moment in np.arange(0, 4, 0.13):
            alpha = renderer.straight(moment)[..., 3]
            assert alpha.any() and not (alpha[0].any() or alpha[-1].any() or alpha[:, 0].any() or alpha[:, -1].any())
        renderer.close()


def test_problems_are_explained(tmp_path):
    with pytest.raises(MouseError, match="no picture"):
        check_video(tmp_path / "missing.mp4")
    empty = make_talking_video(tmp_path / "b.mp4", 1, gone=(0, 9))
    with pytest.raises(MouseError, match="No face"):
        follow_head(empty, 1)


def old_project(path, parts):
    data = {"app": "Mouse", "version": 5, "photo": {"file": "photo.png", "name": "a.png"}, "face": {"set": "paper", "parts": parts},
            "sliders": {"blinking": 0.5, "brow_movement": 0.5, "ear_wiggle": 0.9, "bounce": 0.5}}  # fmt: skip
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("project.json", json.dumps(data))
        archive.writestr("photo.png", cv2.imencode(".png", np.full((60, 80, 3), 90, np.uint8))[1].tobytes())


def test_older_projects_open_without_their_ears(tmp_path):
    parts = [{"kind": kind, "side": side, "x": 0.5, "y": 0.5} for kind, side in (("ear", "L"), ("ear", "R"), ("eye", "L"), ("eye", "R"), ("lips", ""))]
    old_project(tmp_path / "old.mouse", parts)
    content = open_project(tmp_path / "old.mouse", tmp_path / "open").content
    assert content.style == "drawn" and [part.kind for part in content.parts] == ["eye", "eye", "lips"]


def test_a_new_project_keeps_its_face(tmp_path):
    face = RealFace(1.2, 0.9, 1.1, 0.4, False, 0.5, 0.2, 1.3, 0.8, (0.4, 0.6), True, -40)
    content = Content(real=face)
    assert content.style == "real" and content_from_json(json.loads(json.dumps(content_to_json(content)))) == content
    assert Document.new(tmp_path / "x").content.style == "real"
    for wrong in ({"later": 9999}, {"middle": [1]}, {"size": "big"}, {"middle": [7, 0]}):
        with pytest.raises(ValueError):
            content_from_json({**content_to_json(content), "real": wrong})


def test_saving_sound_always_ends(tmp_path):
    """FFmpeg 9.1's other two ways of making AAC never finish with some of these sounds."""
    assert set(AAC) <= set(FORMATS["mp4"].audio)
    random, clock = np.random.default_rng(4), np.arange(3 * 48000) / 48000
    for i in range(24):
        if i % 2:
            late = clock + random.uniform(0, 1)
            sound = 12000 * np.sin(late * 2 * np.pi * random.uniform(80, 3000)) * (late % 1 < 0.3)
        else:
            sound = random.normal(0, random.choice([1, 300, 5000]), len(clock)) * (clock % 0.5 < random.uniform(0.05, 0.4))
        soundfile.write(tmp_path / "a.wav", np.clip(sound, -32768, 32767).astype("<i2"), 48000)
        subprocess.run([program("ffmpeg"), "-v", "error", "-nostdin", "-y", "-i", tmp_path / "a.wav", *AAC, tmp_path / "a.m4a"], timeout=20, check=True)
