"""The Mouth Set: finding the best pictures, bending them from sound to sound, and speaking a recording with them."""

import shutil

import numpy as np
import pytest
import soundfile
from drawn_person import record_set, syllables

from mouse.audio.loudness import Loudness
from mouse.core.errors import MouseError
from mouse.film import mouth_set as ms
from mouse.film.mouth import SHUT, MouthActor, MouthMove, firm_times, head_from_voice, mirrored
from mouse.film.played import play_voice
from mouse.lipsync.closures import LipEar, with_closures
from mouse.lipsync.timeline import MouthTimeline

RATE = 16000


@pytest.fixture(scope="session")
def recorded(tmp_path_factory):
    where = tmp_path_factory.mktemp("set")
    record_set(where)
    return where


@pytest.fixture(scope="session")
def mouths(recorded):
    return ms.build(recorded, ms.takes(recorded))


def line(cues, seconds):
    return MouthTimeline.from_cues(cues, round(seconds * RATE), RATE)


def loud(seconds, level=1.0):
    return Loudness(np.full(int(seconds * 100), level, np.float32))


def opening(face):
    return ms.gap(face.straight)


def test_the_guide_takes_a_minute():
    assert 45 <= sum(prompt.seconds for prompt in ms.PROMPTS) <= 60 and set("ABCDEFGHX") <= set(ms.BY_SHAPE)


def test_every_sound_gets_its_own_picture(mouths):
    gaps, widths = ({k: f(v) for k, v in mouths.shapes.items()} for f in (ms.gap, ms.width))
    assert gaps["A"] < 0.3 and gaps["X"] < 0.3 and gaps["D"] == max(gaps.values()) > 2
    assert widths["F"] == min(widths.values()) and widths["E"] < widths["C"] < widths["B"]
    assert ms.eyes_open(mouths.closed) < 0.5 * ms.eyes_open(mouths.base.straight)
    assert not mouths.notes and {s.shape for s in mouths.mouths} >= set("ABCDEFGH") and 20 < len(mouths.mouths) < 60


def test_lips_that_must_touch_always_do(mouths):
    """However fast it is said, and at whatever moment the video's pictures fall."""
    cues = [(0, "X"), *((0.3 + 0.12 * i + 0.09 * (i % 2 == 0) * 0, "AD"[i % 2]) for i in range(20))]
    short = [(0, "X"), *((0.3 + 0.1 * (i // 2) + (0.02 if i % 2 else 0), "AD"[i % 2]) for i in range(24))]  # closed for only 0.02 s
    for some in (cues, short):
        timeline = line(some, 3)
        starts, shapes = firm_times(timeline)
        ends = [*starts[1:], 3.0]
        assert all(b - a >= min(SHUT, 0.06) - 1e-6 for a, b, s in zip(starts, ends, shapes) if s == "A") and starts == sorted(starts)
        for late in (0, 0.007, 0.02, 0.031):
            actor = MouthActor(mouths, timeline, loud(3))
            seen = np.array([opening(actor.at(t)[1]) for t in np.arange(late, 3, 1 / 30)])
            moments = np.arange(late, 3, 1 / 30)
            for a, b, s in zip(starts, ends, shapes):
                if s == "A":
                    assert seen[(moments >= a) & (moments < b)].min() < 0.3, (a, b)


def test_teeth_reach_the_lip(mouths):
    actor = MouthActor(mouths, line([(0, "D"), (0.5, "G"), (0.55, "D")], 1), loud(1))
    assert np.allclose(actor.at(0.52)[1].straight[13], mouths.shapes["G"][13], atol=0.02)


def test_the_mouth_opens_with_the_sound(mouths):
    for start in (1.0, 1.013, 1.027):
        actor = MouthActor(mouths, line([(0, "X"), (start, "D")], 3), loud(3))
        frames = np.arange(0, 3, 1 / 30)
        seen = np.array([opening(actor.at(t)[1]) for t in frames])
        assert abs(frames[np.argmax(seen > 0.5 * (seen.min() + seen.max()))] - start) <= 1 / 30 + 1e-6


def _shares(actor, moment):
    """How much of each picture is seen in the mouth."""
    before, after, part = actor._move.at(moment)
    wanted = actor.shape(before, moment) * (1 - part) + actor.shape(after, moment) * part
    left, share = 1.0, {}
    for layer in reversed(actor._mouths.layers(wanted, {before: 1 - part, after: part} if before != after else {after: 1.0})):
        share[id(layer.picture)] = share.get(id(layer.picture), 0) + left * layer.amount.max()
        left *= 1 - layer.amount.max()
    return share


def test_moving_is_smooth_and_the_same_after_jumping_about(mouths):
    timeline = line([(0, "X"), (0.2, "D"), (0.5, "F"), (0.8, "B"), (1.1, "E"), (1.4, "H"), (1.7, "C")], 2)
    actor, moments = MouthActor(mouths, timeline, loud(2)), np.arange(0, 2, 1 / 240)
    faces = [actor.at(t)[1] for t in moments]
    lips = np.array([face.straight[[13, 14, 61, 291], :2] for face in faces])
    assert np.abs(np.diff(lips, axis=0)).max() < 0.35  # centimetres in 1/240 s
    for near in (0.2, 0.5, 0.8, 1.1, 1.4, 1.7):  # no picture jumps in, seen in very small steps
        shares = [_shares(actor, moment) for moment in np.arange(near - 0.05, near + 0.05, 1 / 8000)]
        assert max(abs(a.get(key, 0) - b.get(key, 0)) for a, b in zip(shares, shares[1:]) for key in {*a, *b}) < 0.12
    again = MouthActor(mouths, timeline, loud(2))
    for i in (300, 20, 411):
        assert np.array_equal(again.at(moments[i])[1].straight, faces[i].straight)


def test_quiet_speech_opens_less(mouths):
    wide, small = (opening(MouthActor(mouths, line([(0, "D")], 1), loud(1, level)).at(0.5)[1]) for level in (1.0, 0.05))
    assert 0.3 * wide < small < 0.6 * wide


def test_eyes_blink_and_the_head_moves_a_little(mouths):
    actor = MouthActor(mouths, line([(0, "X")], 30), loud(30))
    eyes = np.array([ms.eyes_open(actor.at(t)[1].straight) for t in np.arange(0, 30, 1 / 30)])
    blinks = np.count_nonzero(np.diff((eyes < 0.5 * eyes.max()).astype(int)) == 1)
    assert 4 <= blinks <= 16
    levels = Loudness((np.sin(np.arange(3000) / 40) > 0).astype(np.float32))
    head = head_from_voice(levels, 30)
    assert 1 < np.abs(head.moved[:, :3]).max() < 15 and np.abs(np.diff(head.moved, axis=0)).max() < 1 and head.presence(3) == 1


def test_mirroring_swaps_the_sides(mouths):
    other = mirrored(mouths)
    assert np.allclose(other.base.straight[33], mouths.base.straight[263] * (-1, 1, 1))
    here = np.array([p.points[13] for p in other.mouths[:3]])
    for shot, point in zip(mouths.mouths, here):
        assert point[0] == pytest.approx(shot.picture.shape[1] - 1 - shot.points[13, 0])
    twice = mirrored(other)
    assert np.allclose(twice.shapes["D"], mouths.shapes["D"]) and np.array_equal(twice.picture, mouths.picture)


def test_closed_lips_are_heard():
    ear = LipEar.learn(*(np.asarray(syllables(lips, 6))[::3] for lips in (True, False)))
    assert len(ear.closures(syllables(True, 4, step=0.25)[::3])) >= 13 and not ear.closures(syllables(False, 4, step=0.25)[::3])
    assert LipEar.learn(np.zeros(RATE), np.zeros(RATE)) is None and not ear.closures(np.zeros(100))
    timeline = with_closures(line([(0, "X"), (0.5, "D")], 2), [(0.9, 1.0), (1.0, 1.05), (1.9, 3.0)])
    assert timeline.shapes == "XDADA" and timeline.shape_at(0.95) == "A"


def test_speaking_a_recording(recorded, tmp_path, monkeypatch):
    monkeypatch.setattr(ms, "folder", lambda: recorded)
    sound = np.concatenate([np.zeros(RATE), syllables(True, 2)[::3], np.zeros(RATE)])
    soundfile.write(tmp_path / "मेरी आवाज़.wav", sound, RATE)
    steps = []
    played = play_voice(tmp_path / "मेरी आवाज़.wav", "en", "pa pa pa", steps.append)
    actor = played.make_actor(True)
    seen = np.array([opening(actor.at(t)[1]) for t in np.arange(0, 4, 1 / 30)])
    assert seen[:27].max() < 0.35 and seen[33:85].max() > 0.6 and seen[100:].max() < 0.35 and steps == sorted(steps) and steps[-1] == 1


def test_the_folder(recorded, tmp_path):
    for file in recorded.iterdir():
        shutil.copy(file, tmp_path)
    old = ms.takes(tmp_path)
    assert ms.is_complete(tmp_path)
    ms.keep({"D": ms.Take(old["D"].file, 1.0, 2.0)}, tmp_path)
    assert ms.takes(tmp_path)["D"].begin == 1.0 and ms.version(tmp_path) != ms.version(recorded)
    (tmp_path / "take-cancelled.mp4").write_bytes(b"x")
    ms.tidy(tmp_path)
    assert not (tmp_path / "take-cancelled.mp4").exists() and ms.is_complete(tmp_path)
    ms.delete(tmp_path)
    assert not list(tmp_path.iterdir()) and not ms.is_complete(tmp_path)
    with pytest.raises(MouseError, match="isn’t complete"):
        ms.load(tmp_path)
    for text in ("{", '{"version": 1, "takes": []}', '{"version": 1, "takes": {"D": {"file": "../../x.mp4", "begin": 0, "end": 1}}}'):
        (tmp_path / "set.json").write_text(text)
        assert ms.takes(tmp_path) == {}


def test_no_face_says_which_ones(tmp_path):
    prompts = [p for p in ms.PROMPTS if p.shape in ("X", "D")]
    takes = record_set(tmp_path, prompts)
    takes |= {shape: ms.Take(takes["X"].file, 900, 903) for shape in ms.BY_SHAPE if shape not in takes}
    with pytest.raises(ms.Unclear) as problem:
        ms.build(tmp_path, takes)
    assert "D" not in problem.value.shapes and "A" in problem.value.shapes
