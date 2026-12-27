from dataclasses import replace

import numpy as np
import pytest
import soundfile
from scipy.ndimage import gaussian_filter1d

from mouse.animation.moods import MOODS, MoodSpan, mood_values
from mouse.animation.motion import BLINK, DOUBLE_BLINK_CHANCE, EAR_TURN, GLANCE_X, GLANCE_Y, SQUASH, Motion, extreme_poses
from mouse.audio.loudness import Loudness
from mouse.audio.pitch import Pitch, measure_pitch
from mouse.cli import _moods
from mouse.core.errors import MouseError
from mouse.lipsync.timeline import MouthTimeline

FRAME = 1 / 30


@pytest.fixture
def long_project(project):
    """Ten minutes with bursts of speech, and all sliders in the middle."""
    seconds = 600
    time = np.arange(seconds * 100) / 100
    speaking = (time % 20 < 14) & (np.sin(2 * np.pi * 2.3 * time) > 0)
    mouth = MouthTimeline.from_cues([(i * 0.2, "XDBAEC"[i % 6]) for i in range(seconds * 5)], seconds * 1000, 1000)
    return replace(project, mouth=mouth, loudness=Loudness(gaussian_filter1d(speaking.astype(np.float32), 12)), pitch=Pitch(6 * np.sin(time)),
                   blinking=0.5, brow_movement=0.5, ear_wiggle=0.5, bounce=0.5)  # fmt: skip


def looks(project, start=0.0, end=60.0):
    motion = Motion(project)
    return [motion.at(i * FRAME) for i in range(int(start * 30), int(end * 30))]


def test_blinks_are_natural(long_project):
    starts = np.array(Motion(long_project)._blinks)
    gaps = np.diff(starts)
    double = gaps < 0.5
    assert 0.12 <= BLINK <= 0.18
    assert (gaps[double] > BLINK).all()
    assert gaps[~double].min() >= 2 and gaps[~double].max() <= 6
    assert np.std(gaps[~double]) > 0.4
    assert 0.3 * DOUBLE_BLINK_CHANCE < double.mean() < 2.5 * DOUBLE_BLINK_CHANCE


def test_every_blink_is_seen_at_30_frames_a_second(long_project):
    motion = Motion(long_project)
    for start in motion._blinks[:80]:
        first = int(np.ceil(start * 30))
        assert max(motion.at((first + i) * FRAME).blink for i in range(5)) >= 0.75


def test_seed_decides_the_random_parts(long_project):
    assert looks(long_project) == looks(long_project)
    assert Motion(long_project)._blinks != Motion(replace(long_project, seed=2))._blinks


def test_eyes_mostly_look_at_the_viewer(long_project):
    gaze = np.array([look.gaze for look in looks(long_project, 0, 300)])
    ahead = (np.abs(gaze) < 0.01).all(axis=1).mean()
    assert 0.6 < ahead < 0.95
    assert np.abs(gaze[:, 0]).max() <= GLANCE_X and np.abs(gaze[:, 1]).max() <= GLANCE_Y


def test_silence_rests_the_mouth_but_the_object_stays_alive(project):
    count = 2000
    quiet = replace(project, mouth=MouthTimeline((0,), "X", count, 100), loudness=Loudness(np.zeros(count, np.float32)),
                    pitch=Pitch(np.zeros(count, np.float32)))  # fmt: skip
    seen = looks(quiet, 0, 20)
    assert {look.shape for look in seen} == {"X"}
    assert max(look.blink for look in seen) > 0.9
    assert len({look.pose for look in seen}) > 100
    assert max(abs(look.ear_turn) for look in seen) < 0.01


def test_sliders_at_zero_stop_each_movement(long_project):
    still = looks(replace(long_project, blinking=0, brow_movement=0, ear_wiggle=0, bounce=0))
    assert {(look.blink, look.brow_lift, look.ear_turn, look.pose.lift, look.pose.turn) for look in still} == {(0, 0, 0, 0, 0)}


def test_movement_stays_in_range_and_is_smooth(long_project):
    lively = replace(long_project, blinking=1, brow_movement=1, ear_wiggle=1, bounce=1, moods=(MoodSpan(0, 600, "excited"),))
    seen = looks(lively, 0, 120)
    lift, turn = np.array([(look.pose.lift, look.pose.turn) for look in seen]).T
    limits = extreme_poses(1)
    assert lift.min() >= 0 and lift.max() <= max(p.lift for p in limits)
    assert np.abs(turn).max() <= max(p.turn for p in limits)
    ears, brows = np.array([(look.ear_turn, look.brow_lift) for look in seen]).T
    assert 3 < np.abs(ears).max() <= EAR_TURN and ears.min() < 0  # it swings back past the middle
    assert np.abs(np.diff(ears)).max() < 9 and np.abs(np.diff(brows)).max() < 6
    assert max(abs(look.squash) for look in seen) <= SQUASH


def test_eyebrows_rise_with_pitch(project):
    count = 621
    pitch = np.zeros(count, np.float32)
    pitch[300:400] = 5
    motion = Motion(replace(project, loudness=Loudness(np.zeros(count, np.float32)), pitch=Pitch(pitch)))
    assert motion.at(3.5).brow_lift > motion.at(1.0).brow_lift + 5


def test_moods_blend_over_about_300_ms():
    times = np.arange(0, 6, 0.01)
    corner = mood_values([MoodSpan(1, 3, "sad"), MoodSpan(3, 5, "happy")], times)["corner"]
    at = lambda t: corner[round(t * 100)]
    assert at(0.9) == 0 and at(1.35) == MOODS["sad"].corner and at(3.35) == MOODS["happy"].corner and at(5.5) == 0
    assert MOODS["sad"].corner < at(1.15) < 0
    assert np.abs(np.diff(corner)).max() < 2.5


def test_mood_list_from_the_command_line():
    assert _moods("4.5:Sad, 0:happy,99:calm", 10) == (MoodSpan(0, 4.5, "happy"), MoodSpan(4.5, 10, "sad"))
    for text in ("happy", "0:joyful", "x:sad", "-1:sad"):
        with pytest.raises(MouseError):
            _moods(text, 10)
    with pytest.raises(MouseError):
        mood_values([MoodSpan(0, 2, "sad"), MoodSpan(1, 3, "calm")], np.arange(3.0))


@pytest.mark.parametrize("hertz", [85, 130, 210, 380, 460])
def test_pitch(tmp_path, hertz):
    time = np.arange(16000 * 40) / 16000  # longer than one block
    high = (time > 30.5) & (time < 31.5)
    phase = np.cumsum(hertz * np.where(high, 2 ** (4 / 12), 1)) / 16000 * 2 * np.pi
    soundfile.write(tmp_path / "a.wav", 0.1 * sum(np.sin(k * phase) / k for k in range(1, 6)), 16000)
    pitch = measure_pitch(tmp_path / "a.wav").semitones
    assert len(pitch) == 4000
    assert abs(pitch[3100] - 4) < 0.4 and np.abs(pitch[200:2900]).max() < 0.3


def test_silence_and_noise_have_no_pitch(tmp_path):
    for name, sound in (("quiet", np.zeros(16000)), ("noise", np.random.default_rng(1).normal(0, 0.1, 16000)), ("tiny", np.zeros(5))):
        soundfile.write(tmp_path / name, sound, 16000, format="WAV")
        assert np.abs(measure_pitch(tmp_path / name).semitones).max() < 3
