"""Moods, corrected mouths, suggestions and the waveform overview, without a window."""

import json
from dataclasses import replace

import numpy as np
import pytest

from mouse.animation.moods import MOODS, MoodSpan, mood_values
from mouse.animation.suggest import suggest_moods
from mouse.audio.loudness import Loudness
from mouse.audio.overview import Overview
from mouse.audio.pitch import Pitch
from mouse.core.document import Content, Document, Media
from mouse.core.project_file import content_from_json, content_to_json
from mouse.core.timeline_editor import NEW_MOOD, SHORTEST, Expressions, TimelineEditor
from mouse.lipsync.timeline import MouthFix, MouthTimeline

MOUTH = MouthTimeline((0, 100, 200, 300), "XBDX", 400, 100)


def spans(editor):
    return [(round(m.start, 3), round(m.end, 3), m.mood) for m in editor.moods]


def editor(*moods, seconds=60.0):
    return TimelineEditor(seconds, Expressions(tuple(MoodSpan(*m) for m in moods)))


def test_adding_moods():
    e = editor()
    e.add("happy", 10)
    assert spans(e) == [(10, 14, "happy")] and e.selected == 0
    e.add("sad", 58)  # near the end it moves back to fit
    assert spans(e)[1] == (56, 60, "sad") and e.selected == 1
    e.add("angry", 11)  # on top of another mood
    assert spans(e)[0] == (10, 14, "angry")
    e.add("calm", 8)  # a small gap: as much as fits
    assert spans(e)[0] == (6, 10, "calm")
    for _ in range(4):
        e.undo()
    assert spans(e) == [] and not e.history.can_undo
    e.redo()
    assert spans(e) == [(10, 14, "happy")] and e.selected == 0


def test_a_mood_in_a_very_short_recording_and_a_tight_gap():
    e = editor(seconds=0.5)
    e.add("happy", 0.4)
    assert spans(e) == [(0, 0.5, "happy")]
    e = editor((0, 5, "sad"), (5.2, 9, "calm"))
    e.add("happy", 5.1)
    assert spans(e)[1] == (5, 5.2, "happy")


def test_moving_stops_at_other_moods_and_jumps_into_gaps():
    e = editor((0, 4, "happy"), (10, 14, "sad"), (16, 20, "calm"))
    e.select(0)
    e.begin()
    e.move(7)
    assert spans(e)[0] == (6, 10, "happy")
    e.move(13)  # the 2 second gap is too small
    assert spans(e)[-1] == (20, 24, "happy") or spans(e)[0] == (6, 10, "happy")
    e.move(19)
    assert spans(e)[-1] == (20, 24, "happy") and e.selected == 2 and e.mood.mood == "happy"
    e.move(500)
    assert spans(e)[-1] == (56, 60, "happy")
    e.move(-3)
    assert spans(e)[0] == (0, 4, "happy")
    assert not e.end()  # back where it began
    e.begin()
    e.move(5.9, snap=0.2)
    assert spans(e)[0] == (6, 10, "happy")
    e.move(3.05, snap=0.2, to=(3.0,))
    assert spans(e)[0] == (3, 7, "happy")
    assert e.end() and e.history.can_undo


def test_resizing():
    e = editor((2, 6, "happy"), (10, 14, "sad"))
    e.select(0)
    e.begin()
    e.resize(True, 30)
    assert spans(e)[0] == (2, 10, "happy")
    e.resize(True, -30)
    assert spans(e)[0] == (2, 2 + SHORTEST, "happy")
    e.resize(False, -30)
    assert spans(e)[0] == (0, 6, "happy")
    e.resize(False, 30)
    assert spans(e)[0] == (6 - SHORTEST, 6, "happy")
    e.resize(True, 1.05, snap=0.1, to=(7.0,))
    assert spans(e)[0] == (2, 7, "happy")
    e.end()
    e.undo()
    assert spans(e)[0] == (2, 6, "happy")


def test_random_changes_never_overlap():
    random = np.random.default_rng(3)
    e = editor(seconds=40)
    for _ in range(600):
        kind = random.integers(5)
        if kind == 0 or not e.moods:
            e.add(str(random.choice(list(MOODS))), float(random.uniform(0, 40)))
        elif kind == 1 and len(e.moods) > 5:
            e.select(int(random.integers(len(e.moods))))
            e.delete()
        elif kind == 2:
            e.undo()
        else:
            e.select(int(random.integers(len(e.moods))))
            e.begin()
            for _ in range(4):
                by, snap = float(random.uniform(-50, 50)), float(random.choice([0, 0.5]))
                e.move(by, snap) if kind == 3 else e.resize(bool(random.integers(2)), by, snap)
            e.end()
        assert all(0 <= m.start < m.end <= 40 for m in e.moods) and all(a.end <= b.start for a, b in zip(e.moods, e.moods[1:]))
        mood_values(e.moods, np.arange(0, 40, 1.0))


def test_moods_after_the_end_are_dropped():
    e = editor((1, 5, "sad"), (8, 90, "happy"), (95, 99, "calm"), seconds=10)
    assert spans(e) == [(1, 5, "sad"), (8, 10, "happy")]


def test_correcting_a_mouth():
    e = TimelineEditor(4)
    e.fix_mouth(100, 200, "F", MOUTH)
    fixed = MOUTH.corrected(e.now.fixes)
    assert (fixed.starts, fixed.shapes) == ((0, 100, 200, 300), "XFDX") and e.is_fixed(100, 200) and not e.is_fixed(200, 300)
    e.fix_mouth(100, 200, "D", MOUTH)  # the same as the next one, so they join
    joined = MOUTH.corrected(e.now.fixes)
    assert (joined.starts, joined.shapes) == ((0, 100, 300), "XDX")
    e.fix_mouth(100, 200, "B", MOUTH)  # what it was anyway
    assert e.now.fixes == ()
    e.undo()
    e.fix_mouth(100, 300, None, MOUTH)
    assert e.now.fixes == () and MOUTH.corrected(()) is MOUTH


def test_corrections_that_do_not_match_the_blocks():
    """After choosing another language, the mouths can start at other moments."""
    fixed = MOUTH.corrected((MouthFix(150, 250, "F"), MouthFix(250, 260, "A"), MouthFix(390, 900, "C")))
    assert fixed.starts == (0, 100, 150, 250, 260, 300, 390) and fixed.shapes == "XBFADXC"
    later = MOUTH.corrected((MouthFix(1100, 1150, "F"), MouthFix(5, 9, "A")), offset=1000)
    assert later.starts == (0, 100, 150, 200, 300) and later.shapes == "XFBDX"
    e = TimelineEditor(4, Expressions(fixes=(MouthFix(100, 300, "F"),)))
    e.fix_mouth(150, 200, "A", MOUTH)
    assert e.now.fixes == (MouthFix(100, 150, "F"), MouthFix(150, 200, "A"), MouthFix(200, 300, "F"))


def test_many_random_corrections_match_a_simple_check():
    random = np.random.default_rng(5)
    for _ in range(200):
        e, wanted = TimelineEditor(4), [MOUTH.shape_at(i / 100) for i in range(400)]
        for _ in range(6):
            a, b = sorted(random.choice(401, 2, replace=False).tolist())
            shape = str(random.choice(list("ABCDEFGHX")))
            e.fix_mouth(a, b, shape, MOUTH)
            wanted[a:b] = shape * (b - a)
        fixed = MOUTH.corrected(e.now.fixes)
        assert [fixed.block_at(i)[2] for i in range(400)] == wanted


def test_blocks():
    assert MOUTH.block_at(150) == (100, 200, "B") and MOUTH.block_at(100) == (100, 200, "B")
    assert MOUTH.block_at(9999) == (300, 400, "X") and MOUTH.block_at(-4) == (0, 100, "X")


def test_a_new_recording_clears_corrections_and_keeps_moods_that_fit(tmp_path):
    document = Document.new(tmp_path / "a")
    first, second = Media("voice-00000000.wav", "a"), Media("voice-00000001.wav", "b")
    document.use_voice(first, 60)
    document.update(moods=(MoodSpan(1, 5, "sad"), MoodSpan(8, 20, "happy"), MoodSpan(30, 40, "calm")), mouth_fixes=(MouthFix(0, 5, "A"),))
    before = document.content
    document.use_voice(first, 60)  # only opened again
    assert document.content == before
    document.use_voice(second, 10)
    assert document.content.moods == (MoodSpan(1, 5, "sad"), MoodSpan(8, 10, "happy")) and document.content.mouth_fixes == ()


def test_saving_moods_and_corrections():
    content = Content(moods=(MoodSpan(1, 5, "sad"),), mouth_fixes=(MouthFix(0, 5, "A"), MouthFix(5, 9, "X")), bounce=0.2)
    data = json.loads(json.dumps(content_to_json(content)))
    assert content_from_json(data) == content
    del data["mouth_fixes"]  # as in version 3
    assert content_from_json(data) == replace(content, mouth_fixes=())


@pytest.mark.parametrize("bad", [
    {"moods": [{"start": 0, "end": 5, "mood": "sad"}, {"start": 4, "end": 6, "mood": "sad"}]}, {"mouth_fixes": [[0, 5, "Q"]]},
    {"mouth_fixes": [[5, 5, "A"]]}, {"mouth_fixes": [[-1, 5, "A"]]}, {"mouth_fixes": [[0, 5, "AB"]]}, {"mouth_fixes": [[0, 5, ""]]},
    {"mouth_fixes": [[0, 5, "A"], [4, 6, "A"]]}, {"mouth_fixes": [[True, 5, "A"]]}, {"mouth_fixes": [7]}, {"mouth_fixes": "x"},
])  # fmt: skip
def test_damaged_moods_and_corrections_are_refused(bad):
    with pytest.raises(ValueError):
        content_from_json({**content_to_json(Content()), **bad})


def voice(*pieces):
    """(seconds, loudness, semitones) pieces, with short pauses like real speech."""
    loud = np.concatenate([np.where(np.arange(int(s * 100)) % 100 < 80, level, 0) for s, level, _ in pieces])
    high = np.concatenate([np.full(int(s * 100), tone, float) for s, _, tone in pieces])
    return Loudness(loud.astype(np.float32)), Pitch(high)


def test_suggestions_are_only_calm_and_excited():
    found = suggest_moods(*voice((10, 0.6, 0), (6, 0.95, 5), (10, 0.6, 0), (6, 0.25, -2), (10, 0.6, 0)))
    assert [m.mood for m in found] == ["excited", "calm"]
    assert found[0].start == pytest.approx(10, abs=1.2) and found[0].end == pytest.approx(16, abs=1.2)
    assert found[1].start == pytest.approx(26, abs=1.2) and found[1].end == pytest.approx(32, abs=1.2)


def test_suggestions_leave_the_users_moods_alone():
    sound = voice((10, 0.6, 0), (6, 0.95, 5), (10, 0.6, 0), (6, 0.25, -2), (10, 0.6, 0))
    mine = (MoodSpan(12.5, 30, "sad"),)
    e = TimelineEditor(42, Expressions(mine))
    e.add_all(suggest_moods(*sound, mine))
    assert mine[0] in e.moods and all(a.end <= b.start for a, b in zip(e.moods, e.moods[1:]))


def test_no_suggestions_for_an_even_silent_or_tiny_voice():
    assert suggest_moods(*voice((40, 0.6, 0))) == ()
    assert suggest_moods(Loudness(np.zeros(3000, np.float32)), Pitch(np.zeros(3000))) == ()
    assert suggest_moods(Loudness(np.ones(20, np.float32)), Pitch(np.ones(20))) == ()


def test_the_overview_never_misses_a_loud_moment():
    values = np.random.default_rng(1).random(100_003).astype(np.float32)
    overview = Overview(values, 100)
    for start, step in ((0, 0.01), (3.21, 0.037), (100, 0.5), (0, 1.7), (-5, 12.0), (990, 1.0)):
        bars = overview.bars(start, step, 80)
        for i, bar in enumerate(bars):
            a, b = (start + i * step) * 100, (start + (i + 1) * step) * 100
            inside = values[max(0, int(np.ceil(a - 1e-6))) : max(0, int(np.floor(b + 1e-6)))]
            spare = max(2, step * 100)
            around = values[max(0, int(a - spare)) : max(0, int(b + spare))]
            assert (not len(inside) or bar >= inside.max()) and bar <= (around.max() if len(around) else 0)


def test_mood_values_are_the_same_as_before_the_speed_up():
    moods = (MoodSpan(0.1, 0.25, "sad"), MoodSpan(0.25, 1, "happy"), MoodSpan(2, 3, "angry"))
    times = np.arange(400) / 100
    values = mood_values(moods, times)
    assert values["corner"][99] == MOODS["happy"].corner and values["corner"][-1] == pytest.approx(0) and values["corner"][0] == 0
    assert NEW_MOOD > SHORTEST
