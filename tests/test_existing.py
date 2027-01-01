"""Making a large video that Mouse exported smaller."""

from dataclasses import replace

import numpy as np
import pytest
from conftest import decode, decode_sound

from mouse.core.errors import MouseError
from mouse.export.existing import ExistingVideo, _sizes_in_index, check_copy, look_at
from mouse.export.exporter import export_video, frame_count, packet_sizes
from mouse.render.renderer import Renderer


@pytest.fixture
def big(tmp_path, project, beeps):
    path = tmp_path / "velké वीडियो.mov"
    renderer = Renderer(project, 360)
    export_video(renderer, beeps, path, "mov")
    return path


@pytest.mark.parametrize("kind, ending", [("webm", "webm"), ("mask", "mp4"), ("mp4", "mp4")])
def test_it_becomes_smaller_and_nothing_is_lost(big, tmp_path, kind, ending):
    before = big.read_bytes()
    source = ExistingVideo(big)
    made = export_video(source, big, tmp_path / f"a.{ending}", kind, "blue")
    source.close()
    check_copy(source.facts, made, kind)
    assert made.size < len(before) / 3 and big.read_bytes() == before
    old, new = decode(big, source.width, source.height), decode(made.path, source.width, source.height)
    assert len(old) == len(new) == source.facts.count
    solid = old[36][..., 3] == 255
    assert np.abs(old[36][solid][:, :3].astype(int) - new[36][solid][:, :3]).mean() < 6
    if kind == "webm":
        assert np.abs(old[36][..., 3].astype(int) - new[36][..., 3]).mean() < 1.5
    a, b = decode_sound(big), decode_sound(made.path)
    size = min(len(a), len(b))
    shift = np.fft.irfft(np.fft.rfft(a[:size], 2 * size) * np.conj(np.fft.rfft(b[:size], 2 * size))).argmax()
    assert min(shift, 2 * size - shift) < 48


def test_any_moment_can_be_drawn(big):
    source = ExistingVideo(big)
    every = decode(big, source.width, source.height)
    for number in (0, 1, 2, 50, 30, len(every) - 1):
        assert np.abs(source.straight(number / 30).astype(int) - every[number]).max() <= 2, number
    source.close()
    assert _sizes_in_index(big) == packet_sizes(big) and len(_sizes_in_index(big)) == source.facts.count


def test_what_it_refuses(big, project, beeps, tmp_path):
    (tmp_path / "text.mov").write_bytes(b"no video at all")
    with pytest.raises(MouseError, match="can’t read"):
        look_at(tmp_path / "text.mov")
    made = export_video(Renderer(project, 240), beeps, tmp_path / "green.mp4", "mp4")
    with pytest.raises(MouseError, match="no transparent background"):
        ExistingVideo(made.path)
    facts = look_at(big)
    with pytest.raises(MouseError, match="original is unchanged"):
        check_copy(replace(facts, count=facts.count + 1), made, "mp4")
    assert frame_count(ExistingVideo(big)) == facts.count
