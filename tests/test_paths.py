"""Rhubarb only works from a folder with a plain name."""

from mouse.core import paths


def test_rhubarb_is_copied_to_a_plain_folder_when_needed(tmp_path, monkeypatch):
    monkeypatch.setenv("PROGRAMDATA", str(tmp_path / "ProgramData"))
    paths._plain.cache_clear()
    own = tmp_path / "मेरा फ़ोल्डर" / "rhubarb.exe"
    (own.parent / "res" / "sphinx").mkdir(parents=True)
    own.write_bytes(b"program")
    (own.parent / "res" / "sphinx" / "words.dict").write_bytes(b"words")
    copy = paths._plain(own)
    assert str(copy.relative_to(tmp_path)).isascii() and copy.read_bytes() == b"program"
    assert (copy.parent / "res" / "sphinx" / "words.dict").read_bytes() == b"words"
    copy.write_bytes(b"changed")  # by an update, or by someone else
    paths._plain.cache_clear()
    assert paths._plain(own).read_bytes() == b"program" and not list(copy.parent.glob("*.part"))
    paths._plain.cache_clear()
