"""Gets the programs and the model that go inside the Windows app, always exactly the same files.

    python build_app/get_parts.py           the programs and the model
    python build_app/get_parts.py programs  only the programs

Sources and licences are in THIRD_PARTY_LICENSES.md. Only building Mouse needs this; the app itself never downloads anything.
"""

import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
DOWNLOADS = ROOT / "out" / "downloads"
PROGRAMS = ROOT / "bin" / "windows"
FFMPEG = "ffmpeg-n9.1-7-gb19b76de55-win64-lgpl-shared-9.1.zip"
RHUBARB = "Rhubarb-Lip-Sync-1.14.0-Windows.zip"
MODEL = "birefnet-v2-dis5k.onnx"
FILES = {
    FFMPEG: ("https://github.com/BtbN/FFmpeg-Builds/releases/download/autobuild-2026-11-30-12-45/" + FFMPEG,
             "6a8af335105d39a89a4314b03d913e5e2d37a54301ba3c88e9d4a02b04fdced7"),
    RHUBARB: ("https://github.com/DanielSWolf/rhubarb-lip-sync/releases/download/v1.14.0/" + RHUBARB,
              "62fa416a8d5e382a3828ee4bef358ce520d0b4cabdeaea75a7ac266d098d1fe3"),
    MODEL: ("https://huggingface.co/ZhengPeng7/BiRefNet-V2-DIS5K/resolve/aac41a2f9b42a1a43b6b386f938c8dfbad41e91f/onnx/model.onnx",
            "7d0e39e5daf93491f0266424908e6abd9ae1871bca5780459d347e2bea69576a"),
}  # fmt: skip


def checksum(path: Path) -> str:
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def get(name: str, target: Path) -> Path:
    """Download, unless the right file is already there."""
    url, expected = FILES[name]
    if target.is_file() and checksum(target) == expected:
        print(f"{name}: already here")
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    unfinished = target.with_name(target.name + ".part")
    print(f"{name}: downloading", flush=True)
    with urllib.request.urlopen(url, timeout=60) as source, open(unfinished, "wb") as file:
        shutil.copyfileobj(source, file, 1 << 20)
    if checksum(unfinished) != expected:
        unfinished.unlink()
        sys.exit(f"{name} is not the expected file (its checksum is different), so it was deleted.")
    unfinished.replace(target)
    return target


def unpack(archive: Path, wanted) -> None:
    """`wanted` turns a path inside the zip's own folder into where it goes, or None to leave it out."""
    with zipfile.ZipFile(archive) as packed:
        for item in packed.infolist():
            place = None if item.is_dir() else wanted(PurePosixPath(*PurePosixPath(item.filename).parts[1:]))
            if place is not None:
                target = (PROGRAMS / place).resolve()
                if not target.is_relative_to(PROGRAMS.resolve()):
                    sys.exit(f"{archive.name} has an unsafe path inside: {item.filename}")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(packed.read(item))


def from_ffmpeg(path: PurePosixPath) -> str | None:
    if path.parts[0] == "bin" and path.name != "ffplay.exe":
        return path.name
    return "FFmpeg-LICENSE.txt" if str(path) == "LICENSE.txt" else None


def from_rhubarb(path: PurePosixPath) -> str | None:
    if path.parts[0] == "res" or path.name == "rhubarb.exe":
        return str(path)
    return "Rhubarb-LICENSE.md" if str(path) == "LICENSE.md" else None


if __name__ == "__main__":
    unpack(get(FFMPEG, DOWNLOADS / FFMPEG), from_ffmpeg)
    unpack(get(RHUBARB, DOWNLOADS / RHUBARB), from_rhubarb)
    if sys.argv[1:] != ["programs"]:
        get(MODEL, ROOT / "assets" / "models" / MODEL)
