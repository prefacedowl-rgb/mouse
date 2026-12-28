"""Make a talking object from the command line.

    python -m mouse.cli --photo box.jpg --audio voice.wav --out talk.mov talk.webm talk.mp4

The ending chooses the format: .mov and .webm are transparent, .mp4 is a green
screen, and .png saves one picture (see --at).
"""

import argparse
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from mouse.audio.convert import convert_for_analysis
from mouse.animation.moods import MOODS, MoodSpan
from mouse.audio.loudness import measure_loudness
from mouse.audio.pitch import measure_pitch
from mouse.core.errors import Cancelled, MouseError
from mouse.core.paths import FACE_SETS
from mouse.core.photo import load_photo
from mouse.core.project import Project, default_face
from mouse.core.project_file import open_project
from mouse.cutout.edges import clean_edge_colours
from mouse.cutout.mask import adjust_edges
from mouse.cutout.service import cut_out
from mouse.export.exporter import SPARE_BYTES, estimate_size, export_video, frame_count, free_space
from mouse.export.formats import FORMATS
from mouse.export.key_colour import KEY_COLOURS, suggest_key_colour
from mouse.lipsync.rhubarb import find_mouth_shapes
from mouse.render.renderer import SHAPE_RATIOS, Framing, Renderer

SLIDERS = {"blink": "blinking", "brows": "eyebrow movement", "ears": "ear wiggle", "bounce": "head bounce"}
QUALITIES = {"720p": 720, "1080p": 1080, "4k": 2160}


def _pair(text: str) -> tuple[float, float]:
    try:
        x, y = (float(part) for part in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("use two numbers, like 0.5,0.4") from None
    return x, y


def _moods(text: str, seconds: float) -> tuple[MoodSpan, ...]:
    """Read “0:happy,4.5:sad”. Each mood lasts until the next one."""
    try:
        starts = sorted((float(start), name.strip().lower()) for start, name in (item.split(":") for item in text.split(",")))
    except ValueError:
        raise MouseError("Write moods as start:mood, like --moods 0:happy,4.5:sad") from None
    starts = [item for item in starts if item[0] < seconds]
    ends = [start for start, _ in starts[1:]] + [seconds]
    return tuple(MoodSpan(start, end, name) for (start, name), end in zip(starts, ends))


def _arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mouse", description="Make any object talk.")
    parser.add_argument("--project", type=Path, help="a .mouse file saved by the app, instead of --photo and --audio")
    parser.add_argument("--photo", type=Path)
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--out", type=Path, required=True, nargs="+", help="files ending in .mov, .webm, .mp4 or .png")
    parser.add_argument("--language", default="en", help="en for English; anything else works by sound alone")
    parser.add_argument("--face", default="paper", choices=sorted(p.name for p in FACE_SETS.iterdir() if p.is_dir()))
    parser.add_argument("--face-at", type=_pair, help="middle of the face, as fractions of the photo, like 0.5,0.4")
    parser.add_argument("--face-size", type=float, default=1.0)
    parser.add_argument("--moods", help=f"start:mood pairs, like 0:happy,4.5:sad. Moods: {', '.join(MOODS)}")
    for name, label in SLIDERS.items():
        parser.add_argument(f"--{name}", type=int, default=50, help=f"{label}, 0 to 100")
    parser.add_argument("--seed", type=int, default=1, help="another number gives other blinks and glances")
    parser.add_argument("--shape", default="fit", choices=list(SHAPE_RATIOS))
    parser.add_argument("--zoom", type=float, default=1.0, help="size of the object in the frame")
    parser.add_argument("--move", type=_pair, default=(0.0, 0.0), help="move the object, as fractions of the frame")
    parser.add_argument("--quality", default="1080p", choices=list(QUALITIES))
    parser.add_argument("--key", default="auto", choices=["auto", *KEY_COLOURS], help="green screen colour")
    parser.add_argument("--at", type=float, default=0.0, help="time in seconds for a .png picture")
    return parser


def _clock(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def _show(label: str, part: float) -> None:
    end = "\n" if part >= 1 else ""
    print(f"\r{label} {part:4.0%}", end=end, flush=True)


def run(options: argparse.Namespace) -> None:
    for target in options.out:
        if target.suffix.lower() not in {".png", *(f.suffix for f in FORMATS.values())}:
            raise MouseError(f"“{target.name}” must end in .mov, .webm, .mp4 or .png.")
    sliders = {name: getattr(options, name) for name in SLIDERS}
    if any(not 0 <= value <= 100 for value in sliders.values()) or options.face_size <= 0 or options.zoom <= 0:
        raise MouseError("Blink, brows, ears and bounce must be 0 to 100, and sizes must be more than 0.")
    if options.seed < 0:
        raise MouseError("The seed must be 0 or more.")
    if options.project:
        with tempfile.TemporaryDirectory(prefix="mouse-") as folder:
            document = open_project(options.project, Path(folder) / "project")
            if not document.content.photo or not document.content.voice:
                raise MouseError("This project needs a photo and a voice first. Add them in the app.")
            options.audio = document.media_path(document.content.voice)
            options.language = document.content.language
            if document.painted is None:
                _make(options, *cut_out(document.photo()))
            elif not document.painted.any():
                raise MouseError("Nothing is kept in this project’s cut-out. Fix it in the app first.")
            else:
                edges = document.content.edges
                mask = adjust_edges(document.painted, edges.smooth, edges.feather, edges.grow)
                _make(options, clean_edge_colours(document.photo().rgb, mask), mask)
        return
    if not options.photo or not options.audio:
        raise MouseError("Give a --photo and an --audio file, or a --project saved by the app.")
    photo = load_photo(options.photo)
    if photo.is_small:
        print("Note: this photo is small, so the video may look soft.")
    print("Cutting out the object…", flush=True)
    _make(options, *cut_out(photo))


def _make(options: argparse.Namespace, rgb: np.ndarray, mask: np.ndarray) -> None:
    sliders = {name: getattr(options, name) for name in SLIDERS}
    with tempfile.TemporaryDirectory(prefix="mouse-") as folder:
        wav = Path(folder) / "voice.wav"
        convert_for_analysis(options.audio, wav)
        loudness = measure_loudness(wav)
        pitch = measure_pitch(wav)
        if loudness.is_silent:
            print("Note: this recording is silent, so the mouth will stay still.")
        lipsync = find_mouth_shapes(wav, options.language, lambda part: _show("Finding mouth shapes", part))
    for start, end in lipsync.guessed:
        print(f"Note: lip sync failed from {_clock(start)} to {_clock(end)}, so the mouth follows loudness there. "
              "Run it again to retry just that part.")  # fmt: skip
    mouth = lipsync.mouth
    parts = default_face(mask, options.face_at, options.face_size)
    moods = _moods(options.moods, mouth.length / mouth.rate) if options.moods else ()
    project = Project(rgb, mask, parts, mouth, loudness, pitch, moods, options.face, sliders["blink"] / 100,
                      sliders["brows"] / 100, sliders["ears"] / 100, sliders["bounce"] / 100, options.seed)  # fmt: skip
    renderer = Renderer(project, QUALITIES[options.quality], Framing(options.shape, options.zoom, *options.move))
    for target in options.out:
        _save(options, renderer, target)


def _save(options: argparse.Namespace, renderer: Renderer, target: Path) -> None:
    if target.suffix.lower() == ".png":
        picture = cv2.cvtColor(renderer.straight(options.at), cv2.COLOR_RGBA2BGRA)
        try:
            target.write_bytes(cv2.imencode(".png", picture)[1].tobytes())
        except OSError:
            raise MouseError(f"“{target}” could not be saved. Choose another folder.") from None
        print(f"Saved {target}")
        return
    kind = next(f for f in FORMATS.values() if f.suffix == target.suffix.lower())
    if not target.parent.is_dir():
        raise MouseError(f"The folder “{target.parent}” does not exist. Choose another folder.")
    key = options.key
    if key == "auto":
        key = suggest_key_colour(renderer.straight(0))
    expected, free = estimate_size(renderer, kind.key, key), free_space(target.parent)
    colour = "" if kind.transparent else f", {key} background"
    print(f"{kind.label}{colour}: {renderer.width}x{renderer.height}, about {expected / 1e6:.0f} MB, {free / 1e9:.1f} GB free")
    if expected + SPARE_BYTES > free:
        raise MouseError("There is not enough disk space. Free some space, or choose WebM or the green screen, which are smaller.")
    started = time.monotonic()
    encoder = export_video(renderer, options.audio, target, kind.key, key,
                           lambda done, total: _show(f"Making {target.name}", done / total))  # fmt: skip
    seconds = time.monotonic() - started
    print(f"Saved {target} ({target.stat().st_size / 1e6:.1f} MB, {frame_count(renderer)} frames, {seconds:.0f}s, {encoder})")
    if kind.transparent:
        print("Some video players show transparency as black. That is normal.")


def main() -> int:
    try:
        run(_arguments().parse_args())
        return 0
    except MouseError as error:
        print(f"\n{error}", file=sys.stderr)
        return 1
    except (KeyboardInterrupt, Cancelled):
        print("\nCancelled.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
