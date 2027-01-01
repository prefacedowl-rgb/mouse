"""Make a talking object from the command line.

    python -m mouse.cli --photo box.jpg --video me.mp4 --out talk.mov talk.webm talk.mp4

The video shows you talking: your own eyes, nose and lips go onto the object.

The ending chooses the format: .mov and .webm are transparent, .mp4 is a green
screen, and .png saves one picture (see --at).
"""

import argparse
import sys
import tempfile
import time
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

from mouse.animation.moods import MOODS, MoodSpan
from mouse.audio.convert import convert_for_analysis
from mouse.audio.loudness import measure_loudness
from mouse.audio.pitch import measure_pitch
from mouse.audio.voice import read_voice
from mouse.core.document import VIDEO_TYPES, Content
from mouse.core.errors import Cancelled, MouseError
from mouse.core.photo import load_photo
from mouse.core.project import QUALITIES, SHAPE_RATIOS, Framing, Project, default_face
from mouse.core.project_file import open_project
from mouse.cutout.edges import clean_edge_colours
from mouse.cutout.mask import adjust_edges
from mouse.cutout.service import cut_out
from mouse.export.exporter import DiskFull, Made, check_space, export_video, frame_count, free_space, save_picture, show_size
from mouse.export.existing import ExistingVideo, check_copy
from mouse.export.formats import FORMATS, LEVELS
from mouse.export.plan import plan_export
from mouse.export.time_left import in_words
from mouse.export.key_colour import KEY_COLOURS, suggest_key_colour
from mouse.film.film import Film
from mouse.film.played import play_video, play_voice
from mouse.film.video import check_video
from mouse.lipsync.rhubarb import find_mouth_shapes
from mouse.render.face_set import face_set_names
from mouse.render.renderer import Renderer
from mouse.render.solid import Solid

SLIDERS = {"blink": "blinking", "brows": "eyebrow movement", "bounce": "head bounce"}
SLIDER_FIELDS = {"blink": "blinking", "brows": "brow_movement", "bounce": "bounce"}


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
    parser.add_argument("--photo", type=Path, help="a photo of the object, or a 3D model of it (.glb)")
    parser.add_argument("--front", type=_pair, default=(0.0, 0.0), metavar="TURN,TILT", help="degrees, for a 3D model: which side gets the face")
    parser.add_argument("--video", type=Path, help="a video of you talking: your own eyes, nose and lips go onto the object")
    parser.add_argument("--audio", type=Path, help="with a drawn face, like in older projects")
    parser.add_argument("--out", type=Path, default=[], nargs="+", help="files ending in .mov, .webm, .mp4 or .png")
    parser.add_argument("--language", default="en", help="en for English; anything else works by sound alone")
    parser.add_argument("--face", choices=face_set_names())
    parser.add_argument("--face-at", type=_pair, help="middle of the face, as fractions of the photo, like 0.5,0.4")
    parser.add_argument("--face-size", type=float, default=1.0)
    parser.add_argument("--moods", help=f"start:mood pairs, like 0:happy,4.5:sad. Moods: {', '.join(MOODS)}")
    for name, label in SLIDERS.items():
        parser.add_argument(f"--{name}", type=int, help=f"{label}, 0 to 100 (normally 50)")
    parser.add_argument("--seed", type=int, help="another number gives other blinks and glances")
    parser.add_argument("--shape", default="fit", choices=list(SHAPE_RATIOS))
    parser.add_argument("--zoom", type=float, default=1.0, help="size of the object in the frame")
    parser.add_argument("--move", type=_pair, default=(0.0, 0.0), help="move the object, as fractions of the frame")
    parser.add_argument("--quality", default="1080p", choices=list(QUALITIES))
    parser.add_argument("--key", default="auto", choices=["auto", *KEY_COLOURS], help="green screen colour")
    parser.add_argument("--at", type=float, default=0.0, help="time in seconds for a .png picture")
    parser.add_argument("--format", choices=FORMATS, help="mp4 (green screen), webm (transparent), mask (two MP4s), hevc (transparent, Mac) or mov "
                        "(ProRes, very large). Left out, the ending decides")
    parser.add_argument("--level", choices=("small", "balanced", "high"), default="balanced", help="how good the picture is")
    parser.add_argument("--limit", type=float, metavar="GB", help="the largest size allowed; normally 10 for each hour")
    parser.add_argument("--shrink", type=Path, metavar="BIG.mov", help="make a video that Mouse exported smaller, instead of --photo or --project")
    parser.add_argument("--check-live", type=float, metavar="SECONDS", help="send a drawn test picture to OBS for so long, without a camera")
    return parser


def _clock(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def _show(label: str, part: float) -> None:
    end = "\n" if part >= 1 else ""
    print(f"\r{label} {part:4.0%}", end=end, flush=True)


def run(options: argparse.Namespace) -> None:
    if options.check_live:
        from mouse.live.check import send_test_picture

        print(send_test_picture(options.check_live))
        return
    if not options.out:
        raise MouseError("Say where the video should go, like --out talk.mov.")
    for target in options.out:
        if target.suffix.lower() not in {".png", *(f.suffix for f in FORMATS.values())}:
            raise MouseError(f"“{target.name}” must end in .mov, .webm, .mp4 or .png.")
    if options.limit is not None and options.limit < 0.001:
        raise MouseError("The limit must be at least 0.001 GB.")
    if options.shrink:
        _shrink(options)
        return
    sliders = {name: getattr(options, name) for name in SLIDERS}
    if any(value is not None and not 0 <= value <= 100 for value in sliders.values()) or options.face_size <= 0 or options.zoom <= 0:
        raise MouseError("Blink, brows and bounce must be 0 to 100, and sizes must be more than 0.")
    if options.seed is not None and options.seed < 0:
        raise MouseError("The seed must be 0 or more.")
    if options.project:
        with tempfile.TemporaryDirectory(prefix="mouse-") as folder:
            document = open_project(options.project, Path(folder) / "project")
            if not document.content.photo or not document.content.voice:
                raise MouseError("This project needs a photo and a voice first. Add them in the app.")
            options.audio = document.media_path(document.content.voice)
            options.language = document.content.language
            make = _make
            if document.content.style == "real":
                make = partial(_make_real, source=options.audio)
            if document.content.is_solid:
                photo = document.photo()
                make(options, photo.rgb, photo.alpha, document.content, solid=photo.solid)
            elif document.painted is None:
                make(options, *cut_out(document.photo()), document.content)
            elif not document.painted.any():
                raise MouseError("Nothing is kept in this project’s cut-out. Fix it in the app first.")
            else:
                edges = document.content.edges
                mask = adjust_edges(document.painted, edges.smooth, edges.feather, edges.grow)
                make(options, clean_edge_colours(document.photo().rgb, mask), mask, document.content)
        return
    if not options.photo or not (options.video or options.audio):
        raise MouseError("Give a --photo with a --video of you talking, or a --project saved by the app.")
    photo = load_photo(options.photo, options.front)
    if photo.is_small and photo.solid is None:
        print("Note: this photo is small, so the video may look soft.")
    if photo.solid is None:
        print("Cutting out the object…", flush=True)
    elif not options.video:
        raise MouseError("A 3D model needs a --video of you talking.")
    rgb, mask = cut_out(photo)
    if options.video:
        _make_real(options, rgb, mask, Content(), options.video, photo.solid)
    else:
        _make(options, rgb, mask)


def _make_real(options: argparse.Namespace, rgb: np.ndarray, mask: np.ndarray, content: Content, source: Path, solid: Solid | None = None) -> None:
    is_video = source.suffix.lower() in VIDEO_TYPES
    if is_video:
        check_video(source)
    with tempfile.TemporaryDirectory(prefix="mouse-") as folder:
        voice = read_voice(source, Path(folder) / "voice.wav")
        seconds, label = voice.seconds, "Following your face" if is_video else "Finding mouth shapes"
        if is_video:
            played = play_video(source, seconds, lambda part: _show(label, part))
        else:
            played = play_voice(voice.wav, content.language, content.script, lambda part: _show(label, part))
        _show(label, 1)
    if played.note:
        print(f"Note: {played.note}")
    options.audio, face = source, content.real
    film = Film(rgb, mask, face, played.head, lambda: played.make_actor(face.mirror), (round(seconds * 16000), 16000), solid)
    renderer = film.renderer(QUALITIES[options.quality], Framing(options.shape, options.zoom, *options.move))
    try:
        for target in options.out:
            _save(options, renderer, target)
    finally:
        renderer.close()


def _make(options: argparse.Namespace, rgb: np.ndarray, mask: np.ndarray, content: Content = Content()) -> None:
    """Options given on the command line win over what the project says."""

    def chosen(option, saved):
        return saved if option is None else option

    sliders = {name: chosen(value and value / 100, getattr(content, field))
               for name, field in SLIDER_FIELDS.items() for value in [getattr(options, name)]}  # fmt: skip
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
    mouth = lipsync.mouth.corrected(content.mouth_fixes)
    parts = content.parts
    if parts is None or options.face_at or options.face_size != 1:
        parts = default_face(mask, options.face_at, options.face_size)
    elif options.face:
        parts = tuple(replace(part, style=None, colour=None) for part in parts)
    moods = _moods(options.moods, mouth.length / mouth.rate) if options.moods else content.moods
    project = Project(rgb, mask, parts, mouth, loudness, pitch, moods, chosen(options.face, content.face_set), sliders["blink"],
                      sliders["brows"], sliders["bounce"], chosen(options.seed, content.seed))  # fmt: skip
    renderer = Renderer(project, QUALITIES[options.quality], Framing(options.shape, options.zoom, *options.move))
    for target in options.out:
        _save(options, renderer, target)


def _shrink(options: argparse.Namespace) -> None:
    if not options.shrink.is_file():
        raise MouseError(f"The video “{options.shrink}” was not found.")
    video = ExistingVideo(options.shrink)
    options.audio = options.shrink
    try:
        for target in options.out:
            kind = _kind(options, target)
            if kind == "mov" or target.suffix.lower() == ".png":
                raise MouseError("Choose an ending of .mp4 or .webm, or --format, to make the video smaller.")
            if target.exists() and target.samefile(options.shrink):
                raise MouseError("Choose another name. The original is never replaced.")
            made = _save(options, video, target)
            check_copy(video.facts, made, kind)
            print(f"Before {show_size(video.facts.size)}, now {show_size(made.size)}. The original is unchanged.")
    finally:
        video.close()


def _kind(options: argparse.Namespace, target: Path) -> str:
    fitting = [key for key, kind in FORMATS.items() if kind.suffix == target.suffix.lower()]
    if options.format in fitting:
        return options.format
    return {".mp4": "mp4", ".webm": "webm", ".mov": "mov"}.get(target.suffix.lower(), "")


def _save(options: argparse.Namespace, renderer, target: Path) -> Made | None:
    if target.suffix.lower() == ".png":
        save_picture(renderer, options.at, target)
        print(f"Saved {target}")
        return None
    kind = FORMATS[_kind(options, target)]
    if not target.parent.is_dir():
        raise MouseError(f"The folder “{target.parent}” does not exist. Choose another folder.")
    key = options.key
    if key == "auto":
        key = suggest_key_colour(renderer.straight(0))
    limit = int(options.limit * 1e9) if options.limit else None
    plan = plan_export(renderer, kind.key, options.level, limit, key, progress=lambda part: _show("Working out the size", part))
    colour = "" if kind.transparent else f", {key} background"
    print(f"{kind.label}{colour}: {renderer.width}x{renderer.height}, about {show_size(plan.size)}, {in_words(plan.seconds)}, {show_size(free_space(target.parent))} free")
    if plan.is_poor:
        print(f"Note: this is too small for a good picture. Allow at least {plan.sensible / 1e9:.2f} GB, or choose a lower resolution.")
    elif plan.is_lower:
        print(f"Note: the quality is a little lower, so that it fits in {show_size(plan.limit)}.")
    try:
        check_space(plan.size, target.parent, kind.key)
    except DiskFull as error:
        raise MouseError(f"{error} Free some space, or choose WebM or the green screen, which are smaller.") from None
    started = time.monotonic()
    made = export_video(renderer, options.audio, target, kind.key, key, lambda done, total: _show(f"Making {target.name}", done / total),
                        plan=plan, may_restart=True)  # fmt: skip
    seconds = time.monotonic() - started
    print(f"Saved {' and '.join(str(path) for path in (made.path, *made.others))} ({show_size(made.size)}, {made.size} bytes, {frame_count(renderer)} frames, {seconds:.0f}s, {made.encoder})")
    if kind.key in {"mov", "webm", "hevc"}:
        print("Some video players show transparency as black. That is normal.")
    return made


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")  # a Windows console may not know every letter of a file name
    try:
        run(_arguments().parse_args())
        return 0
    except MouseError as error:
        print(f"\n{error}", file=sys.stderr)
        return 1
    except (KeyboardInterrupt, Cancelled):
        print("\nCancelled.", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"\nSomething unexpected went wrong, and nothing more was made. ({type(error).__name__}: {error})", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
