"""The three kinds of video Mouse can save, and how FFmpeg makes each one."""

import subprocess
import sys
from dataclasses import dataclass

from mouse.audio.convert import AAC
from mouse.core.errors import MouseError
from mouse.core.paths import program
from mouse.core.process import start

TO_YUV = "scale=out_color_matrix=bt709:out_range=limited,format={}," \
         "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=limited"  # fmt: skip


@dataclass(frozen=True)
class VideoFormat:
    key: str
    label: str
    suffix: str
    transparent: bool
    pixels: str
    audio: tuple[str, ...]
    container: tuple[str, ...]


FORMATS = {
    "mov": VideoFormat("mov", "Transparent video (MOV)", ".mov", True, "yuva444p10le", ("-c:a", "pcm_s16le"),
                       ("-f", "mov")),
    "webm": VideoFormat("webm", "Transparent video (WebM)", ".webm", True, "yuva420p",
                        ("-c:a", "libopus", "-b:a", "160k"), ("-f", "webm")),
    "mp4": VideoFormat("mp4", "Green screen (MP4)", ".mp4", False, "yuv420p", AAC,
                       ("-movflags", "+faststart", "-f", "mp4")),
}  # fmt: skip


def video_options(kind: VideoFormat, encoder: str, width: int, height: int, fps: int) -> list[str]:
    if encoder == "prores_ks":
        return ["-c:v", "prores_ks", "-profile:v", "4444", "-vendor", "apl0", "-alpha_bits", "16"]
    if encoder == "libvpx-vp9":
        return ["-c:v", "libvpx-vp9", "-crf", "20", "-b:v", "0", "-g", str(fps * 5), "-deadline", "realtime",
                "-cpu-used", "5", "-row-mt", "1", "-tile-columns", "2", "-auto-alt-ref", "0"]  # fmt: skip
    bitrate = str(int(width * height * fps * 0.2))
    options = ["-c:v", encoder.split(":")[0], "-b:v", bitrate, "-g", str(fps * 2)]
    if encoder == "h264_videotoolbox:software":
        options += ["-allow_sw", "1", "-require_sw", "1"]
    return options


GRAPHICS_CARD = {"h264_nvenc": "NVIDIA graphics card", "h264_qsv": "Intel graphics", "h264_amf": "AMD graphics card",
                 "h264_videotoolbox": "graphics card"}  # fmt: skip


def h264_candidates(graphics_card: bool = True) -> list[str]:
    """The quickest first."""
    if sys.platform == "win32":
        found = ["h264_nvenc", "h264_qsv", "h264_amf", "h264_mf", "libopenh264"]  # some editions of Windows have no h264_mf
    else:
        found = ["h264_videotoolbox", "h264_videotoolbox:software"]
    return [encoder for encoder in found if graphics_card or encoder not in GRAPHICS_CARD]


_works: set[tuple[str, str]] = set()  # only good news is remembered, because a busy computer can fail once


def encoder_works(encoder: str, pixels: str) -> bool:
    """Really encode a few small frames. Being listed is not proof that it works."""
    if (encoder, pixels) not in _works and _try_encoder(encoder, pixels):
        _works.add((encoder, pixels))
    return (encoder, pixels) in _works


def _try_encoder(encoder: str, pixels: str) -> bool:
    kind = next(f for f in FORMATS.values() if f.pixels == pixels)
    process = start(
        [program("ffmpeg"), "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=red:size=320x240:rate=30",
         "-frames:v", 5, "-pix_fmt", pixels, *video_options(kind, encoder, 320, 240, 30), "-f", "null", "-"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    try:
        return process.wait(timeout=20) == 0
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        return False


def working_encoders(kind: VideoFormat, graphics_card: bool = True) -> list[str]:
    wanted = {"mov": ["prores_ks"], "webm": ["libvpx-vp9"], "mp4": h264_candidates(graphics_card)}[kind.key]
    found = [encoder for encoder in wanted if encoder_works(encoder, kind.pixels)]
    if not found:
        raise MouseError(f"This computer cannot make “{kind.label}”. Choose another format.")
    return found


def what_works() -> dict[str, list[str]]:
    """The working encoders of every format. An empty list means that this computer can't make it."""
    found = {}
    for key, kind in FORMATS.items():
        try:
            found[key] = working_encoders(kind)
        except MouseError:
            found[key] = []
    return found
