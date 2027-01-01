"""The kinds of video Mouse can save, and how FFmpeg makes each one.

All of them except ProRes aim for a quality, not for a size, so that simple videos come out small. Each encoder has a
ladder of steps from very good to barely good enough. Mouse starts at the step the user chose, and goes further down only
if the video would not fit in the largest size allowed.
"""

import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from mouse.audio.convert import AAC
from mouse.core.errors import MouseError
from mouse.core.paths import program
from mouse.core.process import start

TO_YUV = "scale=out_color_matrix=bt709:out_range=limited,format={}," \
         "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=limited"  # fmt: skip
# Written in pieces, so that what is there stays readable if the computer stops. `delay_moov` is needed: without it, the
# sound of AAC comes 21 ms late.
# Always 48 kHz: AAC is made of blocks of 1024 samples, and with few samples a second the last one would end too late.
SOUND = (*AAC, "-ar", "48000")
IN_PIECES = "+frag_keyframe+delay_moov"


@dataclass(frozen=True)
class VideoFormat:
    key: str
    label: str
    suffix: str
    transparent: bool
    pixels: str
    audio: tuple[str, ...]
    sound_rate: int  # bits a second
    container: tuple[str, ...]  # while it is being made
    finish: tuple[str, ...] = ()  # what it is then put into, without encoding again
    parts: tuple[str, ...] = ("",)  # what the names of its files end in

    @property
    def is_huge(self) -> bool:
        return self.key == "mov"


FORMATS = {
    "mp4": VideoFormat("mp4", "Green screen (MP4)", ".mp4", False, "yuv420p", SOUND, 192_000,
                       ("-movflags", IN_PIECES, "-flush_packets", "1", "-f", "mp4"), ("-movflags", "+faststart", "-f", "mp4")),
    "webm": VideoFormat("webm", "Transparent video (WebM)", ".webm", True, "yuva420p",
                        ("-c:a", "libopus", "-b:a", "160k"), 160_000, ("-f", "webm")),
    "mask": VideoFormat("mask", "Video and mask (two MP4s)", ".mp4", True, "yuv420p", SOUND, 192_000,
                        ("-movflags", IN_PIECES, "-flush_packets", "1", "-f", "mp4"), ("-movflags", "+faststart", "-f", "mp4"), ("_color", "_mask")),
    "hevc": VideoFormat("hevc", "Transparent video for Mac (HEVC)", ".mov", True, "yuva420p", SOUND, 192_000,
                        ("-tag:v", "hvc1", "-movflags", "+faststart", "-f", "mov")),  # not in pieces: putting them together loses the transparency
    "mov": VideoFormat("mov", "Transparent video (ProRes 4444)", ".mov", True, "yuva444p10le", ("-c:a", "pcm_s16le"), 1_536_000,
                       ("-f", "mov")),
}  # fmt: skip
LEVELS = {"high": 0, "balanced": 1, "small": 2}  # which step each one starts at

# Steps from the best to the smallest, measured with a drawn person on a cactus (tools/compare_formats.py). The first
# three are the levels above; the others are only for making a video fit.
_QUALITY = {
    "h264_videotoolbox": (85, 75, 65, 57, 50, 42),
    "hevc_videotoolbox": (80, 72, 64, 55, 47, 39),
    "libvpx-vp9": (16, 22, 28, 34, 40, 46),
    "h264_nvenc": (19, 23, 27, 31, 35, 39),
    "h264_qsv": (19, 23, 27, 31, 35, 39),
    "h264_amf": (19, 23, 27, 31, 35, 39),
    "h264_mf": (88, 78, 68, 58, 48, 38),
}
# These two can't aim for a quality. They get a bitrate instead: bits for each pixel of each picture.
_BITS = {"h264_videotoolbox:software": (0.20, 0.13, 0.08, 0.055, 0.04, 0.03), "libopenh264": (0.20, 0.13, 0.08, 0.055, 0.04, 0.03)}
STEPS = 6
LOWEST_GOOD = LEVELS["small"]  # further down, one can see that something is missing


def aims_for_rate(encoder: str) -> bool:
    return encoder in _BITS


def rate_of(encoder: str, step: int, width: int, height: int, fps: int) -> int:
    return int(_BITS[encoder][step] * width * height * fps)


def video_options(encoder: str, width: int, height: int, fps: int, step: int = 1, cap: int | None = None) -> list[str]:
    """`cap` is the most bits a second for one picture stream. WebM's transparency is a second stream with the same cap."""
    if encoder == "prores_ks":
        return ["-c:v", "prores_ks", "-profile:v", "4444", "-vendor", "apl0", "-alpha_bits", "16"]
    often = ["-g", str(fps * 2)]  # a whole picture every two seconds, so that the video is easy to cut
    if aims_for_rate(encoder):
        rate = rate_of(encoder, step, width, height, fps)
        rate = str(min(rate, cap) if cap else rate)
        if encoder == "libopenh264":
            return ["-c:v", encoder, "-rc_mode", "bitrate", "-b:v", rate, *often]
        return ["-c:v", "h264_videotoolbox", "-allow_sw", "1", "-require_sw", "1", "-b:v", rate, *often]
    quality = str(_QUALITY[encoder][step])
    limits = ["-maxrate", str(cap), "-bufsize", str(cap * 2)] if cap else []
    if encoder == "libvpx-vp9":
        return ["-c:v", encoder, "-crf", quality, "-b:v", str(cap or 0), *often, "-deadline", "good", "-cpu-used", "4", "-row-mt", "1",
                "-tile-columns", "2", "-auto-alt-ref", "0"]  # fmt: skip
    if encoder in {"h264_videotoolbox", "hevc_videotoolbox"}:
        # Without the cap: with one, Apple's encoder aims much too low and the first seconds look bad.
        more = ["-alpha_quality", "0.9"] if encoder.startswith("hevc") else ["-profile:v", "high"]
        return ["-c:v", encoder, "-q:v", quality, *more, *often]
    if encoder == "h264_nvenc":
        return ["-c:v", encoder, "-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq", quality, "-b:v", "0", *limits, "-spatial-aq", "1", *often]
    if encoder == "h264_qsv":  # with a cap it is called QVBR, without one ICQ
        aim = ["-b:v", str(int(cap * 0.9)), *limits] if cap else []
        return ["-c:v", encoder, "-preset", "slower", "-global_quality", quality, *aim, *often]
    if encoder == "h264_amf":
        aim = ["-b:v", str(int(cap * 0.9)), *limits] if cap else ["-b:v", "20M", "-maxrate", "40M", "-bufsize", "80M"]
        return ["-c:v", encoder, "-quality", "quality", "-rc", "qvbr", "-qvbr_quality_level", quality, *aim, *often]
    return ["-c:v", encoder, "-rate_control", "quality", "-quality", quality, *often]  # h264_mf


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
    if encoder == "hevc_videotoolbox":
        return _keeps_transparency(encoder)
    process = start(
        [program("ffmpeg"), "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=red:size=320x240:rate=30",
         "-frames:v", 5, "-pix_fmt", pixels, *video_options(encoder, 320, 240, 30, cap=8_000_000), "-f", "null", "-"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    try:
        return process.wait(timeout=20) == 0
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        return False


def _keeps_transparency(encoder: str) -> bool:
    """Make a video that is see-through on one side, and read it again."""
    if sys.platform != "darwin":
        return False
    width, height = 320, 240
    half = (bytes(4 * width // 2) + bytes((60, 120, 200, 255)) * (width // 2)) * height
    with tempfile.TemporaryDirectory(prefix="mouse-") as folder:
        sample = Path(folder) / "sample.mov"
        try:
            made = subprocess.run([str(part) for part in (
                program("ffmpeg"), "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{width}x{height}", "-r", 30, "-i", "pipe:0", "-vf", TO_YUV.format("yuva420p"),
                *video_options(encoder, width, height, 30), "-tag:v", "hvc1", sample)], input=half * 5, capture_output=True, timeout=20)  # fmt: skip
            if made.returncode:
                return False
            seen = subprocess.run([str(part) for part in (program("ffmpeg"), "-v", "error", "-i", sample, "-frames:v", 1, "-pix_fmt", "rgba", "-f", "rawvideo", "-")],
                                  capture_output=True, timeout=20).stdout  # fmt: skip
        except subprocess.TimeoutExpired:
            return False
    middle = (height // 2) * width * 4
    return len(seen) == len(half) and seen[middle + 20 * 4 + 3] < 10 and seen[middle + (width - 20) * 4 + 3] > 245


def working_encoders(kind: VideoFormat, graphics_card: bool = True) -> list[str]:
    wanted = {"mov": ["prores_ks"], "webm": ["libvpx-vp9"], "hevc": ["hevc_videotoolbox"]}.get(kind.key) or h264_candidates(graphics_card)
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
