"""How much does a small video lose compared with the ProRes one? Both must show the same project.

    .venv/bin/python tools/compare_formats.py big.mov small.webm green.mp4 "name_color.mp4" --pictures out/side.png

For every 15th picture it gives the SSIM (1 is identical) of the brightness, of the whole object and of the face alone. Green
screen videos are compared on the same green, and then also after removing it; videos with a mask after using the mask.
"""

import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
from mouse.core.paths import program  # noqa: E402


def size_of(video: Path) -> tuple[int, int]:
    said = subprocess.run([program("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", video], capture_output=True, text=True)
    return tuple(int(n) for n in said.stdout.strip().strip(",").split(",")[:2])


def pictures(video: Path, every: int, first: int = 0):
    width, height = size_of(video)
    decoder = ["-c:v", "libvpx-vp9"] if video.suffix == ".webm" else []  # FFmpeg's own VP9 reader leaves the transparency out
    command = [program("ffmpeg"), "-v", "error", *decoder, "-i", video, "-vf", f"select=not(mod(n-{first}\\,{every}))*gte(n\\,{first}),scale=in_range=auto:flags=accurate_rnd+full_chroma_int+full_chroma_inp,format=rgba",
               "-fps_mode", "passthrough", "-f", "rawvideo", "-"]  # fmt: skip
    process = subprocess.Popen([str(part) for part in command], stdout=subprocess.PIPE)
    while len(data := process.stdout.read(width * height * 4)) == width * height * 4:
        yield np.frombuffer(data, np.uint8).reshape(height, width, 4)
    process.wait()


def ssim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """A map of it, for the brightness."""
    a, b = (cv2.cvtColor(x.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) for x in (a, b))
    blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)  # noqa: E731
    ma, mb = blur(a), blur(b)
    va, vb, both = blur(a * a) - ma * ma, blur(b * b) - mb * mb, blur(a * b) - ma * mb
    return (2 * ma * mb + 6.5025) * (2 * both + 58.5225) / ((ma * ma + mb * mb + 6.5025) * (va + vb + 58.5225))


def on(rgba: np.ndarray, colour) -> np.ndarray:
    cover = rgba[..., 3:].astype(np.float32) / 255
    return np.round(rgba[..., :3] * cover + np.array(colour, np.float32) * (1 - cover))


def without_key(rgb: np.ndarray, key: np.ndarray) -> np.ndarray:
    """What an editor's green screen effect does: see-through where the background colour wins, and its light taken off the edge."""
    rgb = rgb.astype(np.float32)
    strong = key > key.max() * 0.6  # green: only G; magenta: R and B
    over = lambda x: x[..., strong].min(axis=-1) - x[..., ~strong].max(axis=-1)  # noqa: E731
    full = float(over(key.astype(np.float32)))
    alpha = np.clip((0.85 - over(rgb) / full) / 0.6, 0, 1)
    clean = rgb.copy()
    clean[..., strong] -= np.clip(over(rgb), 0, None)[..., None]  # “spill suppression”
    return np.dstack([clean, alpha * 255])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("big", type=Path)
    parser.add_argument("small", type=Path, nargs="+")
    parser.add_argument("--every", type=int, default=15)
    parser.add_argument("--face", default="0.38,0.28,0.56,0.56", help="left, top, right, bottom as fractions")
    parser.add_argument("--pictures", type=Path)
    parser.add_argument("--at", type=int, default=12, help="which of the compared pictures to show")
    parser.add_argument("--crop", default="0.42,0.45,300,220", help="middle, then size in pixels")
    options = parser.parse_args()
    width, height = size_of(options.big)
    left, top, right, bottom = (round(float(v) * s) for v, s in zip(options.face.split(","), (width, height) * 2))
    x, y, wide, high = (float(v) for v in options.crop.split(","))
    x, y = int(x * width - wide / 2), int(y * height - high / 2)
    shown = []

    def show(name: str, picture: np.ndarray) -> None:
        tile = np.ascontiguousarray(picture[y : y + int(high), x : x + int(wide)].astype(np.uint8))
        label = np.full((26, tile.shape[1], 3), 255, np.uint8)
        cv2.putText(label, name, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        shown.append(np.vstack([label, tile]))

    for small in options.small:
        mask = small.with_name(small.name.replace("_color", "_mask")) if "_color" in small.name else None
        masks = pictures(mask, options.every) if mask else None
        whole, face, edge, alpha_off, clear, solid, flat = [], [], [], [], 0, 255, 0
        for number, (big, little) in enumerate(zip(pictures(options.big, options.every), pictures(small, options.every))):
            cover = big[..., 3]
            if masks is not None:
                little = np.dstack([little[..., :3], next(masks)[..., 0]])
            if small.suffix in {".webm", ".mov"} or masks is not None:
                a, b = on(big, (128, 128, 128)), on(little, (128, 128, 128))
                alpha_off.append(np.abs(cover.astype(int) - little[..., 3])[cover > 0].mean())
                clear = max(clear, int(little[:8, :8, 3].max()), int(little[-8:, -8:, 3].max()))
                solid = min(solid, int(np.percentile(little[..., 3][cv2.erode(cover, np.ones((25, 25))) == 255], 1)))
            else:
                corners = np.concatenate([little[:40, :40, :3].reshape(-1, 3), little[-40:, -40:, :3].reshape(-1, 3)])
                key = np.median(corners, axis=0)
                flat = max(flat, int(np.abs(corners - key).max()))
                a, b = on(big, key), little[..., :3]
            found = ssim(a, b)
            near = cv2.dilate(cover, np.ones((9, 9))) > 0
            whole.append(found[near].mean())
            face.append(found[top:bottom, left:right].mean())
            rim = near & (cv2.erode(cover, np.ones((9, 9))) < 255)
            edge.append(found[rim].mean())
            if number == options.at and options.pictures:
                if not shown:
                    show("ProRes 4444", on(big, (128, 128, 128)))
                show(small.name, b if alpha_off else on(without_key(little[..., :3], key), (128, 128, 128)))
        extra = f"  transparency off by {np.mean(alpha_off):.2f} of 255, corners {clear}, inside {solid}" if alpha_off else f"  background {key.astype(int)} uneven by {flat}"
        print(f"{small.name:24} {len(whole)} pictures  SSIM object {np.mean(whole):.4f} (worst {np.min(whole):.4f})  face {np.mean(face):.4f}  edge {np.mean(edge):.4f}{extra}", flush=True)
    if options.pictures:
        cv2.imwrite(str(options.pictures), cv2.cvtColor(np.hstack(shown), cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
