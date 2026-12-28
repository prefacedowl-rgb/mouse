"""Loading photos the right way up, in ordinary sRGB colours."""

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms, ImageOps, UnidentifiedImageError

from mouse.core.errors import MouseError

SMALL_SIDE_WARNING = 500
LONGEST_SIDE = 4096  # sharp enough for 4K video; bigger photos are shrunk to this


@dataclass(frozen=True)
class Photo:
    rgb: np.ndarray  # height x width x 3, uint8
    alpha: np.ndarray | None  # height x width, uint8, only if the file had real transparency

    @property
    def is_small(self) -> bool:
        return min(self.rgb.shape[:2]) < SMALL_SIDE_WARNING


def load_photo(path: Path) -> Photo:
    try:
        with Image.open(path) as opened:
            if opened.format not in {"JPEG", "PNG", "WEBP", "MPO"}:
                raise MouseError(f"“{path.name}” is a {opened.format} picture. Use a JPG, PNG or WebP photo.")
            image = _to_srgb(ImageOps.exif_transpose(opened))
    except FileNotFoundError:
        raise MouseError(f"The photo “{path}” was not found. Check the name and folder.") from None
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError):
        raise MouseError(f"“{path.name}” could not be opened. It may be damaged. Try another photo.") from None
    image = image.convert("RGBA")
    if max(image.size) > LONGEST_SIDE:
        image.thumbnail((LONGEST_SIDE, LONGEST_SIDE), Image.Resampling.LANCZOS, reducing_gap=3)
    rgba = np.asarray(image)
    alpha = rgba[..., 3]
    # A few stray see-through pixels do not make a cut-out.
    has_cutout = float((alpha < 128).mean()) > 0.005
    return Photo(rgba[..., :3].copy(), alpha.copy() if has_cutout else None)


def _to_srgb(image: Image.Image) -> Image.Image:
    profile = image.info.get("icc_profile")
    if not profile or image.mode not in {"RGB", "RGBA"}:
        return image
    try:
        return ImageCms.profileToProfile(
            image, ImageCms.ImageCmsProfile(io.BytesIO(profile)), ImageCms.createProfile("sRGB")
        )
    except ImageCms.PyCMSError:
        return image  # an unreadable colour profile is not worth refusing the photo for
