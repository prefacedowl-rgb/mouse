"""Sends finished pictures to OBS, with real transparency.

Mac: Syphon. OBS's "Syphon Client" blends with ordinary (straight) transparency, so that is what it gets.
Windows: Spout. OBS's "Spout2 Capture" has a composite mode "Premultiplied Alpha", so it gets that, straight from the graphics card.
Both use the name "Mouse". Nothing is changed in OBS.
"""

import logging
import sys

import numpy as np

from mouse.core.errors import MouseError

log = logging.getLogger(__name__)
NAME = "Mouse"


class Syphon:
    label = "Syphon"

    def __init__(self, name: str = NAME):
        try:
            import Metal
            import syphon

            self._metal = Metal
            self._server = syphon.SyphonMetalServer(name)
        except Exception as error:
            log.exception("Syphon")
            raise MouseError("Syphon could not be started on this Mac. Use “Mouse Output window” instead.") from error
        self._texture, self._size = None, None

    def send(self, renderer, pixels: np.ndarray) -> None:
        import objc

        height, width = pixels.shape[:2]
        with objc.autorelease_pool():
            if self._size != (width, height):
                metal = self._metal
                kind = metal.MTLTextureDescriptor.texture2DDescriptorWithPixelFormat_width_height_mipmapped_(
                    metal.MTLPixelFormatRGBA8Unorm, width, height, False)  # fmt: skip
                kind.setUsage_(metal.MTLTextureUsageShaderRead)
                self._texture, self._size = self._server.device.newTextureWithDescriptor_(kind), (width, height)
            everything = self._metal.MTLRegionMake2D(0, 0, width, height)
            self._texture.replaceRegion_mipmapLevel_withBytes_bytesPerRow_(everything, 0, pixels.data, width * 4)
            self._server.publish_frame_texture(self._texture)

    @property
    def is_watched(self) -> bool:
        return self._server.has_clients

    def close(self) -> None:
        self._server.stop()


class Spout:
    label = "Spout"

    def __init__(self, name: str = NAME):
        try:
            import SpoutGL

            self._sender = SpoutGL.SpoutSender()
            self._sender.setSenderName(name)
        except Exception as error:
            log.exception("Spout")
            raise MouseError("Spout could not be started on this computer. Use “Mouse Output window” instead.") from error

    def send(self, renderer, pixels: np.ndarray) -> None:
        texture = renderer.finished
        # OpenGL's first row is the bottom one, and Spout's is the top one, so it has to be turned over.
        if not self._sender.sendTexture(texture.glo, 0x0DE1, texture.width, texture.height, True, 0):
            raise MouseError("The graphics card did not accept the picture for OBS. Use “Mouse Output window” instead.")
        self._sender.setFrameSync(NAME)

    @property
    def is_watched(self) -> bool:
        return True  # Spout can't tell

    def close(self) -> None:
        self._sender.releaseSender()


def obs_output():
    """The way into OBS on this computer. Make and use it on the drawing thread."""
    if sys.platform == "darwin":
        return Syphon()
    if sys.platform == "win32":
        return Spout()
    raise MouseError("OBS output works on Windows and Mac. Use “Mouse Output window” instead.")


def on_colour(pixels: np.ndarray, colour: tuple[int, int, int]) -> np.ndarray:
    """RGBA with ordinary transparency on a solid colour: what OBS shows."""
    cover = pixels[..., 3:].astype(np.float32) / 255
    return np.round(pixels[..., :3] * cover + np.array(colour, np.float32) * (1 - cover)).astype(np.uint8)
