"""Sends a drawn test picture to other apps, without a camera: finds out whether graphics, face tracking and Syphon or Spout work here."""

import time

import cv2
import numpy as np

from mouse.live.outputs import obs_output
from mouse.render.live import LiveRenderer, LookSettings
from mouse.tracking.face import FaceTracker
from mouse.tracking.steady import Hold


def send_test_picture(seconds: float) -> str:
    """Returns what was used, for people to read."""
    FaceTracker().track(np.full((480, 640, 3), 90, np.uint8), 0.0)
    mask = cv2.circle(np.zeros((400, 400), np.uint8), (200, 200), 150, 255, -1, cv2.LINE_AA)
    renderer = LiveRenderer(np.full((400, 400, 3), (232, 120, 60), np.uint8), mask, 640, 360)
    try:
        output = obs_output()
        try:
            begin, count = time.monotonic(), 0
            while time.monotonic() < begin + seconds:
                renderer.render(Hold(side=20 * np.sin(count / 15)), LookSettings())
                output.send(renderer, renderer.read_straight())
                count += 1
                time.sleep(max(0.0, begin + count / 30 - time.monotonic()))
            return f"{count} pictures through {output.label}, drawn by {renderer.gl.info['GL_RENDERER']}"
        finally:
            output.close()
    finally:
        renderer.release()
