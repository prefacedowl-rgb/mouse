"""Finds one face in a camera picture: 478 points, which way the head points, and the face seen straight on."""

import struct
import zipfile
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from mouse.core.errors import MouseError
from mouse.core.onnx import onnxruntime
from mouse.core.paths import MODELS
from mouse.tracking.tflite import to_onnx

MODEL = MODELS / "face_landmarker.task"
RIGHT_EYE = (33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7)  # the person's right
LEFT_EYE = (263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249)
LIPS = (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146)
INNER_LIPS = (78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95)
NOSE = (197, 196, 419, 236, 456, 198, 420, 48, 278, 64, 294, 98, 327, 97, 326, 2)
_LANDMARK, _DETECTOR = 256, 128
_SURE = 0.5


@dataclass(frozen=True, eq=False)
class Layer:
    """Another picture to take a part of the face from, bent to the same expression."""

    picture: np.ndarray
    points: np.ndarray  # (468, 2) in pixels of that picture
    amount: np.ndarray  # (468,): how much of it shows at each point


@dataclass(frozen=True, eq=False)
class Face:
    """Lengths are in centimetres of an average head, with y up and z towards the camera."""

    seconds: float  # when the picture was taken
    points: np.ndarray  # (478, 2) in pixels of that picture
    straight: np.ndarray  # (478, 3) the same face looking straight ahead, with its expression
    turn: np.ndarray  # 3x3: from the straight face to how it is held
    middle: np.ndarray  # where the head's centre is, in pixels
    scale: float  # pixels for each centimetre
    layers: tuple[Layer, ...] = ()  # drawn over the picture, in order

    def to_picture(self, straight: np.ndarray) -> np.ndarray:
        """From places on the straight face to pixels."""
        held = straight @ self.turn.T * self.scale
        return np.stack([held[..., 0] + self.middle[0], self.middle[1] - held[..., 1]], axis=-1)


@dataclass(frozen=True, eq=False)
class HeadShape:
    points: np.ndarray  # (468, 3) an average head
    triangles: np.ndarray  # also across the eyes and the mouth
    steady: np.ndarray  # points that hardly move with expressions
    weights: np.ndarray


def _messages(data: bytes):
    """Protocol Buffers fields, one by one."""
    spot = 0

    def whole() -> int:
        nonlocal spot
        value = shift = 0
        while True:
            byte = data[spot]
            spot += 1
            value |= (byte & 127) << shift
            shift += 7
            if byte < 128:
                return value

    while spot < len(data):
        key = whole()
        if key & 7 == 0:
            yield key >> 3, whole()
        elif key & 7 == 5:
            yield key >> 3, struct.unpack_from("<f", data, spot)[0]
            spot += 4
        else:
            size = whole()
            yield key >> 3, data[spot : spot + size]
            spot += size


def _part(name: str) -> bytes:
    try:
        with zipfile.ZipFile(MODEL) as bundle:
            return bundle.read(name)
    except (OSError, KeyError, zipfile.BadZipFile):
        raise MouseError("The part that finds faces is missing. Install Mouse again.") from None


@lru_cache(maxsize=1)
def head_shape() -> HeadShape:
    numbers, corners, steady = [], [], []
    for field, value in _messages(_part("geometry_pipeline_metadata_landmarks.binarypb")):
        if field == 1 or (field == 2 and len(value) > 1000):
            for inner, number in _messages(value):
                if inner == 3:
                    numbers.append(number)
                elif inner == 4:
                    corners.append(number)
        elif isinstance(value, bytes):
            found = dict(_messages(value))
            steady.append((found.get(1, 0), found[2]))
    points = np.array(numbers, np.float64).reshape(-1, 5)[:, :3]
    triangles = np.array(corners, np.int32).reshape(-1, 3)
    who, weight = zip(*steady)
    return HeadShape(points, triangles, np.array(who), np.array(weight))


def _anchors() -> np.ndarray:
    """The places the detector looks at: two for each cell of a 16x16 grid and six for each of an 8x8 one."""
    grids = []
    for cells, each in ((16, 2), (8, 6)):
        y, x = np.mgrid[:cells, :cells]
        middle = np.stack([x, y], axis=-1).reshape(-1, 2)
        grids.append(np.repeat((middle + 0.5) / cells, each, axis=0))
    return np.concatenate(grids)


def _engine(name: str) -> onnxruntime.InferenceSession:
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 2  # a game or OBS may be running too
    options.log_severity_level = 3
    return onnxruntime.InferenceSession(to_onnx(_part(name)), options, providers=["CPUExecutionProvider"])


def _cut(picture: np.ndarray, middle: np.ndarray, side: float, angle: float, size: int) -> tuple[np.ndarray, np.ndarray]:
    """A turned square of the picture as (size, size) from 0 to 1, and the way back to pixels."""
    along = np.array([np.cos(angle), np.sin(angle)]) * side / size
    down = np.array([-along[1], along[0]])
    back = np.column_stack([along, down, middle - (along + down) * size / 2])
    shrink = 1
    while side / size / shrink >= 2:  # skipping pixels would make the points shake
        shrink *= 2
    if shrink > 1:
        picture = cv2.resize(picture, None, fx=1 / shrink, fy=1 / shrink, interpolation=cv2.INTER_AREA)
    way = back / shrink
    way[:, 2] += 0.5 / shrink - 0.5
    square = cv2.warpAffine(picture, way, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT)
    return square.astype(np.float32) / 255, back


class FaceTracker:
    """Give it RGB pictures one after another. It remembers where the face was, which is faster than looking again."""

    def __init__(self):
        self._detector, self._landmarks = _engine("face_detector.tflite"), _engine("face_landmarks_detector.tflite")
        self._anchors = _anchors()
        self._area: tuple[np.ndarray, float, float] | None = None

    def track(self, picture: np.ndarray, seconds: float) -> Face | None:
        for area in (self._area, None):
            area = area or self._look(picture)
            if area is None:
                break
            points = self._measure(picture, *area)
            if points is not None:
                self._area = self._next_area(points)
                return straighten(points, seconds)
        self._area = None
        return None

    def _look(self, picture: np.ndarray) -> tuple[np.ndarray, float, float] | None:
        height, width = picture.shape[:2]
        side = max(height, width)
        square, back = _cut(picture, np.array([width, height]) / 2, side, 0, _DETECTOR)
        boxes, scores = self._detector.run(None, {"picture": square[None] * 2 - 1})
        best = int(scores.argmax())
        if 1 / (1 + np.exp(-float(scores[0, best, 0]))) < _SURE:
            return None
        found = boxes[0, best].reshape(8, 2) / _DETECTOR
        found[[0, *range(2, 8)]] += self._anchors[best]
        places = np.column_stack([found * _DETECTOR, np.ones(8)]) @ back.T
        eyes = places[3] - places[2]
        return places[0], float(found[1].max() * side * 1.5), float(np.arctan2(eyes[1], eyes[0]))

    def _measure(self, picture: np.ndarray, middle: np.ndarray, side: float, angle: float) -> np.ndarray | None:
        square, back = _cut(picture, middle, side, angle, _LANDMARK)
        found, sure, _ = self._landmarks.run(None, {"picture": square[None]})
        if float(sure.ravel()[0]) < _SURE:
            return None
        found = found.reshape(478, 3).astype(np.float64)
        flat = np.column_stack([found[:, :2], np.ones(478)]) @ back.T
        return np.column_stack([flat, found[:, 2] * side / _LANDMARK])

    def _next_area(self, points: np.ndarray) -> tuple[np.ndarray, float, float]:
        eyes = points[263, :2] - points[33, :2]
        angle = float(np.arctan2(eyes[1], eyes[0]))
        turn = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
        level = points[:, :2] @ turn.T
        low, high = level.min(axis=0), level.max(axis=0)
        return (low + high) / 2 @ turn, float((high - low).max() * 1.5), angle


def straighten(points: np.ndarray, seconds: float) -> Face:
    """Fit an average head to the points that expressions hardly move, then undo how the head is held."""
    head = head_shape()
    seen = points * (1, -1, -1)
    part = head.weights / head.weights.sum()
    ours, theirs = head.points[head.steady], seen[head.steady]
    our_middle, their_middle = part @ ours, part @ theirs
    ours, theirs = ours - our_middle, theirs - their_middle
    u, sizes, v = np.linalg.svd((theirs * part[:, None]).T @ ours)
    keep = np.array([1, 1, np.sign(np.linalg.det(u @ v))])
    turn = u @ np.diag(keep) @ v
    scale = float((sizes * keep).sum() / (part @ (ours**2).sum(axis=1)))
    origin = their_middle - scale * turn @ our_middle
    straight = (seen - origin) @ turn / scale
    return Face(seconds, points[:, :2], straight, turn, np.array([origin[0], -origin[1]]), scale)
