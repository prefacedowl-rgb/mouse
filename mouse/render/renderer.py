"""Draws one frame at a given time. Preview and export both use this.

Order: transparent canvas, cut-out object, shadows (on the object only), face.
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np
import skia

from mouse.animation.moods import mood_range
from mouse.animation.motion import EAR_TURN, SQUASH, Look, Motion, Pose, extreme_brows, extreme_poses
from mouse.core.paths import FACE_SETS
from mouse.core.project import Part, Project, object_box
from mouse.lipsync.timeline import SHAPES
from mouse.render.face_set import Drawing, FaceSet, Layer, load_face_set

SHADOW_COLOUR = "#2A1608"
MARGIN = 0.02  # clear space around the object and its movement
SHAPE_RATIOS = {"fit": None, "9:16": (9, 16), "1:1": (1, 1), "16:9": (16, 9)}
EAR_ROOT = 50  # ears turn around their base, this far below their middle
CORNER_STEPS = 4  # mouth corners move in quarter units, so bent mouths can be reused
_SMOOTH = skia.SamplingOptions(skia.FilterMode.kLinear)


@dataclass(frozen=True)
class Framing:
    """Where the object sits in the video frame."""

    shape: str = "fit"
    zoom: float = 1.0  # 1 fills the frame as far as nothing is cut off
    shift_x: float = 0.0  # fractions of the frame
    shift_y: float = 0.0


def _colour(text: str, opacity: float = 1) -> int:
    value = int(text[1:], 16)
    return skia.ColorSetARGB(round(opacity * 255), value >> 16, value >> 8 & 255, value & 255)


def part_matrix(part: Part, width: int, height: int) -> skia.Matrix:
    """From the part's own drawing space to photo pixels. Same sums as the design."""
    turn, k, l = math.radians(part.turn), math.tan(math.radians(part.tilt)), math.tan(math.radians(part.lean))
    c, s = math.cos(turn), math.sin(turn)
    unit = part.size * min(width, height) / 600
    sx, sy = unit * 0.96 * (-1 if part.flip else 1), unit
    return skia.Matrix.MakeAll(
        (c - s * k) * sx, (c * l - s * (k * l + 1)) * sy, part.x * width,
        (s + c * k) * sx, (s * l + c * (k * l + 1)) * sy, part.y * height,
        0, 0, 1,
    )  # fmt: skip


def _brow_move(lift: float, angle: float) -> skia.Matrix:
    return skia.Matrix.Translate(0, -lift).preConcat(skia.Matrix.RotateDeg(angle))


def _ear_move(turn: float) -> skia.Matrix:
    return skia.Matrix.RotateDeg(turn, skia.Point(0, EAR_ROOT))


def _lips_move(squash: float) -> skia.Matrix:
    return skia.Matrix.Scale(1 - 0.6 * squash, 1 + squash)


def _part_move(kind: str, look: Look) -> skia.Matrix:
    """How a part moves in its own space. Mirrored parts mirror their movement too."""
    if kind == "brow":
        return _brow_move(look.brow_lift, look.brow_angle)
    if kind == "ear":
        return _ear_move(look.ear_turn)
    if kind == "lips":
        return _lips_move(look.squash)
    return skia.Matrix()


def _reach(project: Project, face: FaceSet, part: Part) -> skia.Rect:
    """Everywhere a part can go, in its own space."""
    if part.kind == "lips":
        drawings = [face.drawing("lips", s).bent(bend) for s in SHAPES for bend in mood_range("corner")]
        moves = [_lips_move(squash) for squash in (-SQUASH, SQUASH)]
    else:
        drawings = [face.drawing(part.kind, "X")]
        moves = [skia.Matrix()]
        if part.kind == "brow":
            moves = [_brow_move(*pair) for pair in extreme_brows(project.brow_movement)]
        elif part.kind == "ear":
            most = EAR_TURN * project.ear_wiggle
            moves = [_ear_move(turn) for turn in (-most, -most / 2, 0, most / 2, most)]
    reach = skia.Rect.MakeEmpty()
    for drawing in drawings:
        for move in moves:
            reach.join(move.mapRect(drawing.bounds()))
    return reach


def _pose_matrix(pose: Pose, box: tuple[int, int, int, int]) -> skia.Matrix:
    left, top, right, bottom = box
    matrix = skia.Matrix.Translate(0, -pose.lift * (bottom - top))
    return matrix.preConcat(skia.Matrix.RotateDeg(pose.turn, skia.Point((left + right) / 2, bottom)))


def movement_box(project: Project, face: FaceSet) -> skia.Rect:
    """The area, in photo pixels, that the object, face and all movement stay inside."""
    height, width = project.mask.shape
    box = object_box(project.mask)
    still = skia.Rect.MakeLTRB(*box)
    for part in project.parts:
        still.join(part_matrix(part, width, height).mapRect(_reach(project, face, part)))
    moving = skia.Rect.MakeEmpty()
    for pose in extreme_poses(project.bounce):
        moving.join(_pose_matrix(pose, box).mapRect(still))
    edge = MARGIN * max(moving.width(), moving.height())
    return moving.makeOutset(edge, edge)


def frame_size(area: skia.Rect, shape: str, quality: int) -> tuple[int, int]:
    """Even width and height, with `quality` pixels on the shorter side."""
    ratio = SHAPE_RATIOS[shape] or (area.width(), area.height())
    scale = quality / min(ratio)
    longest = quality * 4  # very long, thin objects
    return tuple(max(2, 2 * round(min(side * scale, longest) / 2)) for side in ratio)


class Renderer:
    """Prepares the picture once, then draws any moment of it."""

    def __init__(self, project: Project, quality: int = 1080, framing: Framing = Framing()):
        self.project = project
        self.face = load_face_set(FACE_SETS / project.face_set)
        self.area = movement_box(project, self.face)
        self.width, self.height = frame_size(self.area, framing.shape, quality)
        self.scale = min(self.width / self.area.width(), self.height / self.area.height()) * framing.zoom
        self.motion = Motion(project)
        self._bent_lips: dict[tuple[str, int], Drawing] = {}
        self._to_frame = skia.Matrix.Translate(self.width * (0.5 + framing.shift_x), self.height * (0.5 + framing.shift_y))
        self._to_frame.preScale(self.scale, self.scale).preTranslate(-self.area.centerX(), -self.area.centerY())
        self._box = object_box(project.mask)
        self._object, self._object_scale = self._prepare_object()
        self._surface = skia.Surface.MakeRasterN32Premul(self.width, self.height)
        self._over_edge = [self._reaches_past_object(part) for part in project.parts]

    def _prepare_object(self) -> tuple[skia.Image, tuple[float, float]]:
        """The cut-out at its final size, with colour already multiplied by alpha."""
        left, top, right, bottom = self._box
        alpha = self.project.mask[top:bottom, left:right].astype(np.float32)[..., None] / 255
        colour = self.project.rgb[top:bottom, left:right].astype(np.float32) * alpha
        pixels = np.dstack([colour, alpha * 255])
        size = (max(1, round((right - left) * self.scale)), max(1, round((bottom - top) * self.scale)))
        shrink = size[0] < right - left
        pixels = cv2.resize(pixels, size, interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)
        # A clear border lets skia soften the edge when the object turns.
        pixels = np.pad(np.rint(pixels).astype(np.uint8), ((1, 1), (1, 1), (0, 0)))
        image = skia.Image.fromarray(pixels, skia.ColorType.kRGBA_8888_ColorType, skia.AlphaType.kPremul_AlphaType)
        return image, ((right - left) / size[0], (bottom - top) / size[1])

    def _reaches_past_object(self, part: Part) -> bool:
        height, width = self.project.mask.shape
        box = part_matrix(part, width, height).mapRect(_reach(self.project, self.face, part)).makeOutset(2, 2).roundOut()
        if box.left() < 0 or box.top() < 0 or box.right() > width or box.bottom() > height:
            return True
        return bool(self.project.mask[box.top() : box.bottom(), box.left() : box.right()].min() < 255)

    def _drawing(self, kind: str, look: Look) -> Drawing:
        if kind != "lips":
            return self.face.drawing(kind, look.shape)
        key = look.shape, round(look.corner * CORNER_STEPS)
        if key not in self._bent_lips:
            self._bent_lips[key] = self.face.drawing(kind, look.shape).bent(key[1] / CORNER_STEPS)
        return self._bent_lips[key]

    def draw(self, seconds: float) -> skia.Surface:
        project = self.project
        look = self.motion.at(seconds)
        height, width = project.mask.shape
        canvas = self._surface.getCanvas()
        canvas.clear(skia.ColorTRANSPARENT)
        canvas.save()
        canvas.concat(self._to_frame)
        canvas.concat(_pose_matrix(look.pose, self._box))
        canvas.save()
        canvas.translate(self._box[0], self._box[1])
        canvas.scale(*self._object_scale)
        canvas.drawImage(self._object, -1, -1, _SMOOTH)
        canvas.restore()
        placed = [
            (p, part_matrix(p, width, height).preConcat(_part_move(p.kind, look)), self._drawing(p.kind, look))
            for p in project.parts
        ]
        for part, matrix, drawing in placed:
            self._draw_shadow(canvas, part, matrix, drawing)
        for (part, matrix, drawing), over_edge in zip(placed, self._over_edge):
            self._draw_part(canvas, part, matrix, drawing, look, over_edge)
        canvas.restore()
        return self._surface

    def on_colour(self, seconds: float, rgb: tuple[int, int, int]) -> np.ndarray:
        """The frame on a flat background, as solid RGBA."""
        surface = self.draw(seconds)
        surface.getCanvas().drawColor(skia.ColorSetRGB(*rgb), skia.BlendMode.kDstOver)
        return self._read(surface, skia.AlphaType.kPremul_AlphaType)

    def premultiplied(self, seconds: float) -> np.ndarray:
        return self._read(self.draw(seconds), skia.AlphaType.kPremul_AlphaType)

    def straight(self, seconds: float) -> np.ndarray:
        """RGBA with ordinary (not premultiplied) colours, for PNG and video."""
        self.draw(seconds)
        return self.read_straight()

    def read_straight(self) -> np.ndarray:
        """The frame drawn last, as straight RGBA."""
        return self._read(self._surface, skia.AlphaType.kUnpremul_AlphaType)

    def _read(self, surface: skia.Surface, alpha: skia.AlphaType) -> np.ndarray:
        pixels = np.empty((self.height, self.width, 4), np.uint8)
        info = skia.ImageInfo.Make(self.width, self.height, skia.ColorType.kRGBA_8888_ColorType, alpha)
        if not surface.readPixels(info, pixels, self.width * 4, 0, 0):
            raise RuntimeError("could not read the drawn frame")
        return pixels

    @staticmethod
    def _draw_shadow(canvas: skia.Canvas, part: Part, matrix: skia.Matrix, drawing: Drawing) -> None:
        if part.shadow <= 0 or drawing.shadow is None:
            return
        # "On top" mixing only touches pixels that already have something in them,
        # so a shadow never lands on the empty area.
        paint = skia.Paint(AntiAlias=True, Color=_colour(SHADOW_COLOUR, 0.42 * min(1, part.shadow * 1.4)),
                           BlendMode=skia.BlendMode.kSrcATop)  # fmt: skip
        _as_stroke(paint, drawing.shadow.stroke_width)
        canvas.save()
        canvas.concat(matrix)
        canvas.translate(5 * part.shadow, 13 * part.shadow)
        canvas.drawPath(drawing.shadow.path, paint)
        canvas.restore()

    def _draw_part(
        self, canvas: skia.Canvas, part: Part, matrix: skia.Matrix, drawing: Drawing, look: Look, over_edge: bool
    ) -> None:
        tint = part.colour or self.face.tints[part.kind]
        # "Blend with photo" lets the object show through. Where a part reaches past
        # the object there is nothing to show, so a second pass keeps it solid there.
        passes = [(1 - part.blend * 0.55, skia.BlendMode.kSrcOver)]
        if part.blend > 0 and over_edge:
            passes.append((1.0, skia.BlendMode.kDstOver))
        area = matrix.mapRect(drawing.bounds()).makeOutset(4, 4)
        for opacity, mode in passes:
            canvas.saveLayer(area, skia.Paint(Alphaf=opacity, BlendMode=mode))
            canvas.concat(matrix)
            for layer in drawing.layers:
                if not layer.over_lid:
                    _draw_layer(canvas, layer, tint, look.gaze)
            if part.kind == "eye":
                self._draw_lid(canvas, look, 1 if part.side == "L" else -1, tint)
            for layer in drawing.layers:
                if layer.over_lid:
                    _draw_layer(canvas, layer, tint)
            canvas.restore()

    def _draw_lid(self, canvas: skia.Canvas, look: Look, inner: int, tint: str) -> None:
        """`inner` is 1 if the nose is to the right of this eye, or -1."""
        lid = self.face.lid
        resting = min(0.9, max(0.0, lid.open + look.lid))
        closed = resting + (1 - resting) * look.blink
        if closed > 0.02:
            level = lid.top + lid.height * closed
            canvas.save()
            canvas.clipPath(lid.outline, skia.ClipOp.kIntersect, True)
            canvas.rotate(look.lid_slant * inner * (1 - look.blink), 0, level)
            canvas.drawRect(skia.Rect.MakeLTRB(-200, -200, 200, level), skia.Paint(AntiAlias=True, Color=_colour(lid.colour)))
            if lid.crease and closed < 0.9:
                shade = skia.Paint(AntiAlias=True, Color=_colour(SHADOW_COLOUR, 0.22))
                canvas.drawRect(skia.Rect.MakeLTRB(-200, level, 200, level + 5), shade)
            if lid.line and closed < 0.96:
                line = skia.Paint(AntiAlias=True, Color=_colour("#211D19"))
                _as_stroke(line, lid.line)
                canvas.drawLine(-200, level, 200, level, line)
            canvas.restore()
        if closed > 0.95 and lid.lash:
            _draw_layer(canvas, lid.lash, tint)


def _as_stroke(paint: skia.Paint, width: float) -> None:
    if width:
        paint.setStyle(skia.Paint.kStroke_Style)
        paint.setStrokeWidth(width)
        paint.setStrokeCap(skia.Paint.kRound_Cap)
        paint.setStrokeJoin(skia.Paint.kRound_Join)


def _draw_layer(canvas: skia.Canvas, layer: Layer, tint: str, gaze: tuple[float, float] = (0, 0)) -> None:
    canvas.save()
    canvas.translate(layer.move[0] + layer.gaze[0] * gaze[0], layer.move[1] + layer.gaze[1] * gaze[1])
    for colour, width in ((layer.fill, 0), (layer.stroke, layer.width)):
        if colour:
            paint = skia.Paint(AntiAlias=True, Color=_colour(tint if colour == "tint" else colour, layer.opacity))
            _as_stroke(paint, width)
            canvas.drawPath(layer.path, paint)
    canvas.restore()


def render_frame(project: Project, seconds: float, quality: int = 1080, framing: Framing = Framing()) -> np.ndarray:
    """One frame as straight RGBA. The same inputs always give the same pixels."""
    return Renderer(project, quality, framing).straight(seconds)
