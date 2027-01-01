"""Draws one frame at a given time. The live preview and the export both use Scene.

Order: transparent canvas, cut-out object, shadows (on the object only), face.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache

import cv2
import numpy as np
import skia

from mouse.animation.moods import mood_range
from mouse.animation.motion import SQUASH, STILL, Look, Motion, Pose, extreme_brows, extreme_poses
from mouse.core.placing import corner_matrix, flat_matrix
from mouse.core.project import SHAPE_RATIOS, Framing, Part, Project, object_box
from mouse.lipsync.timeline import SHAPES
from mouse.render.face_set import Drawing, FaceSet, Layer, find_face_set

SHADOW_COLOUR = "#2A1608"
MARGIN = 0.02  # clear space around the object and its movement
CORNER_STEPS = 4  # mouth corners move in quarter units, so bent mouths can be reused
_SMOOTH = skia.SamplingOptions(skia.FilterMode.kLinear)


def _colour(text: str, opacity: float = 1) -> int:
    value = int(text[1:], 16)
    return skia.ColorSetARGB(round(opacity * 255), value >> 16, value >> 8 & 255, value & 255)


def _skia(matrix: np.ndarray) -> skia.Matrix:
    return skia.Matrix.MakeAll(*(float(value) for value in matrix.flat))


def part_matrix(part: Part, width: int, height: int, move: skia.Matrix | None = None) -> skia.Matrix:
    """From the part's own drawing space to photo pixels. `move` is its movement at this moment."""
    matrix = _skia(flat_matrix(part, width, height))
    if move is not None:
        matrix.preConcat(move)
    if part.corners:
        matrix.preConcat(_skia(corner_matrix(part)))
    return matrix


def _brow_move(lift: float, angle: float) -> skia.Matrix:
    return skia.Matrix.Translate(0, -lift).preConcat(skia.Matrix.RotateDeg(angle))


def _lips_move(squash: float) -> skia.Matrix:
    return skia.Matrix.Scale(1 - 0.6 * squash, 1 + squash)


def _part_move(kind: str, look: Look) -> skia.Matrix:
    """How a part moves in its own space. Mirrored parts mirror their movement too."""
    if kind == "brow":
        return _brow_move(look.brow_lift, look.brow_angle)
    if kind == "lips":
        return _lips_move(look.squash)
    return skia.Matrix()


@dataclass(frozen=True)
class Movement:
    """The sliders that decide how far parts can go."""

    brows: float = 0

    @classmethod
    def of(cls, project: Project) -> "Movement":
        return cls(project.brow_movement)


@lru_cache(maxsize=256)
def _moves(kind: str, movement: Movement) -> tuple[skia.Matrix, ...]:
    if kind == "lips":
        return tuple(_lips_move(squash) for squash in (-SQUASH, SQUASH))
    if kind == "brow":
        return tuple(_brow_move(*pair) for pair in extreme_brows(movement.brows))
    return (skia.Matrix(),)


@lru_cache(maxsize=256)
def art_bounds(style: str, kind: str) -> skia.Rect:
    """Everything a part's drawings cover, in its own space, over all mouth shapes."""
    face = find_face_set(style)
    if kind != "lips":
        return face.drawing(kind, "X").bounds()
    box = skia.Rect.MakeEmpty()
    for shape in SHAPES:
        for bend in mood_range("corner"):
            box.join(face.drawing("lips", shape).bent(bend).bounds())
    return box


def part_reach(part: Part, style: str, movement: Movement, width: int, height: int) -> skia.Rect:
    """Everywhere a part can go, in photo pixels."""
    art, reach = art_bounds(style, part.kind), skia.Rect.MakeEmpty()
    tilt = _skia(corner_matrix(part))
    for move in _moves(part.kind, movement):
        reach.join(skia.Matrix.Concat(move, tilt).mapRect(art))
    return _skia(flat_matrix(part, width, height)).mapRect(reach)


def _pose_matrix(pose: Pose, box: tuple[int, int, int, int]) -> skia.Matrix:
    left, top, right, bottom = box
    matrix = skia.Matrix.Translate(0, -pose.lift * (bottom - top))
    return matrix.preConcat(skia.Matrix.RotateDeg(pose.turn, skia.Point((left + right) / 2, bottom)))


def movement_box(project: Project) -> skia.Rect:
    """The area, in photo pixels, that the object, face and all movement stay inside."""
    height, width = project.mask.shape
    box = object_box(project.mask)
    still = skia.Rect.MakeLTRB(*box)
    for part in project.parts:
        still.join(part_reach(part, part.style or project.face_set, Movement.of(project), width, height))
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


def frame_matrix(area: skia.Rect, width: int, height: int, framing: Framing) -> tuple[skia.Matrix, float]:
    """From photo pixels to a frame of this size, and how much bigger that makes them."""
    scale = min(width / area.width(), height / area.height()) * framing.zoom
    matrix = skia.Matrix.Translate(width * (0.5 + framing.shift_x), height * (0.5 + framing.shift_y))
    matrix.preScale(scale, scale).preTranslate(-area.centerX(), -area.centerY())
    return matrix, scale


class ObjectPicture:
    """The cut-out, ready to draw, with colour already multiplied by alpha."""

    def __init__(self, rgb: np.ndarray, mask: np.ndarray, scales: Iterable[float]):
        self.mask, self.box = mask, object_box(mask)
        left, top, right, bottom = self.box
        alpha = mask[top:bottom, left:right].astype(np.float32)[..., None] / 255
        colour = rgb[top:bottom, left:right].astype(np.float32) * alpha
        self._whole = np.dstack([colour, alpha * 255])
        self._sizes = [(scale, *self._at(scale)) for scale in sorted(scales)]
        del self._whole

    @classmethod
    def for_screen(cls, rgb: np.ndarray, mask: np.ndarray) -> "ObjectPicture":
        """Several sizes, so that any zoom looks good without preparing it again."""
        steps = max(1, int(np.ceil(np.log2(max(mask.shape) / 500))))
        return cls(rgb, mask, [0.5**i for i in range(steps + 1)])

    def _at(self, scale: float) -> tuple[skia.Image, tuple[float, float]]:
        height, width = self._whole.shape[:2]
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        way = cv2.INTER_AREA if size[0] < width else cv2.INTER_LINEAR
        pixels = self._whole if size == (width, height) else cv2.resize(self._whole, size, interpolation=way)
        # A clear border lets skia soften the edge when the object turns.
        pixels = np.pad(np.rint(pixels).astype(np.uint8), ((1, 1), (1, 1), (0, 0)))
        image = skia.Image.fromarray(pixels, skia.ColorType.kRGBA_8888_ColorType, skia.AlphaType.kPremul_AlphaType)
        return image, (width / size[0], height / size[1])

    def draw(self, canvas: skia.Canvas, scale: float) -> None:
        """`scale` is how many canvas pixels one photo pixel covers."""
        _, image, stretch = next((s for s in self._sizes if s[0] >= scale * 0.999), self._sizes[-1])
        canvas.save()
        canvas.translate(self.box[0], self.box[1])
        canvas.scale(*stretch)
        canvas.drawImage(image, -1, -1, _SMOOTH)
        canvas.restore()


@dataclass(frozen=True)
class Touch:
    """Extra life for one part while editing: where it looks, and a springy squash."""

    gaze: tuple[float, float] | None = None
    squash: float = 0


@dataclass
class Scene:
    """The object with its face. It can be drawn at any size, at any moment."""

    picture: ObjectPicture
    parts: tuple[Part, ...]
    face_set: str = "paper"
    movement: Movement = Movement()
    _over_edge: dict[Part, bool] = field(default_factory=dict)

    def style(self, part: Part) -> str:
        return part.style or self.face_set

    def _reaches_past_object(self, part: Part) -> bool:
        if part not in self._over_edge:
            mask = self.picture.mask
            height, width = mask.shape
            box = part_reach(part, self.style(part), self.movement, width, height).makeOutset(2, 2).roundOut()
            outside = box.left() < 0 or box.top() < 0 or box.right() > width or box.bottom() > height
            self._over_edge[part] = outside or bool(mask[box.top() : box.bottom(), box.left() : box.right()].min() < 255)
        return self._over_edge[part]

    def draw(self, canvas: skia.Canvas, to_canvas: skia.Matrix, scale: float, look: Look, touches: Mapping[int, Touch] = {}) -> None:
        """`to_canvas` goes from photo pixels to canvas pixels, and is `scale` times bigger."""
        height, width = self.picture.mask.shape
        canvas.save()
        canvas.concat(to_canvas)
        canvas.concat(_pose_matrix(look.pose, self.picture.box))
        self.picture.draw(canvas, scale)
        placed = []
        for index, part in enumerate(self.parts):
            touch = touches.get(index, Touch())
            move = _part_move(part.kind, look)
            if touch.squash:
                move.preScale(1 + touch.squash, 1 - touch.squash)
            face = find_face_set(self.style(part))
            shape = look.shape if part.kind == "lips" else "X"
            corner = round(look.corner * CORNER_STEPS) if part.kind == "lips" else 0
            placed.append((part, face, part_matrix(part, width, height, move), _drawing(face.folder, part.kind, shape, corner), touch.gaze or look.gaze))
        for part, _, matrix, drawing, _ in placed:
            _draw_shadow(canvas, part, matrix, drawing)
        for part, face, matrix, drawing, gaze in placed:
            _draw_part(canvas, face, part, matrix, drawing, look, gaze, part.blend > 0 and self._reaches_past_object(part))
        canvas.restore()


@lru_cache(maxsize=2048)
def _drawing(style: str, kind: str, shape: str, corner: int) -> Drawing:
    """Mouth corners move in steps, so bent mouths can be reused."""
    return find_face_set(style).drawing(kind, shape).bent(corner / CORNER_STEPS)


def screen_canvas(pixels: np.ndarray) -> skia.Surface:
    """Draw straight into (height, width, 4) bytes in the order Qt uses: premultiplied blue, green, red, alpha."""
    info = skia.ImageInfo.Make(pixels.shape[1], pixels.shape[0], skia.ColorType.kBGRA_8888_ColorType, skia.AlphaType.kPremul_AlphaType)
    return skia.Surface.MakeRasterDirect(info, pixels)


class Renderer:
    """Prepares the picture once, then draws any moment of it for a video."""

    def __init__(self, project: Project, quality: int = 1080, framing: Framing = Framing()):
        self.project = project
        self.length = project.mouth.length, project.mouth.rate  # of the sound: samples, and samples a second
        self.area = movement_box(project)
        self.width, self.height = frame_size(self.area, framing.shape, quality)
        self._to_frame, self.scale = frame_matrix(self.area, self.width, self.height, framing)
        self.motion = Motion(project)
        picture = ObjectPicture(project.rgb, project.mask, [self.scale])
        self.scene = Scene(picture, project.parts, project.face_set, Movement.of(project))
        self._surface = skia.Surface.MakeRasterN32Premul(self.width, self.height)

    last = None  # drawn faces are shown by the screen itself

    def close(self) -> None:
        """Nothing has to be let go."""

    def busiest_moment(self) -> float:
        """Where the voice is loudest, in seconds: there the face and the object move most."""
        levels = np.asarray(self.project.loudness.levels, float)
        if len(levels) <= 200:
            return 0.0
        sums = np.cumsum(np.insert(levels, 0, 0.0))
        return float((sums[200:] - sums[:-200]).argmax() / 100)

    def draw(self, seconds: float) -> skia.Surface:
        canvas = self._surface.getCanvas()
        canvas.clear(skia.ColorTRANSPARENT)
        self.scene.draw(canvas, self._to_frame, self.scale, self.motion.at(seconds))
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


def draw_art(canvas: skia.Canvas, face: FaceSet, part: Part, matrix: skia.Matrix, shape: str) -> None:
    """One part on its own, for small pictures. Its shadow falls on whatever is behind it."""
    drawing = face.drawing(part.kind, shape)
    _draw_shadow(canvas, part, matrix, drawing, skia.BlendMode.kSrcOver)
    _draw_part(canvas, face, part, matrix, drawing, STILL, (0, 0), False)


def _draw_shadow(canvas: skia.Canvas, part: Part, matrix: skia.Matrix, drawing: Drawing, mode=skia.BlendMode.kSrcATop) -> None:
    if part.shadow <= 0 or drawing.shadow is None:
        return
    # "On top" mixing only touches pixels that already have something in them,
    # so a shadow never lands on the empty area.
    paint = skia.Paint(AntiAlias=True, Color=_colour(SHADOW_COLOUR, 0.42 * min(1, part.shadow * 1.4) * part.opacity),
                       BlendMode=mode)  # fmt: skip
    _as_stroke(paint, drawing.shadow.stroke_width)
    canvas.save()
    canvas.concat(matrix)
    canvas.translate(5 * part.shadow, 13 * part.shadow)
    canvas.drawPath(drawing.shadow.path, paint)
    canvas.restore()


def _draw_part(canvas: skia.Canvas, face: FaceSet, part: Part, matrix: skia.Matrix, drawing: Drawing, look: Look,
               gaze: tuple[float, float], over_edge: bool) -> None:  # fmt: skip
    tint = part.colour or face.tints[part.kind]
    # "Blend with photo" lets the object show through. Where a part reaches past
    # the object there is nothing to show, so a second pass keeps it solid there.
    front = part.opacity * (1 - part.blend * 0.55)
    if front <= 0:
        return
    passes = [(front, skia.BlendMode.kSrcOver)]
    if over_edge and front < 1:
        passes.append(((part.opacity - front) / (1 - front), skia.BlendMode.kDstOver))
    area = matrix.mapRect(drawing.bounds()).makeOutset(4, 4)
    for opacity, mode in passes:
        canvas.saveLayer(area, skia.Paint(Alphaf=opacity, BlendMode=mode))
        canvas.concat(matrix)
        for layer in drawing.layers:
            if not layer.over_lid:
                _draw_layer(canvas, layer, tint, gaze)
        if part.kind == "eye":
            _draw_lid(canvas, face, look, 1 if part.side == "L" else -1, tint)
        for layer in drawing.layers:
            if layer.over_lid:
                _draw_layer(canvas, layer, tint)
        canvas.restore()


def _draw_lid(canvas: skia.Canvas, face: FaceSet, look: Look, inner: int, tint: str) -> None:
    """`inner` is 1 if the nose is to the right of this eye, or -1."""
    lid = face.lid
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
