"""Draws a 3D object with a real face on it. It can turn much further than a photo, because it has sides.

The user chooses which side is the front. Seen from there, the object looks like a cut-out photo, and the face
is placed on it in the same way. Then the face is laid on the object straight from the front, only on what can
be seen from there, so that it stays on the surface when the object turns.
"""

from dataclasses import dataclass
from functools import cached_property

import cv2
import moderngl
import numpy as np
from scipy.spatial.transform import Rotation

from mouse.core.model import Model
from mouse.render.live import _OBJECT_F, LiveRenderer, onto, open_graphics, smoothing, with_room
from mouse.tracking.steady import Hold, rotation

_VIEW = 1536  # pixels across the front view
_AROUND = 233, 228, 219  # behind the object, where its picture is shown like a photo
_FRONT_V = """#version 330
in vec3 place; in vec3 normal; in vec2 uv; in vec4 tint; uniform mat3 front; uniform float grow;
out vec2 at; out vec4 paint; out vec3 side;
void main() { vec3 p = front * place; at = uv; paint = tint; side = front * normal; gl_Position = vec4(p.xy * grow, -p.z * 0.9, 1); }"""
_LIGHT = """
float light_on(vec3 n) {  // soft light from above the viewer's left shoulder
    float part = clamp(dot(normalize(n), normalize(vec3(-0.45, 0.65, 0.75))) * 0.5 + 0.5, 0.0, 1.0);
    return mix(0.52, 1.06, part);
}"""
_FRONT_F = """#version 330
uniform sampler2D skin; uniform float cut; uniform float lit; in vec2 at; in vec4 paint; in vec3 side;
layout(location = 0) out vec4 plain; layout(location = 1) out vec4 shaded;""" + _LIGHT + """
void main() {
    vec4 c = texture(skin, at) * paint;
    if (c.a < cut) discard;
    vec3 n = gl_FrontFacing ? side : -side;
    plain = vec4(c.rgb, 1); shaded = vec4(clamp(c.rgb * mix(1.0, light_on(n), lit), 0.0, 1.0), 1);
}"""  # fmt: skip
_SOLID_V = """#version 330
in vec3 place; in vec3 normal; in vec2 uv; in vec4 tint;
uniform mat3 turn; uniform mat3 front; uniform vec4 hold; uniform vec2 frame; uniform vec3 pivot; uniform vec2 shift; uniform vec3 middle; uniform float grow;
uniform vec2 half_size; uniform float away;
out vec2 spot; out float deep; out vec3 ahead; out vec3 side; out vec2 at; out vec4 paint;
void main() {
    ahead = front * normal; at = uv; paint = tint;
    vec3 own = front * place;
    deep = own.z;
    vec3 p = (own - middle) * grow;
    spot = vec2(p.x / half_size.x * 0.5 + 0.5, 0.5 - p.y / half_size.y * 0.5);
    p = turn * (p - pivot) + pivot;
    side = turn * ahead;
    float w = max(away - p.z, 0.05);
    vec2 q = (p.xy * away / w * hold.z + hold.xy) * hold.w;
    const float NEAR = 0.1, FAR = 20.0;
    gl_Position = vec4((q / frame + shift) * w, (w * (FAR + NEAR) - 2.0 * FAR * NEAR) / (FAR - NEAR), w);
}"""


def _solid_fragment() -> str:
    """The photo's own shader, with the surface of the model instead of the photo. The face is mixed in exactly the same way."""
    text = _OBJECT_F
    for old, new in (
        ("uniform sampler2D object;", "uniform sampler2D skin_picture; uniform sampler2D depths; uniform float cut; uniform float lit; uniform sampler2D object;"),
        ("in vec2 spot; in float facing; out vec4 colour;", "in vec2 spot; in float deep; in vec3 ahead; in vec3 side; in vec2 at; in vec4 paint; out vec4 colour;" + _LIGHT),
        ("vec4 base = texture(object, spot);\n    if (base.a < 0.002) discard;\n    vec3 own = base.rgb / base.a;",
         "vec4 base = texture(skin_picture, at) * paint;\n    if (base.a < cut) discard;\n    base.a = 1.0;\n    vec3 own = base.rgb;"),
        ("float shown = smoothstep(0.30, 0.62, facing) * has_face;",
         "float first = 1.0 - smoothstep(0.03, 0.07, texture(depths, spot).r - deep);  // only what the front view shows\n"
         "    float shown = smoothstep(0.12, 0.40, abs(normalize(ahead).z)) * first * has_face;"),
        ("colour = vec4(mixed * base.a, base.a);",
         "float light = mix(1.0, light_on(gl_FrontFacing ? side : -side), lit);\n    colour = vec4(clamp(mixed * light, 0.0, 1.0), 1.0);"),
    ):  # fmt: skip
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return text


def front_turn(turn: float, tilt: float) -> np.ndarray:
    """From the model's own directions to how it stands with its front to the viewer."""
    return Rotation.from_euler("yx", (turn, tilt), degrees=True).as_matrix()


@dataclass(frozen=True, eq=False)
class View:
    """The object seen from its front, without perspective."""

    rgb: np.ndarray  # as it looks in the light
    mask: np.ndarray
    plain: np.ndarray  # its own colours
    depth: np.ndarray  # how far forward each place is; very far back where there is nothing


@dataclass(frozen=True, eq=False)
class Solid:
    """A 3D object, and which side of it is the front."""

    model: Model
    turn: float = 0.0  # degrees
    tilt: float = 0.0

    @cached_property
    def view(self) -> View:
        context = open_graphics()
        try:
            return _front_view(context, self.model, self.turn, self.tilt)
        finally:
            context.release()

    def turned(self, turn: float, tilt: float) -> "Solid":
        return Solid(self.model, turn, tilt)

    def _placed(self, points: np.ndarray) -> tuple[np.ndarray, float]:
        """From the front view's directions to object units, and how far away the viewer is."""
        middle, grow, _ = _fit(self.view.mask)
        return (points - middle) * grow, _away(grow)

    def reach(self, holds: np.ndarray) -> tuple[float, float, float, float]:
        """Everywhere the object goes, as `live.reach` tells it for photos."""
        points, away = self._placed(self.model.outline @ front_turn(self.turn, self.tilt).T)
        holds = np.unique(np.round(holds / (1, 1, 1, 0.005, 0.005, 0.005)), axis=0) * (1, 1, 1, 0.005, 0.005, 0.005)
        low, top = np.full(2, np.inf), np.full(2, -np.inf)
        for some in np.array_split(holds, len(holds) // 5000 + 1):
            turns = Rotation.from_euler("xyz", some[:, [1, 0, 2]], degrees=True).as_matrix()
            held = np.einsum("nij,pj->npi", turns, points)
            seen = held[..., :2] * (away / np.maximum(away - held[..., 2:], 0.05)) * some[:, None, 5:] + some[:, None, 3:5]
            low, top = np.minimum(low, seen.min(axis=(0, 1))), np.maximum(top, seen.max(axis=(0, 1)))
        return float(low[0]), float(-top[1]), float(top[0]), float(-low[1])

    def spot(self, hold: Hold, right: float, up: float) -> tuple[float, float]:
        """The place on the front, in fractions of it, that is seen at (right, up) in object units while it is held like this."""
        view = self.view
        rows, columns = (axis * 4 + 2 for axis in np.nonzero(view.mask[2::4, 2::4]))
        flat = (np.column_stack([columns, rows]) + 0.5 - _VIEW / 2) / (_VIEW / 2) / _GROW
        points, away = self._placed(np.column_stack([flat[:, 0], -flat[:, 1], view.depth[rows, columns]]))
        held = points @ rotation(hold).T
        seen = held[:, :2] * (away / np.maximum(away - held[:, 2:], 0.05)) * hold.nearer + (hold.right, hold.up)
        off = np.hypot(*(seen - (right, up)).T)
        near = off < max(0.02, off.min() + 1e-9)
        best = np.flatnonzero(near)[held[near, 2].argmax()]  # what is in front hides what is behind
        half = _fit(view.mask)[2]
        return onto(with_room(view.mask, cv2.BORDER_CONSTANT, view.mask), (points[best, :2] / half * (0.5, -0.5)) + 0.5)


def _away(grow: float) -> float:
    """How far the viewer is: never so near that the object comes too close when it turns."""
    return max(3.2, 2.4 * grow)


def _fit(mask: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """How the front view, cut to the object, lies in the model: its middle, the size of a model unit, and half its sides."""
    marked = np.dstack(np.meshgrid(np.arange(mask.shape[1]), np.arange(mask.shape[0]))).astype(np.float32)
    left, top = marked[mask > 0].min(axis=0)
    room = with_room(mask, cv2.BORDER_CONSTANT, mask)
    high, wide = room.shape
    inside = np.argwhere(room > 0).min(axis=0)
    corner = np.array([left - inside[1], top - inside[0]])  # of the cut picture, in the whole view
    middle = (corner + np.array([wide, high]) / 2 - _VIEW / 2) / (_VIEW / 2) / _GROW
    return np.array([middle[0], -middle[1], 0.0]), _GROW * _VIEW / max(wide, high), np.array([wide, high]) / max(wide, high)


_GROW = 0.96  # so that the furthest corner stays inside the front view


def _vertices(context: moderngl.Context, program: moderngl.Program, model: Model) -> list[tuple]:
    """For each piece: what to draw, its picture, where it is cut, and whether light falls on it."""
    found, pictures = [], {}
    names = [(size, name) for size, name in (("3f", "place"), ("3f", "normal"), ("2f", "uv"), ("4f", "tint"))]
    form = " ".join(size if name in program else {"3f": "12x", "2f": "8x", "4f": "16x"}[size] for size, name in names)
    for piece in model.pieces:
        key = id(piece.picture)
        if key not in pictures:
            pixels = piece.picture if piece.picture is not None else np.full((1, 1, 4), 255, np.uint8)
            made = context.texture((pixels.shape[1], pixels.shape[0]), 4, np.ascontiguousarray(pixels).tobytes(), alignment=1)
            made.build_mipmaps()
            made.filter = moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR
            made.anisotropy = 8.0
            pictures[key] = made
        array = context.vertex_array(program, [(context.buffer(piece.corners.tobytes()), form, *(name for _, name in names if name in program))])
        found.append((array, pictures[key], piece.cut_below, 1.0 if piece.is_lit else 0.0))
    return found


def _front_view(context: moderngl.Context, model: Model, turn: float, tilt: float) -> View:
    program = context.program(vertex_shader=_FRONT_V, fragment_shader=_FRONT_F)
    size = _VIEW, _VIEW
    depth = context.depth_texture(size)
    plain, shaded = context.texture(size, 4), context.texture(size, 4)
    frame = context.framebuffer([plain, shaded], depth)
    frame.use()
    frame.clear(0, 0, 0, 0, depth=1.0)
    context.enable(moderngl.DEPTH_TEST)
    program["front"].write(front_turn(turn, tilt).T.astype("f4").tobytes())
    program["grow"].value = _GROW
    for array, picture, cut, lit in _vertices(context, program, model):
        picture.use(0)
        program["cut"].value, program["lit"].value = cut, lit
        array.render(moderngl.TRIANGLES)
    colours, light = (np.frombuffer(t.read(), np.uint8).reshape(_VIEW, _VIEW, 4)[::-1] for t in (plain, shaded))
    z = np.frombuffer(depth.read(), np.float32).reshape(_VIEW, _VIEW)[::-1]
    solid = colours[..., 3] > 0
    mask = cv2.GaussianBlur(solid.astype(np.uint8) * 255, (3, 3), 0) * solid  # softer edge, never outside
    # Edges need the object's own colour beyond them too.
    return View(_spread(light, solid), mask, _spread(colours, solid), np.where(solid, -(z * 2 - 1) / 0.9, -9.0).astype(np.float32))


def _spread(rgba: np.ndarray, solid: np.ndarray) -> np.ndarray:
    rgb = rgba[..., :3].copy()
    known = solid.astype(np.uint8)
    for _ in range(3):
        wider = cv2.dilate(known, np.ones((3, 3), np.uint8))
        rgb = np.where((known > 0)[..., None], rgb, cv2.dilate(rgb * known[..., None], np.ones((3, 3), np.uint8)))
        known = wider
    rgb[known == 0] = _AROUND
    return rgb


class SolidRenderer(LiveRenderer):
    """The same as LiveRenderer, for a 3D object."""

    def __init__(self, solid: Solid, width: int = 1280, height: int = 720):
        self._solid = solid
        super().__init__(solid.view.plain, solid.view.mask, width, height, _VIEW * 2)
        spots = smoothing(self.gl)
        self._many = self.gl.framebuffer([self.gl.renderbuffer((width, height), 4, samples=spots)], self.gl.depth_renderbuffer((width, height), samples=spots))

    def _make_surface(self, mask: np.ndarray) -> None:
        view = self._solid.view
        middle, grow, _ = _fit(view.mask)
        program = self._draw_object = self.gl.program(vertex_shader=_SOLID_V, fragment_shader=_solid_fragment())
        self._pieces = _vertices(self.gl, program, self._solid.model)
        deep = with_room(view.depth, cv2.BORDER_REPLICATE, view.mask)
        self._depths = self.gl.texture((deep.shape[1], deep.shape[0]), 1, np.ascontiguousarray(cv2.dilate(deep, np.ones((3, 3), np.uint8))).tobytes(), dtype="f4")
        self._depths.filter = moderngl.NEAREST, moderngl.NEAREST
        self._depths.repeat_x = self._depths.repeat_y = False
        program["front"].write(front_turn(self._solid.turn, self._solid.tilt).T.astype("f4").tobytes())
        program["middle"].value, program["grow"].value, program["away"].value = tuple(middle), grow, _away(grow)

    def _pivot(self) -> tuple[float, float, float]:
        return 0.0, 0.0, 0.0

    def _draw_surface(self) -> None:
        program = self._draw_object
        self._depths.use(4)
        program["depths"].value = 4
        program["skin_picture"].value = 5
        self.gl.enable(moderngl.DEPTH_TEST)
        for array, picture, cut, lit in self._pieces:
            picture.use(5)
            program["cut"].value, program["lit"].value = cut, lit
            array.render(moderngl.TRIANGLES)
        self.gl.disable(moderngl.DEPTH_TEST)


def make_renderer(rgb: np.ndarray, mask: np.ndarray, solid: Solid | None, width: int, height: int, sharpest: int = 2048) -> LiveRenderer:
    return LiveRenderer(rgb, mask, width, height, sharpest) if solid is None else SolidRenderer(solid, width, height)
