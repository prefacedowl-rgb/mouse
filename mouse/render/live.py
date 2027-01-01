"""Draws the object with a real face on it, on the graphics card.

First the camera picture is straightened, so that the face looks ahead however the head is held. Then the
object is drawn as a gently curved surface, and each spot of it asks whether an eye, the nose or the mouth
lies there. The face is part of the surface, so it can't slip or show outside the object.
"""

import logging
from dataclasses import dataclass

import cv2
import moderngl
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation

from mouse.core.errors import MouseError
from mouse.core.project import object_box
from mouse.tracking.face import LEFT_EYE, LIPS, NOSE, RIGHT_EYE, Face, head_shape
from mouse.tracking.steady import Hold, OneEuro, rotation

log = logging.getLogger(__name__)

STRAIGHT = 1024  # pixels across the straightened face
REACH = 10.0  # centimetres from its middle to its edge
_MASK = 256
_GRID = 64
_AWAY = 3.2  # how far the viewer is, in object sizes
KINDS = ("right eye", "left eye", "nose", "mouth")

_STRAIGHTEN_V = """#version 330
in vec2 place; in vec2 seen; in float amount; out vec2 spot; out float share;
void main() { spot = seen; share = amount; gl_Position = vec4(place, 0, 1); }"""
_STRAIGHTEN_F = """#version 330
uniform sampler2D camera; uniform vec2 pixel; uniform float calm; uniform float brightness;
in vec2 spot; in float share; out vec4 colour;
vec3 at(vec2 p) { return texture(camera, p).rgb; }
void main() {
    vec3 middle = at(spot), sum = middle; float total = 1.0;
    for (int x = -2; x <= 2; x++) for (int y = -2; y <= 2; y++) {  // calms noise, but keeps edges
        if (x == 0 && y == 0) continue;
        vec3 near = at(spot + vec2(x, y) * pixel); vec3 d = near - middle;
        float w = calm * exp(-dot(d, d) * 350.0 - float(x * x + y * y) * 0.3);
        sum += near * w; total += w;
    }
    colour = vec4(clamp(sum / total * brightness, 0.0, 1.0), share);
}"""
_OBJECT_V = """#version 330
in vec2 place; in float depth; in vec3 normal;
uniform mat3 turn; uniform vec4 hold; uniform vec2 half_size; uniform vec2 frame; uniform vec3 pivot; uniform vec2 shift;
out vec2 spot; out float facing;
void main() {
    spot = place;
    vec3 p = vec3((place.x * 2 - 1) * half_size.x, (1 - place.y * 2) * half_size.y, depth);
    p = turn * (p - pivot) + pivot;
    float away = AWAY / (AWAY - p.z);
    vec2 q = (p.xy * away * hold.z + hold.xy) * hold.w;
    facing = (turn * normalize(normal)).z;
    gl_Position = vec4(q / frame + shift, 0, 1);
}""".replace("AWAY", f"{_AWAY:.2f}")
_OBJECT_F = """#version 330
uniform sampler2D object; uniform sampler2D object_soft; uniform sampler2D face; uniform sampler2D masks;
uniform mat3 to_face[4]; uniform vec4 use[4];  // use: strength, how natural the inside stays, wideness, unused
uniform mat3 skin[4]; uniform float match_colour; uniform float has_face;
in vec2 spot; in float facing; out vec4 colour;
vec3 bright(vec3 c) { return pow(c, vec3(2.2)); }
void main() {
    vec4 base = texture(object, spot);
    if (base.a < 0.002) discard;
    vec3 own = base.rgb / base.a;
    vec3 soft = texture(object_soft, spot).rgb;
    vec3 grain = clamp(bright(own) / max(bright(soft), 0.004), 0.4, 1.8);
    vec3 mixed = own;
    float shown = smoothstep(0.30, 0.62, facing) * has_face;
    for (int i = 0; i < 4; i++) {
        vec2 f = (to_face[i] * vec3(spot, 1)).xy;
        if (abs(f.x) > 0.99 || abs(f.y) > 0.99) continue;
        vec2 t = f * 0.5 + 0.5;
        vec4 all = texture(masks, t);
        float mask = i == 0 ? all.r : i == 1 ? all.g : i == 2 ? all.b : all.a;
        if (mask <= 0.001) continue;
        vec4 real = texture(face, t);
        if (real.a < 0.5) continue;
        // Skin becomes the object's colour. Lips, teeth and eyes keep more of their own.
        vec3 light = bright(real.rgb);
        vec3 skin_here = max(bright(clamp(skin[i] * vec3(f, 1), 0.03, 1.0)), 0.004);
        vec3 goal = bright(soft);
        const vec3 EYE = vec3(.2126, .7152, .0722);
        vec3 ratio = goal / skin_here;
        float grey = pow(dot(goal, EYE) / dot(skin_here, EYE), 0.5);  // half way to the object's brightness
        // How unlike skin this spot is, in colour or by being much brighter. Shadows on skin still count as skin.
        float bright_here = max(dot(light, EYE), 0.002);
        float hue = length(light / bright_here - skin_here / dot(skin_here, EYE)) * smoothstep(0.004, 0.03, bright_here);
        float paler = log2(bright_here / dot(skin_here, EYE));
        float other = max(smoothstep(0.35, 0.95, hue), smoothstep(0.7, 1.5, paler));
        float inside = smoothstep(0.45, 0.95, mask) * use[i].y * other;
        vec3 matched = light * clamp(mix(ratio, vec3(clamp(grey, 0.5, 1.4)), inside), 0.02, 8.0);
        matched *= mix(grain, vec3(1), smoothstep(0.35, 0.95, mask));
        vec3 made = pow(clamp(mix(light, matched, match_colour), 0.0, 1.0), vec3(1.0 / 2.2));
        float cover = smoothstep(0.0, 1.0, mask) * use[i].x * shown;
        mixed = mix(mixed, made, cover);
    }
    colour = vec4(mixed * base.a, base.a);
}"""

_LAST_V = """#version 330
in vec2 place; void main() { gl_Position = vec4(place, 0, 1); }"""
_LAST_F = """#version 330
uniform sampler2D made; out vec4 colour;
void main() {  // Ordinary transparency. Just outside the edge the colour goes on, so that scaling can't bring in black.
    ivec2 last = textureSize(made, 0) - 1, here = ivec2(gl_FragCoord.x, last.y - int(gl_FragCoord.y));  // top row first
    vec4 c = texelFetch(made, here, 0), sum = c;
    if (c.a < 0.02)
        for (int x = -2; x <= 2; x++) for (int y = -2; y <= 2; y++) sum += texelFetch(made, clamp(here + ivec2(x, y), ivec2(0), last), 0);
    colour = vec4(sum.a > 0.0 ? sum.rgb / sum.a : vec3(0), c.a);
}"""


@dataclass
class LookSettings:
    size: float = 1.0
    softness: float = 0.5
    match: float = 0.9
    eyes: float = 1.0
    mouth: float = 1.0
    nose: float = 0.8  # strength; 0 leaves it out
    calm: float = 0.6
    brightness: float = 1.0  # of the camera picture
    strength: float = 1.0
    middle: tuple[float, float] | None = None  # of the face, as fractions of the object's box


def open_graphics() -> moderngl.Context:
    try:
        return moderngl.create_standalone_context(require=330)
    except Exception as error:
        log.exception("graphics")
        raise MouseError("This computer’s graphics can’t draw the object. Update the graphics driver, then open Mouse again.") from error


def smoothing(gl: moderngl.Context) -> int:
    """How many spots of each pixel are looked at, for smooth edges. Drawing without a graphics card may allow only one."""
    return 4 if gl.max_samples >= 4 else 0


class LiveRenderer:
    """One object. Use it from one thread. `draw` gives premultiplied RGBA with real transparency."""

    def __init__(self, rgb: np.ndarray, mask: np.ndarray, width: int = 1280, height: int = 720, sharpest: int = 2048):
        self.gl = open_graphics()
        self.width, self.height = width, height
        rgb, mask = with_room(rgb, cv2.BORDER_REPLICATE, mask), with_room(mask, cv2.BORDER_CONSTANT, mask)
        shrink = min(1.0, sharpest / max(mask.shape))
        if shrink < 1:
            rgb, mask = (cv2.resize(x, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA) for x in (rgb, mask))
        self.mask = mask
        high, wide = mask.shape
        self.half = np.array([wide, high]) / max(wide, high)
        alpha = mask[..., None].astype(np.float32) / 255
        ready = np.dstack([rgb * alpha, mask]).round().astype(np.uint8)
        self._object = self._picture(ready, 4)
        self._object.build_mipmaps()
        self._object.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self._soft = self._picture(_soft_colours(rgb, alpha), 3)
        self._make_surface(mask)
        self.centre = _roomiest(mask)
        head = head_shape()
        self._flat = self.gl.program(vertex_shader=_STRAIGHTEN_V, fragment_shader=_STRAIGHTEN_F)
        self._points = self.gl.buffer(reserve=len(head.points) * 20, dynamic=True)
        self._mesh = self.gl.vertex_array(self._flat, [(self._points, "2f 2f 1f", "place", "seen", "amount")],
                                          self.gl.buffer(head.triangles.astype("i4").tobytes()))  # fmt: skip
        self._straight = self.gl.texture((STRAIGHT, STRAIGHT), 4)
        self._straight.repeat_x = self._straight.repeat_y = False
        self._straight.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self._straight_frame = self.gl.framebuffer([self._straight])
        self._masks = self.gl.texture((_MASK, _MASK), 4)
        self._masks.repeat_x = self._masks.repeat_y = False
        self._masks.write(bytes(_MASK * _MASK * 4))
        self._straight.build_mipmaps()
        self._camera: moderngl.Texture | None = None
        self._kept: dict[int, tuple[np.ndarray, moderngl.Texture]] = {}  # pictures that come back again and again
        self._many = self.gl.framebuffer([self.gl.renderbuffer((width, height), 4, samples=smoothing(self.gl))])
        self.finished = self.gl.texture((width, height), 4)  # premultiplied; row 0 is the bottom
        self._whole = self.gl.framebuffer([self.finished])
        self._last = self.gl.program(vertex_shader=_LAST_V, fragment_shader=_LAST_F)
        self._all = self.gl.vertex_array(self._last, [(self.gl.buffer(np.array([-1, -1, 3, -1, -1, 3], "f4").tobytes()), "2f", "place")])
        self._ordinary = self.gl.framebuffer([self.gl.renderbuffer((width, height), 4)])
        self._skins = [OneEuro(0.8, 0.0) for _ in KINDS]
        self._places = [OneEuro(0.9, 0.25) for _ in KINDS]
        self._homes: list[np.ndarray] = [np.zeros(2)] * 4
        self._moves = [np.zeros(2)] * 4
        self._skin = [np.zeros((3, 3))] * 4
        self._has_face = 0.0

    def _picture(self, pixels: np.ndarray, channels: int) -> moderngl.Texture:
        made = self.gl.texture((pixels.shape[1], pixels.shape[0]), channels, np.ascontiguousarray(pixels).tobytes(), alignment=1)
        made.repeat_x = made.repeat_y = False
        return made

    def _make_surface(self, mask: np.ndarray) -> None:
        """A soft pillow: highest in the middle and falling away towards the object's edge."""
        depth = pillow(mask, self.half)
        down, across = np.gradient(depth, 2 * self.half[1] / _GRID, 2 * self.half[0] / _GRID)
        y, x = np.mgrid[: _GRID + 1, : _GRID + 1] / _GRID
        data = np.dstack([x, y, depth, -across, down, np.ones_like(x)]).astype("f4")
        i = (np.arange(_GRID)[:, None] * (_GRID + 1) + np.arange(_GRID)).ravel()
        faces = np.stack([i, i + 1, i + _GRID + 1, i + 1, i + _GRID + 2, i + _GRID + 1], axis=1).astype("i4")
        self._draw_object = self.gl.program(vertex_shader=_OBJECT_V, fragment_shader=_OBJECT_F)
        self._surface = self.gl.vertex_array(self._draw_object, [(self.gl.buffer(data.tobytes()), "2f 1f 3f", "place", "depth", "normal")],
                                             self.gl.buffer(faces.tobytes()))  # fmt: skip

    def show_face(self, picture: np.ndarray, face: Face, settings: LookSettings) -> None:
        """Use this camera picture (RGB) with the points found in it."""
        if face.layers:
            camera = self._keep(picture)
        else:
            height, width = picture.shape[:2]
            if self._camera is None or self._camera.size != (width, height):
                self._camera = self.gl.texture((width, height), 3, alignment=1)
                self._camera.repeat_x = self._camera.repeat_y = False
            self._camera.write(np.ascontiguousarray(picture))
            camera = self._camera
        self._straight_frame.use()
        self._straight_frame.clear(0, 0, 0, 0)
        self._flat["calm"].value = settings.calm
        self._flat["brightness"].value = settings.brightness
        self.gl.disable(moderngl.BLEND)
        self._bend(camera, face.points[:468], face.straight, np.ones(468))
        self.gl.enable(moderngl.BLEND)
        self.gl.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA, moderngl.ONE, moderngl.ONE
        for layer in face.layers:
            self._bend(self._keep(layer.picture), layer.points[:468], face.straight, layer.amount)
        self.gl.disable(moderngl.BLEND)
        self._straight.build_mipmaps()
        self._masks.write(patch_masks(face, settings.softness).tobytes())
        small = cv2.resize(picture, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (5, 5), 0)
        for i, outline in enumerate((RIGHT_EYE, LEFT_EYE, NOSE, LIPS)):
            middle = face.straight[list(outline), :2].mean(axis=0) if i != 3 else face.straight[[61, 291], :2].mean(axis=0)
            calm = self._places[i](middle, face.seconds)
            self._moves[i] = middle - calm  # takes the shaking out of where the patch is, not out of the picture in it
            self._homes[i] = calm
            self._skin[i] = self._skins[i](_skin_around(face, small, i) * settings.brightness, face.seconds)
        self._has_face = 1.0

    def _keep(self, picture: np.ndarray) -> moderngl.Texture:
        if id(picture) not in self._kept:
            if len(self._kept) >= 100:
                self._kept.pop(next(iter(self._kept)))[1].release()
            self._kept[id(picture)] = picture, self._picture(picture, 3)  # holding the picture keeps its id its own
        return self._kept[id(picture)][1]

    def _bend(self, picture: moderngl.Texture, seen: np.ndarray, straight: np.ndarray, amount: np.ndarray) -> None:
        """Draw this picture of a face so that its points land on the straight face."""
        self._points.write(np.column_stack([straight[:468, :2] / REACH, (seen + 0.5) / picture.size, amount]).astype("f4").tobytes())
        picture.use(0)
        self._flat["pixel"].value = (1 / picture.width, 1 / picture.height)
        self._mesh.render(moderngl.TRIANGLES)

    def fade_face(self, amount: float) -> None:
        self._has_face = max(0.0, min(1.0, amount))

    def draw(self, hold: Hold, settings: LookSettings, zoom: float = 0.72) -> np.ndarray:
        self.render(hold, settings, zoom)
        return self.read()

    def clear(self) -> None:
        """Nothing at all, for a hidden object."""
        self._whole.clear(0, 0, 0, 0)

    def read(self) -> np.ndarray:
        """Premultiplied RGBA."""
        return self._read(self._whole)[::-1]

    def read_straight(self) -> np.ndarray:
        """RGBA with ordinary transparency, in one piece of memory."""
        self._ordinary.use()
        self.gl.disable(moderngl.BLEND)
        self.finished.use(0)
        self._all.render(moderngl.TRIANGLES)
        return self._read(self._ordinary)

    def read_on(self, rgb: tuple[int, int, int]) -> np.ndarray:
        """The picture on a flat background, as solid RGBA."""
        self._ordinary.use()
        self._ordinary.clear(*(value / 255 for value in rgb), 1)
        self.gl.enable(moderngl.BLEND)
        self.gl.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA, moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        self.finished.use(0)
        self._all.render(moderngl.TRIANGLES)
        self.gl.disable(moderngl.BLEND)
        return self._read(self._ordinary)

    def _read(self, source: moderngl.Framebuffer) -> np.ndarray:
        pixels = np.empty((self.height, self.width, 4), np.uint8)
        source.read_into(pixels, components=4, alignment=1)
        return pixels

    def release(self) -> None:
        self.gl.release()

    def render(self, hold: Hold, settings: LookSettings, zoom: float = 0.72, view: tuple[float, float, float] | None = None) -> None:
        """`view` places the object exactly: pixels for each object unit, then where its middle is in the picture."""
        program = self._draw_object
        self._many.use()
        self._many.clear(0, 0, 0, 0)
        for spot, (name, picture) in enumerate((("object", self._object), ("object_soft", self._soft), ("face", self._straight),
                                                ("masks", self._masks))):  # fmt: skip
            picture.use(spot)
            if name in program:
                program[name].value = spot
        program["turn"].write(rotation(hold).T.astype("f4").tobytes())
        frame = np.array([self.width, self.height]) / min(self.width, self.height)
        fit = zoom * min(frame / self.half)
        shift = (0.0, 0.0)
        if view is not None:
            fit = view[0] * 2 / min(self.width, self.height)
            shift = view[1] / self.width * 2 - 1, 1 - view[2] / self.height * 2
        program["shift"].value = shift
        program["hold"].value = (hold.right, hold.up, hold.nearer, fit)
        program["half_size"].value = tuple(self.half)
        program["frame"].value = tuple(frame)
        program["pivot"].value = self._pivot()
        program["match_colour"].value = settings.match
        program["has_face"].value = self._has_face
        centre = settings.middle or self.centre[:2]
        room = self.centre[2]  # radius of the largest circle in the object
        one = room / 8.8 * settings.size  # object units for each centimetre of face
        sizes = (settings.eyes, settings.eyes, 1.0, settings.mouth)
        matrices, uses, skins = [], [], []
        for i in range(4):
            grow = one * sizes[i]
            # From the object's 0 to 1 to the straightened face's -1 to 1.
            home = self._homes[i]
            across, up = 2 * self.half[0], 2 * self.half[1]
            origin_x, origin_y = centre[0] * across, centre[1] * up
            source = home + self._moves[i]
            shift_x = source[0] - (origin_x + home[0] * one) / grow
            shift_y = source[1] + (origin_y - (home[1] - FACE_MIDDLE) * one) / grow
            matrices.append(np.array([[across / grow, 0, shift_x], [0, -up / grow, shift_y], [0, 0, REACH]]) / REACH)
            uses.append((settings.nose if i == 2 else 1.0, (0.9, 0.9, 0.0, 0.9)[i], 0, 0))
            skins.append(self._skin[i])
        program["to_face"].write(np.array([m.T for m in matrices], "f4").tobytes())
        program["use"].write(np.array(uses, "f4").tobytes())
        program["skin"].write(np.array([m.T for m in skins], "f4").tobytes())
        self.gl.disable(moderngl.BLEND)
        self._draw_surface()
        self.gl.copy_framebuffer(self._whole, self._many)

    def _pivot(self) -> tuple[float, float, float]:
        """What the object turns around."""
        return 0.0, -0.25 * float(self.half[1]), 0.0

    def _draw_surface(self) -> None:
        self._surface.render(moderngl.TRIANGLES)


def with_room(picture: np.ndarray, border: int, mask: np.ndarray) -> np.ndarray:
    """Only the object, with a little empty space around it."""
    left, top, right, bottom = object_box(mask)
    pad = max(4, (right - left) // 60)
    return cv2.copyMakeBorder(picture[top:bottom, left:right], pad, pad, pad, pad, border, value=0)


def onto(mask: np.ndarray, spot: np.ndarray) -> tuple[float, float]:
    """The nearest place to `spot` (fractions) that is on the object, and not right at its edge."""
    scale = 200 / max(mask.shape)
    small = cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) > 200
    room = distance_transform_edt(np.pad(small, 1))[1:-1, 1:-1]
    good = np.argwhere(room > min(12, room.max() * 0.5))[:, ::-1] + 0.5
    size = np.array(small.shape[::-1])
    x, y = good[((good - spot * size) ** 2).sum(axis=1).argmin()] / size
    if np.abs((x, y) - spot).max() * max(size) < 1:
        x, y = spot
    return float(x), float(y)


def pillow(mask: np.ndarray, half: np.ndarray) -> np.ndarray:
    """How far each place of the object comes forward."""
    small = cv2.resize(mask, (_GRID + 1, _GRID + 1), interpolation=cv2.INTER_AREA)
    inside = distance_transform_edt(np.pad(small > 100, 1))[1:-1, 1:-1]
    part = np.clip(inside / max(1.0, inside.max()), 0, 1)
    return cv2.GaussianBlur(np.sqrt(1 - (1 - part) ** 2).astype(np.float32), (0, 0), _GRID / 16) * 0.42 * half.min()


def reach(mask: np.ndarray, holds: np.ndarray) -> tuple[float, float, float, float]:
    """Everywhere the object goes while it is held like this, in object units: left, top, right, bottom, with down as plus.

    `holds` has one row for each moment: side, nod, lean in degrees, then right, up and nearer.
    """
    mask = with_room(mask, cv2.BORDER_CONSTANT, mask)
    high, wide = mask.shape
    half = np.array([wide, high]) / max(wide, high)
    hull = cv2.convexHull(cv2.findNonZero((mask > 0).astype(np.uint8)))[:, 0].astype(float) + 0.5
    if len(hull) > 80:
        hull = hull[np.linspace(0, len(hull) - 1, 80).round().astype(int)]
    part = hull / (wide, high)
    depth = pillow(mask, half)[tuple((part[:, ::-1] * _GRID).round().astype(int).T)]
    pivot = np.array([0, -0.25 * half[1], 0])
    points = np.column_stack([(part[:, 0] * 2 - 1) * half[0], (1 - part[:, 1] * 2) * half[1], depth]) - pivot
    holds = np.unique(np.round(holds / (0.5, 0.5, 0.5, 0.005, 0.005, 0.005)), axis=0) * (0.5, 0.5, 0.5, 0.005, 0.005, 0.005)
    low, top = np.full(2, np.inf), np.full(2, -np.inf)
    for some in np.array_split(holds, len(holds) // 5000 + 1):
        turns = Rotation.from_euler("xyz", some[:, [1, 0, 2]], degrees=True).as_matrix()
        held = np.einsum("nij,pj->npi", turns, points) + pivot
        seen = held[..., :2] * (_AWAY / (_AWAY - held[..., 2:])) * some[:, None, 5:] + some[:, None, 3:5]
        low, top = np.minimum(low, seen.min(axis=(0, 1))), np.maximum(top, seen.max(axis=(0, 1)))
    return float(low[0]), float(-top[1]), float(top[0]), float(-low[1])


FACE_MIDDLE = -0.9  # the height on the head that sits at the chosen middle: between eyes and mouth


def _soft_colours(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """The object's colours without its fine texture, not mixed with what is outside it."""
    size = max(alpha.shape[:2]) / 28
    small = min(1.0, 400 / max(alpha.shape[:2]))
    colour = cv2.resize(rgb * alpha, None, fx=small, fy=small, interpolation=cv2.INTER_AREA)
    cover = cv2.resize(alpha, None, fx=small, fy=small, interpolation=cv2.INTER_AREA)
    colour, cover = (cv2.GaussianBlur(x, (0, 0), size * small) for x in (colour, cover))
    return np.clip(colour / np.maximum(cover, 0.02)[..., None], 0, 255).astype(np.uint8)


def _roomiest(mask: np.ndarray) -> tuple[float, float, float]:
    """The middle of the largest circle inside the object, as fractions, and its radius in object units."""
    scale = 200 / max(mask.shape)
    small = cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) > 128
    room = distance_transform_edt(np.pad(small, 1))[1:-1, 1:-1]
    good = np.argwhere(room > room.max() * 0.93)
    y, x = good.mean(axis=0)
    y, x = good[np.abs(good - (y, x)).sum(axis=1).argmin()]
    return (x + 0.5) / small.shape[1], (y + 0.5) / small.shape[0], float(room[y, x]) / 100


def _around(points: np.ndarray, by: float) -> np.ndarray:
    """The outline of these points, pushed outwards by so many centimetres."""
    hull = cv2.convexHull(points.astype(np.float32))[:, 0]
    middle = hull.mean(axis=0)
    away = hull - middle
    return middle + away * (1 + by / np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 0.3))


def _outline(face: Face, kind: int) -> np.ndarray:
    """What must be seen completely. Everything around it fades."""
    flat = face.straight[:, :2]
    if kind < 2:
        eye = flat[list((RIGHT_EYE, LEFT_EYE)[kind])]
        wide = np.ptp(eye[:, 0])
        middle = np.array([eye[:, 0].mean(), (flat[33 if kind == 0 else 263, 1] + flat[133 if kind == 0 else 362, 1]) / 2])
        turn = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        least = middle + np.stack([np.cos(turn) * wide * 0.5, np.sin(turn) * wide * 0.2], axis=1)  # stays while blinking
        return cv2.convexHull(np.vstack([_around(eye, 0.12), least]).astype(np.float32))[:, 0]
    if kind == 2:
        return cv2.convexHull(flat[list(NOSE)].astype(np.float32))[:, 0]
    return _around(flat[list(LIPS)], 0.12)


def patch_masks(face: Face, softness: float) -> np.ndarray:
    """(size, size, 4): how much of each patch shows, from 0 to 1. Row 0 is the chin's end."""
    result = np.zeros((_MASK, _MASK, 4), np.uint8)
    fades = (0.5 + 1.1 * softness, 0.5 + 1.1 * softness, 0.4 + 0.9 * softness, 0.5 + 1.3 * softness)
    for i, fade in enumerate(fades):
        outline = (_outline(face, i) / REACH * 0.5 + 0.5) * _MASK
        edge = int(fade / (2 * REACH) * _MASK) + 5  # nothing shows further out than this
        left, low = np.clip(np.floor(outline.min(axis=0)).astype(int) - edge, 0, _MASK - 1)
        right, high = np.clip(np.ceil(outline.max(axis=0)).astype(int) + edge, 1, _MASK)
        solid = np.full((high - low, right - left), 255, np.uint8)
        cv2.fillPoly(solid, [np.round((outline - (left, low)) * 16).astype(np.int32)], 0, cv2.LINE_AA, 4)
        away = cv2.distanceTransform(solid, cv2.DIST_L2, 5) * (2 * REACH / _MASK)
        result[low:high, left:right, i] = cv2.GaussianBlur(np.clip(1 - away / fade, 0, 1) * 255, (5, 5), 0).astype(np.uint8)
    return result


def _skin_around(face: Face, small: np.ndarray, kind: int) -> np.ndarray:
    """Skin colour just outside a patch, as a gentle slope: 3x3, for (x, y, 1) on the straightened face."""
    points = _outline(face, kind)
    points = _around(points, 0.55 if kind != 2 else 0.35)
    if kind < 2:  # eyebrows and lashes are not skin: look below the eye and beside it
        points = points[points[:, 1] < np.median(points[:, 1]) + 0.1]
    depth = np.full((len(points), 1), face.straight[(159, 386, 1, 13)[kind], 2] - (2.0 if kind == 2 else 0.4))
    seen = face.to_picture(np.hstack([points, depth])) / 4
    x = np.clip(seen[:, 0].round().astype(int), 0, small.shape[1] - 1)
    y = np.clip(seen[:, 1].round().astype(int), 0, small.shape[0] - 1)
    colours = small[y, x].astype(float) / 255
    usual = np.median(colours, axis=0)
    good = np.abs(colours - usual).sum(axis=1) < 0.45  # leaves out hair, glasses and beards
    result = np.zeros((3, 3))
    result[:, 2] = usual
    if good.sum() >= 6:  # light from one side: brightness may slope across the patch, but the colour stays the same
        at = points[good] / REACH
        level = colours[good].sum(axis=1) / max(usual.sum(), 0.05)
        spread = np.column_stack([at, np.ones(good.sum())])
        slope = np.linalg.solve(spread.T @ spread + np.diag([0.08, 0.08, 0]), spread.T @ level)
        slope[:2] = np.clip(slope[:2], -1.0, 1.0)
        slope[2] = level.mean() - slope[:2] @ at.mean(axis=0)
        result = usual[:, None] * slope
    return result
