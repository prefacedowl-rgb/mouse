"""Reads a .glb file: a 3D object with its pictures. Everything is checked, because the file can come from anywhere."""

import base64
import json
import struct
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import ConvexHull, QhullError

from mouse.core.errors import MouseError

MODEL_TYPES = (".glb",)
MOST_BYTES = 500_000_000
MOST_CORNERS = 6_000_000
MOST_PIECES = 20_000
LARGEST_PICTURE = 4096
_KINDS = {5120: "i1", 5121: "u1", 5122: "i2", 5123: "u2", 5125: "u4", 5126: "f4"}
_SIZES = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
_PACKED = {"KHR_draco_mesh_compression": "Draco", "EXT_meshopt_compression": "Meshopt", "KHR_texture_basisu": "KTX2"}


@dataclass(frozen=True, eq=False)
class Piece:
    """Some triangles with one material."""

    corners: np.ndarray  # (n, 12) float32: place 3, normal 3, picture 2, colour 4; three rows for each triangle
    picture: np.ndarray | None  # RGBA
    cut_below: float  # what is more see-through than this is left out
    is_lit: bool = True


@dataclass(frozen=True, eq=False)
class Model:
    """The middle is at 0, and the furthest corner is 1 away. x goes right, y up, and z to the viewer."""

    pieces: tuple[Piece, ...]

    @cached_property
    def outline(self) -> np.ndarray:
        """Few points that everything else lies between."""
        points = np.concatenate([piece.corners[:, :3] for piece in self.pieces]).astype(float)
        try:
            points = points[ConvexHull(points).vertices]
        except QhullError:  # quite flat
            pass
        if len(points) > 300:
            directions = np.random.default_rng(0).normal(size=(400, 3))
            points = points[np.unique((points @ directions.T).argmax(axis=0))]
        return points


class _Wrong(ValueError):
    pass


def load_model(path: Path) -> Model:
    try:
        if path.stat().st_size > MOST_BYTES:
            raise MouseError(f"“{path.name}” is too big. Use a model of up to {MOST_BYTES // 1_000_000} MB.")
        return _File(path.read_bytes(), path.name).model()
    except FileNotFoundError:
        raise MouseError(f"“{path.name}” was not found. It may have been moved or deleted.") from None
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, struct.error, RecursionError, OverflowError, MemoryError, cv2.error):
        raise MouseError(f"“{path.name}” could not be opened. It may be damaged, or not a GLB model.") from None


def _turn_of(q) -> np.ndarray:
    x, y, z, w = np.asarray(q, float) / max(1e-9, np.linalg.norm(q))
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])  # fmt: skip


class _File:
    def __init__(self, data: bytes, name: str):
        self._name = name
        if data[:4] != b"glTF" or struct.unpack_from("<I", data, 4)[0] != 2:
            raise _Wrong("not a GLB 2 file")
        spot, chunks = 12, {}
        while spot + 8 <= len(data):
            size, kind = struct.unpack_from("<II", data, spot)
            if spot + 8 + size > len(data):
                raise _Wrong("cut short")
            chunks.setdefault(kind, memoryview(data)[spot + 8 : spot + 8 + size])
            spot += 8 + size + (-size % 4)
        self._json = json.loads(bytes(chunks[0x4E4F534A]))
        self._bin = chunks.get(0x004E4942, memoryview(b""))
        for needed in self._json.get("extensionsRequired", []):
            if needed in _PACKED:
                raise MouseError(f"“{name}” is packed with {_PACKED[needed]}, which Mouse can’t read. Export it again without compression.")
        self._pictures: dict[int, np.ndarray | None] = {}

    def _item(self, kind: str, index) -> dict:
        items = self._json.get(kind, [])
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(items) or not isinstance(items[index], dict):
            raise _Wrong(kind)
        return items[index]

    def _bytes(self, view: dict) -> memoryview:
        buffer = self._item("buffers", view["buffer"])
        uri = buffer.get("uri")
        if uri is None:
            data = self._bin
        elif uri.startswith("data:") and ";base64," in uri[:200]:
            data = memoryview(base64.b64decode(uri.split(",", 1)[1]))
        else:
            raise MouseError(f"“{self._name}” needs other files beside it. Export it as one GLB file with everything inside.")
        begin, size = view.get("byteOffset", 0), view["byteLength"]
        if begin < 0 or size < 0 or begin + size > len(data):
            raise _Wrong("outside the file")
        return data[begin : begin + size]

    def _numbers(self, index: int) -> np.ndarray:
        """One of the file's lists, as whole numbers, or as floats if it is made for that."""
        accessor = self._item("accessors", index)
        kind, wide, count = np.dtype("<" + _KINDS[accessor["componentType"]]), _SIZES[accessor["type"]], accessor["count"]
        if not isinstance(count, int) or not 0 <= count <= MOST_CORNERS:
            raise _Wrong("count")
        if "bufferView" in accessor:
            values = self._strided(accessor["bufferView"], accessor.get("byteOffset", 0), kind, wide, count)
        else:
            values = np.zeros((count, wide), kind)
        if "sparse" in accessor:
            sparse = accessor["sparse"]
            some = sparse["count"]
            if not isinstance(some, int) or not 0 <= some <= count:
                raise _Wrong("sparse")
            where = self._strided(sparse["indices"]["bufferView"], sparse["indices"].get("byteOffset", 0),
                                  np.dtype("<" + _KINDS[sparse["indices"]["componentType"]]), 1, some)[:, 0]  # fmt: skip
            values = values.copy()
            values[where] = self._strided(sparse["values"]["bufferView"], sparse["values"].get("byteOffset", 0), kind, wide, some)
        if accessor.get("normalized") and kind.kind in "iu":
            return np.maximum(values.astype(np.float32) / np.iinfo(kind).max, -1)
        return values

    def _strided(self, view_index: int, offset: int, kind: np.dtype, wide: int, count: int) -> np.ndarray:
        view = self._item("bufferViews", view_index)
        data, step = self._bytes(view), view.get("byteStride") or kind.itemsize * wide
        if offset < 0 or step < kind.itemsize * wide or (count and offset + step * (count - 1) + kind.itemsize * wide > len(data)):
            raise _Wrong("outside its list")
        return np.ndarray((count, wide), kind, data, offset, (step, kind.itemsize)).copy()

    def _picture(self, texture_index: int) -> np.ndarray | None:
        if texture_index in self._pictures:
            return self._pictures[texture_index]
        texture = self._item("textures", texture_index)
        source = texture.get("source", texture.get("extensions", {}).get("EXT_texture_webp", {}).get("source"))
        picture = None
        if source is not None:
            image = self._item("images", source)
            if "bufferView" in image:
                data = bytes(self._bytes(self._item("bufferViews", image["bufferView"])))
            elif image.get("uri", "").startswith("data:"):
                data = base64.b64decode(image["uri"].split(",", 1)[1])
            else:
                raise MouseError(f"“{self._name}” needs other files beside it. Export it as one GLB file with everything inside.")
            picture = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
            if picture is None:
                raise _Wrong("picture")
            if picture.dtype == np.uint16:
                picture = (picture // 257).astype(np.uint8)
            channels = 1 if picture.ndim == 2 else picture.shape[2]
            picture = cv2.cvtColor(picture, {1: cv2.COLOR_GRAY2RGBA, 3: cv2.COLOR_BGR2RGBA, 4: cv2.COLOR_BGRA2RGBA}[channels])
            shrink = LARGEST_PICTURE / max(picture.shape[:2])
            if shrink < 1:
                picture = cv2.resize(picture, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
        self._pictures[texture_index] = picture
        return picture

    # Putting it together

    def model(self) -> Model:
        nodes = self._json.get("nodes", [])
        if len(nodes) > MOST_PIECES:
            raise _Wrong("nodes")
        places: dict[int, np.ndarray] = {}
        scenes = self._json.get("scenes")
        if scenes:
            roots = self._item("scenes", self._json.get("scene", 0)).get("nodes", [])
        else:
            children = {child for node in nodes for child in node.get("children", [])}
            roots = [i for i in range(len(nodes)) if i not in children]
        waiting = [(root, np.eye(4)) for root in roots]
        while waiting:
            index, above = waiting.pop()
            if index in places:  # a node may have one parent only, and never itself
                raise _Wrong("nodes go in a circle")
            node = self._item("nodes", index)
            places[index] = above @ self._place(node)
            waiting += [(child, places[index]) for child in node.get("children", [])]
        pieces, total = [], 0
        for index, place in places.items():
            node = nodes[index]
            if "mesh" not in node:
                continue
            for part in self._item("meshes", node["mesh"])["primitives"]:
                piece = self._piece(part, place, places, node.get("skin"))
                if piece is not None:
                    pieces.append(piece)
                    total += len(piece.corners)
                    if total > MOST_CORNERS:
                        raise MouseError(f"“{self._name}” has too much detail. Use a model with up to {MOST_CORNERS // 3_000_000} million triangles.")
        if not pieces:
            raise MouseError(f"There is no object in “{self._name}”.")
        low = np.min([piece.corners[:, :3].min(axis=0) for piece in pieces], axis=0)
        high = np.max([piece.corners[:, :3].max(axis=0) for piece in pieces], axis=0)
        middle = (low + high) / 2
        far = max(float(np.linalg.norm(piece.corners[:, :3] - middle, axis=1).max()) for piece in pieces)
        if not np.isfinite(far) or far < 1e-9:
            raise _Wrong("size")
        for piece in pieces:
            piece.corners[:, :3] = (piece.corners[:, :3] - middle) / far
        return Model(tuple(pieces))

    @staticmethod
    def _place(node: dict) -> np.ndarray:
        if "matrix" in node:
            return np.asarray(node["matrix"], float).reshape(4, 4).T
        place = np.eye(4)
        place[:3, :3] = _turn_of(node.get("rotation", (0, 0, 0, 1))) * np.asarray(node.get("scale", (1, 1, 1)), float)
        place[:3, 3] = node.get("translation", (0, 0, 0))
        return place

    def _piece(self, part: dict, place: np.ndarray, places: dict[int, np.ndarray], skin: int | None) -> Piece | None:
        if any(name in part.get("extensions", {}) for name in _PACKED):
            raise MouseError(f"“{self._name}” is compressed in a way Mouse can’t read. Export it again without compression.")
        lists, mode = part["attributes"], part.get("mode", 4)
        if mode not in (4, 5, 6) or "POSITION" not in lists:
            return None  # dots and lines
        points = self._numbers(lists["POSITION"]).astype(np.float64)
        order = self._numbers(part["indices"])[:, 0].astype(np.int64) if "indices" in part else np.arange(len(points))
        if mode == 5:  # each new corner makes a triangle with the two before it, turning the other way every time
            i = np.arange(max(0, len(order) - 2))
            order = order[np.stack([i, i + 1 + i % 2, i + 2 - i % 2], axis=1)].ravel()
        elif mode == 6:
            i = np.arange(1, max(1, len(order) - 1))
            order = order[np.stack([np.zeros_like(i), i, i + 1], axis=1)].ravel()
        order = order[: len(order) // 3 * 3]
        if not len(order):
            return None
        if order.max() >= len(points) or len(order) > MOST_CORNERS:
            raise _Wrong("corners")
        moves = np.broadcast_to(place, (len(points), 4, 4))
        if skin is not None and "JOINTS_0" in lists and "WEIGHTS_0" in lists:
            moves = self._skinned(skin, lists, places)
        normals = self._numbers(lists["NORMAL"]).astype(np.float64) if "NORMAL" in lists else None
        points = np.einsum("nij,nj->ni", moves[:, :3, :3], points) + moves[:, :3, 3]
        corners = np.zeros((len(order), 12), np.float32)
        corners[:, :3] = points[order]
        if normals is None:  # flat sides
            three = points[order].reshape(-1, 3, 3)
            normals = np.repeat(np.cross(three[:, 1] - three[:, 0], three[:, 2] - three[:, 0]), 3, axis=0)
        else:
            sides = moves[:, :3, :3]
            # The matrix of cofactors turns normals the right way, also when the object is squashed or mirrored.
            turned = np.stack([np.cross(sides[:, :, 1], sides[:, :, 2]), np.cross(sides[:, :, 2], sides[:, :, 0]), np.cross(sides[:, :, 0], sides[:, :, 1])], axis=2)
            normals = np.einsum("nij,nj->ni", turned, normals)[order]
        corners[:, 3:6] = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        material = self._item("materials", part["material"]) if "material" in part else {}
        look = material.get("pbrMetallicRoughness", {})
        colour = np.asarray(look.get("baseColorFactor", (1, 1, 1, 1)), np.float32)
        if colour.shape != (4,):
            raise _Wrong("colour")
        colours = np.tile(colour, (len(order), 1))
        if "COLOR_0" in lists:
            own = self._numbers(lists["COLOR_0"]).astype(np.float32)[order]
            colours[:, : own.shape[1]] *= own
        corners[:, 8:12] = np.clip(colours, 0, 1) ** (1 / 2.2, 1 / 2.2, 1 / 2.2, 1)  # as pictures store it
        picture, chosen = None, look.get("baseColorTexture")
        if chosen is not None:
            picture = self._picture(chosen["index"])
            moved = chosen.get("extensions", {}).get("KHR_texture_transform", {})
            spots = lists.get(f"TEXCOORD_{moved.get('texCoord', chosen.get('texCoord', 0))}")
            if spots is None:
                picture = None
            else:
                spots = self._numbers(spots).astype(np.float64)[order]
                angle = float(moved.get("rotation", 0))
                turn = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
                corners[:, 6:8] = (spots * moved.get("scale", (1, 1))) @ turn.T + moved.get("offset", (0, 0))
        if not np.isfinite(corners).all():
            raise _Wrong("numbers")
        mode = material.get("alphaMode", "OPAQUE")
        cut = {"MASK": float(material.get("alphaCutoff", 0.5)), "BLEND": 0.3}.get(mode, 0.0)
        return Piece(corners, picture, cut, "KHR_materials_unlit" not in material.get("extensions", {}))

    def _skinned(self, index: int, lists: dict, places: dict[int, np.ndarray]) -> np.ndarray:
        """Models that can be animated keep their shape in their bones. This is how they stand at the start."""
        skin = self._item("skins", index)
        joints = skin["joints"]
        bones = np.array([places.get(joint, np.eye(4)) for joint in joints])
        if "inverseBindMatrices" in skin:
            bones = bones @ self._numbers(skin["inverseBindMatrices"]).astype(float).reshape(-1, 4, 4).transpose(0, 2, 1)[: len(joints)]
        which, share = self._numbers(lists["JOINTS_0"]).astype(int), self._numbers(lists["WEIGHTS_0"]).astype(float)
        if which.max(initial=0) >= len(bones):
            raise _Wrong("joints")
        share = share / np.maximum(share.sum(axis=1, keepdims=True), 1e-9)
        return np.einsum("nk,nkij->nij", share, bones[which])
