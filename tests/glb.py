"""Makes small .glb files for tests: a mug with a handle, drawn from numbers here, so it belongs to nobody else."""

import json
import struct
from pathlib import Path

import cv2
import numpy as np


def ring(radius_height: list[tuple[float, float]], sides: int = 96) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A shape turned on a wheel: places, picture places and triangles."""
    turn = np.linspace(0, 2 * np.pi, sides + 1)
    rows = np.array(radius_height)
    points = np.stack([rows[:, :1] * np.sin(turn), np.repeat(rows[:, 1:], sides + 1, 1), rows[:, :1] * np.cos(turn)], axis=2).reshape(-1, 3)
    u = np.tile(turn / (2 * np.pi), len(rows))
    v = np.repeat(np.linspace(1, 0, len(rows)), sides + 1)
    i = (np.arange(len(rows) - 1)[:, None] * (sides + 1) + np.arange(sides)).ravel()
    below, above = i, i + sides + 1
    return points, np.column_stack([u, v]), np.stack([below, below + 1, above, below + 1, above + 1, above], axis=1).reshape(-1, 3)


def tube(centre: np.ndarray, radius: float, sides: int = 24) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ahead = np.gradient(centre, axis=0)
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    across = np.array([0, 0, 1.0])
    up = np.cross(ahead, across)
    turn = np.linspace(0, 2 * np.pi, sides + 1)
    points = centre[:, None] + radius * (np.cos(turn)[None, :, None] * across + np.sin(turn)[None, :, None] * up[:, None])
    i = (np.arange(len(centre) - 1)[:, None] * (sides + 1) + np.arange(sides)).ravel()
    faces = np.stack([i, i + sides + 1, i + 1, i + 1, i + sides + 1, i + sides + 2], axis=1)
    return points.reshape(-1, 3), np.zeros((len(centre) * (sides + 1), 2)), faces


def normals_of(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    three = points[faces]
    each = np.cross(three[:, 1] - three[:, 0], three[:, 2] - three[:, 0])
    total = np.zeros_like(points)
    for corner in range(3):
        np.add.at(total, faces[:, corner], each)
    return total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-12)


def mug_picture(size: int = 1024) -> np.ndarray:
    grain = np.random.default_rng(4).normal(0, 1, (size, size, 1))
    grain = cv2.GaussianBlur(grain, (0, 0), 1.2)[..., None] * 9
    picture = np.full((size, size, 3), (214, 132, 74), float) + grain
    picture[int(size * 0.86) : int(size * 0.9)] = (240, 226, 200)
    return np.clip(picture, 0, 255).astype(np.uint8)


def write_glb(target: Path, meshes: list[dict], nodes: list[dict] | None = None, **more) -> Path:
    """`meshes` have points, faces, and maybe uvs, normals, picture (RGB) and colour."""
    data, views, accessors, images, materials, made = b"", [], [], [], [], []

    def keep(raw: bytes) -> int:
        nonlocal data
        views.append({"buffer": 0, "byteOffset": len(data), "byteLength": len(raw)})
        data += raw + b"\0" * (-len(raw) % 4)
        return len(views) - 1

    def numbers(values: np.ndarray, kind: str, code: int) -> int:
        wide = {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4"}[1 if values.ndim == 1 else values.shape[1]]
        accessors.append({"bufferView": keep(values.astype(kind).tobytes()), "componentType": code, "count": len(values), "type": wide})
        return len(accessors) - 1

    for mesh in meshes:
        lists = {"POSITION": numbers(mesh["points"], "<f4", 5126)}
        if "normals" in mesh:
            lists["NORMAL"] = numbers(mesh["normals"], "<f4", 5126)
        look = {"baseColorFactor": [*mesh.get("colour", (1, 1, 1)), 1]}
        if "picture" in mesh:
            lists["TEXCOORD_0"] = numbers(mesh["uvs"], "<f4", 5126)
            images.append({"mimeType": "image/png", "bufferView": keep(cv2.imencode(".png", mesh["picture"][..., ::-1])[1].tobytes())})
            look["baseColorTexture"] = {"index": len(images) - 1}
        materials.append({"pbrMetallicRoughness": look, **mesh.get("material", {})})
        made.append({"primitives": [{"attributes": lists, "indices": numbers(mesh["faces"].ravel(), "<u4", 5125), "material": len(materials) - 1}]})
    nodes = nodes or [{"mesh": i} for i in range(len(made))]
    under = {child for node in nodes for child in node.get("children", [])}
    text = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [i for i in range(len(nodes)) if i not in under]}], "nodes": nodes, "meshes": made,
            "materials": materials, "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(data)}],
            "images": images, "textures": [{"source": i} for i in range(len(images))], **more}  # fmt: skip
    text = json.dumps(text).encode()
    text += b" " * (-len(text) % 4)
    body = struct.pack("<II", len(text), 0x4E4F534A) + text + struct.pack("<II", len(data), 0x004E4942) + data
    target.write_bytes(b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body)
    return target


def make_mug(target: Path) -> Path:
    outside = [(0.0, -1.0), (0.86, -1.0), (0.93, -0.96), (0.95, -0.9), *((0.95, y) for y in np.linspace(-0.85, 0.95, 24)), (0.94, 1.0), (0.9, 1.02),
               (0.86, 0.98), *((0.85, y) for y in np.linspace(0.9, -0.85, 12)), (0.0, -0.87)]  # fmt: skip
    points, uvs, faces = ring(outside)
    turn = np.linspace(-np.pi * 0.5, np.pi * 0.5, 40)
    handle = np.column_stack([0.88 + 0.58 * np.cos(turn), 0.05 + 0.6 * np.sin(turn), np.zeros(40)])
    tube_points, tube_uvs, tube_faces = tube(handle, 0.11)
    return write_glb(target, [
        {"points": points, "uvs": uvs, "faces": faces, "normals": normals_of(points, faces), "picture": mug_picture()},
        {"points": tube_points, "uvs": tube_uvs, "faces": tube_faces, "normals": normals_of(tube_points, tube_faces), "colour": (0.67, 0.23, 0.07)},
    ])  # fmt: skip
