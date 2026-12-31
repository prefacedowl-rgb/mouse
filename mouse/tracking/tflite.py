"""Reads Google's face models (.tflite) and rewrites them as ONNX, which Mouse's own engine runs.

Google's MediaPipe package would run them too, but it reports its use to Google and can't be told not to.
Only what these two models need is supported; anything else stops with an error instead of a wrong answer.
"""

import struct

import numpy as np

_TYPES = {0: np.float32, 1: np.float16, 2: np.int32}


class _Table:
    """One table of a FlatBuffers file. Fields are read by their number in TensorFlow Lite's schema."""

    def __init__(self, data: bytes, place: int):
        self.data, self.place = data, place
        self.fields = place - struct.unpack_from("<i", data, place)[0]
        self.size = struct.unpack_from("<H", data, self.fields)[0]

    def _at(self, field: int) -> int:
        spot = 4 + 2 * field
        offset = struct.unpack_from("<H", self.data, self.fields + spot)[0] if spot < self.size else 0
        return self.place + offset if offset else 0

    def number(self, field: int, kind: str = "<i", default=0):
        spot = self._at(field)
        return struct.unpack_from(kind, self.data, spot)[0] if spot else default

    def _follow(self, spot: int) -> int:
        return spot + struct.unpack_from("<I", self.data, spot)[0]

    def table(self, field: int) -> "_Table":
        return _Table(self.data, self._follow(self._at(field)))

    def items(self, field: int) -> tuple[int, int]:
        spot = self._at(field)
        if not spot:
            return 0, 0
        spot = self._follow(spot)
        return struct.unpack_from("<I", self.data, spot)[0], spot + 4

    def tables(self, field: int) -> list["_Table"]:
        count, spot = self.items(field)
        return [_Table(self.data, self._follow(spot + 4 * i)) for i in range(count)]

    def integers(self, field: int) -> list[int]:
        count, spot = self.items(field)
        return list(struct.unpack_from(f"<{count}i", self.data, spot))

    def raw(self, field: int) -> bytes:
        count, spot = self.items(field)
        return self.data[spot : spot + count]


# --- Just enough of the Protocol Buffers format to write an ONNX file ---


def _whole(value: int) -> bytes:
    value &= (1 << 64) - 1
    out = bytearray()
    while value > 127:
        out.append(value & 127 | 128)
        value >>= 7
    out.append(value)
    return bytes(out)


def _int(field: int, value: int) -> bytes:
    return _whole(field << 3) + _whole(value)


def _bytes(field: int, value: bytes | str) -> bytes:
    value = value.encode() if isinstance(value, str) else value
    return _whole(field << 3 | 2) + _whole(len(value)) + value


def _attribute(name: str, value) -> bytes:
    if isinstance(value, str):
        return _bytes(1, name) + _bytes(4, value) + _int(20, 3)
    if isinstance(value, int):
        return _bytes(1, name) + _int(3, value) + _int(20, 2)
    return _bytes(1, name) + b"".join(_int(8, v) for v in value) + _int(20, 7)


def _tensor(name: str, values: np.ndarray) -> bytes:
    kind = {"f": 1, "i": 7}[values.dtype.kind]
    values = values.astype(np.float32 if kind == 1 else np.int64)
    return b"".join(_int(1, n) for n in values.shape) + _int(2, kind) + _bytes(8, name) + _bytes(9, values.tobytes())


def _value(name: str, shape: list[int]) -> bytes:
    dims = b"".join(_bytes(1, _int(1, n)) for n in shape)
    return _bytes(1, name) + _bytes(2, _bytes(1, _int(1, 1) + _bytes(2, dims)))


class _Writer:
    """Pictures are kept as (1, channels, height, width) inside, which ONNX expects."""

    def __init__(self, data: bytes):
        model = _Table(data, struct.unpack_from("<I", data, 0)[0])
        graph = model.tables(2)[0]
        self.codes = [max(code.number(0, "<b"), code.number(3)) for code in model.tables(1)]
        self.tensors, self.buffers = graph.tables(0), model.tables(4)
        self.steps, self.inputs, self.outputs = graph.tables(3), graph.integers(1), graph.integers(2)
        self.nodes: list[bytes] = []
        self.constants: list[bytes] = []
        self.known: dict[int, np.ndarray] = {}
        self.names: dict[int, str] = {}
        self.count = 0

    def shape(self, index: int) -> list[int]:
        return self.tensors[index].integers(0)

    def constant(self, index: int) -> np.ndarray | None:
        if index not in self.known:
            tensor = self.tensors[index]
            raw = self.buffers[tensor.number(2, "<I")].raw(0)
            if not raw:
                return None
            self.known[index] = np.frombuffer(raw, _TYPES[tensor.number(1, "<b")]).reshape(self.shape(index))
        return self.known[index]

    def new(self) -> str:
        self.count += 1
        return f"t{self.count}"

    def add(self, kind: str, inputs: list[str], **attributes) -> str:
        out = self.new()
        node = b"".join(_bytes(1, name) for name in inputs) + _bytes(2, out) + _bytes(4, kind)
        self.nodes.append(node + b"".join(_bytes(5, _attribute(k, v)) for k, v in attributes.items()))
        return out

    def store(self, values: np.ndarray) -> str:
        name = self.new()
        self.constants.append(_tensor(name, values))
        return name

    def activated(self, name: str, kind: int) -> str:
        if kind == 0:
            return name
        if kind == 1:
            return self.add("Relu", [name])
        if kind == 3:
            return self.add("Clip", [name, self.store(np.float32(0)), self.store(np.float32(6))])
        raise ValueError(f"unknown activation {kind}")

    def step(self, step: _Table) -> None:
        code = self.codes[step.number(0, "<I")]
        inputs, (output,) = step.integers(1), step.integers(2)
        first = self.names.get(inputs[0], "")
        option = (lambda field, kind="<i", default=0: step.table(4).number(field, kind, default)) if step._at(4) else None
        if code == 6:  # numbers stored in half precision
            self.known[output] = self.constant(inputs[0]).astype(np.float32)
            return
        if code in (3, 4):  # convolutions
            weights, bias = self.constant(inputs[1]), self.constant(inputs[2])
            each = code == 4
            weights = weights.transpose(3, 0, 1, 2) if each else weights.transpose(0, 3, 1, 2)
            groups = weights.shape[0] if each else 1
            wide, high = option(1, default=1), option(2, default=1)
            if (each and option(3, default=1) != 1) or option(5 if each else 4, default=1) != 1:
                raise ValueError("unsupported convolution")
            made = self.add("Conv", [first, self.store(weights), self.store(bias)], strides=[high, wide], group=groups,
                            kernel_shape=list(weights.shape[2:]), auto_pad="VALID" if option(0, "<b") else "SAME_UPPER")  # fmt: skip
            made = self.activated(made, option(4 if each else 3, "<b"))
        elif code == 0:
            made = self.activated(self.add("Add", [first, self.names[inputs[1]]]), option(0, "<b") if option else 0)
        elif code == 17:
            made = self.add("MaxPool", [first], kernel_shape=[option(4), option(3)], strides=[option(2), option(1)],
                            auto_pad="VALID" if option(0, "<b") else "SAME_UPPER")  # fmt: skip
        elif code == 34:
            around = self.constant(inputs[1])[[0, 3, 1, 2]]
            made = self.add("Pad", [first, self.store(around.T.ravel())])
        elif code == 54:
            slope = self.constant(inputs[1])
            made = self.add("PRelu", [first, self.store(slope.reshape(slope.shape[-1], 1, 1))])
        elif code == 19:
            made = self.add("Relu", [first])
        elif code == 14:
            made = self.add("Sigmoid", [first])
        elif code == 22:
            if len(self.shape(inputs[0])) == 4:
                first = self.add("Transpose", [first], perm=[0, 2, 3, 1])
            made = self.add("Reshape", [first, self.store(np.array(self.shape(output)))])
            if len(self.shape(output)) == 4:
                made = self.add("Transpose", [made], perm=[0, 3, 1, 2])
        elif code == 2:
            axis = option(0)
            if len(self.shape(output)) == 4:
                axis = [0, 2, 3, 1][axis]
            made = self.add("Concat", [self.names[i] for i in inputs], axis=axis)
        else:
            raise ValueError(f"unknown step {code}")
        self.names[output] = made

    def onnx(self) -> bytes:
        (start,) = self.inputs
        self.names[start] = self.add("Transpose", ["picture"], perm=[0, 3, 1, 2])
        for step in self.steps:
            self.step(step)
        outputs = b""
        for number, index in enumerate(self.outputs):
            shape, name = self.shape(index), self.names[index]
            if len(shape) == 4:
                name = self.add("Transpose", [name], perm=[0, 2, 3, 1])
            self.nodes.append(_bytes(1, name) + _bytes(2, f"out{number}") + _bytes(4, "Identity"))
            outputs += _bytes(12, _value(f"out{number}", shape))
        graph = b"".join(_bytes(1, node) for node in self.nodes) + _bytes(2, "face")
        graph += b"".join(_bytes(5, tensor) for tensor in self.constants)
        graph += _bytes(11, _value("picture", self.shape(start))) + outputs
        return _int(1, 8) + _bytes(7, graph) + _bytes(8, _bytes(1, "") + _int(2, 17))


def to_onnx(tflite: bytes) -> bytes:
    """The same model, for ONNX Runtime. Input "picture" is (1, height, width, 3); outputs are out0, out1 and so on."""
    return _Writer(tflite).onnx()
