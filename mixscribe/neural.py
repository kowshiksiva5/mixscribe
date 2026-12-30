"""Networks on a Mac's Neural Engine, which nothing else here uses, while the graphics chip is at work. ONNX Runtime takes them there; the files
it wants are written here, straight from the published weights. The engine is made for sizes that never change, for channels before places
(1, channels, rows, columns) and for convolutions, and it counts in half precision only."""
import importlib.metadata
import importlib.util
import json
import os
import platform
import shutil
import struct
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

from . import system

HOME = Path(os.environ.get("MIXSCRIBE_NEURAL", Path.home() / ".cache/mixscribe/neural"))
THERE = system.MAC and platform.machine() == "arm64" and importlib.util.find_spec("onnxruntime") is not None and os.environ.get("MIXSCRIBE_DEVICE") != "cpu"
HALF = np.float16
KINDS = {np.dtype("float32"): 1, np.dtype("int64"): 7, np.dtype("float16"): 10}  # as ONNX numbers them
PREPARED = "*/*/model/compiled_model.mlmodelc/weights/weight.bin"  # what ONNX Runtime keeps in the folder it is given
FAILURES = 3
SMALL = 1024  # bytes: longer constants lie in a file next to the graph


def _number(n: int) -> bytes:
    n, out = n & (1 << 64) - 1, b""
    while n > 127:
        out, n = out + bytes([n & 127 | 128]), n >> 7
    return out + bytes([n])


def _field(place: int, value) -> bytes:
    """One field of a protobuf message, the form of an ONNX file."""
    value = value.encode() if isinstance(value, str) else value
    return _number(place << 3 | 2) + _number(len(value)) + value if isinstance(value, bytes) else _number(place << 3) + _number(value)


def _setting(name: str, value) -> bytes:
    if isinstance(value, float):
        return _field(1, name) + _number(2 << 3 | 5) + struct.pack("<f", value) + _field(20, 1)
    if isinstance(value, int):
        return _field(1, name) + _field(3, value) + _field(20, 2)
    return _field(1, name) + b"".join(_field(8, one) for one in value) + _field(20, 7)


class Graph:
    """An ONNX network as it is written down: g.Conv(x, weight, ...) adds a step and gives the name of what comes out."""

    def __init__(self):
        self.steps, self.constants, self.ends, self.weights, self.count = [], [], {11: [], 12: []}, [], 0

    def constant(self, value, kind=HALF) -> str:
        value, name = np.ascontiguousarray(value, kind), f"c{len(self.constants)}"
        held = b"".join(_field(1, size) for size in np.shape(value)) + _field(2, KINDS[value.dtype]) + _field(8, name)
        if value.nbytes <= SMALL:
            held += _field(9, value.tobytes())
        else:
            where = {"location": "weights", "offset": str(sum(map(len, self.weights))), "length": str(value.nbytes)}
            held += b"".join(_field(13, _field(1, key) + _field(2, text)) for key, text in where.items()) + _field(14, 1)
            self.weights.append(value.tobytes())
        self.constants.append(held)
        return name

    def whole(self, *numbers: int) -> str:
        return self.constant(numbers, np.int64)

    def end(self, place: int, name: str, shape: tuple[int, ...]) -> str:
        """What goes in (`place` 11) or comes out (12)."""
        sizes = b"".join(_field(1, _field(1, size)) for size in shape)
        self.ends[place].append(_field(1, name) + _field(2, _field(1, _field(1, KINDS[np.dtype(HALF)]) + _field(2, sizes))))
        return name

    def __getattr__(self, kind: str):
        if kind.startswith("_"):
            raise AttributeError(kind)

        def step(*into: str, outs: int = 1, to: str = "", **settings):
            names = [to] if to else [f"t{self.count + n}" for n in range(outs)]
            self.count += outs
            self.steps.append(b"".join(_field(1, name) for name in into) + b"".join(_field(2, name) for name in names) + _field(3, f"s{len(self.steps)}") + _field(4, kind)
                              + b"".join(_field(5, _setting(name, value)) for name, value in settings.items()))
            return names[0] if outs == 1 else names
        return step

    def conv(self, x: str, weight: np.ndarray, bias: np.ndarray | None = None, stride: int = 1, pads: tuple[int, int] = (0, 0), group: int = 1) -> str:
        """Along the columns. `weight`: (out, in / group) or (out, in / group, columns)."""
        weight = weight.reshape(*weight.shape[:2], 1, -1)
        return self.Conv(x, self.constant(weight), *([] if bias is None else [self.constant(bias)]), kernel_shape=[1, weight.shape[3]], strides=[1, stride], pads=[0, pads[0], 0, pads[1]], group=group)

    def norm(self, x: str, weight: np.ndarray, bias: np.ndarray, scale: float = 1 / 16) -> str:
        """Layer norm over the channels. `scale` keeps the squares within half precision: small for large numbers, 1 or more for small ones."""
        x = self.Mul(x, self.constant(scale))
        x = self.Sub(x, self.ReduceMean(x, self.whole(1), keepdims=1))
        size = self.Sqrt(self.Add(self.ReduceMean(self.Mul(x, x), self.whole(1), keepdims=1), self.constant(max(1e-5 * scale ** 2, 1e-6))))
        return self.Add(self.Mul(self.Div(x, size), self.constant(weight.reshape(1, -1, 1, 1))), self.constant(bias.reshape(1, -1, 1, 1)))

    def save(self, folder: Path) -> None:
        parts = {1: self.steps, 2: ["mixscribe"], 5: self.constants, **self.ends}
        graph = b"".join(_field(place, one) for place, some in parts.items() for one in some)
        (folder / "weights").write_bytes(b"".join(self.weights))
        (folder / "graph.onnx").write_bytes(_field(1, 9) + _field(7, graph) + _field(8, _field(1, "") + _field(2, 20)))


def _here(name: str) -> list[str]:
    """What a preparation holds for: ONNX Runtime finds its own by the path, and the weights beside it are empty by then (slim)."""
    return [importlib.metadata.version("onnxruntime"), platform.mac_ver()[0], platform.machine(), str(HOME / name)]


def _known(name: str) -> dict:
    """{'here', 'works': what the proof said, 'failed': how often it could not run}, or nothing for another macOS, Mac or folder."""
    try:
        known = json.loads((HOME / name / "known.json").read_text())
        return known if known["here"] == _here(name) else {}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def _note(name: str, known: dict) -> None:
    (HOME / name).mkdir(parents=True, exist_ok=True)
    (HOME / name / "known.json").write_text(json.dumps(known | {"here": _here(name)}))


def proven(name: str) -> bool:
    """The network `name` is prepared on this Mac, and gives there what the graphics chip gives."""
    known = _known(name) if THERE else {}
    return known.get("works", False) and known.get("failed", 0) < FAILURES and (HOME / name / "weights").exists() and any((HOME / name).glob(PREPARED))


def failed(name: str) -> None:
    """It stopped. After a few times it is left alone until the next macOS: every try costs half a minute."""
    known = _known(name)
    try:
        _note(name, known | {"failed": known.get("failed", 0) + 1})
    except (OSError, ImportError):
        pass  # no place to note it: it will be tried again


def network(name: str, write: Callable[[Graph], None], proof: Callable[[Callable], bool]):
    """The network `name` (its version in the name), ready to run: {input: array} -> what comes out. None where this Mac has no such engine,
    or one that computes differently: then the graphics chip does the work. The first time, and after every new macOS, it is written by `write`,
    prepared for this Mac and held against the graphics chip by `proof`, about 20 seconds; from then on it is there in half a second."""
    known = _known(name) if THERE else {"works": False}
    if known.get("works") is False or known.get("failed", 0) >= FAILURES:
        return None
    import onnxruntime
    folder = HOME / name

    def load():
        quiet = onnxruntime.SessionOptions()
        quiet.log_severity_level = 3
        engine = ("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndNeuralEngine", "RequireStaticInputShapes": "1", "ModelCacheDirectory": str(folder)})
        session = onnxruntime.InferenceSession(folder / "graph.onnx", quiet, providers=[engine, "CPUExecutionProvider"])
        return lambda **into: session.run(None, into)[0]

    try:
        if proven(name):
            return load()
        shutil.rmtree(folder, ignore_errors=True)
        _note(name, {"failed": known.get("failed", 0) + 1})  # until the opposite is shown: a crash of the engine would end this process without a word
        graph = Graph()
        write(graph)
        graph.save(folder)
        run = load()
        works = bool(proof(run)) and any(folder.glob(PREPARED))
        if works:
            slim(folder)
        else:
            shutil.rmtree(folder)
        _note(name, {"works": works})
        return run if works else None
    except Exception as why:  # whatever it is, there is another way
        print(f"the Neural Engine is left out of {name}: {why}", file=sys.stderr)
        if proven(name):
            failed(name)
        else:  # a half-made one takes up to 1.7 GB
            for made in folder.glob("*"):
                if made.name != "known.json":
                    shutil.rmtree(made, ignore_errors=True) if made.is_dir() else made.unlink(missing_ok=True)
        return None


def slim(folder: Path) -> None:
    """Three copies of the weights are too many: the prepared one stays. The first is only asked for its size from now on, the second not at all."""
    empty = folder / "empty"
    with empty.open("wb") as file:
        file.truncate((folder / "weights").stat().st_size)
    empty.replace(folder / "weights")
    for copy in folder.glob("*/*/model/Data/*/weights/weight.bin"):
        copy.unlink()
