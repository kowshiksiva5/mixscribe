"""PyTorch's files read without PyTorch, which takes seconds to start and half a gigabyte. Nothing in a file can run: only
the names below mean anything."""
import collections
import pickle
import zipfile
from pathlib import Path

import numpy as np

KINDS = {"FloatStorage": np.float32, "HalfStorage": np.float16, "DoubleStorage": np.float64, "LongStorage": np.int64, "IntStorage": np.int32, "BoolStorage": np.bool_}


class Part:
    """A module of a TorchScript file: only what it holds."""

    def __init__(self, *_):
        pass

    def __setstate__(self, held):
        self.__dict__.update(held if isinstance(held, dict) else {})


def _array(storage: np.ndarray, start: int, shape: tuple, strides: tuple, *_) -> np.ndarray:
    return np.lib.stride_tricks.as_strided(storage[start:], shape, [step * storage.itemsize for step in strides])


class _Reader(pickle.Unpickler):
    def __init__(self, file: zipfile.ZipFile, folder: str):
        super().__init__(file.open(f"{folder}/data.pkl"))
        self.file, self.folder = file, folder

    def find_class(self, module: str, name: str):
        if module == "torch" and name in KINDS:
            return KINDS[name]
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
            return _array
        if module == "torch._utils" and name == "_rebuild_parameter":
            return lambda data, *_: data
        if module == "torch.jit._pickle":
            return lambda data, *_: data
        if module.startswith("__torch__"):
            return Part
        raise pickle.UnpicklingError(f"{module}.{name} has no place in a file of weights")

    def persistent_load(self, told: tuple) -> np.ndarray:
        _, kind, name, _, count = told
        return np.frombuffer(self.file.read(f"{self.folder}/data/{name}"), kind)[:count]


def read(path: Path):
    """What torch.save or torch.jit.save put into the file, its tensors as numpy arrays."""
    with zipfile.ZipFile(path) as file:
        folder = next(name for name in file.namelist() if name.endswith("/data.pkl")).split("/")[0]
        return _Reader(file, folder).load()


def flat(held, name: str = "") -> dict[str, np.ndarray]:
    """{'encoder.layers.0.weight': array} of nested dicts and modules."""
    if isinstance(held, np.ndarray):
        return {name: held}
    inside = held if isinstance(held, dict) else vars(held) if isinstance(held, Part) else {}
    return {key: value for part, more in inside.items() for key, value in flat(more, f"{name}.{part}" if name else str(part)).items()}
