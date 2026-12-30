"""MLX at a usable speed on a processor outside macOS, where it lacks two things. Its package for Linux brings the plain reference
BLAS: a matrix product takes 60 times as long as with OpenBLAS, which scipy brings along. And exp and its kin go one number at a
time: numpy and scipy are four to six times faster. A minute of talk took over an hour on four cores without this."""
import concurrent.futures
import ctypes
import math
import mmap
import os
import struct
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from scipy import special

RELOCATIONS, NAMES = 4, 11  # kinds of sections in an ELF file
ADDRESS = {6, 7, 1025, 1026}  # kinds of relocations that hold a function's address, on x86-64 and on ARM
PIECE = 1 << 16  # numbers one thread works on at a time: they stay in its cache
POOL = concurrent.futures.ThreadPoolExecutor(len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count())
WAS = {name: getattr(mx, name) for name in ("softmax", "sigmoid", "erf")} | {"attention": mx.fast.scaled_dot_product_attention}


def _in_pieces(work, x: mx.array) -> mx.array:
    x = np.array(mx.array(x).astype(mx.float32))
    flat, out = x.reshape(-1), np.empty(x.size, np.float32)

    def piece(start: int) -> None:
        out[start:start + PIECE] = work(flat[start:start + PIECE])
    list(POOL.map(piece, range(0, x.size, PIECE)))
    return mx.array(out.reshape(x.shape))


def _one_over(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        return 1 / (1 + np.exp(-x))


def sigmoid(x: mx.array, **_) -> mx.array:
    return _in_pieces(_one_over, x)


def erf(x: mx.array, **_) -> mx.array:
    return _in_pieces(special.erf, x)


def softmax(x: mx.array, axis: int | None = None, **more) -> mx.array:
    if axis not in (-1, x.ndim - 1) or x.ndim < 2 or not x.size:
        return WAS["softmax"](x, axis, **more)
    out = np.array(x.astype(mx.float32), order="C")

    def rows(part: np.ndarray) -> None:
        with np.errstate(over="ignore", invalid="ignore"):
            part -= part.max(-1, keepdims=True)
            part /= np.exp(part, out=part).sum(-1, keepdims=True)
    flat = out.reshape(-1, out.shape[-1])
    step = max(1, PIECE // out.shape[-1])
    list(POOL.map(rows, (flat[at:at + step] for at in range(0, len(flat), step))))
    return mx.array(out)


def attention(q: mx.array, k: mx.array, v: mx.array, *, scale: float, mask=None, **more) -> mx.array:
    if q.shape[1] != k.shape[1]:
        return WAS["attention"](q, k, v, scale=scale, mask=mask, **more)
    near = (q * scale) @ k.swapaxes(-1, -2)
    if isinstance(mask, str) and mask == "causal":
        mask = mx.arange(k.shape[2] - q.shape[2], k.shape[2])[:, None] >= mx.arange(k.shape[2])
    if isinstance(mask, mx.array):
        near = mx.where(mask, near, mx.finfo(mx.float32).min) if mask.dtype == mx.bool_ else near + mask
    return softmax(near, -1) @ v


def calls(library: bytes) -> dict[str, list[int]]:
    """{'cblas_sgemm': [where its address stands, counted from the start of the loaded library]}."""
    start, = struct.unpack_from("<Q", library, 0x28)
    size, count = struct.unpack_from("<HH", library, 0x3A)
    sections = [struct.unpack_from("<IIQQQQIIQQ", library, start + n * size) for n in range(count)]
    found = {}
    for _, kind, _, _, at, length, names, *_ in sections:
        if kind != RELOCATIONS or sections[names][1] != NAMES:
            continue
        symbols, strings = sections[names][4], sections[sections[names][6]][4]
        for place, what in (struct.unpack_from("<QQ", library, at + n) for n in range(0, length, 24)):
            text = strings + struct.unpack_from("<I", library, symbols + 24 * (what >> 32))[0]
            if what & 0xFFFFFFFF in ADDRESS and library.startswith(b"cblas_", text):
                found.setdefault(library[text:library.index(0, text)].decode(), []).append(place)
    return found


def openblas() -> bool:
    """Whether MLX's matrix products now run on OpenBLAS. MLX finds the functions it calls in a table of addresses, and this writes
    OpenBLAS' into it (its pages stay writable). Where anything is not as expected, or a place does not hold the address of a program,
    the table stays as it is: slow, and right."""
    import scipy
    try:
        library = Path(mx.__file__).parent / "lib" / "libmlx.so"
        fast = ctypes.CDLL(str(next(Path(scipy.__file__).parent.with_name("scipy.libs").glob("libscipy_openblas-*.so"))))
        parts = [(*(int(end, 16) for end in line.split()[0].split("-")), line) for line in Path("/proc/self/maps").read_text().splitlines()]
        base = min(start for start, _, line in parts if line.endswith(str(library.resolve())))
        places = {base + at: ctypes.cast(getattr(fast, f"scipy_{name}"), ctypes.c_void_p).value
                  for name, spots in calls(library.read_bytes()).items() if hasattr(fast, f"scipy_{name}") for at in spots}
        inside = lambda address, right: any(start <= address < end and line.split()[1].startswith(right) for start, end, line in parts)
        before = {place: ctypes.c_void_p.from_address(place).value for place in places if inside(place, "r")}
        if len(before) < len(places) or not all(address and inside(address, "r-x") for address in before.values()):
            return False
        change = ctypes.CDLL(None, use_errno=True).mprotect
        change.argtypes = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
        if not places or any(change(place & -mmap.PAGESIZE, mmap.PAGESIZE, mmap.PROT_READ | mmap.PROT_WRITE) for place in places):
            return False
    except (OSError, StopIteration, ValueError, IndexError, struct.error):
        return False

    def put(addresses: dict[int, int]) -> None:
        for place, address in addresses.items():
            ctypes.c_void_p.from_address(place).value = address
    put(places)
    a, b = np.random.default_rng(0).normal(size=(2, 3, 65, 65)).astype(np.float32)
    if np.abs(np.array(mx.matmul(mx.array(a), mx.array(b), stream=mx.cpu)) - a @ b).max() < 1e-3:
        return True
    put(before)
    return False


def quicken() -> None:
    mx.disable_compile()  # outside macOS it needs a C++ compiler on the machine; and it must stay off: it cannot see through the functions below
    mx.softmax, mx.sigmoid, mx.erf, mx.fast.scaled_dot_product_attention = softmax, sigmoid, erf, attention
    if sys.platform == "linux":
        openblas()
