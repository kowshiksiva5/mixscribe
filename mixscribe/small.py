"""Small copies of the published models. Large matrices are kept in 8 bits a number and unpacked to half precision when a model loads:
a quarter of the space, the same speed, and what is trained on top still fits. `mixscribe setup` makes them and lets go of the published files."""
import json
import os
import shutil
from pathlib import Path

from . import weights

HOME = Path(os.environ.get("MIXSCRIBE_MODELS", Path.home() / ".cache/mixscribe/models"))
BITS, GROUP = 8, 64  # numbers side by side that share their scale
LARGE = 1 << 16  # numbers in a matrix that is worth packing
WEIGHTS = "model.safetensors"
KEPT = (".json", ".md", ".model", ".pt", ".py", ".safetensors")  # the files that come along
PACKED = "packed"  # the entry of a file's header that says which are, and their shapes


def copy_of(repo: str) -> Path:
    return HOME / repo.replace("/", "--")


def folder(repo: str, revision: str | None = None, **part) -> Path:
    """Where a model's files are: the small copy, or as published."""
    from huggingface_hub import snapshot_download
    here = copy_of(repo)
    return here if here.exists() else Path(snapshot_download(repo, revision=revision, **part))


def there(repo: str) -> bool:
    """Whether a model that is used as published is on this computer."""
    from huggingface_hub import try_to_load_from_cache
    return isinstance(try_to_load_from_cache(repo, "config.json"), str)


def file(folder: Path, published: str) -> Path:
    """The weights in a folder(): packed, or under the name they are published with."""
    return folder / WEIGHTS if (folder / WEIGHTS).exists() else folder / published


def read(path: Path) -> dict:
    """name -> array of a file of weights, packed or as published. Each is read and unpacked when it is used."""
    import mlx.core as mx
    if path.suffix != ".safetensors":
        return weights.flat(weights.read(path))
    held, header = mx.load(str(path), return_metadata=True)
    if PACKED in header:
        how = json.loads(header[PACKED])
        for name, shape in how["shapes"].items():
            held[name] = mx.dequantize(held[name], held.pop(f"{name}:scale"), held.pop(f"{name}:least"), how["group"], how["bits"]).reshape(shape)
    return held


def write(held: dict, path: Path, bits: int = BITS) -> None:
    """name -> array as a packed file; with 16 `bits` only in half precision."""
    import mlx.core as mx
    out, shapes = {}, {}
    for name, value in held.items():
        value = mx.array(value)
        if not mx.issubdtype(value.dtype, mx.floating):
            continue
        rows = value.reshape(value.shape[0], -1) if value.ndim > 1 else value
        if bits < 16 and value.ndim > 1 and value.size >= LARGE and rows.shape[1] % GROUP == 0:
            shapes[name] = value.shape
            for part, packed in zip(("", ":scale", ":least"), mx.quantize(rows.astype(mx.float32), GROUP, bits)):
                out[name + part] = packed.astype(mx.float16) if part else packed
        else:
            out[name] = value if "batch_norm" in name else value.astype(mx.float16)
        mx.eval([out[key] for key in (name, f"{name}:scale", f"{name}:least") if key in out])
    mx.save_safetensors(str(path), out, {PACKED: json.dumps({"bits": bits, "group": GROUP, "shapes": shapes})})


def make(repo: str, published: Path, bits: int = BITS) -> Path:
    """The small copy of a model: its `published` weights packed, the small files beside them as they are."""
    here = copy_of(repo)
    part = here.with_name(here.name + ".part")  # a stopped run must not leave a folder that looks finished
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    for beside in published.parent.iterdir():
        if beside.is_file() and beside.stat().st_size < 1 << 20 and beside.suffix in KEPT:
            shutil.copy(beside, part)
    write(read(published), part / WEIGHTS, bits)
    shutil.rmtree(here, ignore_errors=True)
    return part.rename(here)


def fetch(repo: str, revision: str | None, published: str, bits: int = BITS, **part) -> None:
    """The small copy of a model, once. What Hugging Face's cache holds already is used and stays, other programs may need it; what has to be
    fetched goes again as soon as the copy is made."""
    from huggingface_hub import snapshot_download
    if copy_of(repo).exists():
        return
    passing = copy_of(f"{repo}.fetched")  # a stopped download goes on from here the next time
    try:
        folder = snapshot_download(repo, revision=revision, local_files_only=True, **part)
    except FileNotFoundError:
        folder = snapshot_download(repo, revision=revision, local_dir=passing, **part)
    make(repo, Path(folder) / published, bits)
    shutil.rmtree(passing, ignore_errors=True)
