"""Does this computer do the work? The matrix product at a usable speed, and one real model (who speaks when, 0.2 GB, fetched) on half a
minute of noise. The other models need their makers' terms accepted, so GitHub's machines cannot run a whole transcription.
uv run --no-sync python eval-scripts/any_computer.py"""
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "0"
import mlx.core as mx
import numpy as np
import soundfile as sf

from mixscribe import device, processor, ready, speakers

print("computes on", ready.computes_on(), "-", os.cpu_count(), "cores")
a = mx.random.normal((2048, 2048))
mx.eval(a)
start = time.time()
mx.eval(a @ a)
took = time.time() - start
print(f"matrix product: {took:.2f} s")
assert took < 2, "with the plain BLAS of MLX's Linux package this takes 7 s"
if sys.platform == "linux" and not device.GPU:
    assert processor.openblas(), "MLX's products could not be pointed at OpenBLAS"
with tempfile.TemporaryDirectory() as folder:
    wav = Path(folder) / "noise.wav"
    sf.write(wav, np.random.default_rng(0).normal(0, 0.05, 30 * 16000).astype(np.float32), 16000)
    start = time.time()
    found = speakers.diarize(wav)
print(f"who speaks when: {len(found['probs'])} moments in {time.time() - start:.1f} s with the model's download; graphics card: {device.GPU}")
