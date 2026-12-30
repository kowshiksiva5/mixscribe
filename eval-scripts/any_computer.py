"""Does this computer do the work? The matrix product at a usable speed, and the models that are free to fetch on half a minute of noise: who
speaks when, noisy rooms and sounds (0.8 GB), the last two through the small copies that setup makes. The readers need their makers' terms
accepted, so GitHub's machines cannot run a whole transcription.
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

from mixscribe import audio, denoise, device, processor, ready, small, sounds, speakers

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
    print(f"who speaks when: {len(found['probs'])} moments in {time.time() - start:.1f} s with the model's download; graphics card: {device.GPU}", flush=True)
    _, repo, revision, published, part, bits = ready.NOISE
    small.fetch(repo, revision, published, bits, **part)
    assert (small.copy_of(denoise.WEIGHTS) / small.WEIGHTS).exists()
    sounds.fetch()
    start = time.time()
    short = Path(folder) / "short.wav"  # a processor of two cores takes five times as long as the sound
    sf.write(short, audio.load(wav)[:8 * 16000], 16000)
    clean = audio.load(denoise.denoised(short, Path(folder) / "clean.wav"))
    assert len(clean) == 8 * 16000 and np.isfinite(clean).all() and clean.std() < 0.05, "the noise is still there"
    print(f"noisy rooms: noise of 0.05 down to {clean.std():.4f} in {time.time() - start:.1f} s", flush=True)
    start = time.time()
    likely = sounds.likelihoods(audio.load(wav)[:10 * 16000])
    assert likely.shape[1] == sounds.CLASSES and np.isfinite(likely).all()
    print(f"sounds: {len(likely)} moments of {likely.shape[1]} kinds in {time.time() - start:.1f} s; small copies {sum(f.stat().st_size for f in small.HOME.rglob('*')) / 1e6:.0f} MB")
