"""sounds_check.py: sounds.mel (numpy) against the torchaudio function it stands in for, and the sound model on MLX (sounds.likelihoods) against BEATs' own torch
code, on made-up audio (a tone without any noise under it differs by 0.009, where 32-bit rounding is all there is). CPU, a quarter of a minute."""
import subprocess, sys, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
rng = np.random.default_rng(3); t = np.arange(160000) / 16000
SOUND = np.stack([0.3 * np.sin(2 * np.pi * 440 * t) + 1e-3 * rng.normal(size=len(t)), 0.05 * rng.normal(size=len(t)), np.zeros(len(t)), 0.9 * np.sign(np.sin(50 * t))]).astype(np.float32)
if len(sys.argv) > 1:
    import torch, torchaudio.compliance.kaldi as kaldi
    rows = [kaldi.fbank(torch.from_numpy(x)[None] * 2 ** 15, num_mel_bins=128, sample_frequency=16000, frame_length=25, frame_shift=10) for x in SOUND]
    x = (torch.stack(rows) - 15.41663) / (2 * 6.55582); from mixscribe import sounds, weights; sys.path.insert(0, str(sounds.code_dir()))
    from models.beats.BEATs import BEATs, BEATsConfig
    saved = torch.load(sounds.FOLDER / "BEATs_strong_1.pt", map_location="cpu", weights_only=True); model, head = BEATs(BEATsConfig()).eval(), torch.nn.Linear(768, sounds.CLASSES)
    model.load_state_dict({k.removeprefix("model.model."): v for k, v in saved.items() if k.startswith("model.model.")}); head.load_state_dict({k: saved[f"strong_head.{k}"] for k in ("weight", "bias")})
    with torch.no_grad():
        y = torch.nn.functional.adaptive_avg_pool1d(model.extract_features(x.unsqueeze(1), do_preprocess=False)[0].transpose(1, 2), sounds.FRAMES).transpose(1, 2)
        np.savez(sys.argv[1], mel=x.numpy(), likely=torch.sigmoid(head(y)).numpy()); sys.exit()
import bodhan_torch
import mlx.core as mx
from mixscribe import sounds
with tempfile.TemporaryDirectory() as folder:
    out = Path(folder) / "want.npz"; subprocess.run([str(bodhan_torch.python()), __file__, str(out)], check=True); want = dict(np.load(out))
got = sounds.mel(SOUND); assert got.shape == want["mel"].shape == (4, 998, 128); off = np.abs(got - want["mel"]).max(); print(f"the spectrum: off by at most {off:.1e}")
mx.set_default_device(mx.cpu); got = sounds.likelihoods(SOUND.reshape(-1), half=False); want = want["likely"].reshape(-1, sounds.CLASSES); assert got.shape == want.shape
far = np.abs(got - want).max(); print(f"the likelihoods: off by at most {far:.1e}, the largest {want.max():.2f}")
good = off < 1e-3 and far < 2e-3; print("ALL THE SAME" if good else "DIFFERENT"); sys.exit(not good)
