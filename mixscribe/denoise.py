"""Speech enhancement for noisy rooms: MossFormer2 SE 48K (Alibaba ClearerVoice, Apache-2.0) in the MLX port by starkdmi.
It runs in a process of its own (python -m mixscribe.denoise <in.wav> <out.wav>), so its ~3 GB leave with it."""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from . import small, system
from .audio import SR, decode, load

CODE_REPO = "https://github.com/starkdmi/mossformer_se_mlx"
CODE_REVISION = "20146bfd9397d55ad5ab9847ad158730093d97cf"  # its Python code runs: pinned to the revision read on 19 Dec 2026
CODE_DIR = Path.home() / ".cache" / "mixscribe-ext" / "mossformer_se_mlx"
WEIGHTS = "starkdmi/MossFormer2_SE_48K_MLX"
WEIGHTS_REVISION = "ccd0ded00e26f38e9f5b0ba21608aa6a0bcd6434"
PUBLISHED = "model_fp32.safetensors"
# The original under the enhanced copy masks the enhancer's artifacts. Noisy tuning file, SraVaani and the third decode
# on the copy (19 Dec): WER 26.9 / Hindi 16.8 / Telugu 42.3 with 0.3 of the original, Hindi 16.3 / Telugu 44.2 with none,
# 28.4 / 18.9 / 43.1 with no copy at all. Decodes 1 and 2 stay on the plain audio: decode 2 on the copy lost (29.7).
MIX_BACK = 0.3


def code_dir(repo: str = CODE_REPO, revision: str = CODE_REVISION, folder: Path = CODE_DIR) -> Path:
    """The Python code of one of these ports at its pinned revision, cloned on first use."""
    if not (folder / ".git").exists():
        system.may_fetch(f"the code of {repo}")
        folder.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", repo, str(folder)], check=True)
    head = subprocess.run(["git", "-C", str(folder), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != revision:
        subprocess.run(["git", "-C", str(folder), "fetch", "-q"], check=True)
        subprocess.run(["git", "-C", str(folder), "checkout", "-q", revision], check=True)
    return folder / "python"


def weights_file(repo_id: str, filename: str) -> str:
    """Stands in for the port's own download: the small copy, or the published file where there is none."""
    return str(small.file(small.folder(repo_id, WEIGHTS_REVISION, allow_patterns=[filename, "*.json"]), filename))


def enhance(src: Path, dst: Path) -> None:
    """Enhanced `src` (16 kHz) plus MIX_BACK of the original, at 16 kHz, on the same timeline."""
    import mlx.core as mx

    from . import device  # noqa: F401  under Linux it brings the fast matrix product
    sys.path.insert(0, str(code_dir()))
    import generate  # the port's own loader and long-audio chunking
    generate.hf_hub_download = weights_file
    if not mx.metal.is_available():  # two steps are written for Apple's graphics chip only; these are the same in plain MLX
        import convmodule
        from flash_attention_kernels import FlashAttentionImplementations as attention
        convmodule.depthwise_conv1d = mx.conv1d
        attention.simple_kernel = attention.standard
    model = generate.load_model("fp32")
    enhanced = np.asarray(generate.enhance_audio(model, str(src), generate.MODEL_CONFIG), dtype=np.float32).reshape(-1)
    with tempfile.TemporaryDirectory() as tmp:
        wide = Path(tmp) / "enhanced.wav"
        sf.write(str(wide), enhanced, generate.MODEL_CONFIG.sampling_rate)
        clean = decode(wide)
    plain = load(src)
    n = min(len(plain), len(clean))
    part = dst.with_name(dst.stem + ".part.wav")  # a stopped run must not leave a half file that looks finished
    sf.write(str(part), np.clip(clean[:n] + MIX_BACK * plain[:n], -1.0, 1.0), SR, subtype="PCM_16")
    part.replace(dst)


def denoised(raw: Path, out: Path) -> Path:
    """The enhanced copy of `raw` at `out`, made once from a process of its own."""
    if not out.exists():
        done = subprocess.run([sys.executable, "-m", "mixscribe.denoise", str(raw), str(out)], capture_output=True, text=True)
        if done.returncode or not out.exists():
            raise RuntimeError(f"denoise stopped (exit {done.returncode}): {done.stderr.strip()[-600:]}")
    return out


if __name__ == "__main__":
    from .child import stop_with_parent
    stop_with_parent()
    enhance(Path(sys.argv[1]), Path(sys.argv[2]))
