"""Bodhan as it was released, on torch (its own code, pinned): the training scripts (not in the public copy) need it, and bodhan_mlx_check.py holds the app's
MLX reader against it. `from bodhan_torch import bodhan` gives mixscribe.bodhan with these in the reader's place: a script in train/
that says `from mixscribe import bodhan` and loads a model was written before 28 Dec 2026 and needs that line instead. Runs in the
environment python() makes: under transformers 5.x its generation returns garbage (checked 20 Dec 2026, CPU and MPS)."""
import gc
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mixscribe import bodhan

ENV = Path.home() / ".cache/mixscribe-ext/bodhan-venv"
ENV_PACKAGES = ["torch==2.11.0", "torchaudio==2.11.1", "transformers==4.57.6", "sentencepiece", "soundfile", "numpy"]


def python() -> Path:
    """The interpreter of an environment with torchaudio, for the models' released code, made on first use (about 1 GB of packages). The app itself has not needed it since 28 Dec 2026."""
    exe, ready = ENV / "bin" / "python", ENV / "ready"
    if ready.exists():
        return exe
    print("first run: making a Python environment for the released code (torch 2.11) ...", flush=True)
    shutil.rmtree(ENV, ignore_errors=True)  # a half-made one from a stopped run
    uv = shutil.which("uv")
    steps = ([[uv, "venv", str(ENV), "--python", "3.12", "-q"], [uv, "pip", "install", "--python", str(exe), "-q", *ENV_PACKAGES]] if uv
             else [[sys.executable, "-m", "venv", str(ENV)], [str(exe), "-m", "pip", "install", "-q", *ENV_PACKAGES]])
    for step in steps:
        done = subprocess.run(step, capture_output=True, text=True)
        if done.returncode:
            shutil.rmtree(ENV, ignore_errors=True)
            raise RuntimeError(f"could not make its environment: {done.stderr.strip()[-300:]}")
    ready.touch()
    return exe


def load(flex: bool):
    """Core or Flex on the GPU, run by Core's code."""
    import torch
    from huggingface_hub import snapshot_download
    code = snapshot_download(bodhan.BODHAN, revision=bodhan.BODHAN_REVISION, ignore_patterns=["nemo/*"])  # a second copy of the weights, 4.9 GB
    if code not in sys.path:
        sys.path.insert(0, code)
    from indic_transcribe import IndicTranscribe
    path = snapshot_download(bodhan.FLEX, revision=bodhan.FLEX_REVISION, allow_patterns=bodhan.FLEX_FILES) if flex else code
    gpu = torch.backends.mps.is_available()
    return IndicTranscribe.from_pretrained(path, device="mps" if gpu else "cpu", dtype=torch.float16 if gpu else None)


def tune(model, path: Path) -> None:
    """Add trained low-rank weights ('<layer>.down' and '<layer>.up', at the file's own 'strength') to the model's own.
    A file that is damaged, or made 'for' something else, raises before anything is changed."""
    import torch
    parts = torch.load(path, map_location="cpu", weights_only=True)
    if (made_for := parts.get("for", path.stem)) != path.stem:
        raise ValueError(f"it was made for {made_for}")
    strength = float(parts.get("strength", bodhan.TUNED_WEIGHT))
    layers = {key.removesuffix(".down"): model.get_submodule(key.removesuffix(".down")).weight for key in parts if key.endswith(".down")}
    if not layers or any((parts[f"{name}.up"].shape[0], parts[f"{name}.down"].shape[1]) != tuple(weight.shape) for name, weight in layers.items()):
        raise ValueError("its layers are not the model's")
    with torch.no_grad():
        for name, weight in layers.items():
            weight.copy_((weight.float().cpu() + strength * parts[f"{name}.up"].float() @ parts[f"{name}.down"].float()).to(weight))


def unload() -> None:
    """Hand back the GPU memory of a model nothing refers to any more, so the next one does not load on top of it."""
    import torch
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def encoded(asr, clips: list):
    """The encoder's view of several clips at once. A clip under a second is centred in one, as the model's own code does."""
    import numpy as np
    import torch
    from mixscribe.audio import SR
    short = [max(0, SR - len(clip)) for clip in clips]
    clips = [np.pad(clip, (gap // 2, gap - gap // 2)) for clip, gap in zip(clips, short)]
    lengths = torch.tensor([len(clip) for clip in clips])
    batch = torch.zeros(len(clips), int(lengths.max()))
    for row, clip in zip(batch, clips):
        row[:len(clip)] = torch.from_numpy(clip)
    with torch.inference_mode():
        features, frames = asr.fe(batch.to(asr.device), lengths.to(asr.device))
        mask = (torch.arange(features.size(2), device=asr.device)[None, :] < frames[:, None]).long()
        return asr.model.model.encoder(features, attention_mask=mask), mask


def heard(asr, clips: list, codes: list[str]) -> list[tuple[str, float]]:
    """asr.identify(clip, allowed_langs=codes)[0] for several clips at once."""
    import torch
    from indic_transcribe import lid_from_encoder_states
    states, _ = encoded(asr, clips)
    with torch.inference_mode():
        return [ranked[0] for ranked in lid_from_encoder_states(asr.model, states.last_hidden_state, states.lengths, tokenizer=asr.tokenizer, allowed_langs=codes)]


def unstuck(repeats: int):
    """A rule for the writing: what was written `repeats` times in a row (a piece of up to 8 tokens) cannot come once more.
    The trained Hindi reader writes a hesitation as dots and, in one clip of nine, then wrote dots until its token limit:
    all that was said after them was lost (28 calls, 27 Dec 2026)."""
    def rule(ids, scores):
        for row, seen in enumerate(ids[:, -8 * repeats:].tolist()):
            for size in range(1, len(seen) // repeats + 1):
                if seen[-size * repeats:] == seen[-size:] * repeats:
                    scores[row, seen[-size]] = float("-inf")
        return scores
    return rule


def written(asr, clips: list, language: str, repeats: int = 0, beams: int = 1) -> list[str]:
    """asr.transcribe(clip, lang=language, mode="mixed") for several clips at once; `repeats`: see unstuck, 0 = as released;
    `beams`: how many possible texts are followed side by side."""
    import torch
    from indic_transcribe import MODES
    states, mask = encoded(asr, clips)
    itn, romanized = MODES["mixed"]
    prompt = asr.tokenizer.encode_prompt(language, itn=itn, romanized=romanized)
    with torch.inference_mode():
        rows = asr.model.generate(encoder_outputs=states, attention_mask=mask, max_new_tokens=512, num_beams=beams,
                                  decoder_input_ids=torch.tensor([prompt] * len(clips), device=asr.device),
                                  logits_processor=[unstuck(repeats)] if repeats else None)
    return [asr.tokenizer.decode(asr.tokenizer.strip_prompt_and_trim(row, prompt)) for row in rows.tolist()]


for made in (load, tune, unload, encoded, heard, unstuck, written):
    setattr(bodhan, made.__name__, made)
