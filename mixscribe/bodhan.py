"""Bodhan Indic-Transcribe, two models of one design (bodhan-ai/indic-transcribe-core and -flex, Indic Open Model
License: free to run locally, credit Bodhan). Core writes Hindi, English in Indic script; Flex writes Telugu, English
in Latin letters. No word times. They run in a process and Python environment of their own: under transformers 5.x
their generation returns garbage (checked 20 Dec 2026, CPU and MPS)."""
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

BODHAN = "bodhan-ai/indic-transcribe-core"
BODHAN_REVISION = "e083ab7dfeeddcb5c0b4a2d7df53f53e7b0f1537"  # its own Python code runs: pinned to the revision read on 20 Dec 2026
# Scripts it writes: on DiarBench tuning alone it beat mixscribe c64af0e on Hindi (strict CER -4.6, 95% interval
# -7.7 to -2.0) and matched it on Telugu (roman CER -1.3, -3.9 to +1.4) (screening log T2-10)
BODHAN_WRITES = ("te", "hi")
FLEX = "bodhan-ai/indic-transcribe-flex"
FLEX_REVISION = "ecba9bac9013c0340fe814b336897ee51ed80be9"
# Weights, tokenizer and features only: Core's pinned code runs both models. The two repositories ship the same model,
# tokenizer and feature code (compared file by file, 22 Dec 2026); this also skips Flex's second 4.9 GB copy (NeMo).
FLEX_FILES = ["*.json", "*.model", "*.safetensors"]
# Languages whose windows Flex decodes in Core's place. On DiarBench tuning Flex alone beat Core on Telugu (strict CER
# 35.96 vs 44.47, WER 50.43 vs 60.24) and lost on Hindi (42.92 vs 34.96: it loops on short answers and skips one
# speaker's turns) (screening log T2-15).
FLEX_DECODES = ("te",)
BODHAN_WINDOW = 30.0  # it trains on clips of up to 30 s; its own long-form helper cuts at pauses into <= 30 s pieces
SURE = 0.98  # Core's certainty of a language from which it overrules SraVaani; 0.95 to 0.995 gave about the same on the tuning recordings
BATCH = 8  # windows decoded side by side
ENV = Path.home() / ".cache/mixscribe-ext/bodhan-venv"
# Our own training on top of Bodhan (eval-scripts/train): te.pt for Flex's Telugu, hi.pt for Core's Hindi.
# Without the file the model reads as released. hi-spelling.pt is not a better reader: Core reads the Hindi once more with it, and only
# its spelling of English words is used (pipeline.spelled).
TUNED = Path(os.environ.get("MIXSCRIBE_TUNED", Path.home() / ".cache/mixscribe/tuned"))
TUNED_WEIGHT = 2.0  # how strongly a trained file counts when it does not say so itself: alpha 32 over rank 16, the first round
# A window that loops to the 512-token limit grew Bodhan to 25 GB (hindi_051 at 26:13, 21 Dec 2026): the GPU allocator
# kept every freed buffer. Freeing its cache above 0.15 of the recommended GPU memory (about 8 GB on a 64 GB Mac) held
# that window at 12.9 GB with the same text.
MPS_LOW_WATERMARK = "0.15"
ENV_PACKAGES = ["torch==2.11.0", "torchaudio==2.11.1", "transformers==4.57.6", "sentencepiece", "soundfile", "numpy"]


def python() -> Path:
    """The interpreter of Bodhan's own environment, made on first use (about 1 GB of packages)."""
    exe, ready = ENV / "bin" / "python", ENV / "ready"
    if ready.exists():
        return exe
    print("first run with Bodhan: making its own Python environment (torch 2.11, transformers 4.57) ...", flush=True)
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


def words(wav: Path, codes: list[str], out: Path, runs: list[tuple[float, str]] = (), apart: Path | None = None) -> dict:
    """Bodhan's two readings of `wav` (transcribe), written to `out` too. `codes`: the Indic languages that may be spoken ('te', 'hi');
    `runs`: where the talk changes from one to the other, when known (audio.language_cuts); `apart`: the voices of the
    overlaps, in a file of their own (voices.split)."""
    part = out.with_suffix(".part.json")
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parent.parent), "PYTORCH_MPS_LOW_WATERMARK_RATIO": MPS_LOW_WATERMARK}
    done = subprocess.run([str(python()), "-m", "mixscribe.bodhan", str(wav), json.dumps(codes), str(part), json.dumps(runs), str(apart or "")],
                          capture_output=True, text=True, env=env)
    if done.returncode:
        raise RuntimeError(f"it stopped (exit {done.returncode}): {done.stderr.strip()[-400:]}")
    part.replace(out)
    return json.loads(out.read_text())


def spread(text: str, a: int, b: int) -> list[dict]:
    """The words of one window (first sample, one past the last) spread evenly over it: fallback times, which retime
    replaces with times from the decodes."""
    from .audio import SR
    said, span = text.split(), (b - a) / SR
    return [{"text": w, "start": round(a / SR + i * span / max(len(said), 1), 2),
             "end": round(a / SR + (i + 1) * span / max(len(said), 1), 2), "fallback_time": True} for i, w in enumerate(said)]


def load(flex: bool):
    """Core or Flex on the GPU, run by Core's code."""
    import torch
    from huggingface_hub import snapshot_download
    code = snapshot_download(BODHAN, revision=BODHAN_REVISION, ignore_patterns=["nemo/*"])  # a second copy of the weights, 4.9 GB
    if code not in sys.path:
        sys.path.insert(0, code)
    from indic_transcribe import IndicTranscribe
    path = snapshot_download(FLEX, revision=FLEX_REVISION, allow_patterns=FLEX_FILES) if flex else code
    gpu = torch.backends.mps.is_available()
    return IndicTranscribe.from_pretrained(path, device="mps" if gpu else "cpu", dtype=torch.float16 if gpu else None)


def trained_files(codes: list[str]) -> dict[str, str]:
    """Our trained files that are in place for these languages, each with the start of its SHA-256."""
    names = [f"{code}.pt" for code in codes] + (["hi-spelling.pt"] if "hi" in codes and not (TUNED / "hi.pt").exists() else [])  # a trained reader spells for itself
    return {name: hashlib.sha256((TUNED / name).read_bytes()).hexdigest()[:12] for name in names if (TUNED / name).exists()}


def tune(model, path: Path) -> None:
    """Add trained low-rank weights ('<layer>.down' and '<layer>.up', at the file's own 'strength') to the model's own.
    A file that is damaged, or made 'for' something else, raises before anything is changed."""
    import torch
    parts = torch.load(path, map_location="cpu", weights_only=True)
    if (made_for := parts.get("for", path.stem)) != path.stem:
        raise ValueError(f"it was made for {made_for}")
    strength = float(parts.get("strength", TUNED_WEIGHT))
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


def batches(windows: list[tuple]) -> list[list[tuple]]:
    """Windows (first sample, one past the last, ...) in groups of BATCH, like lengths together: what a short one is
    padded with costs time and touches its last frames."""
    order = sorted(windows, key=lambda w: w[1] - w[0])
    return [order[i:i + BATCH] for i in range(0, len(order), BATCH)]


def encoded(asr, clips: list):
    """The encoder's view of several clips at once. A clip under a second is centred in one, as the model's own code does."""
    import numpy as np
    import torch
    from .audio import SR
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


def written(asr, clips: list, language: str) -> list[str]:
    """asr.transcribe(clip, lang=language, mode="mixed") for several clips at once."""
    import torch
    from indic_transcribe import MODES
    states, mask = encoded(asr, clips)
    itn, romanized = MODES["mixed"]
    prompt = asr.tokenizer.encode_prompt(language, itn=itn, romanized=romanized)
    with torch.inference_mode():
        rows = asr.model.generate(encoder_outputs=states, attention_mask=mask, max_new_tokens=512,
                                  decoder_input_ids=torch.tensor([prompt] * len(clips), device=asr.device))
    return [asr.tokenizer.decode(asr.tokenizer.strip_prompt_and_trim(row, prompt)) for row in rows.tolist()]


def agreed_runs(core, audio, codes: list[str], runs: list[tuple[float, str]], window: float) -> list[tuple[float, str]]:
    """`runs` after Core has listened to every stretch: where it is SURE of the other language it is right far more often
    than SraVaani, which writes hard Telugu talk as something like Marathi; where it is not, SraVaani is. Neighbours that
    now have one language are one run."""
    from .audio import SR, language_cuts
    agreed, windows = [], language_cuts(audio, runs, window, window / 2)
    named = {w[:2]: found for group in batches(windows) for w, found in zip(group, heard(core, [audio[a:b] for a, b, _ in group], codes))}
    for a, b, told in windows:
        language, certainty = named[a, b]
        language = language if certainty >= SURE or told is None else told
        if not agreed or agreed[-1][1] != language:
            agreed.append((a / SR, language))
    return agreed


def transcribe(audio, codes: list[str], runs: list[tuple[float, str]] = (), window: float = BODHAN_WINDOW, apart: list = ()) -> dict:
    """Bodhan over 16 kHz audio in windows cut at pauses, each window read by both models: 'words' by the better one for
    its language (Flex for FLEX_DECODES, Core otherwise), 'second' by the other, which votes, spells and fills holes. One language given is used as is; with several, Core names each window's
    language among them, and with `runs` (where the talk changes language) no window holds two and each word says its
    'language'. One model is on the GPU at a time. Mode 'mixed' writes numbers as digits; Flex also writes
    English in Latin letters, and its words say so ('own_latin'). `apart`: more clips, each read once, by the better model
    for its language: 'apart' has their texts. 'spelling': the Hindi windows once more, where hi-spelling.pt is there.
    'trained': our trained files in place; 'failed': those that could not be used, the released model read in their stead."""
    from .audio import language_cuts
    asr = load(False)
    runs = agreed_runs(asr, audio, codes, runs, window) if len(codes) > 1 and len(runs) > 1 else []
    windows = language_cuts(audio, runs, window, window / 2)
    open_ones = [w for w in windows if len(codes) > 1 and w[2] is None]
    guessed = {w[:2]: found[0] for group in batches(open_ones) for w, found in zip(group, heard(asr, [audio[a:b] for a, b, _ in group], codes))}
    named = [(a, b, codes[0] if len(codes) == 1 else told or guessed[a, b]) for a, b, told in windows]
    clips = [(0, len(clip), n) for n, clip in enumerate(apart)]
    spoken = {n: codes[0] for *_, n in clips} if len(codes) == 1 else {
        n: found[0] for group in batches(clips) for (*_, n), found in zip(group, heard(asr, [apart[n] for *_, n in group], codes))}
    said, trained, failed = {}, trained_files(codes), {}

    def tuned(name: str) -> bool:
        if name not in trained:
            return False
        try:
            tune(asr.model, TUNED / name)
            return True
        except Exception as why:  # whatever is wrong with the file, the released model can still read
            failed[name] = f"{type(why).__name__}: {why}"[:200]
            return False

    for flex in (False, True):
        if flex:
            asr = None
            unload()
        asr = asr or load(flex)
        for language in sorted(codes, key=lambda code: (code in FLEX_DECODES) == flex):  # the model's own language last: its training is for that one only
            if (language in FLEX_DECODES) == flex:
                tuned(f"{language}.pt")
            for group in batches([w for w in named if w[2] == language]):
                said |= dict(zip(((flex, *w[:2]) for w in group), written(asr, [audio[a:b] for a, b, _ in group], language)))
            for group in batches([c for c in clips if spoken[c[2]] == language and (language in FLEX_DECODES) == flex]):
                said |= dict(zip((n for *_, n in group), written(asr, [apart[n] for *_, n in group], language)))
        hindi = [w for w in named if w[2] == "hi"]
        if not flex and hindi and tuned("hi-spelling.pt"):  # after everything Core reads as released
            for group in batches(hindi):
                said |= dict(zip((("spelling", *w[:2]) for w in group), written(asr, [audio[a:b] for a, b, _ in group], "hi")))
    asr = None
    unload()

    def reading(main: bool) -> list[dict]:
        return [{**w, **({"own_latin": True} if flex else {}), **({"language": language} if len(runs) > 1 else {})}
                for a, b, language in named for flex in ((language in FLEX_DECODES) == main,) for w in spread(said[flex, a, b], a, b)]
    spelling = [w for a, b, _ in named for w in spread(said.get(("spelling", a, b), ""), a, b)]
    return {"words": reading(True), "second": reading(False), "apart": [said[n] for *_, n in clips], "spelling": spelling, "trained": trained, "failed": failed}


if __name__ == "__main__":  # python -m mixscribe.bodhan <wav> <["te", "hi"]> <out.json> <[[second, language], ...]> <voices.wav or "">, in Bodhan's environment
    from .audio import SR, decode
    from .child import stop_with_parent
    stop_with_parent()
    voices = []
    if sys.argv[5]:
        both = decode(Path(sys.argv[5]))
        voices = [both[int(row["at"] * SR):int(row["to"] * SR)] for row in json.loads(Path(sys.argv[5]).with_suffix(".json").read_text())]
    Path(sys.argv[3]).write_text(json.dumps(transcribe(decode(Path(sys.argv[1])), json.loads(sys.argv[2]), json.loads(sys.argv[4]), apart=voices), ensure_ascii=False))
