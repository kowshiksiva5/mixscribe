"""Who spoke when: one pass of NVIDIA Nemotron-3-Diarization over the whole file, then words get a speaker by time."""
from pathlib import Path

import numpy as np

MODEL = "mlx-community/Nemotron-3-Diarization"
WIDER = 0.1  # seconds added on both sides of a word: word times are not exact
SURE = 0.3  # the loudest voice leads the next by this much: the word is surely theirs


def diarize(wav: Path) -> dict:
    """{'stride': seconds per frame, 'probs': [frames, speakers] activity, 'talk_seconds': {speaker: seconds}}."""
    import mlx.core as mx
    from mlx_audio.vad import load

    from .device import GPU

    model = load(MODEL, strict=True)
    if not GPU:
        model.set_dtype(mx.float32)  # it comes in bfloat16, for which a processor under Linux has no fast code
    probs = np.array(model.generate(str(wav)).speaker_probs, dtype=np.float32)
    del model
    mx.clear_cache()  # 1.4 GB that this process would hold to the end
    stride = len(_duration_probe(wav)) / 16000 / max(len(probs), 1)
    active = probs > 0.5
    keep = [s for s in range(probs.shape[1]) if active[:, s].sum() * stride >= 2.0]  # drop ghosts under 2 s
    return {"stride": stride, "probs": probs[:, keep],
            "talk_seconds": {i: round(float(active[:, s].sum() * stride), 1) for i, s in enumerate(keep)}}


def _duration_probe(wav: Path):
    import soundfile as sf
    return sf.read(str(wav), dtype="float32")[0]


def assign(words: list[dict], diar: dict) -> None:
    """Add 'speaker' (index or None) and 'overlap' (True when a second voice is active) to each timed word, in place.
    Of two voices equally loud the one already talking keeps the word."""
    probs, stride, last, sure = diar["probs"], diar["stride"], None, set()
    for n, w in enumerate(words):
        a = min(max(int((w["start"] - WIDER) / stride), 0), len(probs) - 1)
        b = max(a + 1, min(int(np.ceil((w["end"] + WIDER) / stride)), len(probs)))
        mean = probs[a:b].mean(0) if probs.shape[1] else np.zeros(0)
        if mean.size and mean.max() >= 0.3:
            order = np.argsort(mean)[::-1]
            last = w["speaker"] = last if last is not None and mean[last] == mean.max() else int(order[0])
            second = mean[order[1]] if len(order) > 1 else 0.0
            w["overlap"] = bool(second >= 0.5)
            if mean.max() - second >= SURE:
                sure.add(n)
        else:
            w["speaker"], w["overlap"] = None, False
    _settle(words, sure)


def voice_at(diar: dict, start: float, end: float) -> int | None:
    """Whose voice the speaker model hears most in a stretch, None when it hears nobody."""
    probs, a = diar["probs"], int(start / diar["stride"])
    mean = probs[a:max(a + 1, int(np.ceil(end / diar["stride"])))].mean(0) if probs.shape[1] and a < len(probs) else np.zeros(0)
    return int(mean.argmax()) if mean.size and mean.max() >= 0.3 else None


def _settle(words: list[dict], sure: set[int], reach: float = 2.0, island: int = 2) -> None:
    """Word times are good to a syllable or two, so labels flicker at turn edges. A word that fell in a silent frame
    takes the speaker of the nearest labelled word within `reach` seconds (the earlier one first); one or two words
    labelled differently from the same speaker on both sides are given to that speaker, unless the speaker model was `sure`:
    a short reply ("haan") keeps its name."""
    for order in (words, words[::-1]):
        last = None
        for w in order:
            if w["speaker"] is not None:
                last = w
            elif last is not None and abs(w["start"] - last["start"]) <= reach:
                w["speaker"] = last["speaker"]
    runs = []
    for i, w in enumerate(words):
        if runs and words[runs[-1][0]]["speaker"] == w["speaker"]:
            runs[-1][1] = i + 1
        else:
            runs.append([i, i + 1])
    for (a0, _), (b0, b1), (c0, _) in zip(runs, runs[1:], runs[2:]):
        if b1 - b0 <= island and words[a0]["speaker"] == words[c0]["speaker"] is not None:
            for i in set(range(b0, b1)) - sure:
                words[i]["speaker"] = words[a0]["speaker"]


def turns(words: list[dict], max_gap: float = 1.5) -> list[dict]:
    """Group consecutive words of one speaker into turns: {'speaker', 'start', 'end', 'words'}."""
    out = []
    for w in words:
        if out and out[-1]["speaker"] == w.get("speaker") and w["start"] - out[-1]["end"] <= max_gap:
            out[-1]["words"].append(w)
            out[-1]["end"] = w["end"]
        else:
            out.append({"speaker": w.get("speaker"), "start": w["start"], "end": w["end"], "words": [w]})
    return out
