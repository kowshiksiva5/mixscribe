"""Two people talking at the same time, taken apart. Every engine writes one voice at a time and drops the other, and
half of such words were written by nobody. A splitter (MossFormer2 SS 16K, Alibaba ClearerVoice, Apache-2.0, in the MLX
port by starkdmi) makes two clean voices of each overlap, SraVaani and Bodhan read both, and what the two agree on is
the text there. The splitter runs in a process of its own: python -m mixscribe.voices <in.wav> <speakers.npz> <out.wav>."""
import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import soundfile as sf
from rapidfuzz import fuzz

from .audio import SR, load
from .text import norm, script_of, skeleton

CODE_REPO = "https://github.com/starkdmi/mossformer_ss_mlx"
CODE_REVISION = "5ec3faf867c2de1f11b64c20265569aec4f0a3a3"  # its Python code runs: pinned to the revision read on 25 Dec 2026
CODE_DIR = Path.home() / ".cache" / "mixscribe-ext" / "mossformer_ss_mlx"
WEIGHTS = "starkdmi/MossFormer2_SS_2SPK_16K_MLX"
WEIGHTS_REVISION = "3d404393efb7e60ccefa8822db0a943e5830b55d"
SHAPE = {"encoder_embedding_dim": 512, "mossformer_sequence_dim": 512, "num_mossformer_layer": 24, "encoder_kernel_size": 16,
         "num_spks": 2, "skip_mask_multiplication": False}
SHORTEST = 0.4  # seconds of double talk worth taking apart
JOIN, LONGEST = 1.0, 12.0  # overlaps closer than JOIN are one stretch, up to LONGEST seconds: with PAD one window of SraVaani's
PAD = 1.5  # seconds around a stretch: the splitter and the readers need to hear how the voices go on
GAP = 1.0  # silence between two voices in the file the engines read
CLEAR = 0.1  # how much better one pairing of voices and speakers must fit than the next: 0 to 0.2 gave about the same on the tuning recordings
SEAM = 0.5  # seconds around the border of an overlap in which the same word is one word timed twice
ALIKE = 60  # rapidfuzz ratio from which two readings of a word are the same word


def overlaps(probs: np.ndarray, stride: float) -> list[tuple[float, float]]:
    """Stretches in which the speaker model hears two or more people at once."""
    two = np.r_[0, ((probs > 0.5).sum(1) >= 2).astype(int), 0]
    edges, out = np.flatnonzero(np.diff(two)) * stride, []
    for a, b in zip(edges[::2], edges[1::2]):
        if out and a - out[-1][1] < JOIN and b - out[-1][0] < LONGEST:
            out[-1][1], out[-1][2] = b, out[-1][2] + b - a
        else:
            out.append([a, b, b - a])
    return [(float(x), float(min(x + LONGEST, b))) for a, b, both in out if both >= SHORTEST for x in np.arange(a, b, LONGEST)]


def _splitter():
    """The model as a function: samples -> two arrays of samples. Two parts of the port are replaced, with the same sound
    to 100 dB: it built all 24 layers in memory before computing any, and its last step, a transposed convolution, took
    3 GB for 6 seconds. Now 1.6 GB instead of 8."""
    from huggingface_hub import hf_hub_download
    from .denoise import code_dir
    weights = hf_hub_download(WEIGHTS, "model_fp32.safetensors", revision=WEIGHTS_REVISION)  # first: offline and not here yet, it stops before any git clone
    sys.path.insert(0, str(code_dir(CODE_REPO, CODE_REVISION, CODE_DIR)))
    import mlx.core as mx
    from decoder import Decoder_MLX
    from mlx.utils import tree_unflatten
    from mossformer2_ss_16k import MossFormer2_SS_16K_MLX
    from mossformerblock_gfsmn import MossformerBlock_GFSMN_MLX

    def layer_by_layer(self, x, mask=None):
        for attention, memory in zip(self.layers, self.fsmn):
            x = memory(attention(x, mask=mask))
            mx.eval(x)
        return x

    def overlap_add(self, x):  # [1, features, frames] -> [1, samples]; a frame is two strides long
        half = self.stride
        frames = mx.transpose(x, (0, 2, 1)) @ self.weight[0].T
        mx.eval(frames)
        none = mx.zeros((1, half))
        return (mx.concatenate([frames[..., :half].reshape(1, -1), none], 1) + mx.concatenate([none, frames[..., half:].reshape(1, -1)], 1))

    MossformerBlock_GFSMN_MLX.__call__, Decoder_MLX.__call__ = layer_by_layer, overlap_add
    mx.set_cache_limit(1 << 29)
    model = MossFormer2_SS_16K_MLX(types.SimpleNamespace(**SHAPE))
    model.update(tree_unflatten(list(mx.load(weights).items())))

    def split(samples):
        pair = model(mx.array(samples[None]))
        mx.eval(pair)
        return [np.array(voice).reshape(-1)[:len(samples)] for voice in pair]
    return split


def whose(pair: list[np.ndarray], probs: np.ndarray, stride: float) -> tuple[int, int] | None:
    """The speaker of each of two voices. While one person talks alone the louder voice is theirs, and people who talk at
    the same time are the likelier pair. None when another pairing fits almost as well: words under the wrong name are
    worse than words missing."""
    hop = int(stride * SR)
    frames = min(len(pair[0]) // hop, len(probs))
    probs = probs[:frames]
    likely = [int(s) for s in np.argsort(probs.sum(0))[::-1][:3]]
    one, two = (np.convolve((v[:frames * hop].reshape(frames, hop) ** 2).mean(1), np.ones(10) / 10, "same") for v in pair)
    louder = (one - two) / (one + two + 1e-7)  # 1: only the first voice is heard, -1: only the second
    level = np.sqrt(one + two)
    level = np.minimum(level / (np.percentile(level, 95) + 1e-9), 1)

    def fits(p: int, q: int) -> float:
        lead = probs[:, p] - probs[:, q]
        alone = level * (np.abs(lead) > 0.5)
        return float((louder * np.sign(lead) * alone).sum() / max(0.2 / stride, alone.sum()) + np.minimum(probs[:, p], probs[:, q]).mean())

    ranked = sorted(((fits(p, q), (p, q)) for p in likely for q in likely if p != q), reverse=True)
    return ranked[0][1] if ranked[0][0] - ranked[1][0] > CLEAR else None


def split(wav: Path, speakers: Path, out: Path) -> None:
    """Writes both voices of every overlap one after the other to `out`, with silence between, and next to it (.json) one
    row for each, the two of an overlap together and none where it is not clear whose they are: {'start', 'end': the
    overlap, 'from': where its audio starts in the recording, 'at', 'to': where it is in `out`, 'speaker'}, in seconds."""
    marks, sound = np.load(speakers), load(wav)
    probs, stride = marks["probs"], float(marks["stride"])
    apart, parts, rows, at = _splitter(), [], [], 0
    for start, end in overlaps(probs, stride):
        a, b = max(0, int((start - PAD) * SR)), min(len(sound), int((end + PAD) * SR))
        heard = sound[a:b]
        level = float(np.sqrt(np.mean(heard ** 2)))
        pair = [np.clip(v * (level / (float(np.sqrt(np.mean(v ** 2))) + 1e-8)), -1, 1) for v in apart(heard)]
        for voice, speaker in zip(pair, whose(pair, probs[int(a / SR / stride):], stride) or ()):
            rows.append({"start": round(start, 2), "end": round(end, 2), "from": a / SR, "at": at / SR, "to": (at + len(voice)) / SR, "speaker": speaker})
            parts += [voice, np.zeros(int(GAP * SR), np.float32)]
            at += len(voice) + int(GAP * SR)
    part = out.with_name(out.stem + ".part.wav")
    sf.write(str(part), np.concatenate(parts) if parts else np.zeros(SR, np.float32), SR, subtype="PCM_16")
    part.rename(out)
    out.with_suffix(".json").write_text(json.dumps(rows))


def apart(wav: Path, speakers: Path, out: Path) -> list[dict]:
    """The rows of split(), made once, from a process of its own."""
    rows = out.with_suffix(".json")
    if not rows.exists():
        done = subprocess.run([sys.executable, "-m", "mixscribe.voices", str(wav), str(speakers), str(out)], capture_output=True, text=True)
        if done.returncode or not rows.exists():
            raise RuntimeError(f"the splitter stopped (exit {done.returncode}): {done.stderr.strip()[-400:]}")
    return json.loads(rows.read_text())


def _same(a: list[str], b: list[str]) -> list[tuple[int, int]]:
    """The most words two readings of one voice have in common, in order: pairs of places."""
    like = [[bool(x) and bool(y) and (x == y or (min(len(x), len(y)) > 1 and fuzz.ratio(x, y) >= ALIKE)) for y in b] for x in a]
    best = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in reversed(range(len(a))):
        for j in reversed(range(len(b))):
            best[i][j] = max(best[i + 1][j], best[i][j + 1], best[i + 1][j + 1] + 1 if like[i][j] else 0)
    i = j = 0
    pairs = []
    while i < len(a) and j < len(b):
        if like[i][j] and best[i][j] == best[i + 1][j + 1] + 1:
            pairs.append((i, j))
            i, j = i + 1, j + 1
        elif best[i + 1][j] >= best[i][j + 1]:
            i += 1
        else:
            j += 1
    return pairs


def agreed(timed: list[dict], text: str) -> list[dict]:
    """What two readings of one voice share: the second one's words (Bodhan spells better) at the first one's times."""
    said = text.split()
    pairs = _same([skeleton(norm(w)) for w in said], [skeleton(norm(w["text"])) for w in timed])
    return [{**timed[j], "text": timed[j]["text"] if script_of(timed[j]["text"]) == "latin" else said[i]} for i, j in pairs]


def read(rows: list[dict], timed: list[dict], texts: list[str]) -> list[dict]:
    """The rows of split(), each with the 'words' agreed on, in the recording's time. `timed`: SraVaani's words of the
    whole file of voices, in its time; `texts`: what Bodhan wrote for each row."""
    placed = [[{**w, "start": round(w["start"] - row["at"] + row["from"], 2), "end": round(w["end"] - row["at"] + row["from"], 2)}
               for w in timed if row["at"] <= w["start"] < row["to"]] for row in rows]
    return [{**row, "words": agreed(said, text)} for row, said, text in zip(rows, placed, texts)]


def woven(words: list[dict], rows: list[dict]) -> list[dict]:
    """The transcript with every overlap written by its two voices, where they say something that both engines heard and
    that is no less than what stood there. `rows`: those of read(). The voice that was talking goes on first, then the
    other: each keeps its sentence together. On the tuning recordings this lowered the words wrong by speaker (see
    eval-data/screen/LOG.md, 25 Dec 2026)."""
    out = list(words)
    copied = lambda w, others: any(skeleton(w["text"]) == skeleton(x["text"]) and abs(w["start"] - x["start"]) < SEAM for x in others)
    for one, other in zip(rows[::2], rows[1::2]):
        a, b = one["start"], one["end"]
        inside = lambda w: a <= (w["start"] + w["end"]) / 2 < b
        edge = [w for w in out if not inside(w) and a - SEAM <= w["start"] < b + SEAM]  # a word on the border is written once
        said = [[{**w, "support": 1, "pass": "voices", "speaker": row["speaker"], "overlap": True} for w in row["words"] if inside(w) and not copied(w, edge)]
                for row in (one, other)]
        outside = [w for row in (one, other) for w in row["words"] if not inside(w)]
        # A third person's words stay (there are only two voices), and so does a word the voices have just past the border.
        there = [i for i, w in enumerate(out) if inside(w) and w.get("speaker") in (one["speaker"], other["speaker"], None) and not copied(w, outside)]
        said = [voice for voice in said if voice]
        if not said or sum(map(len, said)) < len(there) + (len(said) == 1):  # one voice alone must add words
            continue
        at = there[0] if there else next((i for i, w in enumerate(out) if w["start"] >= a), len(out))
        before = out[at - 1].get("speaker") if at else None
        said.sort(key=lambda voice: (voice[0]["speaker"] != before, voice[0]["start"]))
        gone = set(there)
        out = out[:at] + [w for voice in said for w in voice] + [w for i, w in enumerate(out[at:], at) if i not in gone]
    return out


if __name__ == "__main__":
    from .child import stop_with_parent
    stop_with_parent()
    split(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
