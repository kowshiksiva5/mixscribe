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
from scipy import fft

from .audio import SR, load
from .text import norm, script_of, skeleton

CODE_REPO = "https://github.com/starkdmi/mossformer_ss_mlx"
CODE_REVISION = "5ec3faf867c2de1f11b64c20265569aec4f0a3a3"  # its Python code runs: pinned to the revision read on 25 Dec 2026
CODE_DIR = Path.home() / ".cache" / "mixscribe-ext" / "mossformer_ss_mlx"
WEIGHTS = "starkdmi/MossFormer2_SS_2SPK_16K_MLX"
WEIGHTS_REVISION = "3d404393efb7e60ccefa8822db0a943e5830b55d"
PUBLISHED = "model_fp32.safetensors"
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
    """The model as a function: samples -> two arrays of samples. Parts of the port are replaced, half the time and
    memory for the same sound (50 dB below it is what differs): it built all 24 layers in memory before computing any; its
    last step, a transposed convolution, took 3 GB for 6 seconds; its convolutions left most of the graphics card idle; its
    attention worked out the same weights twice; and all was in full precision."""
    from . import small
    from .denoise import code_dir
    weights = small.file(small.folder(WEIGHTS, WEIGHTS_REVISION, allow_patterns=[PUBLISHED]), PUBLISHED)  # first: offline and not here yet, it stops before any git clone
    sys.path.insert(0, str(code_dir(CODE_REPO, CODE_REVISION, CODE_DIR)))
    import mlx.core as mx

    from .device import GPU, HALF
    from decoder import Decoder_MLX
    from dilated_dense_net import DilatedDenseNet_MLX
    from mlx.utils import tree_unflatten
    from mossformer2_ss_16k import MossFormer2_SS_16K_MLX
    from clayernorm import CLayerNorm_MLX
    from convmodule import ConvModule_MLX
    from flash_sharea_ffconvm import FLASH_ShareA_FFConvM_MLX
    from gated_fsmn_block_dilated import Gated_FSMN_Block_Dilated_MLX
    from mossformerblock_gfsmn import MossformerBlock_GFSMN_MLX
    from scalenorm import ScaleNorm

    # HALF inside the layers; what goes from one to the next, and every norm, is in full

    def sized(self, x):  # ScaleNorm; a sum of squares does not fit into half precision
        x = x.astype(mx.float32)
        return (x * (self.g / mx.maximum(mx.linalg.norm(x, axis=-1, keepdims=True) * self.scale, self.eps))).astype(HALF)

    def levelled(self, x):  # CLayerNorm
        return mx.fast.layer_norm(x, self.weight, self.bias, self.eps)

    def layer_by_layer(self, x, mask=None):
        for attention, memory in zip(self.layers, self.fsmn):
            x = attention(x)
            x = x + memory(x.astype(HALF))
            mx.async_eval(x)
        return x

    def remembered(self, x):  # Gated_FSMN_Block_Dilated without its own sum
        return self.conv2(self.norm2(self.gated_fsmn(self.norm1(self.prelu(self.conv1(x))))))

    def attention(self, x, mask=None):  # near: within 256 frames; far: over all of them, by way of the 128 channels of the keys
        frames, group = x.shape[1], self.group_size
        late, now = mx.split(x, 2, -1)
        moved = mx.concatenate([mx.pad(late[:, :-1], [(0, 0), (1, 0), (0, 0)]), now], -1)
        hidden = self.to_hidden(moved)
        marks = self.to_qk(moved)[0, None] * self.qk_offset_scale.gamma[:, None] + self.qk_offset_scale.beta[:, None]
        marks = self.rotary_pos_emb(marks)  # [near asks, far asks, near answers, far answers]
        fill = [(0, 0), (0, -frames % group), (0, 0)]
        near_q, _, near_k, _ = mx.pad(marks, fill).reshape(4, -1, group, marks.shape[-1])
        weight = mx.square(mx.maximum((near_q / 16) @ (near_k / 16).swapaxes(1, 2), 0))
        near = (weight @ mx.pad(hidden, fill).reshape(-1, group, hidden.shape[-1])).reshape(1, -1, hidden.shape[-1])[:, :frames]
        far = marks[1:2] @ ((marks[3:4] / frames ** 0.5).swapaxes(1, 2) @ hidden / frames ** 0.5)
        (v, u), (heard_v, heard_u) = mx.split(hidden, 2, -1), mx.split(near + far, 2, -1)
        return x + self.to_out(heard_u * v * mx.sigmoid(heard_v * u))

    # Every channel of the output reads its own EACH channels of the input, W points that are DIL apart.
    shader = mx.fast.metal_kernel(name="wide", input_names=["inp", "weight"], output_names=["out"], source="""
        const int L = inp_shape[1], C = inp_shape[2], chan = thread_position_in_grid.x, time = thread_position_in_grid.y;
        const device T* w = weight + chan * W * EACH;
        T acc = 0;
        for (int k = 0; k < W; ++k) {
            const int at = time - PAD + k * DIL;
            if (at < 0 || at >= L) continue;
            const device T* p = inp + at * C + chan * EACH;
            for (int e = 0; e < EACH; ++e) acc += p[e] * w[k * EACH + e];
        }
        out[time * (C / EACH) + chan] = acc;""") if GPU and mx.metal.is_available() else None

    def apart(x, weight, wide, pad):  # weight: [channels, points, EACH]
        channels, points, each = weight.shape
        if shader is None and GPU:  # the same on an NVIDIA card
            return mx.conv1d(x, weight, padding=pad, dilation=wide, groups=channels)
        if shader is None:  # and on a processor, where the way over the spectrum is two to six times faster
            frames, reach = x.shape[1], wide * (points - 1)
            size = fft.next_fast_len(frames + reach, real=True)
            turned = np.zeros((channels, each, reach + 1), np.float32)
            turned[..., ::wide] = np.array(weight).transpose(0, 2, 1)[..., ::-1]
            heard = np.array(x).reshape(frames, channels, each).transpose(1, 2, 0)
            out = fft.irfft((fft.rfft(heard, size, workers=-1) * fft.rfft(turned, size, workers=-1)).sum(1), size, workers=-1)
            return mx.array(out[:, reach - pad:][:, :frames].T.astype(np.float32))[None]
        return shader(inputs=[x, weight], grid=(channels, x.shape[1], 1), threadgroup=(32, 8, 1), template=[("T", x.dtype), ("W", points), ("EACH", each), ("DIL", wide), ("PAD", pad)],
                      output_shapes=[(1, x.shape[1], channels)], output_dtypes=[x.dtype])[0]

    def each_channel(self, x):  # [1, frames, channels], the same shape out
        return x + apart(x, self.weight, 1, self.padding)

    def dense(self, x):  # [1, frames, 1, channels], the same shape out
        heard = out = x[:, :, 0]
        for i, (conv, norm, bend) in enumerate(zip(self.convs, self.norms, self.prelus)):
            weight, wide = conv.weight, 2 ** i  # [channels, points, 1, inputs of a channel]
            out = apart(heard, weight.reshape(self.in_channels, weight.shape[1], -1), wide, wide * (self.lorder - 1))
            whole = out.astype(mx.float32)
            out = bend(((whole - whole.mean(1, keepdims=True)) * mx.rsqrt(whole.var(1, keepdims=True) + norm.eps) * norm.weight + norm.bias).astype(HALF))
            heard = mx.concatenate([out, heard], -1)
        return out[:, :, None]

    def overlap_add(self, x):  # [1, features, frames] -> [1, samples]; a frame is two strides long
        half = self.stride
        frames = mx.transpose(x, (0, 2, 1)) @ self.weight[0].T
        mx.eval(frames)
        none = mx.zeros((1, half))
        return (mx.concatenate([frames[..., :half].reshape(1, -1), none], 1) + mx.concatenate([none, frames[..., half:].reshape(1, -1)], 1))

    ScaleNorm.__call__, CLayerNorm_MLX.__call__, Gated_FSMN_Block_Dilated_MLX.__call__ = sized, levelled, remembered
    MossformerBlock_GFSMN_MLX.__call__, FLASH_ShareA_FFConvM_MLX.__call__, ConvModule_MLX.__call__ = layer_by_layer, attention, each_channel
    Decoder_MLX.__call__, DilatedDenseNet_MLX.__call__ = overlap_add, dense
    mx.set_cache_limit(3 << 29)
    model = MossFormer2_SS_16K_MLX(types.SimpleNamespace(**SHAPE))
    model.update(tree_unflatten([(name, value.astype(HALF) if (".layers." in name or ".fsmn." in name) and not name.endswith(".g") else value) for name, value in small.read(weights).items()]))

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
    part.replace(out)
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
