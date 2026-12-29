"""How a speaker sounds (happy, angry, sad ...), a guess from the voice alone. It runs on the finished turns in a process of
its own, so its memory is free again afterwards."""
import json
import math
from pathlib import Path

import numpy as np

from .child import Helper

# WavLM large trained on the acted-out and podcast speech of the Odyssey 2024 emotion challenge (MIT licence, 1.3 GB)
MODEL = "3loi/SER-Odyssey-Baseline-WavLM-Categorical"
REVISION = "50632bbc8b89cbaa45077f1404601d9776cfe387"
NAMES = ["angry", "sad", "happy", "surprised", "afraid", "disgusted", "contemptuous", "neutral"]
MEAN, STD = -8.278621631819787e-05, 0.08485510250851999  # of its training audio, from its config
# A turn is marked only when its likeliest feeling is over this. On real Hindi and Telugu calls (DiarBench tuning) that marks
# 64% of the turns with a laugh as happy and 8% of the others; the other feelings could only be tested on acted clips.
SURE = 0.6
SHORTEST, LONGEST = 1.5, 12.0  # seconds: less voice than this says little; more than this is judged in pieces
NOT_SHOWN = {"neutral"}
TOGETHER = 8  # stretches judged side by side


def pieces(turns: list[dict]) -> list[list[float]]:
    """[start, end] of the stretches of voice to judge: each turn, cut at a word border when it is long."""
    out = []
    for turn in turns:
        start = end = turn["start"]
        for word in turn["words"]:
            if word["end"] - start > LONGEST and end - start >= SHORTEST:
                out.append([start, end])
                start = word["start"]
            end = word["end"]
        if end - start >= SHORTEST:
            out.append([start, end])
    return out


def feeling(kept: list[dict], start: float, end: float) -> str | None:
    """The feeling to show for a turn: the likeliest one over its stretches, when it is likely enough and not neutral."""
    inside = [(min(k["end"], end) - max(k["start"], start), k["likely"]) for k in kept if k["start"] < end and k["end"] > start]
    if not inside:
        return None
    share = {name: sum(length * likely[name] for length, likely in inside) / sum(length for length, _ in inside) for name in inside[0][1]}
    top = max(share, key=share.get)
    return top if top not in NOT_SHOWN and share[top] >= SURE else None


def judged(wav: Path, stretches: list[list[float]], out: Path, helper: Helper | None = None) -> list[dict]:
    """How likely each feeling is in each stretch: {'start', 'end', 'likely': {feeling: share}}. Kept in `out` for the
    same stretches. `helper`: its process, when it was started early."""
    if out.exists():
        kept = json.loads(out.read_text())
        if [[k["start"], k["end"]] for k in kept] == stretches:
            return kept
    if not stretches:
        return []
    kept = (helper or Helper("feelings")).tell([str(wav), stretches]).answer()
    out.write_text(json.dumps(kept))
    return kept


def gelu(x):  # the exact one, which neither model was trained without
    import mlx.core as mx
    return x * (1 + mx.erf(x / math.sqrt(2))) / 2


def distances(steps: int, buckets: int = 320, furthest: int = 800) -> np.ndarray:
    """Which of WavLM's (and BEATs') distance classes each pair of steps falls in: exact when near, by the logarithm when far."""
    apart = np.arange(steps)[None] - np.arange(steps)[:, None]
    half, near = buckets // 2, buckets // 4
    away = np.maximum(np.abs(apart), 1)
    far = np.minimum(near + (np.log(away.astype(np.float32) / near) / math.log(furthest / near) * (half - near)).astype(np.int64), half - 1)
    return np.where(np.abs(apart) < near, np.abs(apart), far) + half * (apart > 0)


def likelihoods(asked, half: bool = True) -> list[dict]:
    """The model on each stretch (`asked` gives the sound and the stretches once the model is there), written out for MLX (eval-scripts/feelings_check.py holds it against transformers' WavLM): sound
    to frames, 24 layers, then the small part on top (attention-weighted mean and spread of the frames, two linear layers).
    In half precision, a fifth faster and half the memory: on 153 stretches of real talk no share moved by more than 0.015."""
    import mlx.core as mx
    from huggingface_hub import hf_hub_download

    from .audio import SR
    mx.set_cache_limit(1 << 29)
    w = {name.removeprefix("ssl_model."): value for name, value in mx.load(hf_hub_download(MODEL, "model.safetensors", revision=REVISION)).items()}
    size, along = w.pop("encoder.pos_conv_embed.conv.weight_g"), w.pop("encoder.pos_conv_embed.conv.weight_v")
    w["encoder.pos_conv_embed.conv.weight"] = size * along / mx.sqrt((along ** 2).sum((0, 1), keepdims=True))
    w = {name: value.transpose(0, 2, 1) if name.endswith("conv.weight") else value for name, value in w.items()}  # MLX keeps channels last
    kind = mx.float16 if half else mx.float32
    w = {name: value.astype(kind) for name, value in w.items()}
    mx.eval(w)

    def linear(name: str, x: mx.array) -> mx.array:
        return mx.addmm(w[f"{name}.bias"], x, w[f"{name}.weight"].T)

    def norm(name: str, x: mx.array) -> mx.array:
        return mx.fast.layer_norm(x, w[f"{name}.weight"], w[f"{name}.bias"], 1e-5)

    def shares(voices: list[np.ndarray]) -> list[list[float]]:
        """Side by side, each as if it were alone: what a short one is filled up with is never looked at."""
        sound = np.zeros((len(voices), max(map(len, voices)), 1), np.float32)
        own = np.array([len(voice) for voice in voices])
        for row, voice in zip(sound, voices):
            row[:len(voice), 0] = voice
        x = mx.array(sound).astype(kind)
        for n, (wide, stride) in enumerate(((10, 5), (3, 2), (3, 2), (3, 2), (3, 2), (2, 2), (2, 2))):
            layer = f"feature_extractor.conv_layers.{n}"
            x = gelu(norm(f"{layer}.layer_norm", mx.conv1d(x, w[f"{layer}.conv.weight"], stride)))
            own = (own - wide) // stride + 1
        many, steps = x.shape[:2]
        there = np.arange(steps) < own[:, None]
        x = linear("feature_projection.projection", norm("feature_projection.layer_norm", x)) * mx.array(there[..., None]).astype(kind)
        x = x + gelu(mx.conv1d(x, w["encoder.pos_conv_embed.conv.weight"], padding=64, groups=16) + w["encoder.pos_conv_embed.conv.bias"])[:, :-1]
        split = lambda y: y.reshape(many, steps, 16, 64).swapaxes(1, 2)
        apart = w["encoder.layers.0.attention.rel_attn_embed.weight"][mx.array(distances(steps))].transpose(2, 0, 1)
        hidden = mx.array(np.where(there, 0, -np.inf)[:, None, None]).astype(kind)
        for n in range(24):
            layer = f"encoder.layers.{n}"
            y = norm(f"{layer}.layer_norm", x)
            gate = mx.sigmoid(linear(f"{layer}.attention.gru_rel_pos_linear", split(y)).reshape(many, 16, steps, 2, 4).sum(-1))
            gate = gate[..., :1] * (gate[..., 1:] * w[f"{layer}.attention.gru_rel_pos_const"] - 1) + 2
            q, k, v = (split(linear(f"{layer}.attention.{part}_proj", y)) for part in "qkv")
            y = mx.fast.scaled_dot_product_attention(q, k, v, scale=1 / 8, mask=gate * apart + hidden)
            x = x + linear(f"{layer}.attention.out_proj", y.swapaxes(1, 2).flatten(2))
            x = x + linear(f"{layer}.feed_forward.output_dense", gelu(linear(f"{layer}.feed_forward.intermediate_dense", norm(f"{layer}.final_layer_norm", x))))
        x = norm("encoder.layer_norm", x).astype(mx.float32)
        weight = mx.softmax(mx.tanh(linear("pool_model.sap_linear", x)) @ w["pool_model.attention"] + hidden[:, 0, 0, :, None], 1)
        mean = (x * weight).sum(1)
        spread = mx.sqrt(mx.maximum((x ** 2 * weight).sum(1) - mean ** 2, 1e-5))
        x = mx.maximum(norm("ser_model.fc.0.1", linear("ser_model.fc.0.0", mx.concatenate([mean, spread], 1))), 0)
        return mx.softmax(linear("ser_model.out.0", x), -1).tolist()

    audio, stretches = asked()
    voices = [audio[int(start * SR):int(end * SR)] for start, end in stretches]
    order = sorted((n for n, voice in enumerate(voices) if len(voice) >= SR // 2), key=lambda n: len(voices[n]))
    found = {}
    for i in range(0, len(order), TOGETHER):  # stretches of like length side by side
        group = order[i:i + TOGETHER]
        found |= zip(group, shares([(voices[n] - MEAN) / (STD + 1e-6) for n in group]))
    nothing = [float(name == "neutral") for name in NAMES]  # a last word stamped past the end of the recording: nothing there to judge
    return [{"start": start, "end": end, "likely": {name: round(share, 3) for name, share in zip(NAMES, found.get(n, nothing))}}
            for n, (start, end) in enumerate(stretches)]


if __name__ == "__main__":  # python -m mixscribe.feelings, then its order: [wav, [[start, end], ...]]
    from .audio import load
    from .child import order, stop_with_parent
    stop_with_parent()

    def asked():
        wav, stretches = order()
        return load(Path(wav)), stretches
    print(json.dumps(likelihoods(asked)))
