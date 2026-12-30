"""How a speaker sounds (happy, angry, sad ...), a guess from the voice alone. It runs on the finished turns in a process of
its own, so its memory is free again afterwards."""
import json
import math
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import neural, small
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
# A Mac's Neural Engine takes ROOM frames at a time, several stretches in them, through the first EARLY layers: what turns sound into frames has numbers too
# small for its half precision, and the last layers' scores are too large for it (26,000): those stay on the graphics chip.
ENGINE, ROOM, EARLY = "feelings-1", 600, 22
FULL = 0.7  # a room takes the engine as long when it is half empty: until it is this full, it waits for more
STEP, FIRST = 320, 400  # samples from one frame to the next, and in the first
SAME = 0.03  # what may differ between the two chips, as a share of the numbers: one is written without its known weak spots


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


def prepare() -> None:
    """Has the Neural Engine ready before the first recording; without this it is not used."""
    Helper("feelings", "prepare").tell([None, [], True]).answer()


def feeling(kept: list[dict], start: float, end: float) -> str | None:
    """The feeling to show for a turn: the likeliest one over its stretches, when it is likely enough and not neutral."""
    inside = [(min(k["end"], end) - max(k["start"], start), k["likely"]) for k in kept if k["start"] < end and k["end"] > start]
    if not inside or start == end:
        return None
    share = {name: sum(length * likely[name] for length, likely in inside) / sum(length for length, _ in inside) for name in inside[0][1]}
    top = max(share, key=share.get)
    return top if top not in NOT_SHOWN and share[top] >= SURE else None


def judged(wav: Path, stretches: list[list[float]], out: Path, helper: Helper | None = None) -> list[dict]:
    """How likely each feeling is in each stretch: {'start', 'end', 'likely': {feeling: share}}. Kept in `out` for the
    same stretches. `helper`: its process, when it was started early and maybe told of some stretches already (soon())."""
    if out.exists():
        kept = json.loads(out.read_text())
        if [[k["start"], k["end"]] for k in kept] == stretches:
            return kept
    if not stretches:
        if helper:
            helper.dismiss()
        return []
    everything, engine = [str(wav), stretches, True], neural.proven(ENGINE)
    try:
        kept = (helper or Helper("feelings")).tell(everything).answer()
    except RuntimeError as why:
        if not neural.THERE:
            raise
        kept = Helper("feelings", "chip").tell(everything).answer()
        if engine:
            neural.failed(ENGINE)
        print(f"the feelings were judged on the graphics chip alone, the first try stopped: {why}", flush=True)
    out.write_text(json.dumps(kept))
    return kept


def soon(helper: Helper, wav: Path, stretches: list[list[float]]) -> None:
    """These will be asked for: a proven Neural Engine judges them while the graphics chip still writes the text."""
    helper.tell([str(wav), stretches, False])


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


def early_layers(g: neural.Graph, w) -> None:
    """What the Neural Engine runs. 'frames'; 'seen': what is added to the score of each pair of them."""
    held = lambda name: np.array(w[name], np.float32)
    linear = lambda name, x: g.conv(x, held(f"{name}.weight"), held(f"{name}.bias"))
    norm = lambda name, x: g.norm(x, held(f"{name}.weight"), held(f"{name}.bias"))
    turned = lambda x: g.Transpose(x, perm=[0, 1, 3, 2])
    x, seen = g.end(11, "frames", (1, 1024, 1, ROOM)), g.end(11, "seen", (1, 1, ROOM, ROOM))
    apart = g.constant(held("encoder.layers.0.attention.rel_attn_embed.weight")[distances(ROOM)].transpose(2, 0, 1)[None])
    heads, one, two = g.whole(1, 16, 64, ROOM), g.constant(1.0), g.constant(2.0)
    for n in range(EARLY):
        layer = f"encoder.layers.{n}"
        y = norm(f"{layer}.layer_norm", x)
        added = lambda part: np.tile(held(f"{layer}.attention.gru_rel_pos_linear.{part}").reshape(2, 4, -1).sum(1), (16, 1))  # each gate is the sum of four
        gate = g.Reshape(g.Sigmoid(g.conv(y, added("weight"), added("bias").reshape(-1), group=16)), g.whole(1, 16, 2, ROOM))
        ours, theirs = g.Split(gate, g.whole(1, 1), outs=2, axis=2)
        gate = g.Add(g.Mul(ours, g.Sub(g.Mul(theirs, g.constant(held(f"{layer}.attention.gru_rel_pos_const").reshape(1, 16, 1, 1))), one)), two)
        q, k, v = (g.Reshape(linear(f"{layer}.attention.{part}_proj", y), heads) for part in "qkv")
        score = g.Add(g.Mul(g.MatMul(turned(q), k), g.constant(1 / 8)), g.Mul(turned(gate), apart))
        y = g.MatMul(v, turned(g.Softmax(g.Add(score, seen), axis=-1)))
        x = g.Add(x, linear(f"{layer}.attention.out_proj", g.Reshape(y, g.whole(1, 1024, 1, ROOM))))
        x = g.Add(x, linear(f"{layer}.feed_forward.output_dense", g.Gelu(linear(f"{layer}.feed_forward.intermediate_dense", norm(f"{layer}.final_layer_norm", x)))))
    g.end(12, g.Identity(x, to="out"), (1, 1024, 1, ROOM))


def rooms(sizes: dict[int, int]) -> list[list[tuple[int, int, int]]]:
    """Stretches of so many frames in as few rooms as they need, the longest first: per room [(stretch, its first frame, one past its last)]."""
    out = []
    for n in sorted(sizes, key=lambda n: -sizes[n]):
        room = next((room for room in out if room[-1][2] + sizes[n] <= ROOM), None)
        if room is None:
            out.append(room := [])
        at = room[-1][2] if room else 0
        room.append((n, at, at + sizes[n]))
    return out


def likelihoods(asked, half: bool = True, engine: bool = True) -> list[dict]:
    """The model on each stretch, written out for MLX (eval-scripts/feelings_check.py holds it against transformers' WavLM): sound
    to frames, 24 layers, then the small part on top (attention-weighted mean and spread of the frames, two linear layers).
    In half precision, a fifth faster and half the memory: on 153 stretches of real talk no share moved by more than 0.015.
    `asked(wait)` gives (sound, stretches, whether those are all), or None when nothing has come and it shall not wait. What comes before all are known
    goes to the Neural Engine; the graphics chip does the rest."""
    import mlx.core as mx

    from .audio import SR
    from .device import HALF
    mx.set_cache_limit(1 << 29)
    w = {name.removeprefix("ssl_model."): value for name, value in small.read(small.folder(MODEL, REVISION, allow_patterns=[small.WEIGHTS]) / small.WEIGHTS).items()}
    size, along = w.pop("encoder.pos_conv_embed.conv.weight_g"), w.pop("encoder.pos_conv_embed.conv.weight_v")
    w["encoder.pos_conv_embed.conv.weight"] = size * along / mx.sqrt((along ** 2).sum((0, 1), keepdims=True))
    w = {name: value.transpose(0, 2, 1) if name.endswith("conv.weight") else value for name, value in w.items()}  # MLX keeps channels last
    kind = HALF if half else mx.float32
    w = {name: value.astype(kind) for name, value in w.items()}

    def linear(name: str, x: mx.array) -> mx.array:
        return mx.addmm(w[f"{name}.bias"], x, w[f"{name}.weight"].T)

    def norm(name: str, x: mx.array) -> mx.array:
        return mx.fast.layer_norm(x, w[f"{name}.weight"], w[f"{name}.bias"], 1e-5)

    def frames_of(voices: list[np.ndarray]) -> tuple[mx.array, np.ndarray]:
        """(stretch, frame, 1024), and how many frames each stretch has: the rest is only there because another is longer."""
        sound = np.zeros((len(voices), max(map(len, voices)), 1), np.float32)
        own = np.array([len(voice) for voice in voices])
        for row, voice in zip(sound, voices):
            row[:len(voice), 0] = voice
        x = mx.array(sound).astype(kind)
        for n, (wide, stride) in enumerate(((10, 5), (3, 2), (3, 2), (3, 2), (3, 2), (2, 2), (2, 2))):
            layer = f"feature_extractor.conv_layers.{n}"
            x = gelu(norm(f"{layer}.layer_norm", mx.conv1d(x, w[f"{layer}.conv.weight"], stride)))
            own = (own - wide) // stride + 1
        there = np.arange(x.shape[1]) < own[:, None]
        x = linear("feature_projection.projection", norm("feature_projection.layer_norm", x)) * mx.array(there[..., None]).astype(kind)
        return x + gelu(mx.conv1d(x, w["encoder.pos_conv_embed.conv.weight"], padding=64, groups=16) + w["encoder.pos_conv_embed.conv.bias"])[:, :-1], own

    def layers(x: mx.array, seen: mx.array, first: int) -> mx.array:
        """The layers from `first` on. `seen`: what is added to the score of each pair of frames."""
        many, steps = x.shape[:2]
        split = lambda y: y.reshape(many, steps, 16, 64).swapaxes(1, 2)
        apart = w["encoder.layers.0.attention.rel_attn_embed.weight"][mx.array(distances(steps))].transpose(2, 0, 1)
        for n in range(first, 24):
            layer = f"encoder.layers.{n}"
            y = norm(f"{layer}.layer_norm", x)
            gate = mx.sigmoid(linear(f"{layer}.attention.gru_rel_pos_linear", split(y)).reshape(many, 16, steps, 2, 4).sum(-1))
            gate = gate[..., :1] * (gate[..., 1:] * w[f"{layer}.attention.gru_rel_pos_const"] - 1) + 2
            q, k, v = (split(linear(f"{layer}.attention.{part}_proj", y)) for part in "qkv")
            y = mx.fast.scaled_dot_product_attention(q, k, v, scale=1 / 8, mask=gate * apart + seen)
            x = x + linear(f"{layer}.attention.out_proj", y.swapaxes(1, 2).flatten(2))
            x = x + linear(f"{layer}.feed_forward.output_dense", gelu(linear(f"{layer}.feed_forward.intermediate_dense", norm(f"{layer}.final_layer_norm", x))))
        return norm("encoder.layer_norm", x).astype(mx.float32)

    def shares(x: mx.array, seen: mx.array | float = 0.0) -> list[list[float]]:
        weight = mx.softmax(mx.tanh(linear("pool_model.sap_linear", x)) @ w["pool_model.attention"] + seen, 1)
        mean = (x * weight).sum(1)
        spread = mx.sqrt(mx.maximum((x ** 2 * weight).sum(1) - mean ** 2, 1e-5))
        x = mx.maximum(norm("ser_model.fc.0.1", linear("ser_model.fc.0.0", mx.concatenate([mean, spread], 1))), 0)
        return mx.softmax(linear("ser_model.out.0", x), -1).tolist()

    def same_there(run) -> bool:
        """A made-up voice of 12 seconds: do the layers on the engine give what the graphics chip gives?"""
        t = np.arange(int(LONGEST * SR)) / SR
        voice = sum(np.sin(2 * np.pi * 130 * n * (t + 0.002 * np.sin(4 * t))) / n for n in range(1, 25)) * np.sin(6 * t) ** 2 + 0.05 * np.random.default_rng(0).standard_normal(len(t))
        x, _ = frames_of([(voice / voice.std()).astype(np.float32)])
        steps = x.shape[1]
        room, seen = np.zeros((1, 1024, 1, ROOM), neural.HALF), np.full((1, 1, ROOM, ROOM), -1e4, neural.HALF)
        room[0, :, 0, :steps], seen[..., :steps, :steps] = np.array(x[0]).T, 0
        there = layers(mx.array(run(frames=room, seen=seen)[:, :, 0, :steps].transpose(0, 2, 1)), mx.array(0.0, kind), EARLY)
        here = layers(x, mx.array(0.0, kind), 0)
        return (mx.abs(there - here).mean() / mx.abs(here).mean()).item() < SAME

    engine = neural.network(ENGINE, lambda graph: early_layers(graph, w), same_there) if half and engine else None
    later = tuple(f"encoder.layers.{n}." for n in range(EARLY)) if engine else ()  # not in memory before the graphics chip needs them, when the text is done
    mx.eval([value for name, value in w.items() if not name.startswith(later) or name.endswith("rel_attn_embed.weight")])

    def voice(stretch: tuple[float, float]) -> np.ndarray:
        return (sound[int(stretch[0] * SR):int(stretch[1] * SR)] - MEAN) / (STD + 1e-6)

    def begin(room: list) -> tuple:
        x, seen = np.zeros((1, 1024, 1, ROOM), neural.HALF), np.full((1, 1, ROOM, ROOM), -1e4, neural.HALF)
        frames, _ = frames_of([voice(stretch) for stretch, _, _ in room])
        for own, (_, a, b) in zip(np.array(frames), room):
            x[0, :, 0, a:b], seen[..., a:b, a:b] = own[:b - a].T, 0
        return room, seen, beside.submit(engine, frames=x, seen=seen)

    def end(room: list, seen: np.ndarray, out) -> None:
        seen = np.where((seen < 0) & ~np.eye(ROOM, dtype=bool), -np.inf, 0)  # their scores go beyond 1e4; a frame of nobody sees itself
        x = layers(mx.array(out.result()[:, :, 0].transpose(0, 2, 1)), mx.array(seen).astype(kind), EARLY)
        judged_there = {stretch: shares(x[:, a:b])[0] for stretch, a, b in room}
        found.update((stretch, likely) for stretch, likely in judged_there.items() if np.isfinite(likely).all())

    found, waiting, under_way, whole = {}, {}, deque(), False  # waiting: {stretch: its frames}
    with ThreadPoolExecutor(1) as beside:  # while the engine has one room, the graphics chip ends the one before and begins the one after
        while not whole:
            room = next(iter(rooms(waiting)), None)
            full = room and room[-1][2] >= FULL * ROOM
            if order := asked(not full and not under_way):
                sound, stretches, whole = order
                sizes = {(a, b): len(voice((a, b))) for a, b in stretches} if engine and not whole else {}
                waiting |= {stretch: (size - FIRST) // STEP + 1 for stretch, size in sizes.items() if SR // 2 <= size <= LONGEST * SR}
            elif full and len(under_way) < 2:
                under_way.append(begin(room))
                for stretch, _, _ in room:
                    del waiting[stretch]
            else:
                end(*under_way.popleft())
        while under_way:
            end(*under_way.popleft())
    left = {(a, b): voice((a, b)) for a, b in stretches if (a, b) not in found}
    order = sorted((stretch for stretch in left if len(left[stretch]) >= SR // 2), key=lambda stretch: len(left[stretch]))
    for i in range(0, len(order), TOGETHER):  # stretches of like length side by side
        group = order[i:i + TOGETHER]
        x, own = frames_of([left[stretch] for stretch in group])
        seen = mx.array(np.where(np.arange(x.shape[1]) < own[:, None], 0, -np.inf)).astype(kind)
        found |= zip(group, shares(layers(x, seen[:, None, None], 0), seen[..., None]))
    nothing = [float(name == "neutral") for name in NAMES]  # a last word stamped past the end of the recording: nothing there to judge
    return [{"start": start, "end": end, "likely": {name: round(share, 3) for name, share in zip(NAMES, found.get((start, end), nothing))}}
            for start, end in stretches]


if __name__ == "__main__":  # python -m mixscribe.feelings, then its orders: [wav, [[start, end], ...], whether these are all]
    import queue

    from .audio import load
    from .child import orders, stop_with_parent
    stop_with_parent()
    come, sounds = orders(), {None: None}

    def asked(wait: bool):
        try:
            order = come.get(wait)
        except queue.Empty:
            return None
        wav, stretches, whole = order or sys.exit("no order came")
        if wav not in sounds:
            sounds[wav] = load(Path(wav))
        return sounds[wav], stretches, whole
    print(json.dumps(likelihoods(asked, engine="prepare" in sys.argv or "chip" not in sys.argv and neural.proven(ENGINE))))
