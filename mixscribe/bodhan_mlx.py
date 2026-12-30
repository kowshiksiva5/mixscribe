"""Bodhan's model (bodhan.py) on MLX: the same network, features and beam search as the released torch code, number for
number (eval-scripts/bodhan_mlx_check.py), without its cost on a Mac: torch builds a new GPU program for every new length.
SraVaani listens with a network of the same design (sravaani.py), so it uses heard_in() too."""
import concurrent.futures
import importlib.util
import json
import math
import unicodedata
from collections.abc import Callable
from pathlib import Path

import mlx.core as mx
import numpy as np

from . import small
from .device import HALF

SR, HOP, WINDOW, FFT, BANDS = 16000, 160, 400, 512, 128
MOST = 512  # tokens written for one clip
ENDS = (3, 2)  # <|endoftext|> and <pad>: either ends a text
FAR = -10000.0  # what a masked score gets, as in the released code
RUN = 8  # tokens in the longest piece the repeat rule looks at
CACHE = 1 << 30  # bytes of freed GPU memory kept for reuse
TOGETHER = 8  # clips listened to at once
# How much more likely (e to this power) every token of an expected name gets, and for how many times it is said in a clip. Lists of 100 names, each
# call's own among them, 28 tuning calls: names written right, Telugu 212 of 334 -> 273 (0.75: 285, but twice as many that nobody said; 2: hundreds),
# Hindi 24 of 64 -> 27; words wrong by speaker 37.34 -> 37.06 and 21.84 -> 21.89 (28 Dec 2026).
LIFT, TWICE = 0.5, 2
ROOM = 32  # tokens written before what no open text can see any more is thrown out
ENDED = 0.25  # share of the clips that have ended before they are taken out too: each time the whole memory is copied


def log_mel(line: np.ndarray, count: int, bank: np.ndarray, window: np.ndarray) -> np.ndarray:
    """The first `count` log-mel frames (frame, band) of a clip that has FFT / 2 samples more on both sides, each band at mean 0 and
    spread 1 over them."""
    lead = (FFT - WINDOW) // 2
    whole = np.pad(window, (lead, FFT - WINDOW - lead))
    power = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(line, FFT)[::HOP][:count] * whole)) ** 2
    bands = np.log(power @ bank.T + 2.0 ** -24)
    return ((bands - bands.mean(0)) / (bands.std(0, ddof=1) + 1e-5)).astype(np.float32)


def features(clips: list[np.ndarray], bank: np.ndarray, window: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """log_mel() of clips padded to the longest (clip, frame, band), and how many frames each clip has. A clip under a second is centred in one."""
    clips = [np.pad(clip, ((gap := max(0, SR - len(clip))) // 2, gap - gap // 2)) for clip in clips]
    frames = np.array([len(clip) // HOP + 1 for clip in clips])
    sound = np.zeros((len(clips), max(map(len, clips))), np.float32)
    for row, clip in zip(sound, clips):
        row[:len(clip)] = clip
    sound[:, 1:] -= 0.97 * sound[:, :-1].copy()
    padded = np.pad(sound, ((0, 0), (FFT // 2, FFT // 2)), mode="reflect")
    out = np.zeros((len(clips), frames.max(), BANDS), np.float32)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        for row, bands in zip(out, pool.map(lambda line, count: log_mel(line, count, bank, window), padded, frames)):
            row[:len(bands)] = bands
    return out, frames


def barred(seen: list[int], repeats: int) -> set[int]:
    """The tokens that would write a piece once more that already stands `repeats` times in a row at the end of `seen`."""
    seen = seen[-RUN * repeats:]
    return {seen[-size] for size in range(1, len(seen) // repeats + 1) if seen[-size * repeats:] == seen[-size:] * repeats}


class Names:
    """Names and jargon to expect. A text that spells one is lifted a little with every token of it, and loses all of that again
    when it turns out to be another word, or the same name for the third time: else a clip fills up with them (the rules of
    github.com/hannan72/whisper-ctc-trie-biasing, MIT). A place is (what may come next, lifted so far, names finished)."""

    def __init__(self, spelled: list[list[int]], begins: np.ndarray, lift: float = LIFT):
        self.tree, self.begins, self.lift = {}, begins, lift  # `begins`: which tokens do not go on with the word before them
        for n, ids in enumerate(spelled):
            node = self.tree
            for token in ids:
                node = node.setdefault(token, {})
            node[None] = n  # a name ends here
        self.start = (self.tree, 0.0, ())

    def lifts(self, place: tuple) -> dict[int, float]:
        """The tokens that begin a name or go on with the one begun, and by how much each is better off than others."""
        node, held, _ = place
        return {**dict.fromkeys(self.tree, self.lift), **{token: held + self.lift for token in node if token is not None}}

    def step(self, place: tuple, token: int) -> tuple[tuple, float]:
        """The place after one more token, and what it does to the text's score."""
        node, held, done = place
        if None in node and self.begins[token] and done.count(node[None]) < TWICE:
            held, done = 0.0, (*done, node[None])  # the word was that name: it keeps what it got
        if token in node:
            return (node[token], held + self.lift, done), self.lift
        return ((self.tree[token], self.lift, done), self.lift - held) if token in self.tree else ((self.tree, 0.0, done), -held)


class Beams:
    """One clip's texts, followed side by side: the rules of transformers' beam search (length penalty 1, no early stop)."""

    def __init__(self, prompt: list[int], beams: int, repeats: int, names: Names | None = None):
        self.prompt, self.beams, self.repeats, self.names = prompt, beams, repeats, names
        self.open, self.ended = [(np.float32(0), [])], []  # (score, tokens), best first
        self.places = [names.start] if names else []  # of every open text

    def grow(self, likely: np.ndarray, tokens: np.ndarray) -> list[int]:
        """One more token on every open text, from its likeliest next ones; the rows the new open texts came from, none when the clip is done."""
        found = []
        for row, (score, said) in enumerate(self.open):
            out = barred(self.prompt + said, self.repeats) if self.repeats else ()
            found += [(score + p + (self.names.step(self.places[row], t)[1] if self.names else 0), row, t)
                      for p, t in zip(likely[row], tokens[row].tolist()) if t not in out]
        found = sorted(found, key=lambda f: -f[0])[:(1 + len(ENDS)) * self.beams]
        count = len(self.open[0][1]) + 1
        self.ended += [(score / count, [*self.open[row][1], t]) for score, row, t in found[:self.beams] if t in ENDS or count == MOST]
        self.ended = sorted(self.ended, key=lambda e: -e[0])[:self.beams]
        going = [f for f in found if f[2] not in ENDS][:self.beams]
        if count == MOST or len(self.ended) == self.beams and going[0][0] / count <= self.ended[-1][0]:
            self.open, self.places = [], []
            return []
        if self.names:
            self.places = [self.names.step(self.places[row], t)[0] for _, row, t in going]
        self.open = [(score, [*self.open[row][1], t]) for score, row, t in going]
        return [row for _, row, _ in going]

    def best(self) -> list[int]:
        said = list(self.ended[0][1])
        while said and said[-1] in ENDS:
            said.pop()
        return said


class Listener:
    """The listening half of these networks (NeMo's FastConformer): Bodhan's and SraVaani's."""

    def __init__(self, layers: int, heads: int, kind: mx.Dtype = HALF):
        mx.set_cache_limit(CACHE)
        self.kind, self.layers, self.heads, self.w = kind, layers, heads, {}

    def put_all(self, weights: dict[str, mx.array], together: int = 48) -> None:
        """Takes the weights in, `together` at a time, and lets go of what it was given."""
        names = list(weights)
        for i in range(0, len(names), together):
            mx.eval([self._put(name, weights.pop(name)) for name in names[i:i + together]])

    def _put(self, name: str, value: mx.array) -> mx.array:
        if value.ndim == 4:
            value = value.transpose(0, 2, 3, 1)  # MLX keeps channels last
        elif value.ndim == 3 and "depthwise" in name:
            value = value.transpose(0, 2, 1)
        elif value.ndim == 3:
            value = value.squeeze(-1)  # a convolution over one frame is a linear layer
        self.w[name] = value.astype(mx.float32 if "batch_norm" in name else self.kind)
        return self.w[name]

    def _linear(self, name: str, x: mx.array) -> mx.array:
        return mx.addmm(self.w[f"{name}.bias"], x, self.w[f"{name}.weight"].T)

    def _norm(self, name: str, x: mx.array) -> mx.array:
        return mx.fast.layer_norm(x, self.w[f"{name}.weight"], self.w[f"{name}.bias"], 1e-5)

    def heard_in(self, frames: np.ndarray, counts: np.ndarray, scale: float = 1.0, hide: bool = False) -> tuple[mx.array, mx.array]:
        """What the network makes of several clips' log-mel frames (clip, frame, band), `counts` of them a clip's own: (clip, step,
        width), and which steps are a clip's own. SraVaani's differs in two places: it is louder by `scale` after the first
        convolutions, and they never see what a clip is padded with (`hide`)."""
        w, heads = self.w, self.heads
        x = mx.array(frames).astype(self.kind)[..., None]
        for at, groups, stride in ((0, 1, 2), (2, 256, 2), (3, 1, 1), (5, 256, 2), (6, 1, 1)):
            name = f"model.encoder.pre_encode.conv.{at}"
            groups = w[f"{name}.weight"].shape[0] if groups > 1 else 1
            if hide:
                x = x * (mx.arange(x.shape[1])[None] < mx.array(counts)[:, None])[..., None, None]
            x = mx.conv2d(x, w[f"{name}.weight"], stride, 1 if stride == 2 else 0, groups=groups) + w[f"{name}.bias"]
            x = x if at in (2, 5) else mx.maximum(x, 0)
            counts = (counts - 1) // 2 + 1 if stride == 2 else counts
        if hide:
            x = x * (mx.arange(x.shape[1])[None] < mx.array(counts)[:, None])[..., None, None]
        x = self._linear("model.encoder.pre_encode.out", x.transpose(0, 1, 3, 2).flatten(2)) * scale
        size, steps, width = x.shape
        own = mx.arange(steps)[None] < mx.array(counts)[:, None]
        apart = mx.where(own, 0.0, FAR).astype(self.kind)[:, None, None]

        place = np.arange(steps - 1, -steps, -1)[:, None] * np.exp(np.arange(0, width, 2) * -(math.log(10000.0) / width))
        places = np.empty((2 * steps - 1, width), np.float32)
        places[:, ::2], places[:, 1::2] = np.sin(place), np.cos(place)
        places = mx.array(places).astype(self.kind)
        each = width // heads
        split = lambda y: y.reshape(*y.shape[:-1], heads, each).swapaxes(-2, -3)

        for n in range(self.layers):
            layer = f"model.encoder.layers.{n}"

            def forward(name, y):
                y = self._linear(f"{layer}.{name}.linear1", self._norm(f"{layer}.norm_{name}", y))
                return self._linear(f"{layer}.{name}.linear2", y * mx.sigmoid(y)) * 0.5
            x = x + forward("feed_forward1", x)

            y = self._norm(f"{layer}.norm_self_att", x)
            q, k, v = (split(self._linear(f"{layer}.self_attn.linear_{part}", y)) for part in "qkv")
            p = split(places @ w[f"{layer}.self_attn.linear_pos.weight"].T)
            bias = lambda part: w[f"{layer}.self_attn.pos_bias_{part}"][:, None]
            far = (q + bias("v")) @ p.swapaxes(-1, -2)  # how far apart two steps are: (clip, head, step, 2 steps - 1)
            far = mx.pad(far, ((0, 0), (0, 0), (0, 0), (1, 0))).reshape(size, heads, 2 * steps, steps)[:, :, 1:].reshape(size, heads, steps, -1)[..., :steps]
            y = mx.fast.scaled_dot_product_attention(q + bias("u"), k, v, scale=1 / math.sqrt(each), mask=far / math.sqrt(each) + apart)
            x = x + self._linear(f"{layer}.self_attn.linear_out", y.swapaxes(1, 2).flatten(2))

            y = self._linear(f"{layer}.conv.pointwise_conv1", self._norm(f"{layer}.norm_conv", x))
            y = y[..., :width] * mx.sigmoid(y[..., width:]) * own[..., None]
            deep = w[f"{layer}.conv.depthwise_conv.weight"]
            y = mx.conv1d(y, deep, padding=deep.shape[1] // 2, groups=width) + w[f"{layer}.conv.depthwise_conv.bias"]
            mean, spread, by, plus = (w[f"{layer}.conv.batch_norm.{part}"] for part in ("running_mean", "running_var", "weight", "bias"))
            by = by / mx.sqrt(spread + 1e-5)
            y = (y * by + (plus - mean * by)).astype(self.kind)
            x = x + self._linear(f"{layer}.conv.pointwise_conv2", y * mx.sigmoid(y))

            x = self._norm(f"{layer}.norm_out", x + forward("feed_forward2", x))
        mx.eval(x)
        return x, own


class Reader(Listener):
    """Core or Flex from its folder of files; `code`: the folder with the tokenizer's Python (Core's)."""

    def __init__(self, folder: Path, code: Path, kind: mx.Dtype = HALF):
        self.config = json.loads((folder / "config.json").read_text())
        super().__init__(self.config["encoder_layers"], self.config["encoder_attention_heads"], kind)
        spec = importlib.util.spec_from_file_location("bodhan_tokenizer", code / "tokenization_indic_canary.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.tokenizer = module.IndicCanaryTokenizer(str(folder / module.SPL_FILE), str(folder / module.MULTI_FILE))
        heard = mx.load(str(folder / "feature_extractor.safetensors"))
        self.bank, self.window = np.array(heard["fb"])[0], np.array(heard["window"])
        self.put_all({name: value for name, value in small.read(folder / "model.safetensors").items() if mx.issubdtype(value.dtype, mx.floating)})  # read when it is used

    def tune(self, layers: dict[str, tuple[np.ndarray, np.ndarray]], strength: float) -> None:
        """Adds trained low-rank weights, {layer: (down, up)}. Nothing is changed when one does not fit."""
        if not layers or any(self.w.get(f"{name}.weight", mx.zeros(0)).shape != (up.shape[0], down.shape[1]) for name, (down, up) in layers.items()):
            raise ValueError("its layers are not the model's")
        for name, (down, up) in layers.items():
            more = strength * mx.array(up, mx.float32) @ mx.array(down, mx.float32)
            self.w[f"{name}.weight"] = (self.w[f"{name}.weight"].astype(mx.float32) + more).astype(self.kind)
        mx.eval([self.w[f"{name}.weight"] for name in layers])

    def encoded(self, clips: list[np.ndarray]) -> tuple[mx.array, mx.array]:
        """The encoder's view of several clips (clip, step, width), and which steps are a clip's own."""
        return self.heard_in(*features(clips, self.bank, self.window))

    def _split(self, x: mx.array) -> mx.array:
        heads = self.config["decoder_attention_heads"]
        return x.reshape(*x.shape[:2], heads, -1).swapaxes(1, 2)

    def crossed(self, states: mx.array) -> list[tuple[mx.array, mx.array]]:
        """Per decoder layer, what its attention over the sound needs: the same for all texts of a clip. In one piece in memory, so that it is read once for all of them."""
        names = [f"model.decoder.layers.{n}.second_sub_layer" for n in range(self.config["decoder_layers"])]
        out = [tuple(mx.contiguous(self._split(self._linear(f"{name}.{part}", states))) for part in ("key_net", "value_net")) for name in names]
        mx.eval(out)
        return out

    def _next(self, tokens: mx.array, places: mx.array, cross: list, apart: mx.array, kept: list, used: int, sees: mx.array | str) -> mx.array:
        """Scores of the token after `tokens` (clip, token), which stand at `places` of their text. `kept`, a clip's written tokens for
        every layer, takes them in from `used` on; `sees` says which of those each token may look at."""
        w = self.w
        x = w["model.decoder.embedding.token_embedding.weight"][tokens] + w["model.decoder.embedding.position_embedding.pos_enc"][places]
        x = self._norm("model.decoder.embedding.layer_norm", x)
        scale, upto = 1 / math.sqrt(x.shape[-1] // self.config["decoder_attention_heads"]), used + tokens.shape[1]
        for n in range(self.config["decoder_layers"]):
            layer = f"model.decoder.layers.{n}"
            y = self._norm(f"{layer}.layer_norm_1", x)
            q, k, v = (self._split(self._linear(f"{layer}.first_sub_layer.{part}_net", y)) for part in ("query", "key", "value"))
            kept[n][0][:, :, used:upto], kept[n][1][:, :, used:upto] = k, v
            y = mx.fast.scaled_dot_product_attention(q, *(part[:, :, :upto] for part in kept[n]), scale=scale, mask=sees)
            x = x + self._linear(f"{layer}.first_sub_layer.out_projection", y.swapaxes(1, 2).flatten(2))
            q = self._split(self._linear(f"{layer}.second_sub_layer.query_net", self._norm(f"{layer}.layer_norm_2", x)))
            y = mx.fast.scaled_dot_product_attention(q, *cross[n], scale=scale, mask=apart)
            x = x + self._linear(f"{layer}.second_sub_layer.out_projection", y.swapaxes(1, 2).flatten(2))
            y = self._linear(f"{layer}.third_sub_layer.dense_in", self._norm(f"{layer}.layer_norm_3", x))
            x = x + self._linear(f"{layer}.third_sub_layer.dense_out", mx.maximum(y, 0))
        x = self._norm("model.decoder.final_layer_norm", x)
        scores = (x @ w["model.decoder.embedding.token_embedding.weight"].T + w["lm_head.bias"]).astype(mx.float32)
        return scores - mx.logsumexp(scores, -1, keepdims=True)

    def _begun(self, prompt: list[int], clips: int, cross: list, apart: mx.array, room: int = 0) -> tuple[mx.array, list]:
        """Scores of each clip's first token, and the memory of its written ones, the prompt in it and `room` for more."""
        heads = self.config["decoder_attention_heads"]
        blank = lambda: mx.zeros((clips, heads, len(prompt) + room, cross[0][0].shape[-1]), self.kind)
        kept = [[blank(), blank()] for _ in cross]
        return self._next(mx.array([prompt] * clips), mx.arange(len(prompt)), cross, apart, kept, 0, "causal")[:, -1], kept

    def heard(self, clips: list[np.ndarray], codes: list[str]) -> list[tuple[str, float]]:
        """The likeliest of the languages `codes` in each clip, and how likely the model finds it among all it knows."""
        states, own = self.encoded(clips)
        scores, _ = self._begun(self.tokenizer.encode_prompt(codes[0])[:3], len(clips), self.crossed(states), mx.where(own, 0.0, FAR).astype(self.kind)[:, None, None])
        shares = np.exp(np.array(scores[:, mx.array([self.tokenizer.spl.piece_to_id(f"<|{code}|>") for code in codes])]))
        return [(codes[int(row.argmax())], float(row.max())) for row in shares]

    def names(self, words: list[str], lift: float = LIFT) -> Names | None:
        """The names to expect, as the tokens the model writes them with."""
        pieces, first = self.tokenizer.multi, self.tokenizer.spl_size
        spelled = [ids for ids in map(pieces.encode, words) if ids and pieces.unk_id() not in ids]  # else it holds a letter the model cannot write
        if not spelled:
            return None
        begins = np.array([True] * first + [not pieces.id_to_piece(n)[:1].isalnum() and not unicodedata.category(pieces.id_to_piece(n)[:1] or " ").startswith("M")
                                            for n in range(self.tokenizer.multi_size)])
        return Names([[first + n for n in ids] for ids in spelled], begins, lift)

    def written(self, clips: list[np.ndarray], language: str, repeats: int = 0, beams: int = 1, names: Names | None = None,
                ended: Callable[[int, str], None] | None = None) -> list[str]:
        """What is said in several clips, numbers as digits and English as the model writes it. `repeats`: see bodhan.unstuck;
        `beams`: how many texts are followed side by side; `names`: which to expect; `ended` is told each clip's text once it is written. The open texts of a clip are nearly the same, so each token is
        kept once and a mask (`sees`) tells which of them belong to which text: nothing is copied when one text grows out of another."""
        prompt = self.tokenizer.encode_prompt(language, itn=True)
        parts = [self.encoded(clips[i:i + TOGETHER]) for i in range(0, len(clips), TOGETHER)]
        steps = max(own.shape[1] for _, own in parts)
        states = mx.concatenate([mx.pad(x, ((0, 0), (0, steps - x.shape[1]), (0, 0))) for x, _ in parts])
        own = mx.concatenate([mx.pad(own, ((0, 0), (0, steps - own.shape[1]))) for _, own in parts])
        cross, apart = self.crossed(states), mx.where(own, 0.0, FAR).astype(self.kind)[:, None, None]
        del parts, states
        texts, live, at = [Beams(prompt, beams, repeats, names) for _ in clips], list(range(len(clips))), len(prompt)
        most = (1 + len(ENDS)) * beams + (RUN if repeats else 0)
        scores, kept = self._begun(prompt, len(clips), cross, apart)
        used = full = at  # tokens in the memory, and how many it has room for
        sees = np.ones((len(clips), 1, at), bool)  # (clip, text, token)
        still = set(live)
        while True:
            scores = scores.reshape(len(live), -1, scores.shape[-1])
            ranked = scores
            if names:
                up = [(place, row, token, lift) for place, clip in enumerate(live) for row, at_name in enumerate(texts[clip].places) for token, lift in names.lifts(at_name).items()]
                *where, lift = (mx.array(part) for part in zip(*up))
                ranked = scores.at[tuple(where)].add(lift)
            top = mx.argpartition(-ranked, most, -1)[..., :most]
            likely = mx.take_along_axis(scores, top, -1)
            mx.eval(top, likely, kept)
            grown = [texts[clip].grow(*row) if texts[clip].open else [] for clip, *row in zip(live, np.array(likely), np.array(top))]
            stay = [place for place, rows in enumerate(grown) if rows]
            for clip in still.difference(live[place] for place in stay) if ended else ():
                still.remove(clip)
                ended(clip, self.tokenizer.decode(texts[clip].best()))
            if not stay:
                return [self.tokenizer.decode(text.best()) for text in texts]
            wide, fewer = len(grown[stay[0]]), len(stay) <= (1 - ENDED) * len(live)
            if fewer:
                live, grown, sees, which = [live[place] for place in stay], [grown[place] for place in stay], sees[stay], mx.array(stay)
                cross, apart = [(k[which], v[which]) for k, v in cross], apart[which]
            sees = np.stack([row[rows] if rows else np.zeros((wide, used), bool) for row, rows in zip(sees, grown)])
            if fewer or used + wide > full:
                seen = sees.any(1)
                used = int(seen.sum(1).max())
                full = used + ROOM * wide
                order = np.argsort(~seen, axis=1, kind="stable")[:, :used]  # a clip's own first, in the order they were written
                sees, pick = np.take_along_axis(sees, order[:, None], 2), mx.array(order)[:, None, :, None]
                for n, pair in enumerate(kept):
                    pair[:] = [mx.pad(mx.take_along_axis(part[which] if fewer else part, pick, 2), ((0, 0), (0, 0), (0, full - used), (0, 0))) for part in pair]
                    mx.eval(pair, cross[n])  # one layer after the other: never twice the whole
            sees = np.concatenate([sees, np.broadcast_to(np.eye(wide, dtype=bool), (len(live), wide, wide))], 2)
            tokens = mx.array([[said[-1] for _, said in texts[clip].open] or [0] * wide for clip in live])
            scores = self._next(tokens, mx.array([at]), cross, apart, kept, used, mx.array(sees)[:, None])
            used, at = used + wide, at + 1
